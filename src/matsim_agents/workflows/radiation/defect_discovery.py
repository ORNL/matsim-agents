##############################################################################
# Copyright (c) 2026, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of MATSIM-AGENTS and is distributed under a BSD 3-clause #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# SPDX-License-Identifier: BSD-3-Clause                                      #
##############################################################################

"""Select observed cascade defects for active learning and prepare candidate pathways."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.io.jsonio import decode

from matsim_agents.backends.dft.base import DFTResult
from matsim_agents.backends.dft.qe_neb import QENebConfig, QENebMagnetism
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.execution.locking import exclusive_lock
from matsim_agents.science.defects.point_defects import (
    DefectConfiguration,
    DefectSite,
    DefectSpec,
    geometry_fingerprint,
)
from matsim_agents.science.magnetism.defects import check_neb_magnetic_compatibility
from matsim_agents.science.magnetism.survey import (
    SURVEY_MODES,
    MagneticSurvey,
    derive_survey_for_defect,
    survey_configurations,
)
from matsim_agents.science.neb.endpoints import generate_frenkel_recombination
from matsim_agents.science.neb.serialization import read_pathway
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.config import ALConfig
from matsim_agents.workflows.active_learning.dft_attempts import read_attempts
from matsim_agents.workflows.active_learning.labelling import _completed_dft_count
from matsim_agents.workflows.active_learning.loop import run_active_learning
from matsim_agents.workflows.neb.workflow import PLAN_FILE, read_neb_plan, run_neb_workflow
from matsim_agents.workflows.radiation.neb_execution import NebExecutionSpec, run_checked_neb

CascadeRoundSampler = Callable[[ALConfig, int, Calculator], tuple[list[dict], Path, str]]


def _read_structure(tasks_dir: Path, artifact: dict[str, str]) -> Atoms:
    path = tasks_dir / artifact["path"]
    if not path.is_file() or sha256_file(path) != artifact["sha256"]:
        raise ValueError(f"cascade structure is missing or changed: {path}")
    atoms = decode(path.read_text())
    if not isinstance(atoms, Atoms):
        raise ValueError(f"cascade structure is not an ASE Atoms object: {path}")
    return atoms


def build_candidates(
    records: list[dict], tasks_dir: Path, *, campaign_id: str, potential_id: str
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    """Load unambiguous surviving defects; retain rejected records and their reasons."""
    candidates: list[Candidate] = []
    rejected: list[dict[str, Any]] = []
    for record in records:
        reasons = []
        if not record["numerically_stable"]:
            reasons.append("numerically unstable")
        if not record["boundary_ok"]:
            reasons.append("boundary contaminated")
        ws = record["wigner_seitz"]
        if ws["n_ambiguous"]:
            reasons.append("ambiguous Wigner-Seitz assignments")
        damage = record["n_vacancies"] + record["n_interstitials"] + record["n_antisites"]
        if not damage:
            reasons.append("no observed defects")
        if reasons:
            rejected.append({"task_id": record["id"], "reasons": reasons})
            continue
        atoms = _read_structure(tasks_dir, record["defect_structures"]["final"])
        if "atom_id" not in atoms.arrays:
            atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
        fingerprint = geometry_fingerprint(atoms)
        candidate_id = f"cascade-{sha256_json([campaign_id, record['event_id'], fingerprint])[:20]}"
        candidates.append(
            Candidate(
                candidate_id=candidate_id,
                atoms=atoms,
                sampling_method="cascade",
                parent_id=record["event_id"],
                sampling_run_id=campaign_id,
                geometry_fingerprint=fingerprint,
                model_id=potential_id,
                provenance={
                    "cascade_task_id": record["id"],
                    "pka_event_id": record["event_id"],
                    "pka_spectrum_sha256": record["spectrum_sha256"],
                    "pka_channel": record.get("reaction") or record["spectrum_channel"],
                    "pka_recoil_species": record["recoil_species"],
                    "pka_energy_eV": record["energy_eV"],
                    "pka_bin_probability": record["event_probability"],
                    "pka_probability_basis": record["event_probability_basis"],
                    "pka_bin": json.dumps(record["spectrum_bin"]),
                    "pka_bin_low_mev": record["spectrum_bin_low_mev"],
                    "pka_bin_high_mev": record["spectrum_bin_high_mev"],
                    "cascade_seed": record["seed"],
                    "cascade_temperature_K": record["temperature_K"],
                    "cascade_execution_fingerprint": record["execution_fingerprint"],
                    "cascade_reference_sha256": record["defect_structures"]["reference"]["sha256"],
                    "cascade_final_sha256": record["defect_structures"]["final"]["sha256"],
                    "cascade_qualification": record["qualification"],
                    "cascade_sampling": (
                        "targeted_coverage" if "target_spectrum_bin" in record else "rate_sampled"
                    ),
                },
                metadata={
                    "cascade_vacancies": record["n_vacancies"],
                    "cascade_interstitials": record["n_interstitials"],
                    "cascade_antisites": record["n_antisites"],
                    "cascade_damage_count": damage,
                    "cascade_ws_ambiguous": ws["n_ambiguous"],
                },
            )
        )
    return candidates, rejected


def select_defects(
    candidates: list[Candidate],
    scores: np.ndarray,
    limit: int,
    *,
    max_candidates: int,
    coverage_quota: int,
    damage_quota: int,
) -> list[Candidate]:
    """Reserve rare-bin and high-damage slots, then use measured uncertainty."""
    if len(scores) != len(candidates):
        raise ValueError("one uncertainty score is required per cascade candidate")
    limit = min(limit, max_candidates)
    chosen: list[int] = []
    bins: dict[str, list[int]] = {}
    for i, candidate in enumerate(candidates):
        bins.setdefault(candidate.provenance["pka_bin"], []).append(i)
    ordered_bins = sorted(
        bins,
        key=lambda key: (
            min(candidates[i].provenance["pka_bin_probability"] for i in bins[key]),
            key,
        ),
    )
    for key in ordered_bins[: min(coverage_quota, limit)]:
        chosen.append(
            max(bins[key], key=lambda i: (candidates[i].metadata["cascade_damage_count"], -i))
        )
    remaining = [i for i in range(len(candidates)) if i not in chosen]
    remaining.sort(key=lambda i: (-candidates[i].metadata["cascade_damage_count"], i))
    chosen.extend(remaining[: min(damage_quota, max(0, limit - len(chosen)))])
    remaining = [i for i in range(len(candidates)) if i not in chosen and np.isfinite(scores[i])]
    remaining.sort(key=lambda i: (-float(scores[i]), i))
    chosen.extend(remaining[: max(0, limit - len(chosen))])
    return [candidates[i] for i in chosen]


def write_selection(
    path: Path, candidates: list[Candidate], all_candidates: list[Candidate], scores: np.ndarray
) -> None:
    by_id = {
        candidate.candidate_id: float(score)
        for candidate, score in zip(all_candidates, scores, strict=True)
    }
    payload = [
        {
            "candidate_id": candidate.candidate_id,
            "uncertainty": (
                by_id[candidate.candidate_id]
                if np.isfinite(by_id[candidate.candidate_id])
                else None
            ),
            "provenance": candidate.provenance,
            "metadata": candidate.metadata,
        }
        for candidate in candidates
    ]
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _frenkel_pair(candidate: Candidate, record: dict, tasks_dir: Path):
    ws = record["wigner_seitz"]
    if len(ws["vacant_sites"]) != 1 or len(ws["interstitial_atoms"]) != 1 or ws["antisites"]:
        raise ValueError("only a single Frenkel pair without antisites is supported")
    vacancy = int(ws["vacant_sites"][0])
    interstitial = int(ws["interstitial_atoms"][0])
    if vacancy != interstitial:
        raise ValueError("vacancy and interstitial atom identities do not match")
    parent = _read_structure(tasks_dir, record["defect_structures"]["reference"])
    parent.positions += np.asarray(ws["translation"], dtype=float)
    initial = candidate.atoms.copy()
    symbol = parent[vacancy].symbol
    config = DefectConfiguration(
        config_id=candidate.candidate_id,
        parent_id=record["event_id"],
        spec=DefectSpec(defect_type="frenkel_pair", site_indices=(vacancy,)),
        n_parent_atoms=len(parent),
        n_atoms=len(initial),
        cell=tuple(tuple(float(value) for value in row) for row in parent.cell.array),
        sites=(
            DefectSite(
                role="vacancy",
                species=symbol,
                atom_id=vacancy,
                lattice_site=vacancy,
                position=tuple(parent.positions[vacancy]),
            ),
            DefectSite(
                role="interstitial",
                species=initial[interstitial].symbol,
                atom_id=interstitial,
                position=tuple(initial.positions[interstitial]),
            ),
        ),
        geometry_fingerprint=candidate.geometry_fingerprint,
    )
    return generate_frenkel_recombination(initial, config, parent)


def prepare_pathways(
    candidates: list[Candidate],
    records: list[dict],
    tasks_dir: Path,
    directory: Path,
    config: QENebConfig,
    budget: int,
    magnetic_survey: MagneticSurvey,
    magnetic_nn_cutoff_A: float,
) -> list[dict[str, Any]]:
    """Prepare all matching magnetic states of supported paths, without dispatch."""
    if config.nspin != 1 or config.starting_magnetization or config.magnetic_config is not None:
        raise ValueError("NEB base config must be nonmagnetic; the magnetic survey sets each path")
    by_task = {record["id"]: record for record in records}
    results: list[dict[str, Any]] = []
    prepared = (
        {
            path.name
            for path in directory.iterdir()
            if path.is_dir() and (path / PLAN_FILE).is_file()
        }
        if directory.exists()
        else set()
    )
    if len(prepared) > budget:
        raise ValueError(f"{directory}: existing NEB plans exceed the configured budget")
    for candidate in candidates:
        record = by_task[candidate.provenance["cascade_task_id"]]
        try:
            pair = _frenkel_pair(candidate, record, tasks_dir)
        except ValueError as exc:
            results.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "status": "unsupported",
                    "reason": str(exc),
                }
            )
            continue
        modes = (
            SURVEY_MODES
            if set(magnetic_survey.elements) & set(pair.initial.get_chemical_symbols())
            else ("nonmagnetic",)
        )
        state_ids = [f"{candidate.candidate_id}-{mode}" for mode in modes]
        needed = sum(state_id not in prepared for state_id in state_ids)
        if len(prepared) + needed > budget:
            results.append({"candidate_id": candidate.candidate_id, "status": "budget_exhausted"})
            continue
        parent = _read_structure(tasks_dir, record["defect_structures"]["reference"])
        parent.set_array("atom_id", np.arange(len(parent), dtype=np.int64))
        parent_states = survey_configurations(
            parent, candidate.parent_id, magnetic_survey, nn_cutoff_A=magnetic_nn_cutoff_A
        )
        initial_states = derive_survey_for_defect(
            parent_states, pair.initial, candidate.candidate_id, "cascade", magnetic_survey
        )
        final_states = derive_survey_for_defect(
            parent_states, pair.final, candidate.candidate_id, "cascade", magnetic_survey
        )
        if tuple(state.mode for state in initial_states) != modes:
            raise ValueError(f"{candidate.candidate_id}: unexpected magnetic survey states")
        for state_id, initial, final in zip(state_ids, initial_states, final_states, strict=True):
            check = check_neb_magnetic_compatibility((initial, final))
            if not check.compatible:
                raise ValueError(f"{state_id}: incompatible NEB magnetic states: {check.problems}")
            if initial.spin_polarized and not np.array_equal(
                initial.polarizations_for_atoms(pair.initial),
                final.polarizations_for_atoms(pair.initial),
            ):
                raise ValueError(f"{state_id}: endpoint QE polarizations do not match")
            magnetic_config = QENebMagnetism(
                spin_polarized=initial.spin_polarized,
                atom_ids=initial.atom_ids,
                species=initial.species,
                group_labels=initial.group_labels,
                qe_starting_magnetization=initial.qe_starting_magnetization,
            )
            path_config = QENebConfig.model_validate(
                {
                    **config.model_dump(mode="json"),
                    "nspin": 2 if initial.spin_polarized else 1,
                    "magnetic_config": magnetic_config.model_dump(mode="json"),
                }
            )
            path = directory / state_id
            if (path / PLAN_FILE).is_file():
                plan = read_neb_plan(path)
                if plan.transition_id != pair.transition.transition_id:
                    raise ValueError(f"{path}: NEB transition changed on resume")
                stage = QENebConfig.model_validate(
                    {**path_config.model_dump(mode="json"), "workdir": str(path.resolve() / "qe")}
                )
                if plan.config_hash != stage.config_hash():
                    raise ValueError(f"{path}: NEB configuration changed on resume")
                if plan.pathway_id and read_pathway(path / "pathway").pathway_id != plan.pathway_id:
                    raise ValueError(f"{path}: NEB pathway changed on resume")
                if plan.input_sha256 and (
                    not plan.input_path
                    or not Path(plan.input_path).is_file()
                    or sha256_file(Path(plan.input_path)) != plan.input_sha256
                ):
                    raise ValueError(f"{path}: NEB input changed on resume")
            else:
                plan = run_neb_workflow(pair, path_config, path).plan
            prepared.add(state_id)
            results.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "magnetic_state": initial.mode,
                    "status": plan.status,
                    "directory": str(path),
                    "transition_id": plan.transition_id,
                    "pathway_state": plan.pathway_state,
                    "reasons": list(plan.reasons),
                    "warnings": list(plan.warnings),
                }
            )
    return results


def _validate_reference_budget(config: ALConfig) -> None:
    references = config.trainer.training_references
    if references is not None and references.phase_plan is not None:
        raise ValueError(
            "cascade discovery requires a precomputed training reference manifest; "
            "reference DFT is outside the campaign attempt budget"
        )


def _validate_al_config(config: ALConfig, *, minimum_candidates: int, spin_count: int) -> None:
    if config.dft.backend != "qe":
        raise ValueError("cascade magnetic-state labelling requires the QE backend")
    _validate_reference_budget(config)
    if not config.loop.resume:
        raise ValueError("cascade discovery requires resumable active learning")
    if (
        config.loop.max_dft_calculations is None
        or config.loop.max_dft_calculations < minimum_candidates * spin_count
    ):
        raise ValueError("cascade discovery requires an explicit DFT budget covering all quotas")
    if config.acquisition.n_select < minimum_candidates:
        raise ValueError("active-learning n_select must cover the cascade selection quotas")
    if config.acquisition.strategy == "random":
        raise ValueError("cascade discovery requires an uncertainty-based acquisition strategy")
    if config.acquisition.min_uncertainty_eV_per_A != 0:
        raise ValueError("cascade discovery requires min_uncertainty_eV_per_A=0 for coverage")
    if config.sampling is not None and any(
        strategy.method != "md" for strategy in config.sampling.strategies
    ):
        raise ValueError("cascade discovery cannot replace configured non-MD sampling strategies")


def validate_al_config(path: Path, *, minimum_candidates: int, spin_count: int) -> ALConfig:
    config = ALConfig.from_yaml(path)
    _validate_al_config(config, minimum_candidates=minimum_candidates, spin_count=spin_count)
    return config


def run_discovery(
    records: list[dict],
    tasks_dir: Path,
    directory: Path,
    *,
    campaign_id: str,
    potential_id: str,
    al_config: ALConfig,
    max_candidates: int,
    coverage_quota: int,
    damage_quota: int,
    neb_config: QENebConfig,
    neb_budget: int,
    magnetic_survey: MagneticSurvey,
    magnetic_nn_cutoff_A: float,
    dispatch: bool,
    approved_by: str | None,
    neb_execution: NebExecutionSpec | None = None,
    neb_approved_by: str | None = None,
    round_sampler: CascadeRoundSampler | None = None,
) -> dict[str, Any]:
    if neb_approved_by and (not dispatch or neb_execution is None):
        raise ValueError("NEB approval requires dispatch and an NEB execution configuration")
    with exclusive_lock(directory / ".discovery.lock", timeout=0):
        return _run_discovery(
            records,
            tasks_dir,
            directory,
            campaign_id=campaign_id,
            potential_id=potential_id,
            al_config=al_config,
            max_candidates=max_candidates,
            coverage_quota=coverage_quota,
            damage_quota=damage_quota,
            neb_config=neb_config,
            neb_budget=neb_budget,
            magnetic_survey=magnetic_survey,
            magnetic_nn_cutoff_A=magnetic_nn_cutoff_A,
            dispatch=dispatch,
            approved_by=approved_by,
            neb_execution=neb_execution,
            neb_approved_by=neb_approved_by,
            round_sampler=round_sampler,
        )


def _run_discovery(
    records: list[dict],
    tasks_dir: Path,
    directory: Path,
    *,
    campaign_id: str,
    potential_id: str,
    al_config: ALConfig,
    max_candidates: int,
    coverage_quota: int,
    damage_quota: int,
    neb_config: QENebConfig,
    neb_budget: int,
    magnetic_survey: MagneticSurvey,
    magnetic_nn_cutoff_A: float,
    dispatch: bool,
    approved_by: str | None,
    neb_execution: NebExecutionSpec | None,
    neb_approved_by: str | None,
    round_sampler: CascadeRoundSampler | None,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    if coverage_quota < 1 or damage_quota < 1 or coverage_quota + damage_quota >= max_candidates:
        raise ValueError("coverage and damage quotas must leave an uncertainty slot")
    if neb_budget < 1 or not np.isfinite(magnetic_nn_cutoff_A) or magnetic_nn_cutoff_A <= 0:
        raise ValueError("NEB budget and magnetic neighbour cutoff must be positive")
    if al_config.loop.n_iterations > 1 and round_sampler is None:
        raise ValueError("multiple discovery rounds require a cascade sampler")
    candidates, rejected = build_candidates(
        records, tasks_dir, campaign_id=campaign_id, potential_id=potential_id
    )
    for candidate in candidates:
        candidate.provenance["acquisition_model_id"] = al_config.mlip.model_identifier()
    if al_config.loop.max_dft_calculations is None:
        raise ValueError("cascade discovery requires an explicit DFT calculation budget")
    attempt_limit = al_config.loop.max_dft_calculations
    magnetic = bool(
        candidates
        and set(magnetic_survey.elements) & set(candidates[0].atoms.get_chemical_symbols())
    )
    spin_count = 3 if magnetic else 1
    _validate_al_config(
        al_config, minimum_candidates=coverage_quota + damage_quota + 1, spin_count=spin_count
    )
    budget = min(
        max_candidates,
        al_config.acquisition.n_select,
        attempt_limit // spin_count,
    )
    unknown_scores = np.full(len(candidates), np.nan)
    preview = select_defects(
        candidates,
        unknown_scores,
        budget,
        max_candidates=max_candidates,
        coverage_quota=coverage_quota,
        damage_quota=damage_quota,
    )
    write_selection(directory / "preview.json", preview, candidates, unknown_scores)
    pathways = prepare_pathways(
        preview,
        records,
        tasks_dir,
        directory / "neb",
        neb_config,
        neb_budget,
        magnetic_survey,
        magnetic_nn_cutoff_A,
    )
    summary: dict[str, Any] = {
        "state": "awaiting_approval" if candidates else "no_eligible_candidates",
        "n_candidates": len(candidates),
        "magnetic_states_per_candidate": spin_count,
        "rejected": rejected,
        "preview": str(directory / "preview.json"),
        "neb_pathways": pathways,
        "selection_note": (
            "The preview reserves rare-bin and high-damage candidates; uncertainty slots are "
            "selected only when active learning scores the candidates."
        ),
    }

    def update_coverage(selected: list[Candidate], pool: list[Candidate]) -> None:
        available = {candidate.provenance["pka_bin"] for candidate in pool}
        covered = {candidate.provenance["pka_bin"] for candidate in selected}
        summary["selected_bins"] = [json.loads(value) for value in sorted(covered)]
        summary["unselected_candidate_bins"] = [
            json.loads(value) for value in sorted(available - covered)
        ]

    def save() -> None:
        atomic_write_text(
            directory / "discovery.json", json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )

    update_coverage(preview, candidates)
    save()
    if not candidates or not dispatch:
        return summary
    if not approved_by or not approved_by.strip():
        raise PermissionError("cascade DFT dispatch requires an explicit approver")

    active_records = records
    active_tasks_dir = tasks_dir
    active_candidates = candidates
    active_iteration = 0

    def round_dir(iteration: int) -> Path:
        return directory if iteration == 0 else directory / "rounds" / f"round-{iteration:04d}"

    def sampler(
        config: ALConfig, iteration: int, iteration_dir: Path, calculator: Calculator
    ) -> list[Candidate]:
        nonlocal active_records, active_tasks_dir, active_candidates, active_iteration
        active_iteration = iteration
        if iteration:
            attempts = read_attempts(Path(config.loop.out_dir), kind="single_point")
            remaining = attempt_limit - len(attempts)
            minimum = (coverage_quota + damage_quota + 1) * spin_count
            if remaining < minimum and not any(
                attempt["iteration"] == iteration for attempt in attempts
            ):
                round_dir(iteration).mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    round_dir(iteration) / "stopping.json",
                    json.dumps(
                        {
                            "reason": "insufficient_dft_attempt_budget",
                            "remaining_attempts": remaining,
                            "minimum_attempts": minimum,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                )
                return []
            assert round_sampler is not None
            active_records, active_tasks_dir, round_potential = round_sampler(
                config, iteration, calculator
            )
            active_candidates, round_rejected = build_candidates(
                active_records,
                active_tasks_dir,
                campaign_id=campaign_id,
                potential_id=round_potential,
            )
            for candidate in active_candidates:
                candidate.provenance["acquisition_model_id"] = config.mlip.model_identifier()
            round_dir(iteration).mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                round_dir(iteration) / "candidates.json",
                json.dumps(
                    {"n_candidates": len(active_candidates), "rejected": round_rejected},
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        return active_candidates

    def selector(pool: list[Candidate], scores: np.ndarray, limit: int) -> list[Candidate]:
        completed = _completed_dft_count(al_config, Path(al_config.loop.out_dir))
        remaining_geometries = max(0, attempt_limit - completed) // spin_count
        selected = select_defects(
            pool,
            scores,
            min(limit, budget, remaining_geometries),
            max_candidates=max_candidates,
            coverage_quota=coverage_quota,
            damage_quota=damage_quota,
        )
        write_selection(round_dir(active_iteration) / "selection.json", selected, pool, scores)
        records_by_id = {record["id"]: record for record in active_records}
        atomic_write_text(
            round_dir(active_iteration) / "selected-records.json",
            json.dumps(
                {
                    "tasks_dir": str(active_tasks_dir.resolve()),
                    "potential_id": selected[0].model_id if selected else potential_id,
                    "records": [
                        records_by_id[candidate.provenance["cascade_task_id"]]
                        for candidate in selected
                    ],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        summary["neb_pathways"] = prepare_pathways(
            selected,
            active_records,
            active_tasks_dir,
            directory / "neb",
            neb_config,
            neb_budget,
            magnetic_survey,
            magnetic_nn_cutoff_A,
        )
        summary["selected_candidate_ids"] = [candidate.candidate_id for candidate in selected]
        update_coverage(selected, pool)
        atomic_write_text(
            round_dir(active_iteration) / "selection-report.json",
            json.dumps(
                {
                    "neb_pathways": summary["neb_pathways"],
                    "selected_bins": summary["selected_bins"],
                    "unselected_candidate_bins": summary["unselected_candidate_bins"],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        summary["state"] = "labelling"
        summary["approved_by"] = approved_by
        save()
        return selected

    def expand(selected: list[Candidate]) -> list[Candidate]:
        records_by_id = {record["id"]: record for record in active_records}
        variants = []
        for candidate in selected:
            record = records_by_id[candidate.provenance["cascade_task_id"]]
            parent = _read_structure(active_tasks_dir, record["defect_structures"]["reference"])
            parent.set_array("atom_id", np.arange(len(parent), dtype=np.int64))
            states = survey_configurations(
                parent, candidate.parent_id, magnetic_survey, nn_cutoff_A=magnetic_nn_cutoff_A
            )
            states = derive_survey_for_defect(
                states, candidate.atoms, candidate.candidate_id, "cascade", magnetic_survey
            )
            if len(states) != spin_count:
                raise ValueError(f"{candidate.candidate_id}: unexpected magnetic survey size")
            for state in states:
                state_atoms = candidate.atoms.copy()
                state_atoms.arrays.pop("initial_magmoms", None)
                state_atoms.set_initial_magnetic_moments(
                    state.moments_for_atoms(state_atoms)
                    if state.spin_polarized
                    else np.zeros(len(state_atoms))
                )
                variants.append(
                    replace(
                        candidate,
                        candidate_id=f"{candidate.candidate_id}-{state.mode}-{state.fingerprint()[:8]}",
                        atoms=state_atoms,
                        magnetic_config=state,
                        provenance={
                            **candidate.provenance,
                            "cascade_base_candidate_id": candidate.candidate_id,
                            "magnetic_state": state.mode,
                            "magnetic_configuration_id": state.config_id,
                            "magnetic_configuration_sha256": state.fingerprint(),
                            "magnetic_configuration": state.model_dump_json(),
                        },
                    )
                )
        return variants

    def choose_ground_state(
        variants: list[Candidate], results: list[DFTResult]
    ) -> tuple[list[Candidate], list[DFTResult]]:
        result_by_id = {Path(result.work_dir).name: result for result in results}
        groups: dict[str, list[tuple[Candidate, DFTResult]]] = {}
        for variant in variants:
            result = result_by_id[variant.candidate_id]
            groups.setdefault(variant.provenance["cascade_base_candidate_id"], []).append(
                (variant, result)
            )
        outcomes = []
        winners = []
        incomplete = []
        for candidate_id, group in groups.items():
            good = [
                (candidate, result)
                for candidate, result in group
                if result.converged
                and result.energy_eV is not None
                and np.isfinite(result.energy_eV)
            ]
            outcomes.append(
                {
                    "candidate_id": candidate_id,
                    "states": [
                        {
                            "mode": candidate.provenance["magnetic_state"],
                            "converged": result.converged,
                            "energy_eV": (
                                result.energy_eV
                                if result.energy_eV is not None and np.isfinite(result.energy_eV)
                                else None
                            ),
                            "work_dir": result.work_dir,
                        }
                        for candidate, result in group
                    ],
                    "complete": len(good) == spin_count,
                }
            )
            if len(good) != spin_count:
                incomplete.append(candidate_id)
            else:
                winners.append(min(good, key=lambda item: item[1].energy_eV))
        atomic_write_text(
            round_dir(active_iteration) / "magnetic_states.json",
            json.dumps(outcomes, indent=2, sort_keys=True) + "\n",
        )
        if incomplete:
            raise ValueError(f"incomplete magnetic surveys for {', '.join(incomplete)}")
        return [item[0] for item in winners], [item[1] for item in winners]

    al_config.loop.out_dir = directory / "active_learning"
    run_active_learning(
        al_config,
        candidate_sampler=sampler,
        candidate_selector=selector,
        candidate_expander=expand,
        result_filter=choose_ground_state,
        attempt_budget=attempt_limit,
    )
    rounds = []
    for state_path in sorted(al_config.loop.out_dir.glob("iteration_*/state.json")):
        iteration_state = json.loads(state_path.read_text())
        if iteration_state.get("status") != "complete":
            raise ValueError("cascade active-learning iteration did not complete")
        iteration = iteration_state["iteration"]
        selection = round_dir(iteration) / "selection.json"
        selected_ids = (
            [item["candidate_id"] for item in json.loads(selection.read_text())]
            if selection.is_file()
            else []
        )
        if iteration_state["n_selected"] and not selected_ids:
            raise ValueError("active learning completed without a saved cascade selection")
        expanded_ids = iteration_state["selected_candidate_ids"]
        if (
            len(selected_ids) != len(set(selected_ids))
            or len(expanded_ids) != iteration_state["n_selected"]
            or len(expanded_ids) != len(selected_ids) * spin_count
            or any(
                sum(variant.startswith(f"{candidate_id}-") for variant in expanded_ids)
                != spin_count
                for candidate_id in selected_ids
            )
        ):
            raise ValueError("saved cascade selection does not match the iteration state")
        if selected_ids:
            selected_records_file = round_dir(iteration) / "selected-records.json"
            saved_records = json.loads(selected_records_file.read_text())
            saved_tasks = Path(saved_records["tasks_dir"])
            selected, rejected_saved = build_candidates(
                saved_records["records"],
                saved_tasks,
                campaign_id=campaign_id,
                potential_id=saved_records["potential_id"],
            )
            saved_selection = json.loads(selection.read_text())
            if (
                rejected_saved
                or [candidate.candidate_id for candidate in selected] != selected_ids
                or any(
                    any(
                        item["provenance"].get(key) != value
                        for key, value in candidate.provenance.items()
                    )
                    or item["metadata"] != candidate.metadata
                    for candidate, item in zip(selected, saved_selection, strict=True)
                )
            ):
                raise ValueError("saved cascade selection does not match retained structures")
            for record in saved_records["records"]:
                _read_structure(saved_tasks, record["defect_structures"]["reference"])
            prepare_pathways(
                selected,
                saved_records["records"],
                saved_tasks,
                directory / "neb",
                neb_config,
                neb_budget,
                magnetic_survey,
                magnetic_nn_cutoff_A,
            )
        rounds.append(
            {
                "iteration": iteration,
                "selected_candidate_ids": selected_ids,
                "n_dft_converged": iteration_state["n_dft_converged"],
                "n_dft_failed": iteration_state["n_dft_failed"],
                "training_status": iteration_state["training_status"],
                "training_deferred_reasons": iteration_state["training_deferred_reasons"],
                "model_promoted": iteration_state["model_promoted"],
                "new_logdir": iteration_state["new_logdir"],
                "notes": iteration_state["notes"],
            }
        )
    if not rounds:
        raise ValueError("active learning completed without an iteration state")
    selection_report = round_dir(rounds[-1]["iteration"]) / "selection-report.json"
    if selection_report.is_file():
        summary.update(json.loads(selection_report.read_text()))
    stopping = round_dir(rounds[-1]["iteration"]) / "stopping.json"
    if stopping.is_file():
        summary["stopping"] = json.loads(stopping.read_text())
    elif len(rounds) < al_config.loop.n_iterations:
        summary["stopping"] = {"reason": "dft_calculation_limit_reached"}
    summary["rounds"] = rounds
    summary["selected_candidate_ids"] = rounds[-1]["selected_candidate_ids"]
    summary["n_dft_converged"] = sum(round_["n_dft_converged"] for round_ in rounds)
    summary["n_dft_failed"] = sum(round_["n_dft_failed"] for round_ in rounds)
    summary["training_status"] = rounds[-1]["training_status"]
    summary["training_deferred_reasons"] = rounds[-1]["training_deferred_reasons"]
    summary["model_promoted"] = any(round_["model_promoted"] for round_ in rounds)
    summary["state"] = (
        "complete"
        if (
            len(rounds) == al_config.loop.n_iterations
            and all(round_["selected_candidate_ids"] for round_ in rounds)
            and not summary["n_dft_failed"]
        )
        else "partial"
    )
    summary["approved_by"] = approved_by
    if neb_execution is not None:
        if summary["state"] == "complete":
            summary["neb_execution"] = run_checked_neb(
                directory, rounds, al_config, neb_execution, approved_by=neb_approved_by
            )
        else:
            summary["neb_execution"] = {
                "state": "blocked",
                "reason": "active-learning discovery is incomplete",
            }
        if summary["neb_execution"]["state"] != "complete":
            summary["state"] = "partial"
    save()
    return summary
