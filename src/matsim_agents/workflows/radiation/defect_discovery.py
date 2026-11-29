"""Select observed cascade defects for active learning and prepare candidate pathways."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io.jsonio import decode

from matsim_agents.backends.dft.base import DFTResult
from matsim_agents.backends.dft.qe_neb import QENebConfig
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.execution.locking import exclusive_lock
from matsim_agents.science.defects.point_defects import (
    DefectConfiguration,
    DefectSite,
    DefectSpec,
    geometry_fingerprint,
)
from matsim_agents.science.magnetism.survey import (
    MagneticSurvey,
    derive_survey_for_defect,
    survey_configurations,
)
from matsim_agents.science.neb.endpoints import generate_frenkel_recombination
from matsim_agents.science.neb.serialization import read_pathway
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.config import ALConfig
from matsim_agents.workflows.active_learning.loop import run_active_learning
from matsim_agents.workflows.neb.workflow import PLAN_FILE, read_neb_plan, run_neb_workflow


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
                    "pka_channel": record["spectrum_channel"],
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
) -> list[dict[str, Any]]:
    """Prepare only geometrically supported recombination proposals, without dispatch."""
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
        if candidate.candidate_id not in prepared and len(prepared) >= budget:
            results.append({"candidate_id": candidate.candidate_id, "status": "budget_exhausted"})
            continue
        path = directory / candidate.candidate_id
        if (path / PLAN_FILE).is_file():
            plan = read_neb_plan(path)
            if plan.transition_id != pair.transition.transition_id:
                raise ValueError(f"{path}: NEB transition changed on resume")
            stage = QENebConfig.model_validate(
                {**config.model_dump(mode="json"), "workdir": str(path.resolve() / "qe")}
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
            plan = run_neb_workflow(pair, config, path).plan
        prepared.add(candidate.candidate_id)
        results.append(
            {
                "candidate_id": candidate.candidate_id,
                "status": plan.status,
                "directory": str(path),
                "transition_id": plan.transition_id,
                "pathway_state": plan.pathway_state,
                "reasons": list(plan.reasons),
                "warnings": list(plan.warnings),
            }
        )
    return results


def validate_al_config(path: Path, *, minimum_candidates: int, spin_count: int) -> ALConfig:
    config = ALConfig.from_yaml(path)
    if config.dft.backend != "qe":
        raise ValueError("cascade magnetic-state labelling requires the QE backend")
    if config.loop.n_iterations != 1 or not config.loop.resume:
        raise ValueError("cascade discovery requires one resumable active-learning iteration")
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
) -> dict[str, Any]:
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
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    candidates, rejected = build_candidates(
        records, tasks_dir, campaign_id=campaign_id, potential_id=potential_id
    )
    for candidate in candidates:
        candidate.provenance["acquisition_model_id"] = al_config.mlip.model_identifier()
    if al_config.loop.max_dft_calculations is None:
        raise ValueError("cascade discovery requires an explicit DFT calculation budget")
    magnetic = bool(
        candidates
        and set(magnetic_survey.elements) & set(candidates[0].atoms.get_chemical_symbols())
    )
    spin_count = 3 if magnetic else 1
    budget = min(
        max_candidates,
        al_config.acquisition.n_select,
        al_config.loop.max_dft_calculations // spin_count,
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
        preview, records, tasks_dir, directory / "neb", neb_config, neb_budget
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

    def update_coverage(selected: list[Candidate]) -> None:
        available = {candidate.provenance["pka_bin"] for candidate in candidates}
        covered = {candidate.provenance["pka_bin"] for candidate in selected}
        summary["selected_bins"] = [json.loads(value) for value in sorted(covered)]
        summary["unselected_candidate_bins"] = [
            json.loads(value) for value in sorted(available - covered)
        ]

    def save() -> None:
        atomic_write_text(
            directory / "discovery.json", json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )

    update_coverage(preview)
    save()
    if not candidates or not dispatch:
        return summary
    if not approved_by or not approved_by.strip():
        raise PermissionError("cascade DFT dispatch requires an explicit approver")

    def sampler(config: ALConfig, iteration: int, iteration_dir: Path) -> list[Candidate]:
        return candidates

    def selector(pool: list[Candidate], scores: np.ndarray, limit: int) -> list[Candidate]:
        selected = select_defects(
            pool,
            scores,
            min(limit, budget),
            max_candidates=max_candidates,
            coverage_quota=coverage_quota,
            damage_quota=damage_quota,
        )
        write_selection(directory / "selection.json", selected, pool, scores)
        summary["neb_pathways"] = prepare_pathways(
            selected, records, tasks_dir, directory / "neb", neb_config, neb_budget
        )
        summary["selected_candidate_ids"] = [candidate.candidate_id for candidate in selected]
        update_coverage(selected)
        summary["state"] = "labelling"
        summary["approved_by"] = approved_by
        save()
        return selected

    records_by_id = {record["id"]: record for record in records}

    def expand(selected: list[Candidate]) -> list[Candidate]:
        variants = []
        for candidate in selected:
            record = records_by_id[candidate.provenance["cascade_task_id"]]
            parent = _read_structure(tasks_dir, record["defect_structures"]["reference"])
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
                variants.append(
                    replace(
                        candidate,
                        candidate_id=f"{candidate.candidate_id}-{state.mode}-{state.fingerprint()[:8]}",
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
            directory / "magnetic_states.json",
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
        attempt_budget=al_config.loop.max_dft_calculations,
    )
    selection = directory / "selection.json"
    if not selection.is_file():
        raise ValueError("active learning completed without a saved cascade selection")
    saved = json.loads(selection.read_text())
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    if any(item["candidate_id"] not in by_id for item in saved):
        raise ValueError("saved cascade selection does not match the candidate pool")
    selected = [by_id[item["candidate_id"]] for item in saved]
    state_path = al_config.loop.out_dir / "iteration_0000" / "state.json"
    if not state_path.is_file():
        raise ValueError("active learning completed without an iteration state")
    iteration_state = json.loads(state_path.read_text())
    if iteration_state.get("status") != "complete":
        raise ValueError("cascade active-learning iteration did not complete")
    summary["neb_pathways"] = prepare_pathways(
        selected, records, tasks_dir, directory / "neb", neb_config, neb_budget
    )
    summary["selected_candidate_ids"] = [candidate.candidate_id for candidate in selected]
    update_coverage(selected)
    summary["n_dft_converged"] = iteration_state["n_dft_converged"]
    summary["n_dft_failed"] = iteration_state["n_dft_failed"]
    summary["training_status"] = iteration_state["training_status"]
    summary["training_deferred_reasons"] = iteration_state["training_deferred_reasons"]
    summary["model_promoted"] = iteration_state["model_promoted"]
    summary["state"] = (
        "complete"
        if iteration_state["n_dft_converged"] == len(selected) * spin_count
        and not iteration_state["n_dft_failed"]
        else "partial"
    )
    summary["approved_by"] = approved_by
    save()
    return summary
