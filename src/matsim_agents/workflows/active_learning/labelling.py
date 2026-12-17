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

"""Selection of candidates for DFT labelling, the DFT label cache and provenance."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from matsim_agents.backends.dft.base import DFTJobSpec, make_backend
from matsim_agents.backends.dft.qe_fingerprint import qe_label_stamp
from matsim_agents.backends.dft.runner import run_dft_batch
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY
from matsim_agents.core.restart import KeyedResultLog
from matsim_agents.core.seeding import stream_seed
from matsim_agents.data.governance import (
    structure_identity,
)
from matsim_agents.execution.placement import Placement
from matsim_agents.science.magnetism.results import (
    KEPT_STATE,
    compare_with_request,
    result_from_moments,
)
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.config import (
    ALConfig,
    MDSamplingStrategy,
    SamplingStrategy,
)
from matsim_agents.workflows.active_learning.dft_attempts import (
    ATTEMPTS_DIR,
    create_attempt,
    read_attempts,
    update_attempt,
)
from matsim_agents.workflows.active_learning.dft_protocol import (
    dft_method_signature,
    scientific_dft_payload,
)
from matsim_agents.workflows.active_learning.iteration_state import IterationState
from matsim_agents.workflows.active_learning.uncertainty import select_candidates

log = logging.getLogger(__name__)

CandidateSelector = Callable[[list[Candidate], np.ndarray, int], list[Candidate]]


class DFTDeferred(RuntimeError):
    """Labels remain pending for a fresh scheduler allocation."""


def _save_pending_selection(path: Path, candidates: list[Candidate]) -> None:
    from ase.io.jsonio import encode

    records = []
    for candidate in candidates:
        record = dict(vars(candidate))
        record["magnetic_config"] = (
            candidate.magnetic_config.model_dump(mode="json")
            if candidate.magnetic_config is not None
            else None
        )
        records.append(record)
    atomic_write_text(path, encode(records))


def _load_pending_selection(path: Path) -> list[Candidate]:
    from ase.io.jsonio import decode

    from matsim_agents.science.magnetism.config import MagneticConfiguration

    records = decode(path.read_text())
    for record in records:
        if record["magnetic_config"] is not None:
            record["magnetic_config"] = MagneticConfiguration.model_validate(
                record["magnetic_config"]
            )
    return [Candidate(**record) for record in records]


def _time_deferred(result: Any) -> bool:
    if result.converged:
        return False
    notes = result.notes or ""
    return ("checkpoint refused:" in notes and "s left for a segment" in notes) or (
        result.return_code == 0 and "checkpoint segment" in notes and "): stopped" in notes
    )


class TerminalNoLabelOutcome:
    """Marker for a terminal no-label outcome (e.g., FM collapse) that should not be rerun."""

    def __init__(self, attempt_id: str):
        self.attempt_id = attempt_id
        self.converged = False
        self.backend = None
        self.return_code = None
        self.notes = "Terminal no-label outcome (e.g., FM collapse)"


def _scientific_dft_payload(cfg: ALConfig, elements: set[str]) -> dict[str, Any]:
    return scientific_dft_payload(cfg.dft, elements)


def _dft_method_signature(cfg: ALConfig, elements: set[str]) -> str:
    return dft_method_signature(cfg.dft, elements)


def _completed_dft_count(cfg: ALConfig, root: Path) -> int:
    """DFT calculations already spent by completed iterations when resuming."""
    completed_dft = 0
    if cfg.loop.resume:
        for state_path in root.glob("iteration_*/state.json"):
            state_data = json.loads(state_path.read_text(encoding="utf-8"))
            if state_data.get("status") == "complete":
                completed_dft += int(state_data.get("n_dft_converged", 0)) + int(
                    state_data.get("n_dft_failed", 0)
                )
    return completed_dft


def _select_for_labelling(
    cfg: ALConfig,
    candidates: list,
    primary_calc: Any,
    ensemble_calcs: list,
    i: int,
    completed_dft: int,
    state: IterationState,
    selector: CandidateSelector | None = None,
) -> list:
    """Score sampling candidates and pick those to label within the remaining DFT budget."""
    t0 = time.time()
    _validate_candidate_ids(candidates)
    selected, scores = select_candidates(
        candidates,
        cfg.acquisition,
        primary_calculator=primary_calc,
        ensemble_calculators=ensemble_calcs or None,
        seed=stream_seed(cfg.random_seed, "acquisition", i),
    )
    limit = cfg.acquisition.n_select
    if cfg.loop.max_dft_calculations is not None:
        limit = min(limit, max(0, cfg.loop.max_dft_calculations - completed_dft))
    if selector is not None:
        selected = selector(candidates, scores, limit)
        candidates_by_id = {candidate.candidate_id: candidate for candidate in candidates}
        selected_ids = [candidate.candidate_id for candidate in selected]
        if (
            len(selected) > limit
            or len(set(selected_ids)) != len(selected_ids)
            or any(
                candidates_by_id.get(candidate.candidate_id) is not candidate
                for candidate in selected
            )
        ):
            raise ValueError("candidate selector returned invalid or over-budget candidates")
    else:
        selected = selected[:limit]
    state.n_selected = len(selected)
    state.selected_candidate_ids = [candidate.candidate_id for candidate in selected]
    selected_ids = set(state.selected_candidate_ids)
    if cfg.acquisition.strategy != "random":
        for candidate, score in zip(candidates, scores, strict=True):
            candidate.uncertainty = float(score) if np.isfinite(score) else None
    state.candidate_uncertainty = {
        candidate.candidate_id: candidate.uncertainty
        for candidate in candidates
        if candidate.candidate_id in selected_ids and candidate.uncertainty is not None
    }
    finite_scores = scores[np.isfinite(scores)]
    if finite_scores.size:
        state.score_min = float(np.min(finite_scores))
        state.score_max = float(np.max(finite_scores))
        state.score_mean = float(np.mean(finite_scores))
    state.timings_sec["acquisition"] = time.time() - t0
    log.info(
        "Iter %d: selected %d/%d candidates (score min/mean/max = %s/%s/%s)",
        i,
        len(selected),
        len(candidates),
        state.score_min,
        state.score_mean,
        state.score_max,
    )
    return selected


def _label_with_dft(
    cfg: ALConfig,
    selected: list,
    it_dir: Path,
    i: int,
    state: IterationState,
    placement: Placement,
    *,
    attempt_budget: int | None = None,
) -> tuple[list, Any]:
    """Run single-point DFT for the selected candidates and record outcome counts."""
    t0 = time.time()
    _validate_candidate_ids(selected)
    backend = make_backend(cfg.dft)
    state.dft_backend = backend.name
    for cand in selected:
        if cand.magnetic_config is not None:
            cand.magnetic_config.check_site_moments(cand.atoms)
    specs = [
        DFTJobSpec(
            job_id=cand.candidate_id,
            atoms=cand.atoms,
            work_dir="",
            magnetic_config=cand.magnetic_config,
        )
        for cand in selected
    ]
    ledger = it_dir.parent / _DFT_LABEL_CACHE / f"{it_dir.name}.jsonl"
    cached = _load_dft_labels(ledger)
    reused: dict[str, Any] = {}
    pending = []
    terminal_outcomes: dict[str, str] = {}  # job_id -> attempt_id for terminal outcomes
    for spec in specs:
        result = cached.get(_dft_label_key(cfg, spec))
        if (
            result is None
            or result.backend != backend.name
            or not _cached_attempt_valid(it_dir.parent, i, spec, result, cfg)
        ):
            # Check if this spec has a terminal no-label outcome (e.g., FM collapse) from a
            # previous iteration; if so, skip rerunning it.
            terminal = False
            terminal_attempt_id = None
            for attempt_record in read_attempts(it_dir.parent, kind="single_point"):
                if attempt_record.get("identity") == spec.job_id:
                    attempt_dir = it_dir.parent / ATTEMPTS_DIR / attempt_record["attempt_id"]
                    if _attempt_has_terminal_outcome(attempt_dir):
                        terminal = True
                        terminal_attempt_id = attempt_record["attempt_id"]
                        break
            if terminal:
                terminal_outcomes[spec.job_id] = terminal_attempt_id
            else:
                pending.append(spec)
            continue
        reused[spec.job_id] = result
    if attempt_budget is not None:
        spent = sum(
            record.get("status") not in {"deferred", "running"}
            for record in read_attempts(it_dir.parent, kind="single_point")
        )
        if spent + len(pending) > attempt_budget:
            raise ValueError(
                f"DFT attempt budget exhausted: {spent} spent, {len(pending)} needed, "
                f"limit {attempt_budget}"
            )
    for spec in pending:
        from ase.io.jsonio import encode

        matching = [
            record
            for record in read_attempts(it_dir.parent, kind="single_point")
            if record.get("status") in {"deferred", "running"}
            and record.get("iteration") == i
            and record.get("identity") == spec.job_id
            and record.get("structure_identity") == structure_identity(spec.atoms)
            and record.get("method_signature")
            == _dft_method_signature(cfg, set(spec.atoms.get_chemical_symbols()))
            and record.get("magnetic_fingerprint")
            == (spec.magnetic_config.fingerprint() if spec.magnetic_config is not None else None)
        ]
        attempt = (
            it_dir.parent / ATTEMPTS_DIR / matching[-1]["attempt_id"]
            if matching
            else create_attempt(
                it_dir.parent, iteration=i, kind="single_point", identity=spec.job_id
            )
        )
        atomic_write_text(attempt / "structure.json", encode(spec.atoms))
        update_attempt(
            attempt,
            status="running",
            backend=backend.name,
            structure_identity=structure_identity(spec.atoms),
            method_signature=_dft_method_signature(cfg, set(spec.atoms.get_chemical_symbols())),
            magnetic_fingerprint=(
                spec.magnetic_config.fingerprint() if spec.magnetic_config is not None else None
            ),
        )
        spec.work_dir = str(attempt / spec.job_id)
    if reused:
        log.info("Iter %d: reusing %d saved DFT labels from %s", i, len(reused), ledger)
    state.n_dft_reused = len(reused)

    if terminal_outcomes:
        log.info(
            "Iter %d: %d specs have terminal no-label outcomes (not rerunning)",
            i,
            len(terminal_outcomes),
        )

    by_job = dict(reused)
    # Add terminal outcomes to by_job with marker objects
    for job_id, attempt_id in terminal_outcomes.items():
        by_job[job_id] = TerminalNoLabelOutcome(attempt_id)

    def save(spec: DFTJobSpec, result: Any) -> None:
        from matsim_agents.backends.dft.qe_fm_collapse import STOP_REASON

        by_job[spec.job_id] = result
        hashes = _artifact_hashes(Path(spec.work_dir), backend.name) if result.converged else {}

        # FM collapse is a terminal no-label outcome: stopped by the watcher, will be rerun
        # with SCF fallback mixing in a later iteration. Mark it so it is not rerun on resume.
        status = (
            "converged" if result.converged else "deferred" if _time_deferred(result) else "failed"
        )
        attempt_fields = {
            "status": status,
            "return_code": result.return_code,
            "notes": result.notes,
            "artifact_sha256": hashes,
        }
        if not result.converged and result.notes and STOP_REASON in result.notes:
            attempt_fields["no_label_terminal"] = True

        update_attempt(Path(spec.work_dir).parent, **attempt_fields)
        if result.converged:
            _save_dft_label(ledger, _dft_label_key(cfg, spec), result)

    run_dft_batch(pending, backend, placement.pool("dft"), on_complete=save)
    results = [by_job[spec.job_id] for spec in specs]
    n_ok = sum(1 for r in results if r.converged)
    n_terminal = sum(1 for r in results if isinstance(r, TerminalNoLabelOutcome))
    state.n_dft_converged = n_ok
    state.n_dft_deferred = sum(_time_deferred(result) for result in results)
    state.n_dft_failed = len(results) - n_ok - n_terminal - state.n_dft_deferred
    state.timings_sec["dft"] = time.time() - t0
    log.info(
        "Iter %d: %s converged=%d failed=%d terminal=%d",
        i,
        backend.name.upper(),
        n_ok,
        state.n_dft_failed,
        n_terminal,
    )

    if state.n_dft_deferred:
        raise DFTDeferred(f"{state.n_dft_deferred} DFT labels deferred until a fresh allocation")
    if cfg.loop.fail_fast and state.n_dft_failed:
        raise RuntimeError(f"{state.n_dft_failed} {backend.name} jobs failed and fail_fast=True")
    return results, backend


_DFT_LABEL_CACHE = "dft_label_cache"


def _validate_candidate_ids(candidates: list) -> None:
    ids = [candidate.candidate_id for candidate in candidates]
    if any(
        not isinstance(value, str) or not value or value in {".", ".."} or Path(value).name != value
        for value in ids
    ):
        raise ValueError("candidate IDs must be nonempty single path components")
    if len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be unique within an iteration")


def _cached_attempt_valid(
    root: Path, iteration: int, spec: DFTJobSpec, result: Any, cfg: ALConfig
) -> bool:
    work_dir = Path(result.work_dir)
    attempt = work_dir.parent
    if work_dir.name != spec.job_id or attempt.parent.resolve() != (root / ATTEMPTS_DIR).resolve():
        return False
    if not work_dir.is_dir() or not (attempt / "attempt.json").is_file():
        return False
    record = json.loads((attempt / "attempt.json").read_text(encoding="utf-8"))
    hashes = record.get("artifact_sha256")
    if not isinstance(hashes, dict) or not hashes:
        return False
    try:
        if hashes != _artifact_hashes(work_dir, result.backend):
            return False
    except FileNotFoundError:
        return False
    return (
        record.get("attempt_id") == attempt.name
        and record.get("iteration") == iteration
        and record.get("kind") == "single_point"
        and record.get("identity") == spec.job_id
        and record.get("status") == "converged"
        and record.get("backend") == result.backend
        and record.get("structure_identity") == structure_identity(spec.atoms)
        and record.get("method_signature")
        == _dft_method_signature(cfg, set(spec.atoms.get_chemical_symbols()))
        and record.get("magnetic_fingerprint")
        == (spec.magnetic_config.fingerprint() if spec.magnetic_config is not None else None)
        and result.converged
    )


def _attempt_has_terminal_outcome(attempt_dir: Path) -> bool:
    """True if the attempt holds a terminal outcome that should not be rerun (e.g., FM collapse)."""
    if not (attempt_dir / "attempt.json").is_file():
        return False
    try:
        record = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))
        return bool(record.get("no_label_terminal"))
    except (OSError, json.JSONDecodeError):
        return False


def _artifact_hashes(work_dir: Path, backend: str) -> dict[str, str]:
    if backend == "qe":
        names = ("pw.in", "pw.out")
    elif backend == "vasp":
        names = ("POSCAR", "INCAR", "POTCAR", "vasprun.xml")
        if (work_dir / "KPOINTS").exists():
            names += ("KPOINTS",)
    else:
        raise ValueError(f"unsupported DFT backend {backend!r} for attempt archive")
    return {name: sha256_file(work_dir / name) for name in names}


def _dft_label_key(cfg: ALConfig, spec: DFTJobSpec) -> str:
    elements = set(spec.atoms.get_chemical_symbols())
    parts = [spec.job_id, structure_identity(spec.atoms), _dft_method_signature(cfg, elements)]
    if spec.magnetic_config is not None:
        parts.append(spec.magnetic_config.fingerprint())
    return "|".join(parts)


def _dft_label_log(ledger: Path) -> KeyedResultLog:
    from ase.io.jsonio import decode, encode

    return KeyedResultLog(ledger, encode=encode, decode=decode)


def _load_dft_labels(ledger: Path) -> dict[str, Any]:
    from matsim_agents.backends.dft.base import DFTResult

    def decode(result: dict) -> DFTResult:
        if "magmoms_muB" not in result:
            raise ValueError(
                f"DFT label entry in {ledger} predates recorded per-atom moments "
                "(magmoms_muB); it is not reused and the label is recomputed"
            )
        return DFTResult(**result)

    return _dft_label_log(ledger).load(decode)


def _save_dft_label(ledger: Path, key: str, result: Any) -> None:
    _dft_label_log(ledger).save(key, asdict(result))


def _record_provenance(cfg: ALConfig, frames: list, selected: list, i: int) -> None:
    """Record where each label came from, for grouped and chronological dataset splits.

    Method-independent identity and sampling provenance are shared. MD steps remain
    MD-only; NEB image indices are recorded as optimization coordinates, not time.
    """
    candidates = {candidate.candidate_id: candidate for candidate in selected}
    stamp = qe_label_stamp(cfg.dft.qe) if cfg.dft.backend == "qe" and cfg.dft.qe is not None else {}
    for frame in frames:
        work_dir = Path(frame.source_work_dir)
        candidate = candidates.get(work_dir.name)
        info = frame.atoms.info
        if candidate is not None:
            frame_info = dict(info)
            info.update(candidate.atoms.info)
            info.update(frame_info)
            method = candidate.atoms.info.get("sampling_method", candidate.sampling_method)
            info["sampling_method"] = method
            info["candidate_id"] = candidate.candidate_id
            if candidate.parent_id is not None:
                info["parent_structure_id"] = candidate.parent_id
            else:
                info.pop("parent_structure_id", None)
            if candidate.sampling_run_id is not None:
                info["sampling_run_id"] = candidate.sampling_run_id
            else:
                info.pop("sampling_run_id", None)
            if candidate.model_id is not None:
                info["mlip_model_id"] = candidate.model_id
            else:
                info.pop("mlip_model_id", None)
            if candidate.geometry_fingerprint is not None:
                info["geometry_fingerprint"] = candidate.geometry_fingerprint
            else:
                info.pop("geometry_fingerprint", None)
            if candidate.uncertainty is not None:
                info["configuration_uncertainty"] = candidate.uncertainty
            else:
                info.pop("configuration_uncertainty", None)
            if method == "md":
                temperature = candidate.metadata.get("temperature_K")
                md_config = cfg.md
                if md_config is None:
                    md_strategies = [
                        strategy.parameters
                        for strategy in _sampling_strategies(cfg)
                        if isinstance(strategy, MDSamplingStrategy)
                    ]
                    strategy_index = candidate.provenance.get("sampling_strategy_index", 0)
                    if isinstance(strategy_index, int) and strategy_index < len(md_strategies):
                        md_config = md_strategies[strategy_index]
                if temperature is None and md_config is not None:
                    temperature = md_config.temperature_K
                if temperature is not None:
                    info["temperature_K"] = temperature
                thermostat = candidate.metadata.get(
                    "thermostat", None if md_config is None else md_config.thermostat
                )
                if thermostat is not None:
                    info["thermostat"] = thermostat
                info["md_step"] = candidate.md_step
            elif method == "neb":
                info["transition_id"] = candidate.provenance.get("transition_id", "")
                info["neb_state"] = candidate.provenance.get("neb_state", "")
                for key, value in candidate.provenance.items():
                    if value is not None:
                        info[key] = value
                info.update(candidate.metadata)
                # Set last so no candidate field can relabel a fixed-geometry image as a DFT MEP.
                info["label_kind"] = "dft_single_point"
                info["label_is_dft_mep"] = False
            elif method == "cascade":
                info.update(
                    {key: value for key, value in candidate.provenance.items() if value is not None}
                )
                info.update(candidate.metadata)
            for key in ("e3_action_id", "e3_geometry_stage", "incumbent_checkpoint_sha256"):
                if key in candidate.atoms.info:
                    info[key] = candidate.atoms.info[key]
        info["source_campaign"] = str(cfg.loop.out_dir)
        info.update(stamp)
        if work_dir.parent.parent.name == ATTEMPTS_DIR:
            info["dft_attempt_id"] = work_dir.parent.name
        if candidate is None:
            continue
        info["config_id"] = f"iteration-{i:04d}/{candidate.candidate_id}"
        # The magnetic states of one geometry share its trajectory, so a grouped split
        # keeps them in one partition.
        geometry_id = candidate.metadata.get("magnetic_parent_candidate_id")
        if geometry_id is not None:
            info["magnetic_parent_candidate_id"] = geometry_id
        else:
            geometry_id = candidate.candidate_id
        if candidate.magnetic_config is not None:
            _record_magnetic_outcome(candidate, getattr(frame, "magmoms_muB", None), info)
            _record_starting_pattern(candidate, frame.atoms)
        method = candidate.atoms.info.get("sampling_method", candidate.sampling_method)
        if method == "md":
            seed = Path(candidate.seed_path).stem
            run_id = candidate.sampling_run_id or seed
            info["trajectory_id"] = f"iteration-{i:04d}/{run_id}"
            info["time_index"] = int(candidate.md_step or 0)
            info["initial_structure_id"] = seed
        elif method == "neb":
            run_id = candidate.sampling_run_id or candidate.parent_id or geometry_id
            info["trajectory_id"] = f"iteration-{i:04d}/{run_id}"
            info["initial_structure_id"] = candidate.parent_id or run_id
        elif method == "cascade":
            run_id = candidate.parent_id or geometry_id
            info["trajectory_id"] = f"iteration-{i:04d}/{run_id}"
            info["time_index"] = 0
            info["initial_structure_id"] = run_id
        else:
            seed = (
                geometry_id
                if method == "e3_geometry_optimization"
                else Path(candidate.seed_path).stem
            )
            info["trajectory_id"] = f"iteration-{i:04d}/{seed}"
            info["time_index"] = int(candidate.md_step or 0)
            info["initial_structure_id"] = seed


def _record_starting_pattern(candidate: Candidate, atoms: Any) -> None:
    """Keep each site's starting direction (``STARTING_MOMENTS_ARRAY``) on the label.

    A moment-size head takes the start as its input (``moment_pattern``); without it an FM or
    AFM start that converged below the sign threshold would train as a zero-direction site.
    The DFT run keeps the candidate's site order, so the candidate's requested moments label
    the frame's sites. Only the signs are stored (+1, -1, 0 for an unstarted site): they are
    what the head and the duplicate key read, and they carry no claim about QE units.
    """
    start = np.asarray(candidate.atoms.get_initial_magnetic_moments(), dtype=float)
    if len(start) != len(atoms):
        raise ValueError(
            f"{candidate.candidate_id}: {len(start)} starting moments for {len(atoms)} sites"
        )
    if start.ndim == 2:  # (N, 3): keep the directions
        norm = np.linalg.norm(start, axis=1, keepdims=True)
        atoms.arrays[STARTING_MOMENTS_ARRAY] = np.divide(
            start, norm, out=np.zeros_like(start), where=norm > 0
        )
    else:
        atoms.arrays[STARTING_MOMENTS_ARRAY] = np.sign(start)


def _record_magnetic_outcome(candidate: Candidate, moments: Any, info: dict) -> None:
    """Record whether DFT kept the requested magnetic state; a label that left it is kept.

    The training moments are the converged ones, so a collapsed label is still valid data,
    but it no longer represents the requested state in a comparison between states.
    """
    config = candidate.magnetic_config
    info["magnetic_state_requested"] = config.mode
    values = None if moments is None else np.asarray(moments, dtype=float)
    if values is None or values.ndim != 1 or len(values) != len(candidate.atoms):
        info["magnetic_state_relation"] = "indeterminate"
        info["magnetic_state_converged"] = "insufficient_evidence"
        return
    # DFT keeps the input site order, so the candidate's atom_ids label the moments.
    result = result_from_moments(values, candidate.atoms.get_array("atom_id"))
    comparison = compare_with_request(config, result)
    info["magnetic_state_relation"] = comparison.relation
    info["magnetic_state_converged"] = comparison.classification
    if comparison.relation not in KEPT_STATE:
        log.warning(
            "%s: requested %s, DFT converged to %s (%s)",
            candidate.candidate_id,
            config.mode,
            comparison.classification,
            comparison.relation,
        )


def _sampling_strategies(cfg: ALConfig) -> list[SamplingStrategy]:
    if cfg.sampling is not None:
        strategies = list(cfg.sampling.strategies)
        if cfg.md is not None and not any(
            isinstance(strategy, MDSamplingStrategy) for strategy in strategies
        ):
            strategies.insert(0, MDSamplingStrategy(method="md", parameters=cfg.md))
        return strategies
    if cfg.md is None:
        raise ValueError("legacy MD sampling requires md configuration")
    return [MDSamplingStrategy(method="md", parameters=cfg.md)]


def _audit_force_errors(
    selected: list[Candidate], results: list, predictions: dict[str, np.ndarray]
) -> dict[str, float]:
    """Compare force components only at the identical labelled geometry."""
    candidates = {candidate.candidate_id: candidate for candidate in selected}
    errors = {}
    for result in results:
        if not result.converged:
            continue
        key = Path(result.work_dir).name
        if key not in candidates:
            raise ValueError(f"DFT audit result has unknown candidate ID: {key}")
        source = candidates[key].atoms
        labelled = result.final_atoms
        # QE's SCF output rounds cell vectors and positions more than its input.
        tolerance = 1e-5 if result.backend == "qe" else 1e-8
        if (
            labelled is None
            or not np.array_equal(source.numbers, labelled.numbers)
            or not np.allclose(source.cell, labelled.cell, rtol=0, atol=tolerance)
            or not np.allclose(source.positions, labelled.positions, rtol=0, atol=tolerance)
        ):
            raise ValueError(f"DFT audit changed the geometry of {key}")
        forces = np.asarray(result.forces_eV_per_A, dtype=float)
        if forces.shape != (len(source), 3) or not np.isfinite(forces).all():
            raise ValueError(f"Missing or non-finite DFT audit forces for {key}")
        errors[key] = float(np.mean(np.abs(forces - predictions[key])))
        if result.backend == "qe":
            result.final_atoms = source.copy()
            result.final_atoms.info["qe_output_geometry_tolerance_A"] = tolerance
    return errors
