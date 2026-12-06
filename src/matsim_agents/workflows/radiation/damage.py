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

"""End-to-end radiation-damage recovery workflow: alloy -> vacancy hop -> NEB -> kinetics.

The workflow composes the existing building blocks (alloy generation, defect and migration
endpoints, the NEB workflow, the transition network and CT-KMC) behind one checkpointed
state file. It adds no scheduler and no orchestration framework.

Guarantees:

* Everything is a dry run unless ``dispatch=True`` is passed explicitly.
* The state file ``radiation-damage-run.json`` records each stage and the configuration hash;
  ``resume=True`` refuses a different configuration and skips finished stages.
* Kinetics need NEB evidence. Without it the stage is ``blocked``; a missing barrier is never
  replaced by zero or a default.
* A barrier from this workflow is at most ``unqualified``, so kinetics run in the
  ``exploratory`` mode and the result is never labelled qualified.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from matsim_agents.backends.dft.process import run_launcher
from matsim_agents.backends.dft.qe_neb import QENebConfig
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.execution.ledger import EvidenceLedger
from matsim_agents.science.defects.point_defects import generate_vacancy
from matsim_agents.science.kinetics.contracts import NetworkProvenance
from matsim_agents.science.kinetics.ensemble import EnsembleResult, run_ensemble
from matsim_agents.science.kinetics.evidence import attach_neb_result
from matsim_agents.science.kinetics.graph import TransitionNetwork
from matsim_agents.science.kinetics.transitions import add_candidate_transition, state_from_endpoint
from matsim_agents.science.kinetics.validation import NetworkReport, validate_network
from matsim_agents.science.magnetism.consistency import NebMagneticAssessment
from matsim_agents.science.neb.contracts import NebResult
from matsim_agents.science.neb.endpoints import (
    MigrationPair,
    generate_vacancy_hop,
    vacancy_neighbors,
)
from matsim_agents.science.phonons.modes import ModeAnalysis, StationaryKind
from matsim_agents.science.phonons.transition import computed_tst_rate, transition_modes
from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy
from matsim_agents.workflows.neb.workflow import (
    RESULT_FILE,
    NebWorkflowError,
    dispatch_neb_workflow,
    prepare_neb_workflow,
    read_neb_plan,
)

STATE_FILE = "radiation-damage-run.json"
STATE_SCHEMA = "matsim-radiation-damage-run/1"
NEB_DIR = "neb"
STAGES = ("structure", "neb_prepare", "neb_run", "kinetics")

StageStatus = Literal["pending", "done", "blocked", "skipped", "failed"]


class RadiationDamageError(RuntimeError):
    """The run cannot continue; the message says why."""


class RadiationDamageConfig(BaseModel):
    """One vacancy-hop recovery study of a seeded BCC alloy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    counts: Mapping[str, StrictInt]
    repeats: tuple[int, int, int] = (2, 2, 2)
    lattice_parameter: float = Field(default=3.16, gt=0, allow_inf_nan=False)
    seed: StrictInt = Field(ge=0)
    vacancy_site: int = Field(default=0, ge=0)
    mover_index: int = Field(default=0, ge=0)
    qe: QENebConfig
    temperature_K: float = Field(gt=0, allow_inf_nan=False)
    n_trajectories: int = Field(default=200, ge=1)
    horizon_s: float = Field(gt=0, allow_inf_nan=False)
    max_events: int = Field(default=10_000, ge=1)
    attempt_frequency_hz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    prefactor_note: str | None = None
    initial_mode_analysis: ModeAnalysis | None = None
    final_mode_analysis: ModeAnalysis | None = None
    saddle_mode_analysis: ModeAnalysis | None = None
    mode_method_id: str | None = None

    @model_validator(mode="after")
    def _validate_mode_evidence(self) -> RadiationDamageConfig:
        analyses = (
            self.initial_mode_analysis,
            self.final_mode_analysis,
            self.saddle_mode_analysis,
        )
        if any(analysis is not None for analysis in analyses) and not all(
            analysis is not None for analysis in analyses
        ):
            raise ValueError("initial, final, and saddle mode analyses must be supplied together")
        if self.attempt_frequency_hz is not None and all(
            analysis is not None for analysis in analyses
        ):
            raise ValueError(
                "choose harmonic mode analyses or a scalar attempt frequency, not both"
            )
        if any(analysis is not None for analysis in analyses) != (self.mode_method_id is not None):
            raise ValueError(
                "mode_method_id must be supplied exactly when mode analyses are supplied"
            )
        expected_kinds = (
            StationaryKind.MINIMUM,
            StationaryKind.MINIMUM,
            StationaryKind.SADDLE,
        )
        for label, analysis, expected_kind, expected_imaginary in zip(
            ("initial", "final", "saddle"), analyses, expected_kinds, (0, 0, 1), strict=True
        ):
            if analysis is None:
                continue
            if analysis.kind != expected_kind or analysis.n_imaginary != expected_imaginary:
                raise ValueError(
                    f"{label} mode analysis must be {expected_kind.value} with "
                    f"{expected_imaginary} imaginary mode(s)"
                )
            if (
                analysis.n_soft_imaginary != 0
                or analysis.n_imaginary != len(analysis.imaginary_frequencies_hz)
                or len(analysis.frequencies_hz)
                != len(analysis.real_frequencies_hz)
                + len(analysis.imaginary_frequencies_hz)
                + analysis.n_soft_imaginary
                or any(not math.isfinite(value) for value in analysis.frequencies_hz)
                or any(value <= 0 for value in analysis.real_frequencies_hz)
                or any(value >= 0 for value in analysis.imaginary_frequencies_hz)
            ):
                raise ValueError(
                    f"{label} mode analysis has inconsistent frequency counts or signs"
                )
            if analysis.problems:
                raise ValueError(
                    f"{label} mode analysis has problems: {'; '.join(analysis.problems)}"
                )
        if all(analysis is not None for analysis in analyses):
            assert self.initial_mode_analysis is not None
            assert self.final_mode_analysis is not None
            assert self.saddle_mode_analysis is not None
            try:
                transition_modes(self.initial_mode_analysis, self.saddle_mode_analysis)
                transition_modes(self.final_mode_analysis, self.saddle_mode_analysis)
            except ValueError as exc:
                raise ValueError(f"mode analyses are incompatible: {exc}") from exc
        return self

    def config_hash(self) -> str:
        import hashlib

        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, allow_nan=False)
        return hashlib.sha256(text.encode()).hexdigest()

    def neb_input_hash(self) -> str:
        import hashlib

        data = self.model_dump(mode="json")
        for key in (
            "temperature_K",
            "n_trajectories",
            "horizon_s",
            "max_events",
            "attempt_frequency_hz",
            "prefactor_note",
            "initial_mode_analysis",
            "final_mode_analysis",
            "saddle_mode_analysis",
            "mode_method_id",
        ):
            data.pop(key)
        text = json.dumps(data, sort_keys=True, allow_nan=False)
        return hashlib.sha256(text.encode()).hexdigest()

    def alloy_spec(self) -> AlloySpec:
        return AlloySpec(
            counts=dict(self.counts),
            repeats=self.repeats,
            lattice_parameter=self.lattice_parameter,
            seed=self.seed,
        )


class StageRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    status: StageStatus = "pending"
    detail: str = ""


class RunState(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_id: str = Field(default=STATE_SCHEMA, alias="schema")
    config_hash: str
    neb_input_hash: str | None = None
    transition_id: str | None = None
    dry_run: bool = True
    stages: tuple[StageRecord, ...]

    def stage(self, name: str) -> StageRecord:
        return next(s for s in self.stages if s.name == name)

    def with_stage(self, name: str, status: StageStatus, detail: str = "") -> RunState:
        updated = tuple(
            StageRecord(name=name, status=status, detail=detail) if s.name == name else s
            for s in self.stages
        )
        return self.model_copy(update={"stages": updated})


class RadiationDamageRun(BaseModel):
    """What a run produced; ``qualification`` is always ``not_qualified``."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    directory: str
    state: RunState
    network_report: NetworkReport | None = None
    ensemble: EnsembleResult | None = None
    qualification: Literal["not_qualified"] = "not_qualified"
    blockers: tuple[str, ...] = ()


def _write_state(root: Path, state: RunState) -> None:
    text = json.dumps(state.model_dump(mode="json", by_alias=True), indent=2) + "\n"
    atomic_write_text(root / STATE_FILE, text)


def read_state(directory: str | os.PathLike) -> RunState:
    """The saved state of a run directory."""
    path = Path(directory) / STATE_FILE
    try:
        return RunState.model_validate_json(path.read_text())
    except FileNotFoundError as exc:
        raise RadiationDamageError(f"{path} does not exist") from exc
    except ValueError as exc:
        raise RadiationDamageError(f"{path} is not a valid run state: {exc}") from exc


def build_pair(config: RadiationDamageConfig) -> MigrationPair:
    """The deterministic vacancy-hop endpoints for ``config``."""
    parent = generate_alloy(config.alloy_spec())
    parent_id = f"alloy-seed{config.seed}"
    try:
        initial, defect = generate_vacancy(parent, parent_id, config.vacancy_site)
        movers = vacancy_neighbors(initial, defect)
        if config.mover_index >= len(movers):
            raise RadiationDamageError(
                f"mover_index {config.mover_index} but the vacancy has {len(movers)} neighbours"
            )
        return generate_vacancy_hop(initial, defect, parent, movers[config.mover_index])
    except (ValueError, IndexError) as exc:
        raise RadiationDamageError(f"cannot build the hop: {exc}") from exc


def _network(config: RadiationDamageConfig, pair: MigrationPair) -> TransitionNetwork:
    provenance = NetworkProvenance(
        network_id=f"rd-{config.config_hash()[:12]}",
        parent_id=pair.transition.initial.parent_id,
        parent_ordering_id=pair.transition.initial.parent_ordering_id,
        notes=("vacancy hop from the radiation-damage workflow",),
    )
    network = TransitionNetwork(provenance)
    add_candidate_transition(network, pair.transition)
    return network


def run_radiation_damage(
    config: RadiationDamageConfig,
    directory: str | os.PathLike,
    *,
    dispatch: bool = False,
    resume: bool = False,
    allow_unrelaxed_endpoints: bool = False,
    launcher=run_launcher,
    ledger: EvidenceLedger | None = None,
) -> RadiationDamageRun:
    """Run, or resume, the staged workflow in ``directory``.

    ``dispatch=False`` (the default) prepares the pathway and QE input and runs nothing.
    """
    root = Path(directory).resolve()
    chash = config.config_hash()
    neb_hash = config.neb_input_hash()
    if (root / STATE_FILE).exists():
        if not resume:
            raise RadiationDamageError(f"{root} already holds a run; pass resume=True")
        state = read_state(root)
        if state.config_hash != chash:
            result_path = root / NEB_DIR / RESULT_FILE
            if (
                state.neb_input_hash != neb_hash
                or state.stage("neb_run").status != "done"
                or not result_path.is_file()
            ):
                raise RadiationDamageError("the configuration differs from the saved run")
            state = state.model_copy(update={"config_hash": chash})
    else:
        if resume:
            raise RadiationDamageError(f"{root} holds no run to resume")
        root.mkdir(parents=True, exist_ok=True)
        state = RunState(
            config_hash=chash,
            neb_input_hash=neb_hash,
            stages=tuple(StageRecord(name=n) for n in STAGES),
        )
    state = state.model_copy(update={"dry_run": not dispatch})

    def save(new: RunState) -> RunState:
        _write_state(root, new)
        return new

    pair = build_pair(config)
    state = save(
        state.model_copy(update={"transition_id": pair.transition.transition_id}).with_stage(
            "structure", "done", f"transition {pair.transition.transition_id}"
        )
    )
    neb_dir = root / NEB_DIR

    if state.stage("neb_prepare").status != "done":
        try:
            plan = prepare_neb_workflow(pair, config.qe, neb_dir)
        except NebWorkflowError as exc:
            state = save(state.with_stage("neb_prepare", "failed", str(exc)))
            raise RadiationDamageError(str(exc)) from exc
        status: StageStatus = "done" if plan.status == "planned" else "failed"
        state = save(state.with_stage("neb_prepare", status, "; ".join(plan.reasons)))
        if plan.status != "planned":
            return RadiationDamageRun(
                directory=str(root), state=state, blockers=("NEB pathway rejected", *plan.reasons)
            )
    plan = read_neb_plan(neb_dir)
    if (
        plan.config_hash
        != config.qe.model_copy(update={"workdir": str(neb_dir / "qe")}).config_hash()
    ):
        raise RadiationDamageError("the saved NEB plan does not match the configuration")

    result_path = neb_dir / RESULT_FILE
    if state.stage("neb_run").status != "done" or not result_path.is_file():
        if not dispatch:
            state = save(state.with_stage("neb_run", "skipped", "dry run; neb.x not launched"))
        else:
            try:
                dispatch_neb_workflow(
                    plan,
                    config.qe,
                    allow_unrelaxed_endpoints=allow_unrelaxed_endpoints,
                    launcher=launcher,
                    ledger=ledger,
                )
            except NebWorkflowError as exc:
                state = save(state.with_stage("neb_run", "failed", str(exc)))
                raise RadiationDamageError(str(exc)) from exc
            state = save(state.with_stage("neb_run", "done", RESULT_FILE))

    blockers: list[str] = []
    if not result_path.is_file():
        reason = "no NEB result: barrier evidence is missing, not zero"
        state = save(state.with_stage("kinetics", "blocked", reason))
        return RadiationDamageRun(directory=str(root), state=state, blockers=(reason,))
    has_modes = config.initial_mode_analysis is not None
    if config.attempt_frequency_hz is None and not has_modes:
        reason = "no attempt frequency or harmonic mode evidence supplied; rates are not defined"
        state = save(state.with_stage("kinetics", "blocked", reason))
        return RadiationDamageRun(directory=str(root), state=state, blockers=(reason,))

    saved = json.loads(result_path.read_text())
    neb_result = NebResult.model_validate(saved["result"])
    if has_modes and config.mode_method_id != neb_result.method_id:
        reason = "harmonic mode analyses use a different method_id from the NEB barriers"
        state = save(state.with_stage("kinetics", "blocked", reason))
        return RadiationDamageRun(directory=str(root), state=state, blockers=(reason,))
    attempt_frequencies: dict[str, float] = {}
    if config.attempt_frequency_hz is not None:
        attempt_frequencies = {
            "forward": config.attempt_frequency_hz,
            "reverse": config.attempt_frequency_hz,
        }
    elif has_modes:
        assert config.initial_mode_analysis is not None
        assert config.final_mode_analysis is not None
        assert config.saddle_mode_analysis is not None
        if neb_result.forward_barrier_eV is None or neb_result.reverse_barrier_eV is None:
            reason = "NEB barriers are missing; harmonic TST rates are not defined"
            state = save(state.with_stage("kinetics", "blocked", reason))
            return RadiationDamageRun(directory=str(root), state=state, blockers=(reason,))
        attempt_frequencies = {
            "forward": computed_tst_rate(
                neb_result.forward_barrier_eV,
                config.initial_mode_analysis,
                config.saddle_mode_analysis,
                config.temperature_K,
            ).effective_prefactor_hz,
            "reverse": computed_tst_rate(
                neb_result.reverse_barrier_eV,
                config.final_mode_analysis,
                config.saddle_mode_analysis,
                config.temperature_K,
            ).effective_prefactor_hz,
        }
        neb_result = NebResult.model_validate(
            {
                **neb_result.model_dump(),
                "n_imaginary_modes_at_saddle": config.saddle_mode_analysis.n_imaginary,
            }
        )
    blockers.extend(saved.get("qualification_blockers", ()))
    if has_modes:
        mode_analyses = (
            ("initial", config.initial_mode_analysis),
            ("final", config.final_mode_analysis),
            ("saddle", config.saddle_mode_analysis),
        )
        blockers.extend(
            f"{label} mode analysis: {limitation}"
            for label, analysis in mode_analyses
            if analysis is not None
            for limitation in analysis.limitations
        )
        blockers.append(
            "caller-supplied mode analyses are method-matched but their structure fingerprints "
            "are not independently verified"
        )
    network = _network(config, pair)
    attach_neb_result(
        network,
        pair.transition,
        neb_result,
        magnetic=(
            NebMagneticAssessment.from_dict(saved["magnetic"]) if "magnetic" in saved else None
        ),
        attempt_frequencies_hz=attempt_frequencies,
        prefactor_note=config.prefactor_note
        or ("harmonic TST from supplied mode analyses" if has_modes else "user-supplied frequency"),
    )
    source_id = state_from_endpoint(pair.transition.initial).state_id
    report = validate_network(network, source_id)
    if not report.ready_for_exploratory_kmc:
        reason = "network not ready for exploratory kinetics: " + "; ".join(report.issues)
        state = save(state.with_stage("kinetics", "blocked", reason))
        return RadiationDamageRun(
            directory=str(root),
            state=state,
            network_report=report,
            blockers=(*blockers, reason),
        )
    ensemble = run_ensemble(
        network,
        source_id,
        config.temperature_K,
        n_trajectories=config.n_trajectories,
        seed=config.seed,
        horizon_s=config.horizon_s,
        max_events=config.max_events,
        require="exploratory",
    )
    state = save(
        state.with_stage(
            "kinetics",
            "done",
            "exploratory harmonic-TST ensemble"
            if has_modes
            else "exploratory constant-prefactor ensemble",
        )
    )
    return RadiationDamageRun(
        directory=str(root),
        state=state,
        network_report=report,
        ensemble=ensemble,
        blockers=tuple(blockers),
    )


__all__ = [
    "NEB_DIR",
    "STAGES",
    "STATE_FILE",
    "RadiationDamageConfig",
    "RadiationDamageError",
    "RadiationDamageRun",
    "RunState",
    "StageRecord",
    "build_pair",
    "read_state",
    "run_radiation_damage",
]
