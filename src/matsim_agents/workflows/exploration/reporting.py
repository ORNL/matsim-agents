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

"""Read-only exploration summaries and cumulative relative-energy reports."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from matsim_agents.execution.run_directory import ScientificRunDirectory
from matsim_agents.science.thermodynamics.stability import score_stability
from matsim_agents.workflows.exploration.checkpoint import RoundState, _state


class ExplorationSummary(BaseModel):
    run_directory: str
    status: Literal["completed", "failed"]
    outcome: str
    counts: dict[str, int]
    termination_reasons: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    calculator_loads: int | None = None
    rounds_completed: int = 0
    rounds_requested: int = 1


def summarize_rounds(run: ScientificRunDirectory) -> ExplorationSummary:
    state = _state(run)
    attempts = [attempt for round_ in state.rounds for attempt in round_.attempts]
    results = [attempt.result for attempt in attempts if attempt.result is not None]
    errors = [attempt.error for attempt in attempts if attempt.error is not None]
    if state.error:
        errors.append(state.error)
    counts = {
        "generated": sum(len(round_.candidates) for round_ in state.rounds),
        "attempted": len(attempts),
        "completed": len(results),
        "converged": sum(result.converged for result in results),
        "nonconverged": sum(not result.converged for result in results),
        "backend_errors": sum(attempt.error is not None for attempt in attempts),
    }
    counts["failed"] = counts["nonconverged"] + counts["backend_errors"]
    if state.config.selection == "diverse":
        counts.update(
            {
                disposition: sum(
                    decision.disposition == disposition
                    for round_ in state.rounds
                    if round_.selection is not None
                    for decision in round_.selection.decisions
                )
                for disposition in ("selected", "duplicate", "deferred")
            }
        )
    reasons: dict[str, int] = {}
    for result in results:
        reason = result.termination_reason or "not_recorded"
        reasons[reason] = reasons.get(reason, 0) + 1
    errors.extend(
        f"No candidates generated in round {index + 1}."
        for index, round_ in enumerate(state.rounds)
        if not round_.candidates
    )
    return ExplorationSummary(
        run_directory=str(run.path),
        status="failed" if errors or not state.complete else "completed",
        outcome=(
            "incomplete"
            if not state.complete
            else "usable_minimum"
            if counts["converged"]
            else "relaxation_non_convergence"
        ),
        counts=counts,
        errors=errors,
        termination_reasons=reasons,
        calculator_loads=state.calculator_loads,
        rounds_completed=sum(round_.complete for round_ in state.rounds),
        rounds_requested=state.config.iterations,
    )


def summarize_exploration(run_directory: str | Path) -> ExplorationSummary:
    """Read the canonical persisted evidence, without importing a model."""
    run = ScientificRunDirectory.open(run_directory)
    return summarize_rounds(run)


def _write_ranking(run: ScientificRunDirectory, state: RoundState) -> None:
    _write_screened_structures(run, state)
    results = [
        attempt.result
        for round_ in state.rounds
        for attempt in round_.attempts
        if attempt.result is not None
        and attempt.result.converged
        and attempt.result.final_max_force_eV_per_A <= state.config.relaxation.fmax
    ]
    report = (
        score_stability(
            state.config.formula,
            results,
            force_tol_eV_per_A=state.config.relaxation.fmax,
            candidates=[candidate for round_ in state.rounds for candidate in round_.candidates],
        )
        if results
        else None
    )
    if report is None:
        run.write_json("cumulative-ranking.json", None)
        return
    payload = report.model_dump(
        mode="json",
        include={
            "formula",
            "ground_state",
            "ranking",
            "evidence_level",
            "ranking_mode",
            "limitations",
        },
    )
    payload["summary"] = (
        f"Relative energy ranking of {len(report.ranking)} eligible relaxation attempt(s). "
        "The ground_state entry is the lowest-energy observed candidate, "
        "not a proven ground state. "
        "Equivalent relaxed structures may appear more than once; no polymorph-degeneracy "
        "or chemical-stability proxy is assessed."
    )
    run.write_json("cumulative-ranking.json", payload)


def _write_screened_structures(run: ScientificRunDirectory, state: RoundState) -> None:
    """Keep generated/final geometries joined to all available round-screening evidence."""
    import json

    from ase.io import read, write

    from matsim_agents.core.fileio import atomic_write_text
    from matsim_agents.core.hashing import sha256_file

    for round_index, round_ in enumerate(state.rounds, start=1):
        if not round_.complete:
            continue
        destination = run.path / "scientific-output" / f"round-{round_index:04d}"
        manifest_path = destination / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if sha256_file(destination / manifest["structures"]) != manifest["sha256"]:
                raise ValueError(f"Screened structure archive checksum mismatch: {destination}")
            continue
        destination.mkdir(parents=True, exist_ok=True)
        eligible = [
            attempt.result
            for completed in state.rounds[:round_index]
            for attempt in completed.attempts
            if attempt.result is not None
            and attempt.result.converged
            and attempt.result.final_max_force_eV_per_A <= state.config.relaxation.fmax
        ]
        ranking = (
            score_stability(
                state.config.formula,
                eligible,
                force_tol_eV_per_A=state.config.relaxation.fmax,
                candidates=[
                    candidate
                    for completed in state.rounds[:round_index]
                    for candidate in completed.candidates
                ],
            )
            if eligible
            else None
        )
        merits = (
            {
                item.optimized_structure_path: item.model_dump(mode="json")
                for item in ranking.ranking
            }
            if ranking is not None
            else {}
        )
        attempts = {attempt.candidate: attempt for attempt in round_.attempts}
        frames, records = [], []
        for candidate_index, candidate in enumerate(round_.candidates):
            attempt = attempts.get(candidate_index)
            result = None if attempt is None else attempt.result
            decision = (
                round_.selection.decisions[candidate_index].model_dump(mode="json")
                if round_.selection is not None
                else None
            )
            record = {
                "candidate_id": f"round-{round_index:04d}/candidate-{candidate_index:04d}",
                "candidate": candidate.model_dump(mode="json"),
                "selection": decision,
                "result": result.model_dump(mode="json") if result is not None else None,
                "figures_of_merit": merits.get(
                    result.optimized_structure_path,
                    {
                        "final_energy_eV": result.final_energy_eV,
                        "final_max_force_eV_per_A": result.final_max_force_eV_per_A,
                        "converged": result.converged,
                        "eligible_for_ranking": False,
                    },
                )
                if result is not None
                else None,
                "error": attempt.error if attempt is not None else None,
                "status": "not_attempted"
                if attempt is None
                else "error"
                if result is None
                else "converged"
                if result.converged
                else "nonconverged",
                "frames": {},
            }
            paths = {"generated": candidate.structure_path}
            if result is not None:
                paths["final"] = result.optimized_structure_path
            for role, path in paths.items():
                atoms = read(path)
                atoms.info.update(
                    screening_candidate_id=record["candidate_id"],
                    screening_round=round_index,
                    screening_geometry_role=role,
                    screening_status=record["status"],
                    model_id=state.model_identifier,
                )
                if role == "final":
                    atoms.info.update(
                        screening_energy_eV=result.final_energy_eV,
                        screening_max_force_eV_per_A=result.final_max_force_eV_per_A,
                        screening_converged=result.converged,
                        screening_num_steps=result.num_steps,
                    )
                    for name, value in (record["figures_of_merit"] or {}).items():
                        if isinstance(value, (bool, int, float)):
                            atoms.info[f"screening_{name}"] = value
                record["frames"][role] = len(frames)
                frames.append(atoms)
            records.append(record)
        structures = destination / "structures.extxyz"
        if frames:
            write(structures, frames, format="extxyz")
        else:
            atomic_write_text(structures, "")
        manifest = {
            "schema": "matsim-screened-output/1",
            "round": round_index,
            "structures": structures.name,
            "sha256": sha256_file(structures),
            "model_identifier": state.model_identifier,
            "model_files": state.model_files,
            "ranking_mode": str(ranking.ranking_mode) if ranking is not None else None,
            "limitations": ranking.limitations if ranking is not None else [],
            "candidate_count": len(records),
            "frame_count": len(frames),
            "units": {"energy": "eV/cell", "max_force": "eV/angstrom"},
            "candidates": records,
        }
        atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")


def write_exploration_report(run: ScientificRunDirectory, summary: ExplorationSummary) -> None:
    """Present evidence and next steps without inferring stability from completion."""
    lines = [
        "# Exploration report",
        "",
        f"- Execution: **{summary.status}**",
        f"- Scientific outcome: **{summary.outcome}**",
        f"- Rounds: {summary.rounds_completed}/{summary.rounds_requested}",
        f"- Calculator loads across executing processes: {summary.calculator_loads}",
        "",
        "## Candidate accounting",
        "",
        "| Measure | Count |",
        "| --- | --- |",
        *[f"| {key} | {value} |" for key, value in summary.counts.items()],
        "",
        "## Termination reasons",
        "",
        *[f"- {reason}: {count}" for reason, count in summary.termination_reasons.items()],
        "",
        "## Interpretation",
        "",
        "Completed execution does not imply convergence. Nonconverged results are not ranked.",
        "Relative energies compare only the explored same-composition candidates; they do not "
        "establish thermodynamic stability or prove a ground state.",
        "Structural diversity is a screening heuristic, not an uncertainty estimate.",
        "",
        "## Evidence",
        "",
        "- [Configuration](resolved_config.json)",
        "- [Candidate and attempt checkpoints](rounds-state.json)",
        "- [Relative ranking](cumulative-ranking.json)",
        "- [Machine-readable summary](exploration-summary.json)",
        "",
        "## Next actions",
        "",
    ]
    if summary.outcome == "incomplete":
        lines.append("Resume outstanding attempts with `explore resume RUN_DIRECTORY`.")
    if summary.errors:
        lines.extend(
            [
                "Inspect the errors before requesting more compute:",
                *[f"- {error}" for error in summary.errors],
            ]
        )
    if summary.counts.get("nonconverged"):
        lines.append(
            "Inspect trajectories and force/stress histories. Start a fresh run for changed "
            "optimizer settings; do not edit checkpoint budgets or convergence labels."
        )
    if summary.counts.get("converged"):
        lines.append(
            "Review the ranked structures, then explicitly plan DFT or other validation if "
            "the scientific question requires higher-fidelity evidence."
        )
    lines.append("No LLM, DFT, or scheduler job is launched by this report.")
    run.write_text("report.md", "\n".join(lines) + "\n")
