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

"""Matched-recipe phase-retention screen: arrangements -> thermal cycles -> ranking.

Stages (``run_retention_screen``):

1. ``references``: each reference phase structure runs the schedule's first hold; its window
   signature is the reference for classification (same model and protocol as the candidates).
2. ``arrangements``: ``matched_arrangements`` builds shared defect patterns for every recipe and
   writes them to ``structures/``.
3. ``cycles``: every (arrangement, recipe) runs ``run_thermal_cycle``. Results go to a
   ``KeyedResultLog`` keyed by model, schedule, recipe and arrangement, so ``resume`` skips
   finished work and a changed setting reruns.
4. ``classify``: start-hold and end-hold windows are classified; an arrangement is ``retained``
   when the start phase is the target and the end phase is the same, ``transformed`` when the end
   phase is a different resolved phase, ``unresolved`` when either is unresolved, ``failed`` when
   the trajectory reported a numerical problem.
5. ``report``: retention records, worst-case ranking and residual strains in ``report.json``.

Nothing here names a composition or element; all come from the YAML configuration.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read, write
from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_json
from matsim_agents.core.restart import KeyedResultLog
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.science.phases.diagnostics import (
    UNRESOLVED,
    DiagnosticSettings,
    PhaseSignature,
    classify,
    mean_signature,
    signature,
)
from matsim_agents.science.phases.model_checks import check_model
from matsim_agents.science.phases.retention import rank_recipes, retention_record
from matsim_agents.science.phases.thermal_cycle import (
    CycleTrajectory,
    ThermalSchedule,
    run_thermal_cycle,
)
from matsim_agents.science.structures.aliovalent import (
    DopantRecipe,
    VacancyPlacement,
    matched_arrangements,
)

SCHEMA = "matsim-agents.phase-retention-report/1"


class RetentionScreenConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mlip: dict[str, Any]
    parent: Path
    target_phase: str
    references: dict[str, Path] = Field(min_length=2)
    recipes: list[DopantRecipe] = Field(min_length=1)
    n_arrangements: int = Field(ge=1)
    first_arrangement: int = Field(default=0, ge=0)
    placement: VacancyPlacement = "random"
    seed: int
    schedule: ThermalSchedule
    diagnostics: DiagnosticSettings
    window_frames: int = Field(default=10, ge=1)
    min_classified: int = Field(default=3, ge=1)
    require_smooth_extensive: bool = Field(
        default=True, description="Refuse a model without a node_sum SiLU head."
    )


def load_retention_config(path: str | Path) -> RetentionScreenConfig:
    from matsim_agents.backends.mlip.config import expand_mlip_block

    path = Path(path).expanduser().resolve()
    data = load_yaml_mapping(path)
    vars_block = data.pop("vars", None)
    if isinstance(data.get("mlip"), dict):
        data["mlip"] = expand_mlip_block(data["mlip"], path, vars_block)
    config = RetentionScreenConfig.model_validate(data)
    base = path.parent

    def resolve(p: Path) -> Path:
        return p if p.is_absolute() else (base / p).resolve()

    return config.model_copy(
        update={
            "parent": resolve(config.parent),
            "references": {k: resolve(v) for k, v in config.references.items()},
        }
    )


def _window_signature(
    traj: CycleTrajectory, segment: str, settings: DiagnosticSettings, atoms: Atoms, last: int
) -> PhaseSignature:
    sigs = []
    for i in traj.window(segment, last):
        frame = atoms.copy()
        frame.set_cell(traj.frames[i].cell_A, scale_atoms=False)
        frame.set_positions(traj.positions_A[i])
        sigs.append(signature(frame, settings, reference_positions_A=traj.reference_positions_A))
    return mean_signature(sigs)


def _cycle_summary(
    traj: CycleTrajectory, atoms: Atoms, config: RetentionScreenConfig
) -> dict[str, Any]:
    first = config.schedule.segments[0].label
    last = config.schedule.segments[-1].label
    out: dict[str, Any] = {
        "problems": traj.problems,
        "residual_strain": list(traj.residual_strain),
        "residual_volume_strain": traj.residual_volume_strain,
        "max_force_eV_A": traj.max_force_eV_A,
    }
    if not traj.problems:
        for name, seg in (("start", first), ("end", last)):
            sig = _window_signature(traj, seg, config.diagnostics, atoms, config.window_frames)
            out[f"{name}_signature"] = sig.model_dump()
    return out


def _outcome(entry: dict[str, Any], refs: dict[str, list[PhaseSignature]], config) -> dict:
    if entry["problems"]:
        return {"outcome": "failed", "reasons": entry["problems"]}
    start = classify(PhaseSignature(**entry["start_signature"]), refs, config.diagnostics)
    end = classify(PhaseSignature(**entry["end_signature"]), refs, config.diagnostics)
    info = {
        "start_phase": start.phase,
        "end_phase": end.phase,
        "reasons": start.reasons + end.reasons,
    }
    if UNRESOLVED in (start.phase, end.phase):
        info["outcome"] = "unresolved"
    elif start.phase != config.target_phase:
        info["outcome"] = "unresolved"
        info["reasons"].append(f"relaxed start is {start.phase}, not {config.target_phase}")
    else:
        info["outcome"] = "retained" if end.phase == start.phase else "transformed"
    return info


def run_retention_screen(
    config: RetentionScreenConfig,
    out_dir: str | Path,
    *,
    resume: bool = False,
    calc_factory: Callable[[], object] | None = None,
    model_id: str | None = None,
) -> Path:
    out = Path(out_dir)
    if not resume and out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory {out} is not empty; give a new one or resume")
    (out / "structures").mkdir(parents=True, exist_ok=True)
    if calc_factory is None:
        from matsim_agents.backends.mlip.calculator import make_mlip_calculator

        shared: list[object] = []

        def calc_factory() -> object:
            if not shared:
                shared.append(make_mlip_calculator(config.mlip))
            return shared[0]

    model_id = model_id or sha256_json(config.mlip, default=str)
    key_base = {
        "model": model_id,
        "schedule": config.schedule.model_dump(),
        "diag": config.diagnostics.model_dump(),
    }
    log = KeyedResultLog(out / "cycles.jsonl")
    done = log.load() if resume else {}

    def cycle(label: str, atoms: Atoms) -> dict[str, Any]:
        key = sha256_json(
            {**key_base, "label": label, "pos": np.round(atoms.positions, 6).tolist()}
        )
        if key not in done:
            try:
                traj = run_thermal_cycle(atoms, calc_factory, config.schedule)
                done[key] = {"label": label, **_cycle_summary(traj, atoms, config)}
            except Exception as exc:  # noqa: BLE001 - one failed trajectory must not stop the rest
                done[key] = {"label": label, "problems": [f"{type(exc).__name__}: {exc}"]}
            log.save(key, done[key])
        return done[key]

    parent = read(config.parent)
    suitability = check_model(
        calc_factory(),
        [parent, *(read(p) for p in config.references.values())],
        require_smooth_extensive=config.require_smooth_extensive,
    )
    refs: dict[str, list[PhaseSignature]] = {}
    ref_schedule = config.schedule.model_copy(
        update={
            "segments": (
                config.schedule.segments[0],
                config.schedule.segments[0].model_copy(update={"label": "_ref_end"}),
            )
        }
    )
    for phase, path in config.references.items():
        atoms = read(path)
        key = sha256_json(
            {**key_base, "reference": phase, "pos": np.round(atoms.positions, 6).tolist()}
        )
        if key not in done:
            traj = run_thermal_cycle(atoms, calc_factory, ref_schedule)
            if traj.problems:
                raise ValueError(f"reference {phase} failed: {traj.problems}")
            sig = _window_signature(
                traj, "_ref_end", config.diagnostics, atoms, config.window_frames
            )
            done[key] = {"label": f"reference/{phase}", "signature": sig.model_dump()}
            log.save(key, done[key])
        entry = done[key]
        refs[phase] = [PhaseSignature(**entry["signature"])]

    arrangements = matched_arrangements(
        parent,
        config.recipes,
        n_arrangements=config.n_arrangements,
        seed=config.seed,
        placement=config.placement,
        first_index=config.first_arrangement,
    )
    per_recipe: dict[str, list[str]] = {r.name: [] for r in config.recipes}
    rows = []
    for arr in arrangements:
        for recipe in config.recipes:
            atoms = arr.structures[recipe.name]
            label = f"{recipe.name}/arr{arr.index:04d}"
            write(out / "structures" / f"{recipe.name}_arr{arr.index:04d}.extxyz", atoms)
            entry = cycle(label, atoms)
            info = _outcome(entry, refs, config)
            per_recipe[recipe.name].append(info["outcome"])
            rows.append(
                {
                    "recipe": recipe.name,
                    "arrangement": arr.index,
                    "residual_strain": entry.get("residual_strain"),
                    **info,
                }
            )
    records = [
        retention_record(name, outcomes, planned=config.n_arrangements)
        for name, outcomes in per_recipe.items()
    ]
    ranking = rank_recipes(records, min_classified=config.min_classified)
    report = {
        "schema": SCHEMA,
        "status": "exploratory",
        "model_identifier": model_id,
        "target_phase": config.target_phase,
        "placement": config.placement,
        "arrangements": [a.index for a in arrangements],
        "simulated_ps_per_cycle": config.schedule.simulated_ps,
        "model_suitability": suitability,
        "ranking": ranking.model_dump(),
        "runs": rows,
        "note": "MD samples picoseconds; it does not reproduce a furnace exposure or a lifetime.",
    }
    path = out / "report.json"
    atomic_write_text(path, json.dumps(report, indent=2, default=float))
    return path


__all__ = ["RetentionScreenConfig", "load_retention_config", "run_retention_screen"]
