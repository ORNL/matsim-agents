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

"""Stage: MD tracer diffusion with an optional point defect, per temperature, and Arrhenius.

Each temperature is one trajectory whose analysis is stored through ``memo`` so a run cut
off by the wall clock resumes at the next temperature. With one defect in N atoms, the
tracer diffusivity of all atoms is ``f D_defect / N`` up to correlation, so the stage also
reports ``N * D_tracer`` as the defect-scaled diffusivity.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms

from matsim_agents.science.diffusion.arrhenius import fit_arrhenius
from matsim_agents.science.diffusion.md import DiffusionMDSettings, run_diffusion_md
from matsim_agents.science.diffusion.msd import DiffusionAnalysis, analyze_diffusion
from matsim_agents.workflows.materials_properties.calculators import ModelCalls
from matsim_agents.workflows.materials_properties.config import DiffusionStage, MaterialSpec
from matsim_agents.workflows.materials_properties.equilibrium import cubic_cell

Memo = Callable[[str, Callable[[], dict[str, Any]]], dict[str, Any]]


def defect_cell(material: MaterialSpec, a0_A: float, stage: DiffusionStage) -> Atoms:
    host = cubic_cell(material, a0_A, stage.supercell)
    centre = np.asarray(host.cell).sum(axis=0) / 2
    site = int(np.argmin(np.linalg.norm(host.positions - centre, axis=1)))
    if stage.defect == "none":
        return host
    if stage.defect == "vacancy":
        del host[site]
        return host
    u = np.asarray(stage.dumbbell_direction, float)
    u /= np.linalg.norm(u)
    offset = stage.dumbbell_half_length_in_a * a0_A * u
    p = host.positions[site].copy()
    host.positions[site] = p - offset
    host += Atoms(material.symbol, positions=[p + offset], cell=host.cell, pbc=True)
    host.wrap()
    return host


def run_diffusion(
    material: MaterialSpec,
    a0_A: float,
    stage: DiffusionStage,
    calls: ModelCalls,
    memo: Memo,
) -> dict[str, Any]:
    atoms, start_energy, relaxed = calls.relax(defect_cell(material, a0_A, stage))
    # A defect in a flat valley (the <111> crowdion) can stall short of fmax; the hot
    # equilibration removes the remaining strain, so only a failed model call is a problem.
    problems: list[str] = []
    notes: list[str] = []
    if not math.isfinite(start_energy):
        problems.append("starting defect structure could not be evaluated")
    elif not relaxed:
        notes.append("starting defect structure stopped short of fmax; MD started from it")
    settings = DiffusionMDSettings(
        timestep_fs=stage.timestep_fs,
        equilibration_steps=stage.equilibration_steps,
        production_steps=stage.production_steps,
        sample_every=stage.sample_every,
        friction_inv_ps=stage.friction_inv_ps,
        equilibration_friction_inv_ps=stage.equilibration_friction_inv_ps,
        max_equilibration_extensions=stage.max_equilibration_extensions,
        seed=stage.seed,
    )
    groups = {"all": list(range(len(atoms)))}

    def one(t: float) -> dict[str, Any]:
        traj = run_diffusion_md(atoms, calls.factory, t, settings)
        analysis = analyze_diffusion(
            traj.positions_A,
            traj.cells_A,
            traj.frame_interval_fs,
            groups,
            masses=traj.masses,
            n_blocks=stage.n_blocks,
            min_msd_A2=stage.min_msd_A2,
        )
        out = analysis.model_dump(mode="json")
        out["mean_temperature_K"] = traj.mean_temperature_K
        out["equilibration_temperature_K"] = traj.equilibration_temperature_K
        out["equilibration_steps_run"] = traj.equilibration_steps_run
        out["md_problems"] = traj.problems
        return out

    per_t: dict[str, dict[str, Any]] = {}
    for t in stage.temperatures_K:
        per_t[f"{t:g}"] = memo(f"T={t:g}", lambda t=t: one(t))
    ts, ds, ss, excluded = [], [], [], []
    for t in stage.temperatures_K:
        res = per_t[f"{t:g}"]
        problems.extend(f"T={t:g} K: {p}" for p in res["md_problems"] + res["problems"])
        est = res["estimates"]["all"]
        analysis = DiffusionAnalysis.model_validate(
            {k: v for k, v in res.items() if k in DiffusionAnalysis.model_fields}
        )
        # D measured away from the requested temperature must not enter the Arrhenius fit.
        if analysis.usable("all") and not res["md_problems"]:
            ts.append(t)
            ds.append(est["diffusivity_m2_s"])
            ss.append(est["stderr_m2_s"])
        else:
            excluded.append(t)
    n = len(atoms)
    arrhenius = None
    if len(ts) >= 3:
        fit = fit_arrhenius(ts, ds, ss)
        problems.extend(fit.problems)
        arrhenius = fit.model_dump(mode="json")
        arrhenius["defect_scaled_prefactor_m2_s"] = fit.prefactor_m2_s * n
    else:
        problems.append(f"only {len(ts)} usable temperatures: no Arrhenius fit")
    return {
        "defect": stage.defect,
        "n_atoms": n,
        "temperatures": {
            k: {
                "tracer_diffusivity_m2_s": v["estimates"]["all"]["diffusivity_m2_s"],
                "tracer_stderr_m2_s": v["estimates"]["all"]["stderr_m2_s"],
                "defect_scaled_diffusivity_m2_s": v["estimates"]["all"]["diffusivity_m2_s"] * n,
                "loglog_slope": v["estimates"]["all"]["loglog_slope"],
                "msd_at_window_end_A2": v["estimates"]["all"]["msd_at_window_end_A2"],
                "diffusive": v["estimates"]["all"]["diffusive"],
                "mean_temperature_K": v["mean_temperature_K"],
                "equilibration_temperature_K": v.get("equilibration_temperature_K"),
                "equilibration_steps_run": v.get("equilibration_steps_run"),
            }
            for k, v in per_t.items()
        },
        "excluded_temperatures_K": excluded,
        "arrhenius": arrhenius,
        "start_relaxed": relaxed,
        "converged": arrhenius is not None and not problems,
        "problems": problems,
        "notes": notes,
        "limitations": [
            "Defect-scaled diffusivity N * D_tracer includes the tracer correlation factor and "
            "assumes one defect in the cell.",
            "No finite-size correction; periodic images of the defect interact.",
        ],
    }


__all__ = ["defect_cell", "run_diffusion"]
