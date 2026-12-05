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

"""Stages: surfaces, generalized stacking faults, grain boundaries and prismatic loops.

All relaxations are at fixed cell (the model may provide no stress). For a grain boundary
this suppresses the boundary expansion and overestimates gamma; that is reported.
"""

from __future__ import annotations

import math
from typing import Any

from matsim_agents.science.extended_defects.grain_boundaries import grain_boundary_energy
from matsim_agents.science.extended_defects.loops import (
    build_prismatic_loop,
    fit_loop_scaling,
    formation_energy_eV,
)
from matsim_agents.science.extended_defects.stacking_faults import gamma_line, oriented_cubic
from matsim_agents.science.extended_defects.surfaces import surface_energy_series
from matsim_agents.workflows.materials_properties.calculators import ModelCalls
from matsim_agents.workflows.materials_properties.config import (
    GrainBoundaryStage,
    LoopStage,
    MaterialSpec,
    StackingFaultStage,
    SurfaceStage,
)
from matsim_agents.workflows.materials_properties.equilibrium import cubic_cell

FIXED_CELL_LIMITATION = (
    "Relaxed at fixed cell: the excess volume normal to the defect plane is not relaxed."
)


def run_surface(
    material: MaterialSpec,
    a0_A: float,
    e_bulk_eV_atom: float,
    stage: SurfaceStage,
    miller: tuple[int, int, int],
    calls: ModelCalls,
) -> dict[str, Any]:
    res = surface_energy_series(
        cubic_cell(material, a0_A),
        miller,
        stage.layer_counts,
        calls.relax,
        e_bulk_eV_atom,
        vacuum_A=stage.vacuum_A,
        fix_central_layers=stage.fix_central_layers,
        max_fit_disagreement_J_m2=stage.max_fit_disagreement_J_m2,
    )
    return res.model_dump(mode="json")


def run_stacking_fault(
    material: MaterialSpec, a0_A: float, stage: StackingFaultStage, calls: ModelCalls
) -> dict[str, Any]:
    cell = oriented_cubic(material.symbol, material.lattice, a0_A, stage.directions, stage.size)
    path = (stage.path_in_a[0] * a0_A, stage.path_in_a[1] * a0_A)
    closure = stage.max_closure_J_m2 if stage.lattice_translation else math.inf
    line = gamma_line(cell, path, calls.relax, n_points=stage.n_points, max_closure_J_m2=closure)
    out = line.model_dump(mode="json")
    out["n_atoms"] = len(cell)
    out["limitations"] = [*out["limitations"], FIXED_CELL_LIMITATION]
    return out


def run_grain_boundary(
    material: MaterialSpec,
    a0_A: float,
    e_bulk_eV_atom: float,
    stage: GrainBoundaryStage,
    calls: ModelCalls,
) -> dict[str, Any]:
    res = grain_boundary_energy(
        material.symbol,
        material.lattice,
        a0_A,
        stage.axis,
        stage.normal,
        calls.relax,
        e_bulk_eV_atom,
        size=stage.size,
        n_shift=stage.n_shift,
        overlap_fractions=stage.overlap_fractions,
    )
    out = res.model_dump(mode="json")
    out["limitations"] = [
        *out["limitations"],
        FIXED_CELL_LIMITATION + " For a grain boundary this overestimates the energy.",
    ]
    return out


def run_loops(
    material: MaterialSpec,
    a0_A: float,
    e_bulk_eV_atom: float,
    stage: LoopStage,
    calls: ModelCalls,
) -> dict[str, Any]:
    if stage.supercell_directions is not None:
        host = oriented_cubic(
            material.symbol, material.lattice, a0_A, stage.supercell_directions, stage.supercell
        )
    else:
        host = cubic_cell(material, a0_A, stage.supercell)
    burgers = [b * a0_A for b in stage.burgers_in_a]
    e_perfect = e_bulk_eV_atom * len(host)
    loops: list[dict[str, Any]] = []
    problems: list[str] = []
    seen: set[int] = set()
    for radius in sorted(stage.radii_A):
        loop = build_prismatic_loop(host, burgers, radius, stage.kind)
        if loop.n_defects in seen:
            problems.append(f"radius {radius:g} A gives a repeated loop size; skipped")
            continue
        seen.add(loop.n_defects)
        _, energy, ok = calls.relax(loop.atoms)
        if not ok:
            problems.append(f"loop of {loop.n_defects} defects did not relax")
        ef = formation_energy_eV(energy, len(loop.atoms), e_perfect, len(host))
        loops.append(
            {
                "radius_A": radius,
                "n_defects": loop.n_defects,
                "n_atoms": len(loop.atoms),
                "formation_energy_eV": ef,
                "formation_energy_per_defect_eV": ef / loop.n_defects,
                "converged": ok,
            }
        )
    fit = None
    good = [x for x in loops if x["converged"]]
    if len(good) >= 4:
        scaling = fit_loop_scaling(
            [x["n_defects"] for x in good], [x["formation_energy_eV"] for x in good]
        )
        problems.extend(scaling.problems)
        fit = scaling.model_dump(mode="json")
    else:
        problems.append("fewer than four relaxed loop sizes: no size-scaling fit")
    return {
        "kind": stage.kind,
        "burgers_A": burgers,
        "host_atoms": len(host),
        "loops": loops,
        "scaling_fit": fit,
        "converged": not problems,
        "problems": problems,
        "limitations": [
            FIXED_CELL_LIMITATION,
            "Elastic interaction with periodic images is not corrected; converge the cell size.",
        ],
    }


__all__ = ["run_grain_boundary", "run_loops", "run_stacking_fault", "run_surface"]
