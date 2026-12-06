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

"""Stage: the model's own lattice parameter, bulk modulus and bulk energy per atom.

The MLIP calculators here may not provide stress, so the cell is found from an energy-volume
scan and a Birch-Murnaghan fit instead of a cell relaxation. Every later stage builds its
structures at this lattice parameter and uses this bulk energy as its reference, so that
defect energies are not contaminated by a residual strain or a mismatched reference.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.build import bulk
from ase.eos import EquationOfState

from matsim_agents.core.site_moments import without_default_moments
from matsim_agents.workflows.materials_properties.calculators import ModelCalls
from matsim_agents.workflows.materials_properties.config import EquilibriumStage, MaterialSpec


def cubic_cell(material: MaterialSpec, a_A: float, repeat: tuple[int, int, int] = (1, 1, 1)):
    atoms = bulk(material.symbol, material.lattice, a=a_A, cubic=True).repeat(repeat)
    return without_default_moments(atoms)


def run_equilibrium(
    material: MaterialSpec, stage: EquilibriumStage, calls: ModelCalls
) -> dict[str, Any]:
    base = cubic_cell(material, material.lattice_parameter_A, stage.supercell)
    n_cells = int(np.prod(stage.supercell))
    points = []
    problems: list[str] = []
    for s in stage.linear_strains:
        atoms: Atoms = base.copy()
        atoms.set_cell(np.asarray(base.cell) * (1 + s), scale_atoms=True)
        if stage.relax_positions:
            atoms, energy, ok = calls.relax(atoms)
        else:
            energy, ok = calls.energy(atoms)
        if not ok:
            problems.append(f"strain {s:+.3f}: model evaluation failed or did not converge")
        points.append(
            {"linear_strain": s, "volume_A3": atoms.get_volume(), "energy_eV": energy, "ok": ok}
        )
    good = [p for p in points if p["ok"]]
    result: dict[str, Any] = {"points": points, "n_atoms": len(base)}
    if len(good) < 5:
        problems.append("fewer than five successful volumes: no equation-of-state fit")
        return {**result, "converged": False, "problems": problems}
    vols = np.array([p["volume_A3"] for p in good])
    energies = np.array([p["energy_eV"] for p in good])
    try:
        eos = EquationOfState(vols, energies, eos="birchmurnaghan")
        v0, e0, b0 = eos.fit()
    except (RuntimeError, ValueError) as exc:
        problems.append(f"equation-of-state fit failed: {exc}")
        return {**result, "converged": False, "problems": problems}
    a0 = (v0 / n_cells) ** (1.0 / 3.0)
    if not vols.min() < v0 < vols.max():
        problems.append("energy minimum outside the sampled volumes: widen linear_strains")
    # Residual of the fit, per atom: a large value means the window is too wide or noisy.
    fitted = np.array([eos.func(v, *eos.eos_parameters) for v in vols])
    rms = float(np.sqrt(np.mean((fitted - energies) ** 2))) / len(base)
    if rms > 1e-3:
        problems.append(f"Birch-Murnaghan residual {rms * 1e3:.2f} meV/atom")
    if not math.isfinite(b0) or b0 <= 0:
        problems.append("non-positive bulk modulus: the model is mechanically unstable here")
    ref_energy, ok = calls.energy(cubic_cell(material, a0, stage.supercell))
    if not ok:
        problems.append("bulk reference energy at a0 failed")
    return {
        **result,
        "lattice_parameter_A": a0,
        "volume_per_atom_A3": v0 / len(base),
        "bulk_modulus_GPa": b0 / units.GPa,
        "eos_minimum_energy_eV_atom": e0 / len(base),
        "bulk_energy_eV_atom": ref_energy / len(base),
        "fit_rms_eV_atom": rms,
        "converged": not problems,
        "problems": problems,
        "limitations": [
            "Static lattice (0 K, no zero-point motion); the cell is isotropic, so it applies "
            "to cubic lattices only."
        ],
    }


def fixed_lattice(material: MaterialSpec, calls: ModelCalls) -> dict[str, Any]:
    """Reference values when the equilibrium stage is disabled: the configured a."""
    a = material.lattice_parameter_A
    cell = cubic_cell(material, a, (2, 2, 2))
    energy, ok = calls.energy(cell)
    return {
        "lattice_parameter_A": a,
        "bulk_energy_eV_atom": energy / len(cell),
        "converged": ok,
        "problems": [] if ok else ["bulk reference energy failed"],
        "limitations": ["Lattice parameter taken from the config, not from the model."],
    }


__all__ = ["cubic_cell", "fixed_lattice", "run_equilibrium"]
