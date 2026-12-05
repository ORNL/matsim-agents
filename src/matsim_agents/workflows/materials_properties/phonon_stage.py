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

"""Stage: Gamma-point phonons of a perfect supercell, harmonic thermodynamics and the QHA."""

from __future__ import annotations

from typing import Any

import numpy as np

from matsim_agents.science.phonons.force_constants import (
    DisplacementSettings,
    compute_force_constants,
)
from matsim_agents.science.phonons.modes import THZ, ModeSettings, analyze_modes
from matsim_agents.science.phonons.qha import (
    QHAInput,
    VolumePoint,
    quasi_harmonic,
    scaled_structures,
)
from matsim_agents.science.phonons.thermo import thermo_table
from matsim_agents.workflows.materials_properties.calculators import ModelCalls
from matsim_agents.workflows.materials_properties.config import MaterialSpec, PhononStage
from matsim_agents.workflows.materials_properties.equilibrium import cubic_cell


def _modes(atoms, stage: PhononStage, calls: ModelCalls):
    settings = DisplacementSettings(
        displacements_A=stage.displacements_A,
        max_residual_force_eV_A=stage.max_residual_force_eV_A,
    )
    fc = compute_force_constants(atoms, calls.forces, settings)
    return fc, analyze_modes(fc, ModeSettings(imaginary_tol_THz=stage.imaginary_tol_THz))


def run_phonons(
    material: MaterialSpec, a0_A: float, stage: PhononStage, calls: ModelCalls
) -> dict[str, Any]:
    perfect = cubic_cell(material, a0_A, stage.supercell)
    fc, modes = _modes(perfect, stage, calls)
    problems = [*fc.problems, *modes.problems]
    real = np.asarray(modes.real_frequencies_hz)
    out: dict[str, Any] = {
        "n_atoms": len(perfect),
        "force_calculations": fc.calculations,
        "force_constants_converged": fc.converged,
        "n_imaginary": modes.n_imaginary,
        "kind": str(modes.kind),
        "dynamically_stable": modes.dynamically_stable,
        "max_frequency_THz": float(real.max() / THZ) if real.size else None,
        "mean_frequency_THz": float(real.mean() / THZ) if real.size else None,
        "frequencies_THz": (np.asarray(modes.frequencies_hz) / THZ).tolist(),
        "harmonic": [
            {**h.model_dump(), "per_atom_free_energy_eV": h.free_energy_eV / len(perfect)}
            for h in thermo_table(modes.real_frequencies_hz, stage.thermo_temperatures_K)
        ]
        if real.size
        else [],
    }
    limitations = [*fc.limitations, *modes.limitations]
    if stage.qha_linear_strains:
        points = []
        for s, atoms in zip(
            stage.qha_linear_strains,
            scaled_structures(perfect, stage.qha_linear_strains),
            strict=True,
        ):
            energy, ok = calls.energy(atoms)
            fc_s, modes_s = _modes(atoms, stage, calls)
            if not ok or not fc_s.converged or not modes_s.dynamically_stable:
                problems.append(f"QHA strain {s:+.3f}: unconverged or unstable; volume dropped")
                continue
            if modes_s.problems:
                # e.g. soft imaginary modes dropped from the spectrum: the free energy would
                # be summed over an incomplete set of modes.
                problems.append(
                    f"QHA strain {s:+.3f}: mode analysis reported "
                    f"{'; '.join(modes_s.problems)}; volume dropped"
                )
                continue
            points.append(
                VolumePoint(
                    volume_A3=atoms.get_volume(),
                    static_energy_eV=energy,
                    frequencies_hz=modes_s.real_frequencies_hz,
                )
            )
        try:
            qha = quasi_harmonic(
                QHAInput(n_atoms=len(perfect), volumes=points), stage.qha_temperatures_K
            )
        except ValueError as exc:
            problems.append(f"QHA not possible: {exc}")
        else:
            problems.extend(qha.problems)
            limitations.extend(qha.limitations)
            out["qha"] = [
                {
                    **p.model_dump(),
                    "lattice_parameter_A": (p.volume_A3 / np.prod(stage.supercell)) ** (1 / 3),
                }
                for p in qha.points
            ]
    out["converged"] = fc.converged and modes.dynamically_stable and not problems
    out["problems"] = problems
    out["limitations"] = sorted(set(limitations))
    return out


__all__ = ["run_phonons"]
