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

"""Analytic stress and forces against central finite differences of the energy.

``sigma_ij = (1/V) dE/deps_ij`` is compared with ``[E(+h) - E(-h)] / (2 h V)`` for each of the six
symmetric strain components; forces ``-dE/dx`` with the central difference on the first
``n_force_atoms`` atoms. These are consistency checks of the autograd path (no reference data):
a model whose graph changes discontinuously under small deformations (a ``max_neighbours`` cap
that splits an equidistant shell) or with kinks (ReLU) fails them. Run in fp64.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
EV_PER_A3_TO_GPA = 160.21766208


def strained(atoms: Atoms, eps: np.ndarray) -> Atoms:
    a = atoms.copy()
    a.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
    return a


def _energy(calc, atoms: Atoms) -> float:
    atoms = atoms.copy()
    atoms.calc = calc
    return atoms.get_potential_energy()


def finite_difference_check(
    calc,
    atoms: Atoms,
    *,
    h_strain: float = 1e-4,
    h_pos: float = 1e-4,
    n_force_atoms: int = 3,
    stress: bool = True,
) -> dict:
    atoms = atoms.copy()
    atoms.calc = calc
    forces = atoms.get_forces()
    report: dict = {"h_strain": h_strain, "h_pos": h_pos}
    if stress:
        analytic = atoms.get_stress(voigt=True)
        vol = atoms.get_volume()
        fd = np.zeros(6)
        for k, (i, j) in enumerate(VOIGT):
            e = np.zeros((3, 3))
            e[i, j] = e[j, i] = h_strain
            if i != j:
                e *= 0.5  # engineering -> tensor shear: dE/dgamma with gamma = 2 eps_ij
            fd[k] = (_energy(calc, strained(atoms, e)) - _energy(calc, strained(atoms, -e))) / (
                2 * h_strain * vol
            )
        report |= {
            "stress_analytic_GPa": (analytic * EV_PER_A3_TO_GPA).tolist(),
            "stress_fd_GPa": (fd * EV_PER_A3_TO_GPA).tolist(),
            "stress_max_abs_err_GPa": float(np.max(np.abs(analytic - fd)) * EV_PER_A3_TO_GPA),
        }
    fd_forces, an_forces = [], []
    for idx in range(min(n_force_atoms, len(atoms))):
        for c in range(3):
            p, m = atoms.copy(), atoms.copy()
            p.positions[idx, c] += h_pos
            m.positions[idx, c] -= h_pos
            fd_forces.append(-(_energy(calc, p) - _energy(calc, m)) / (2 * h_pos))
            an_forces.append(float(forces[idx, c]))
    report |= {
        "forces_analytic": an_forces,
        "forces_fd": fd_forces,
        "forces_max_abs_err_eV_per_A": float(np.max(np.abs(np.subtract(an_forces, fd_forces)))),
    }
    return report


__all__ = ["EV_PER_A3_TO_GPA", "VOIGT", "finite_difference_check", "strained"]
