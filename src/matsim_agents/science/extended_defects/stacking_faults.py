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

"""Generalized stacking-fault energies (gamma-lines and gamma-surfaces), tilted-cell method.

The cell is oriented with the fault plane normal to z: cell vectors a and b lie in the plane
and c is along z. Adding an in-plane slip ``s`` to c (``c' = c + s``) creates one fault per
cell at the periodic boundary, with no free surfaces. Atoms relax only along z (``x`` and
``y`` fixed), the usual GSF convention; the cell is not relaxed.

``gamma(s) = (E(s) - E(0)) / A``. Along a path the unstable stacking-fault energy is the
maximum, and interior local minima are stable faults (e.g. the intrinsic fault in FCC
along <112>). Converge the cell height: the fault interacts with its periodic image.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms
from ase.constraints import FixCartesian
from ase.lattice.cubic import BodyCenteredCubic, FaceCenteredCubic, SimpleCubic
from pydantic import BaseModel, Field

from matsim_agents.science.extended_defects.common import RelaxFn, j_per_m2

_LATTICES = {"fcc": FaceCenteredCubic, "bcc": BodyCenteredCubic, "sc": SimpleCubic}


def oriented_cubic(
    symbol: str,
    lattice: str,
    lattice_parameter_A: float,
    directions: Sequence[Sequence[int]],
    size: tuple[int, int, int],
) -> Atoms:
    """Cubic crystal with cell vectors along integer ``directions`` (x, y, z), orthogonal."""
    if lattice not in _LATTICES:
        raise ValueError(f"lattice must be one of {sorted(_LATTICES)}")
    d = np.asarray(directions, int)
    if d.shape != (3, 3):
        raise ValueError("three integer directions are required")
    gram = d @ d.T
    if np.any(gram[~np.eye(3, dtype=bool)] != 0):
        raise ValueError("directions must be mutually orthogonal")
    return _LATTICES[lattice](
        directions=d.tolist(),
        size=size,
        symbol=symbol,
        latticeconstant=lattice_parameter_A,
        pbc=True,
    )


def _check_fault_cell(atoms: Atoms) -> None:
    cell = np.asarray(atoms.cell)
    if abs(cell[0, 2]) > 1e-8 or abs(cell[1, 2]) > 1e-8:
        raise ValueError("cell vectors a and b must lie in the fault plane (no z component)")
    if abs(cell[2, 0]) > 1e-8 or abs(cell[2, 1]) > 1e-8:
        raise ValueError("cell vector c must be along z in the unfaulted cell")


def faulted_cell(atoms: Atoms, slip_A: Sequence[float]) -> Atoms:
    """Copy with ``c' = c + slip`` and z-only relaxation constraints on every atom."""
    _check_fault_cell(atoms)
    s = np.asarray(slip_A, float)
    if s.shape != (2,):
        raise ValueError("slip is an in-plane (x, y) vector")
    out = atoms.copy()
    cell = np.asarray(out.cell).copy()
    cell[2, :2] += s
    out.set_cell(cell, scale_atoms=False)
    out.wrap()
    out.set_constraint(FixCartesian(range(len(out)), mask=(True, True, False)))
    return out


def fault_area_A2(atoms: Atoms) -> float:
    cell = np.asarray(atoms.cell)
    return float(abs(np.cross(cell[0], cell[1])[2]))


class GammaPoint(BaseModel):
    fraction: float
    slip_A: tuple[float, float]
    energy_eV: float
    gamma_J_m2: float
    converged: bool


class GammaLine(BaseModel):
    path_A: tuple[float, float]
    area_A2: float
    points: list[GammaPoint]
    unstable_J_m2: float
    unstable_fraction: float
    stable_faults: list[GammaPoint]
    converged: bool
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def gamma_line(
    atoms: Atoms,
    path_A: Sequence[float],
    relax_fn: RelaxFn,
    *,
    n_points: int = 11,
    max_closure_J_m2: float = 0.02,
) -> GammaLine:
    """GSF energy along ``fraction * path`` for fractions in [0, 1].

    When the path is a lattice translation, gamma(1) must return to gamma(0); the closure
    error is checked. Pass a partial path (not a lattice vector) with a closure tolerance that
    cannot apply by setting ``max_closure_J_m2`` to ``float('inf')``.
    """
    if n_points < 5:
        raise ValueError("at least five points are needed to locate extrema")
    path = np.asarray(path_A, float)
    area = fault_area_A2(atoms)
    problems: list[str] = []
    points: list[GammaPoint] = []
    e0 = None
    for f in np.linspace(0.0, 1.0, n_points):
        slip = f * path
        _, energy, ok = relax_fn(faulted_cell(atoms, slip))
        if e0 is None:
            e0 = energy
        if not ok:
            problems.append(f"relaxation at fraction {f:.3f} did not converge")
        points.append(
            GammaPoint(
                fraction=float(f),
                slip_A=(float(slip[0]), float(slip[1])),
                energy_eV=energy,
                gamma_J_m2=j_per_m2((energy - e0) / area),
                converged=ok,
            )
        )
    gammas = np.array([p.gamma_J_m2 for p in points])
    k = int(np.argmax(gammas))
    stable = [
        points[i]
        for i in range(1, len(points) - 1)
        if gammas[i] < gammas[i - 1] and gammas[i] < gammas[i + 1]
    ]
    if np.isfinite(max_closure_J_m2) and abs(gammas[-1]) > max_closure_J_m2:
        problems.append(
            f"gamma(1) = {gammas[-1]:.3g} J/m^2: the path is not a lattice translation or the "
            "cell is too short"
        )
    if k in (0, len(points) - 1):
        problems.append("the maximum is at an endpoint: no unstable fault found on this path")
    return GammaLine(
        path_A=(float(path[0]), float(path[1])),
        area_A2=area,
        points=points,
        unstable_J_m2=float(gammas[k]),
        unstable_fraction=points[k].fraction,
        stable_faults=stable,
        converged=not problems,
        problems=problems,
        limitations=[
            "z-only relaxation at fixed cell; extrema located on the sampled grid only.",
            "Converge with cell height: the fault interacts with its periodic image.",
        ],
    )


def gamma_surface(
    atoms: Atoms, relax_fn: RelaxFn, *, n_a: int = 8, n_b: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Gamma (J/m^2) on an ``n_a x n_b`` grid over the in-plane cell, and the slips (A).

    Raises ``RuntimeError`` naming the slips whose relaxation did not converge: the arrays
    carry no per-point flag, and every point is referenced to the unslipped cell.
    """
    cell = np.asarray(atoms.cell)
    area = fault_area_A2(atoms)
    gammas = np.zeros((n_a, n_b))
    slips = np.zeros((n_a, n_b, 2))
    e0 = None
    failed: list[str] = []
    for i in range(n_a):
        for j in range(n_b):
            s = (i / n_a) * cell[0, :2] + (j / n_b) * cell[1, :2]
            _, energy, ok = relax_fn(faulted_cell(atoms, s))
            if not ok:
                failed.append(f"({i}, {j})")
            e0 = energy if e0 is None else e0
            gammas[i, j] = j_per_m2((energy - e0) / area)
            slips[i, j] = s
    if failed:
        raise RuntimeError(
            f"gamma-surface relaxation did not converge at grid points {', '.join(failed)}"
            + (" including the reference (0, 0)" if failed[0] == "(0, 0)" else "")
        )
    return gammas, slips


__all__ = [
    "GammaLine",
    "GammaPoint",
    "fault_area_A2",
    "faulted_cell",
    "gamma_line",
    "gamma_surface",
    "oriented_cubic",
]
