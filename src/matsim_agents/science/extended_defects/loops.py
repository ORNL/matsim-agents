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

"""Prismatic dislocation loops: construction, formation energies and size scaling.

A pure prismatic loop with Burgers vector b has its habit plane normal to b. Atoms form
columns along b with spacing |b| (true for 1/2<111> and <100> in BCC and 1/2<110> in FCC,
taking b as the shortest lattice translation along the column). Inside a disc of radius R
centred on the loop axis:

* a **vacancy loop** removes, from each column, the atom closest to the habit plane;
* an **interstitial loop** inserts, in each column, one atom midway between the two atoms
  that straddle the habit plane (a crowdion platelet).

Relaxation converts the platelet into the loop. The number of point defects equals the
number of columns in the disc. Formation energies follow
``E_f = E_loop - (N_loop / N_perfect) E_perfect``; the size dependence is fit to the
continuum form ``E_f(n) = a n + b sqrt(n) ln(n) + c sqrt(n)``, valid only for loops large
compared with the core.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from pydantic import BaseModel, Field

from matsim_agents.core.site_moments import extend_with_moments

LoopKind = Literal["vacancy", "interstitial"]


class LoopStructure(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    kind: LoopKind
    burgers_A: tuple[float, float, float]
    radius_A: float
    n_defects: int
    atoms: Atoms
    removed_indices: list[int] = Field(default_factory=list)
    inserted_indices: list[int] = Field(default_factory=list)


def _min_image(vectors: np.ndarray, cell: np.ndarray) -> np.ndarray:
    frac = np.linalg.solve(cell.T, vectors.T).T
    frac -= np.round(frac)
    return frac @ cell


def build_prismatic_loop(
    perfect: Atoms,
    burgers_A: Sequence[float],
    radius_A: float,
    kind: LoopKind,
    *,
    center_A: Sequence[float] | None = None,
    column_tol_A: float = 0.2,
    min_separation_A: float = 1.0,
    inserted_moment: float | None = None,
) -> LoopStructure:
    """Insert or remove one atom per column inside the disc; ``perfect`` is not modified.

    ``inserted_moment`` (muB) is required for an interstitial loop when ``perfect`` carries
    per-site ``initial_magmoms``; it is the moment of every inserted atom.
    """
    b = np.asarray(burgers_A, float)
    blen = float(np.linalg.norm(b))
    if blen < 1e-6 or radius_A <= 0:
        raise ValueError("Burgers vector and radius must be nonzero")
    if not perfect.pbc.all():
        raise ValueError("the host must be periodic")
    n_hat = b / blen
    cell = np.asarray(perfect.cell)
    center = np.asarray(center_A if center_A is not None else cell.sum(axis=0) / 2, float)
    rel = _min_image(perfect.positions - center, cell)
    axial = rel @ n_hat
    radial = rel - np.outer(axial, n_hat)
    rdist = np.linalg.norm(radial, axis=1)
    if radius_A > 0.45 * min(np.linalg.norm(cell, axis=1)):
        raise ValueError("loop diameter approaches the cell size: enlarge the supercell")
    inside = np.where(rdist < radius_A)[0]
    columns: list[list[int]] = []
    for idx in inside[np.argsort(rdist[inside])]:
        for col in columns:
            if np.linalg.norm(radial[idx] - radial[col[0]]) < column_tol_A:
                col.append(int(idx))
                break
        else:
            columns.append([int(idx)])
    if not columns:
        raise ValueError("no atomic columns inside the loop radius")
    atoms = perfect.copy()
    removed: list[int] = []
    new_positions: list[np.ndarray] = []
    new_symbols: list[str] = []
    symbols = perfect.get_chemical_symbols()
    for col in columns:
        z = axial[col]
        if kind == "vacancy":
            removed.append(col[int(np.argmin(np.abs(z)))])
            continue
        below = [c for c in col if axial[c] <= 0]
        above = [c for c in col if axial[c] > 0]
        if not below or not above:
            # The column inside the cell may be represented by one atom per period |b|:
            # the neighbour across the plane is that atom's periodic image along b.
            anchor = col[int(np.argmin(np.abs(z)))]
            za = axial[anchor]
            pos = perfect.positions[anchor] + (-0.5 if za > 0 else 0.5) * b
        else:
            lo = max(below, key=lambda c: axial[c])
            hi = min(above, key=lambda c: axial[c])
            if not math.isclose(axial[hi] - axial[lo], blen, rel_tol=0.05):
                raise ValueError(
                    "column spacing is not |b|: b must be the shortest translation along the column"
                )
            # lo and hi are neighbours in the minimum-image frame about the centre; their
            # wrapped positions can sit on opposite sides of the cell, so average there.
            pos = center + (rel[lo] + rel[hi]) / 2
        new_positions.append(pos)
        new_symbols.append(symbols[col[0]])
    if kind == "vacancy":
        del atoms[sorted(removed)]
        inserted: list[int] = []
    else:
        start = len(atoms)
        extend_with_moments(
            atoms,
            Atoms(new_symbols, positions=new_positions, cell=atoms.cell, pbc=True),
            inserted_moment,
        )
        inserted = list(range(start, len(atoms)))
        atoms.wrap()
        close = neighbor_list("d", atoms, min_separation_A)
        if len(close):
            raise ValueError(
                f"inserted atoms are {close.min():.2f} A from a neighbour: wrong Burgers vector "
                "or column assignment"
            )
    return LoopStructure(
        kind=kind,
        burgers_A=tuple(float(x) for x in b),
        radius_A=radius_A,
        n_defects=len(columns),
        atoms=atoms,
        removed_indices=sorted(removed),
        inserted_indices=inserted,
    )


def formation_energy_eV(
    defect_energy_eV: float, n_defect_atoms: int, perfect_energy_eV: float, n_perfect: int
) -> float:
    """``E_defect - (N_defect / N_perfect) E_perfect`` (elemental or fixed-composition host)."""
    if n_defect_atoms <= 0 or n_perfect <= 0:
        raise ValueError("atom counts must be positive")
    return defect_energy_eV - n_defect_atoms / n_perfect * perfect_energy_eV


class LoopScalingFit(BaseModel):
    a_eV: float
    b_eV: float
    c_eV: float
    rms_eV: float
    sizes: list[int]
    problems: list[str] = Field(default_factory=list)

    def predict(self, n: int | float) -> float:
        if n < 1:
            raise ValueError("loop size must be at least one defect")
        s = math.sqrt(n)
        return self.a_eV * n + self.b_eV * s * math.log(n) + self.c_eV * s

    def binding_energy_eV(self, n: int, monomer_formation_eV: float) -> float:
        """Energy to remove one defect: ``E_f(n-1) + E_f(1) - E_f(n)`` from the fit."""
        if n < 2:
            raise ValueError("binding energy needs n >= 2")
        return self.predict(n - 1) + monomer_formation_eV - self.predict(n)


def fit_loop_scaling(sizes: Sequence[int], formation_eV: Sequence[float]) -> LoopScalingFit:
    """Least-squares continuum fit; needs at least four sizes and reports the residual."""
    n = np.asarray(sizes, float)
    e = np.asarray(formation_eV, float)
    if n.shape != e.shape or len(n) < 4 or np.any(n < 1):
        raise ValueError("need at least four loop sizes (>= 1) with one energy each")
    design = np.column_stack([n, np.sqrt(n) * np.log(n), np.sqrt(n)])
    coef, *_ = np.linalg.lstsq(design, e, rcond=None)
    rms = float(np.sqrt(np.mean((design @ coef - e) ** 2)))
    problems = []
    if n.min() < 7:
        problems.append(
            "sizes below about 7 defects are core-dominated; the continuum form is "
            "not expected to hold there"
        )
    return LoopScalingFit(
        a_eV=float(coef[0]),
        b_eV=float(coef[1]),
        c_eV=float(coef[2]),
        rms_eV=rms,
        sizes=[int(x) for x in n],
        problems=problems,
    )


__all__ = [
    "LoopKind",
    "LoopScalingFit",
    "LoopStructure",
    "build_prismatic_loop",
    "fit_loop_scaling",
    "formation_energy_eV",
]
