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

"""Symmetric tilt grain boundaries in cubic crystals (periodic bicrystals).

Grain A is oriented with x along the tilt axis and z along the boundary-plane normal (hkl).
Grain B is its mirror image through the boundary plane, which for a symmetric tilt boundary is
the same as rotating by the misorientation about x. Grain A is centred in its slab, so that both
interfaces of the periodic A|B stack are cut midway between atomic planes (no atom on either
mirror plane). Cubic lattices are centrosymmetric, so inversion maps one interface onto the
other: at zero in-plane shift the two boundaries are equivalent and
``gamma_GB = (E - N e_bulk) / (2 A)`` is the energy of one. With an in-plane shift s of B,
the second boundary is the first at shift -s, so gamma is the mean of gamma(s) and gamma(-s);
the scan's minimum is exact whenever the gamma surface is symmetric about the shift.

Grain-boundary energies depend strongly on the rigid in-plane translation of B relative to A
and on which atoms are removed where the grains overlap. Both are scanned here (a translation
grid and an overlap-deletion distance), and the minimum is reported with the whole scan. That
is the standard gamma-surface search; it does not replace a grand-canonical or
evolutionary search for complexions.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from pydantic import BaseModel, Field

from matsim_agents.science.extended_defects.common import RelaxFn, j_per_m2
from matsim_agents.science.extended_defects.stacking_faults import oriented_cubic


def nearest_neighbour_distance_A(lattice: str, lattice_parameter_A: float) -> float:
    factors = {"fcc": 1 / math.sqrt(2), "bcc": math.sqrt(3) / 2, "sc": 1.0}
    if lattice not in factors:
        raise ValueError(f"lattice must be one of {sorted(factors)}")
    return factors[lattice] * lattice_parameter_A


def tilt_directions(axis: Sequence[int], normal: Sequence[int]) -> list[list[int]]:
    """Orthogonal integer (x, y, z) = (axis, normal x axis, normal), reduced by their gcd."""
    x, z = np.asarray(axis, int), np.asarray(normal, int)
    if int(x @ z) != 0:
        raise ValueError("the tilt axis must lie in the boundary plane (axis . normal = 0)")
    y = np.cross(z, x)

    def reduce(v: np.ndarray) -> list[int]:
        g = math.gcd(*[int(abs(c)) for c in v if c]) or 1
        return [int(c // g) for c in v]

    return [reduce(x), reduce(y), reduce(z)]


def _cubic_rotations() -> np.ndarray:
    """The 24 proper rotations of the cube: signed permutation matrices with det +1."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signs
            if np.linalg.det(m) > 0:
                mats.append(m)
    return np.asarray(mats)


def misorientation_deg(axis: Sequence[int], normal: Sequence[int]) -> float:
    """Smallest tilt angle about the axis that maps grain A onto grain B.

    B is A mirrored through the boundary plane. Cubic lattices are centrosymmetric, so
    that is the 180 degree rotation R = 2 n n^T - I about the unit normal n. Every
    S1 R S2 with S1, S2 cubic rotations describes the same pair of grains; the tilt angle
    is the smallest rotation angle among those whose rotation axis is the tilt axis.
    Raises ValueError when the angle is zero: the plane is a mirror plane of the crystal
    and there is no boundary.
    """
    x = np.asarray(axis, float)
    n = np.asarray(normal, float)
    if abs(float(x @ n)) > 1e-9:
        raise ValueError("the tilt axis must lie in the boundary plane (axis . normal = 0)")
    x /= np.linalg.norm(x)
    n /= np.linalg.norm(n)
    mirror_rotation = 2 * np.outer(n, n) - np.eye(3)
    group = _cubic_rotations()
    candidates = np.einsum("aij,jk,bkl->abil", group, mirror_rotation, group).reshape(-1, 3, 3)
    about_axis = candidates[np.all(np.abs(candidates @ x - x) < 1e-9, axis=1)]
    # R itself is a rotation about n, not x, but S R S' always contains a 180 degree
    # rotation about x (n x x is a two-fold axis of the bicrystal), so this is never empty.
    cosines = np.clip((np.trace(about_axis, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    angle = math.degrees(math.acos(float(cosines.max())))
    if angle < 1e-3:
        raise ValueError(
            f"({' '.join(str(int(v)) for v in normal)}) is a mirror plane of the cubic crystal "
            "containing this axis: the two grains coincide and there is no boundary"
        )
    return angle


def build_symmetric_tilt_bicrystal(
    symbol: str,
    lattice: str,
    lattice_parameter_A: float,
    axis: Sequence[int],
    normal: Sequence[int],
    *,
    size: tuple[int, int, int] = (1, 1, 4),
    shift_A: tuple[float, float] = (0.0, 0.0),
    overlap_A: float | None = None,
) -> Atoms:
    """Periodic bicrystal with two boundaries; B is A mirrored through z and shifted in-plane.

    A occupies ``(g/2, h - g/2)`` of its slab height ``h``, where ``g`` is the interplanar gap
    across the slab boundary, so both interfaces sit midway between atomic planes.
    ``overlap_A`` deletes one atom of every cross-boundary pair closer than it (default 0.4
    of the nearest-neighbour distance, i.e. near-duplicates only).
    """
    directions = tilt_directions(axis, normal)
    grain = oriented_cubic(symbol, lattice, lattice_parameter_A, directions, size)
    height = float(grain.cell[2, 2])
    z = np.mod(grain.positions[:, 2], height)
    z[z > height - 1e-8] -= height  # an atom on the top face belongs to the bottom plane
    gap = height - float(z.max() - z.min())
    centred = grain.positions.copy()
    centred[:, 2] = z - z.min() + gap / 2
    grain.positions = centred
    mirrored = grain.copy()
    pos = mirrored.positions
    pos[:, 2] = 2 * height - pos[:, 2]
    pos[:, 0] += shift_A[0]
    pos[:, 1] += shift_A[1]
    mirrored.positions = pos
    cell = np.asarray(grain.cell).copy()
    cell[2, 2] = 2 * height
    bicrystal = grain.copy()
    bicrystal.set_cell(cell, scale_atoms=False)
    bicrystal += mirrored
    bicrystal.set_cell(cell, scale_atoms=False)
    bicrystal.pbc = True
    bicrystal.wrap()
    nn = nearest_neighbour_distance_A(lattice, lattice_parameter_A)
    cutoff = 0.4 * nn if overlap_A is None else overlap_A
    n_a = len(grain)
    remove: set[int] = set()
    first, second = neighbor_list("ij", bicrystal, cutoff)
    for i, j in zip(first.tolist(), second.tolist(), strict=True):
        # Pairs across the boundary only (i in grain A, j in grain B): delete the B atom.
        if i < n_a <= j and j not in remove:
            remove.add(j)
    if remove:
        del bicrystal[sorted(remove)]
    return bicrystal


class GBTrial(BaseModel):
    shift_A: tuple[float, float]
    overlap_A: float
    n_atoms: int
    energy_eV: float
    gamma_J_m2: float
    converged: bool


class GBResult(BaseModel):
    axis: tuple[int, int, int]
    normal: tuple[int, int, int]
    misorientation_deg: float
    area_A2: float
    best: GBTrial
    trials: list[GBTrial]
    converged: bool
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def grain_boundary_energy(
    symbol: str,
    lattice: str,
    lattice_parameter_A: float,
    axis: Sequence[int],
    normal: Sequence[int],
    relax_fn: RelaxFn,
    bulk_energy_eV_atom: float,
    *,
    size: tuple[int, int, int] = (1, 1, 4),
    n_shift: tuple[int, int] = (3, 3),
    overlap_fractions: Sequence[float] = (0.4, 0.7),
) -> GBResult:
    """Minimum GB energy over in-plane shifts and overlap-deletion distances.

    The relaxation should allow the cell length along z to change (the boundary expands);
    a fixed-cell relaxation overestimates gamma and is the caller's choice to make.
    """
    directions = tilt_directions(axis, normal)
    tilt_deg = misorientation_deg(axis, normal)  # refuses mirror planes before any relaxation
    ref = oriented_cubic(symbol, lattice, lattice_parameter_A, directions, size)
    cell = np.asarray(ref.cell)
    area = float(cell[0, 0] * cell[1, 1])
    nn = nearest_neighbour_distance_A(lattice, lattice_parameter_A)
    trials: list[GBTrial] = []
    problems: list[str] = []
    for i in range(n_shift[0]):
        for j in range(n_shift[1]):
            shift = (cell[0, 0] / size[0] * i / n_shift[0], cell[1, 1] / size[1] * j / n_shift[1])
            for frac in overlap_fractions:
                structure = build_symmetric_tilt_bicrystal(
                    symbol,
                    lattice,
                    lattice_parameter_A,
                    axis,
                    normal,
                    size=size,
                    shift_A=shift,
                    overlap_A=frac * nn,
                )
                relaxed, energy, ok = relax_fn(structure)
                r_cell = np.asarray(relaxed.cell)
                r_area = float(np.linalg.norm(np.cross(r_cell[0], r_cell[1])))
                gamma = (energy - len(relaxed) * bulk_energy_eV_atom) / (2 * r_area)
                trials.append(
                    GBTrial(
                        shift_A=(float(shift[0]), float(shift[1])),
                        overlap_A=frac * nn,
                        n_atoms=len(relaxed),
                        energy_eV=energy,
                        gamma_J_m2=j_per_m2(gamma),
                        converged=ok,
                    )
                )
    good = [t for t in trials if t.converged]
    if not good:
        raise ValueError("no grain-boundary relaxation converged")
    if len(good) < len(trials):
        problems.append(f"{len(trials) - len(good)} of {len(trials)} trials did not converge")
    best = min(good, key=lambda t: t.gamma_J_m2)
    if best.gamma_J_m2 <= 0:
        problems.append("non-positive GB energy: the bulk reference is inconsistent")
    return GBResult(
        axis=tuple(int(v) for v in axis),
        normal=tuple(int(v) for v in normal),
        misorientation_deg=tilt_deg,
        area_A2=area,
        best=best,
        trials=trials,
        converged=not problems,
        problems=problems,
        limitations=[
            "Rigid-translation and overlap scan only; no grand-canonical (atom-count) or "
            "complexion search. Converge with grain thickness (size[2]).",
        ],
    )


__all__ = [
    "GBResult",
    "GBTrial",
    "build_symmetric_tilt_bicrystal",
    "grain_boundary_energy",
    "misorientation_deg",
    "nearest_neighbour_distance_A",
    "tilt_directions",
]
