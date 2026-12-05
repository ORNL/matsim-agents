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

"""Surface energies from symmetric slabs.

``gamma = (E_slab - N e_bulk) / (2 A)`` for a slab with two equivalent faces. Subtracting a
separately computed bulk energy makes gamma drift linearly with thickness when the bulk and
slab numerics differ (k-points, smearing, MLIP noise). The thickness series fit
``E_slab(N) = 2 A gamma + N e_bulk`` (Fiorentini and Methfessel) is reported alongside, and the
two must agree for the result to count as converged.

Only stoichiometric slabs whose two faces are equivalent are handled. For polar,
off-stoichiometric or asymmetrically terminated slabs (for example B2 (001), one face of each
species) the excess energy is not twice one surface energy and is refused here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms
from ase.build import surface
from ase.constraints import FixAtoms
from pydantic import BaseModel, Field

from matsim_agents.science.extended_defects.common import RelaxFn, j_per_m2


class SlabPoint(BaseModel):
    layers: int
    n_atoms: int
    energy_eV: float
    converged: bool
    gamma_reference_J_m2: float


class SurfaceEnergyResult(BaseModel):
    miller: tuple[int, int, int]
    area_A2: float
    points: list[SlabPoint]
    gamma_fit_J_m2: float
    bulk_energy_fit_eV_atom: float
    bulk_energy_reference_eV_atom: float
    gamma_thickest_reference_J_m2: float
    converged: bool
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def build_slab(
    bulk: Atoms,
    miller: tuple[int, int, int],
    layers: int,
    vacuum_A: float,
    *,
    fix_central_layers: int = 0,
) -> Atoms:
    """Slab of ``layers`` repeat units along (hkl) with vacuum on both sides.

    ``fix_central_layers`` freezes that many central repeat units to mimic bulk; zero leaves
    all atoms free. The bulk must be the relaxed conventional or primitive cell.

    ``miller`` is expressed in the basis of ``bulk``'s cell vectors (ASE convention): for an FCC
    primitive cell, (1, 0, 0) is a {111} plane. Pass the conventional cubic cell to use cubic
    Miller indices.
    """
    if layers < 2:
        raise ValueError("a slab needs at least two layers")
    if vacuum_A < 8:
        raise ValueError("vacuum below 8 A lets the periodic images of the faces interact")
    slab = surface(bulk, miller, layers, vacuum=vacuum_A / 2, periodic=True)
    if len(slab) != layers * len(surface(bulk, miller, 1)):
        raise ValueError("slab atom count is not a multiple of the repeat unit")
    if fix_central_layers:
        if fix_central_layers >= layers:
            raise ValueError("cannot fix every layer")
        z = slab.positions[:, 2]
        order = np.argsort(z)
        per_layer = len(slab) // layers
        start = (layers - fix_central_layers) // 2 * per_layer
        fixed = order[start : start + fix_central_layers * per_layer]
        slab.set_constraint(FixAtoms(indices=fixed))
    return slab


def slab_area_A2(slab: Atoms) -> float:
    cell = np.asarray(slab.cell)
    return float(np.linalg.norm(np.cross(cell[0], cell[1])))


def _is_stoichiometric(slab: Atoms, bulk: Atoms) -> bool:
    from collections import Counter

    s, b = Counter(slab.get_chemical_symbols()), Counter(bulk.get_chemical_symbols())
    ratios = {s[k] / b[k] for k in b}
    return set(s) == set(b) and len(ratios) == 1


def _layer_profile(z: np.ndarray, symbols: list[str], tol_A: float) -> list[tuple[float, str]]:
    """``(depth below the first layer, sorted species)`` per layer, from the low-z face."""
    order = np.argsort(z)
    layers: list[tuple[float, list[str]]] = []
    for k in order:
        if layers and z[k] - (z[order[0]] + layers[-1][0]) < tol_A:
            layers[-1][1].append(symbols[k])
        else:
            layers.append((float(z[k] - z[order[0]]), [symbols[k]]))
    return [(depth, "".join(sorted(species))) for depth, species in layers]


def _faces_are_equivalent(slab: Atoms, tol_A: float = 1e-3) -> bool:
    """Whether the layer sequence (spacing and species) reads the same from either face.

    Necessary for ``gamma = excess / (2 A)`` to be one surface energy. It does not compare
    in-plane registry, which for a stoichiometric slab of one bulk crystal follows the stacking.
    """
    z = slab.positions[:, 2]
    symbols = slab.get_chemical_symbols()
    bottom = _layer_profile(z, symbols, tol_A)
    top = _layer_profile(-z, symbols, tol_A)
    return len(bottom) == len(top) and all(
        sb == st and abs(db - dt) < 10 * tol_A
        for (db, sb), (dt, st) in zip(bottom, top, strict=True)
    )


def surface_energy_series(
    bulk: Atoms,
    miller: tuple[int, int, int],
    layer_counts: Sequence[int],
    relax_fn: RelaxFn,
    bulk_energy_eV_atom: float,
    *,
    vacuum_A: float = 15.0,
    fix_central_layers: int = 0,
    max_fit_disagreement_J_m2: float = 0.05,
) -> SurfaceEnergyResult:
    """Surface energy from slabs of increasing thickness (at least three)."""
    counts = sorted(set(layer_counts))
    if len(counts) < 3:
        raise ValueError("at least three distinct slab thicknesses are needed for the fit")
    problems: list[str] = []
    points: list[SlabPoint] = []
    area = None
    for layers in counts:
        slab = build_slab(bulk, miller, layers, vacuum_A, fix_central_layers=fix_central_layers)
        if not _is_stoichiometric(slab, bulk):
            raise ValueError("off-stoichiometric slab: gamma would depend on chemical potentials")
        if not _faces_are_equivalent(slab):
            raise ValueError(
                f"the two {miller} faces of the {layers}-layer slab are not equivalent: the "
                "excess energy would average two different terminations"
            )
        a = slab_area_A2(slab)
        if area is not None and abs(a - area) > 1e-6 * area:
            raise ValueError("slab area changed with thickness")
        area = a
        _, energy, ok = relax_fn(slab)
        if not ok:
            problems.append(f"{layers}-layer slab relaxation did not converge")
        gamma = (energy - len(slab) * bulk_energy_eV_atom) / (2 * a)
        points.append(
            SlabPoint(
                layers=layers,
                n_atoms=len(slab),
                energy_eV=energy,
                converged=ok,
                gamma_reference_J_m2=j_per_m2(gamma),
            )
        )
    assert area is not None
    n = np.array([p.n_atoms for p in points], float)
    e = np.array([p.energy_eV for p in points])
    slope, intercept = np.polyfit(n, e, 1)
    gamma_fit = j_per_m2(intercept / (2 * area))
    thick = points[-1].gamma_reference_J_m2
    if abs(gamma_fit - thick) > max_fit_disagreement_J_m2:
        problems.append(
            f"fit gamma {gamma_fit:.3f} and thickest-slab gamma {thick:.3f} J/m^2 disagree: "
            "bulk reference and slab numerics are inconsistent, or slabs are too thin"
        )
    rel = abs(slope - bulk_energy_eV_atom)
    if rel > 2e-3:
        problems.append(
            f"fitted bulk energy differs from the reference by {rel * 1e3:.2f} meV/atom"
        )
    return SurfaceEnergyResult(
        miller=miller,
        area_A2=area,
        points=points,
        gamma_fit_J_m2=float(gamma_fit),
        bulk_energy_fit_eV_atom=float(slope),
        bulk_energy_reference_eV_atom=bulk_energy_eV_atom,
        gamma_thickest_reference_J_m2=thick,
        converged=not problems,
        problems=problems,
        limitations=[
            "Zero-temperature, unreconstructed starting termination; reconstructions are not "
            "searched.",
        ],
    )


__all__ = [
    "SlabPoint",
    "SurfaceEnergyResult",
    "build_slab",
    "slab_area_A2",
    "surface_energy_series",
]
