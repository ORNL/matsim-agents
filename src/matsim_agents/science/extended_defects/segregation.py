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

"""Solute segregation to a grain boundary in a periodic bicrystal, at fixed composition.

The solute (with any compensating defect the caller already placed) sits at a host site a
distance ``d`` from the nearest boundary plane; ``E_seg(d) = E(d) - E_interior`` after
relaxation, negative favouring the boundary. The interior reference is the mean over the
``n_interior`` sites farthest from both boundaries; their spread is reported, and a spread above
``interior_tolerance_eV`` means the grains are too thin to have a bulk-like middle. A preferred
site says where a solute is favoured, not how fast it gets there (that needs barriers).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms
from pydantic import BaseModel, Field

from matsim_agents.science.extended_defects.common import RelaxFn


class SiteEnergy(BaseModel):
    site: int
    distance_A: float
    energy_eV: float
    segregation_eV: float | None = None
    converged: bool


class SegregationProfile(BaseModel):
    solute: str
    host: str
    interior_energy_eV: float
    interior_spread_eV: float
    sites: list[SiteEnergy]
    strongest: SiteEnergy | None
    problems: list[str] = Field(default_factory=list)


def boundary_distance_A(atoms: Atoms, boundary_fractions: Sequence[float]) -> np.ndarray:
    """Periodic distance of each atom from the nearest boundary plane (fractional z along c)."""
    c = float(np.linalg.norm(atoms.cell[2]))
    frac = atoms.get_scaled_positions(wrap=True)[:, 2]
    d = np.abs(frac[:, None] - np.asarray(boundary_fractions)[None, :])
    d = np.minimum(d, 1 - d)
    return d.min(axis=1) * c


def candidate_sites(
    atoms: Atoms,
    host: str,
    boundary_fractions: Sequence[float],
    *,
    max_distance_A: float,
    n_interior: int,
    plane_tolerance_A: float = 0.3,
) -> tuple[list[int], list[int]]:
    """One host site per distinct layer within ``max_distance_A``, and the ``n_interior``
    host sites farthest from any boundary."""
    d = boundary_distance_A(atoms, boundary_fractions)
    hosts = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == host]
    order = sorted(hosts, key=lambda i: d[i])
    near: list[int] = []
    for i in order:
        if d[i] > max_distance_A:
            break
        if not near or d[i] - d[near[-1]] > plane_tolerance_A:
            near.append(i)
    interior = sorted(hosts, key=lambda i: -d[i])[:n_interior]
    return near, interior


def segregation_profile(
    atoms: Atoms,
    solute: str,
    host: str,
    boundary_fractions: Sequence[float],
    relax_fn: RelaxFn,
    *,
    max_distance_A: float,
    n_interior: int = 2,
    interior_tolerance_eV: float = 0.05,
    compensate: str | None = None,
) -> SegregationProfile:
    """``compensate`` removes the nearest atom of that species with the solute (for example
    the anion vacancy that keeps an aliovalent substitution neutral)."""
    near, interior = candidate_sites(
        atoms, host, boundary_fractions, max_distance_A=max_distance_A, n_interior=n_interior
    )
    d = boundary_distance_A(atoms, boundary_fractions)
    problems: list[str] = []

    def place(site: int) -> SiteEnergy:
        trial = atoms.copy()
        symbols = trial.get_chemical_symbols()
        symbols[site] = solute
        trial.set_chemical_symbols(symbols)
        if compensate is not None:
            partners = [i for i, x in enumerate(symbols) if x == compensate]
            dist = trial.get_distances(site, partners, mic=True)
            del trial[partners[int(np.argmin(dist))]]
        _, energy, ok = relax_fn(trial)
        if not ok:
            problems.append(f"relaxation with {solute} at site {site} did not converge")
        return SiteEnergy(site=site, distance_A=float(d[site]), energy_eV=energy, converged=ok)

    ref = [place(i) for i in interior]
    ref_e = np.array([r.energy_eV for r in ref])
    spread = float(np.ptp(ref_e)) if len(ref_e) > 1 else float("nan")
    if len(ref_e) > 1 and spread > interior_tolerance_eV:
        problems.append(
            f"interior sites differ by {spread:.3f} eV > {interior_tolerance_eV}: "
            "thicken the grains"
        )
    e0 = float(ref_e.mean())
    sites = []
    for i in near:
        s = place(i)
        sites.append(s.model_copy(update={"segregation_eV": s.energy_eV - e0}))
    ok = [s for s in sites if s.converged]
    strongest = min(ok, key=lambda s: s.segregation_eV) if ok else None
    return SegregationProfile(
        solute=solute,
        host=host,
        interior_energy_eV=e0,
        interior_spread_eV=spread,
        sites=sites,
        strongest=strongest,
        problems=problems,
    )


__all__ = [
    "SegregationProfile",
    "SiteEnergy",
    "boundary_distance_A",
    "candidate_sites",
    "segregation_profile",
]
