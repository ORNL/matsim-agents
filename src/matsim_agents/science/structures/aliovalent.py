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

"""Aliovalent substitution with charge-compensating anion vacancies, in matched arrangements.

A recipe replaces host cations by lower-valent dopants; each unit of missing positive charge is
compensated by anion vacancies (``sum n_d (q_host - q_d) / |q_anion|`` of them). Recipes compared
in one *matched* set share the dopant sites and vacancy sites of every arrangement and differ only
in which dopant species sits on each site, so a difference between recipes is not a difference in
defect placement. Dopant identities are filled along one shared random order of the dopant sites:
going from 10:10 to 12:8 relabels exactly two sites.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from ase import Atoms
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.core.seeding import numpy_rng

VacancyPlacement = Literal["random", "near_dopant", "far_from_dopant"]


class DopantRecipe(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    host_cation: str
    anion: str
    dopants: dict[str, int] = Field(min_length=1)
    host_charge: int = Field(gt=0)
    dopant_charges: dict[str, int]
    anion_charge: int = Field(lt=0)

    @model_validator(mode="after")
    def _check(self) -> DopantRecipe:
        if set(self.dopants) - set(self.dopant_charges):
            raise ValueError("every dopant needs a charge in dopant_charges")
        if any(n < 0 for n in self.dopants.values()):
            raise ValueError("dopant counts must be non-negative")
        if any(self.dopant_charges[d] > self.host_charge for d in self.dopants):
            raise ValueError("a dopant above the host charge needs interstitial compensation")
        missing = sum(
            n * (self.host_charge - self.dopant_charges[d]) for d, n in self.dopants.items()
        )
        if missing % -self.anion_charge:
            raise ValueError(f"{self.name}: missing charge {missing} is not a whole vacancy count")
        return self

    @property
    def n_dopants(self) -> int:
        return sum(self.dopants.values())

    @property
    def n_vacancies(self) -> int:
        missing = sum(
            n * (self.host_charge - self.dopant_charges[d]) for d, n in self.dopants.items()
        )
        return missing // -self.anion_charge


class Arrangement(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: int
    dopant_sites: list[int]
    vacancy_sites: list[int]
    placement: VacancyPlacement
    structures: dict[str, Atoms]


def net_charge(atoms: Atoms, charges: dict[str, int]) -> int:
    return int(sum(charges[s] for s in atoms.get_chemical_symbols()))


def _check_matched(parent: Atoms, recipes: Sequence[DopantRecipe]) -> None:
    first = recipes[0]
    for r in recipes:
        if (r.host_cation, r.anion) != (first.host_cation, first.anion):
            raise ValueError("matched recipes need the same host cation and anion")
        if (r.n_dopants, r.n_vacancies) != (first.n_dopants, first.n_vacancies):
            raise ValueError(
                f"{r.name} has {r.n_dopants} dopants/{r.n_vacancies} vacancies; matched recipes "
                f"need {first.n_dopants}/{first.n_vacancies}"
            )
    symbols = parent.get_chemical_symbols()
    if symbols.count(first.host_cation) < first.n_dopants:
        raise ValueError("more dopants than host cation sites")
    if symbols.count(first.anion) < first.n_vacancies:
        raise ValueError("more vacancies than anion sites")


def _choose_vacancies(
    parent: Atoms,
    anion_sites: np.ndarray,
    dopant_sites: np.ndarray,
    count: int,
    placement: VacancyPlacement,
    rng: np.random.Generator,
) -> np.ndarray:
    if placement == "random" or count == 0 or not len(dopant_sites):
        return np.sort(rng.choice(anion_sites, size=count, replace=False))
    nearest = np.array(
        [parent.get_distances(int(a), dopant_sites, mic=True).min() for a in anion_sites]
    )
    # Random tie-breaking keeps equidistant shells from always picking the lowest index.
    order = np.lexsort((rng.random(len(anion_sites)), nearest))
    if placement == "far_from_dopant":
        order = order[::-1]
    return np.sort(anion_sites[order[:count]])


def matched_arrangements(
    parent: Atoms,
    recipes: Sequence[DopantRecipe],
    *,
    n_arrangements: int,
    seed: int,
    placement: VacancyPlacement = "random",
    first_index: int = 0,
) -> list[Arrangement]:
    """``n_arrangements`` shared defect patterns, each realized for every recipe.

    ``first_index`` offsets the arrangement stream so an independent repeat sample
    (``first_index=n_arrangements``) never reuses a pattern of the first one.
    """
    if not recipes:
        raise ValueError("need at least one recipe")
    _check_matched(parent, recipes)
    first = recipes[0]
    symbols = np.array(parent.get_chemical_symbols())
    cation_sites = np.flatnonzero(symbols == first.host_cation)
    anion_sites = np.flatnonzero(symbols == first.anion)
    out = []
    for k in range(first_index, first_index + n_arrangements):
        rng = numpy_rng(seed, "aliovalent", placement, k)
        dopant_sites = rng.choice(cation_sites, size=first.n_dopants, replace=False)
        vacancies = _choose_vacancies(
            parent, anion_sites, dopant_sites, first.n_vacancies, placement, rng
        )
        structures = {}
        for recipe in recipes:
            labels = [d for d, n in sorted(recipe.dopants.items()) for _ in range(n)]
            new = symbols.copy()
            new[dopant_sites] = labels
            keep = np.setdiff1d(np.arange(len(parent)), vacancies)
            atoms = parent.copy()
            atoms.set_chemical_symbols(new.tolist())
            structures[recipe.name] = atoms[keep]
        out.append(
            Arrangement(
                index=k,
                dopant_sites=sorted(int(i) for i in dopant_sites),
                vacancy_sites=[int(i) for i in vacancies],
                placement=placement,
                structures=structures,
            )
        )
    return out


__all__ = ["Arrangement", "DopantRecipe", "matched_arrangements", "net_charge"]
