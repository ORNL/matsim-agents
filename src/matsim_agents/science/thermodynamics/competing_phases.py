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

"""Competing-phase candidates for alloy phase-stability (convex-hull) screening.

The candidates are prototype structures only: unary BCC/FCC/HCP references and binary
Laves (C14, C15), A15 and sigma phases built from the atomic volumes of their elements.
They are starting geometries for a cell relaxation, not a database of known phases, and
the set is not exhaustive (no ternary or off-stoichiometric ordered phases, no chi/mu/R,
a single size-ordered sigma site assignment). A hull built from them can show that an
alloy is unstable against a listed phase; it cannot show that no competing phase exists.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal

from matsim_agents.core.site_moments import set_species_with_moments

Prototype = Literal["bcc", "fcc", "hcp", "laves_c14", "laves_c15", "a15", "sigma"]
UNARY_PROTOTYPES: tuple[str, ...] = ("bcc", "fcc", "hcp")
BINARY_PROTOTYPES: tuple[str, ...] = ("laves_c14", "laves_c15", "a15", "sigma")
Verdict = Literal["stable", "metastable", "unstable"]

# Fractional coordinates of the sigma (D8_b, P4_2/mnm) sites: 2a, 4f, 8i1, 8i2, 8j.
_SIGMA_SITES = (
    (0, 0, 0),
    (0.3977, 0.3977, 0),
    (0.4643, 0.1313, 0),
    (0.7413, 0.0655, 0),
    (0.1824, 0.1824, 0.2523),
)
_SIGMA_CELL = (8.8, 8.8, 4.6, 90.0, 90.0, 90.0)
_C14_CELL = (5.0, 5.0, 8.1, 90.0, 90.0, 120.0)


@dataclass(frozen=True)
class CompetingCandidate:
    """One prototype structure to relax: ``atoms`` is an unrelaxed ase.Atoms."""

    phase_id: str
    prototype: str
    elements: tuple[str, ...]
    atoms: Any

    @property
    def formula(self) -> str:
        return atoms_formula(self.atoms)


def atoms_formula(atoms: Any) -> str:
    """Formula with explicit counts (pymatgen parses it), in first-appearance order."""
    symbols = atoms.get_chemical_symbols()
    counts: dict[str, int] = {}
    for symbol in symbols:
        counts[symbol] = counts.get(symbol, 0) + 1
    return "".join(f"{element}{count}" for element, count in counts.items())


def reference_volume_per_atom(element: str) -> float:
    """Volume per atom (A^3) of the element's ASE reference ground-state cell."""
    from ase.build import bulk

    atoms = bulk(element)
    return float(atoms.get_volume()) / len(atoms)


def _scale_to_volume(atoms: Any, volume_per_atom: float) -> Any:
    factor = (volume_per_atom * len(atoms) / float(atoms.get_volume())) ** (1.0 / 3.0)
    atoms.set_cell(atoms.cell * factor, scale_atoms=True)
    return atoms


def unary_candidates(element: str, volume_per_atom: float) -> list[CompetingCandidate]:
    """BCC, FCC and ideal-c/a HCP cells of one element at a common volume per atom."""
    from ase.build import bulk

    a_bcc = (2.0 * volume_per_atom) ** (1.0 / 3.0)
    a_fcc = (4.0 * volume_per_atom) ** (1.0 / 3.0)
    a_hcp = (math.sqrt(2.0) * volume_per_atom) ** (1.0 / 3.0)
    cells = {
        "bcc": bulk(element, "bcc", a=a_bcc, cubic=True),
        "fcc": bulk(element, "fcc", a=a_fcc, cubic=True),
        "hcp": bulk(element, "hcp", a=a_hcp, c=a_hcp * math.sqrt(8.0 / 3.0)),
    }
    return [
        CompetingCandidate(f"{name}:{element}", name, (element,), atoms)
        for name, atoms in cells.items()
    ]


def _binary_structure(prototype: str, large: str, small: str) -> Any:
    from ase.spacegroup import crystal

    if prototype == "laves_c15":
        return crystal(
            [large, small],
            [(0, 0, 0), (5 / 8, 5 / 8, 5 / 8)],
            spacegroup=227,
            cellpar=[7.0, 7.0, 7.0, 90, 90, 90],
            primitive_cell=True,
        )
    if prototype == "laves_c14":
        return crystal(
            [large, small, small],
            [(1 / 3, 2 / 3, 0.0629), (0, 0, 0), (0.8304, 0.6608, 0.25)],
            spacegroup=194,
            cellpar=list(_C14_CELL),
        )
    if prototype == "a15":
        return crystal(
            [large, small],
            [(0, 0, 0), (0.25, 0, 0.5)],
            spacegroup=223,
            cellpar=[4.7, 4.7, 4.7, 90, 90, 90],
        )
    if prototype == "sigma":
        # Size-ordered: the large element on the CN14/CN15 sites (4f, 8i1, 8j), the small on
        # the CN12 sites (2a, 8i2).
        symbols = [small, large, large, small, large]
        return crystal(symbols, list(_SIGMA_SITES), spacegroup=136, cellpar=list(_SIGMA_CELL))
    raise ValueError(f"unknown binary prototype {prototype!r}")


def binary_candidates(
    first: str,
    second: str,
    volumes: Mapping[str, float],
    prototypes: Sequence[str] = BINARY_PROTOTYPES,
) -> list[CompetingCandidate]:
    """Size-ordered binary prototypes: the element with the larger atomic volume is ``large``."""
    large, small = sorted((first, second), key=lambda e: (-volumes[e], e))
    out = []
    for prototype in prototypes:
        if prototype not in BINARY_PROTOTYPES:
            raise ValueError(f"unknown binary prototype {prototype!r}")
        atoms = _binary_structure(prototype, large, small)
        symbols = atoms.get_chemical_symbols()
        mean_volume = sum(volumes[s] for s in symbols) / len(symbols)
        _scale_to_volume(atoms, mean_volume)
        out.append(
            CompetingCandidate(f"{prototype}:{large}-{small}", prototype, (large, small), atoms)
        )
    return out


def generate_candidates(
    elements: Sequence[str],
    *,
    unary: Sequence[str] = UNARY_PROTOTYPES,
    binary: Sequence[str] = BINARY_PROTOTYPES,
    pairs: Sequence[tuple[str, str]] | None = None,
    volumes_A3_per_atom: Mapping[str, float] | None = None,
    volume_lookup: Callable[[str], float] = reference_volume_per_atom,
) -> list[CompetingCandidate]:
    """Unary references for every element plus binary prototypes for every pair.

    ``pairs`` defaults to all unordered pairs of ``elements``; ``volumes_A3_per_atom``
    overrides the ASE reference volume of any element.
    """
    unique = tuple(dict.fromkeys(elements))
    if not unique:
        raise ValueError("at least one element is required")
    volumes = {el: float(volume_lookup(el)) for el in unique}
    for el, volume in (volumes_A3_per_atom or {}).items():
        if el in volumes:
            volumes[el] = float(volume)
    if any(not math.isfinite(v) or v <= 0 for v in volumes.values()):
        raise ValueError("atomic volumes must be positive and finite")
    chosen = list(pairs) if pairs is not None else list(combinations(unique, 2))
    candidates: list[CompetingCandidate] = []
    for element in unique:
        candidates += [
            c for c in unary_candidates(element, volumes[element]) if c.prototype in unary
        ]
    for first, second in chosen:
        if first == second or first not in volumes or second not in volumes:
            raise ValueError(f"pair {(first, second)!r} must be two distinct configured elements")
        candidates += binary_candidates(first, second, volumes, binary)
    ids = [c.phase_id for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate competing-phase ids; check the element pairs")
    return candidates


def classify_hull_distance(
    energy_above_hull_eV_per_atom: float,
    *,
    stable_tolerance_eV_per_atom: float,
    metastable_tolerance_eV_per_atom: float,
) -> Verdict:
    """Map a hull distance onto the three-level verdict used by materials classification.

    The tolerances are screening conventions chosen by the caller, not validated limits.
    """
    if not stable_tolerance_eV_per_atom <= metastable_tolerance_eV_per_atom:
        raise ValueError("stable tolerance must not exceed metastable tolerance")
    if energy_above_hull_eV_per_atom <= stable_tolerance_eV_per_atom:
        return "stable"
    if energy_above_hull_eV_per_atom <= metastable_tolerance_eV_per_atom:
        return "metastable"
    return "unstable"


def substitute_fraction(atoms: Any, source: str, replacement: str, fraction: float) -> Any:
    """Copy of ``atoms`` with ``fraction`` of the ``source`` atoms replaced, evenly spaced."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    indices = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == source]
    if not indices:
        raise ValueError(f"structure has no {source} atoms to replace")
    count = round(fraction * len(indices))
    if count < 1:
        raise ValueError(
            f"fraction {fraction} replaces no {source} atoms in a cell with {len(indices)}"
        )
    chosen = [indices[int(i * len(indices) / count)] for i in range(count)]
    out = atoms.copy()
    symbols = out.get_chemical_symbols()
    for i in chosen:
        symbols[i] = replacement
    set_species_with_moments(out, symbols)
    return out


__all__ = [
    "BINARY_PROTOTYPES",
    "UNARY_PROTOTYPES",
    "CompetingCandidate",
    "atoms_formula",
    "binary_candidates",
    "classify_hull_distance",
    "generate_candidates",
    "reference_volume_per_atom",
    "substitute_fraction",
    "unary_candidates",
]
