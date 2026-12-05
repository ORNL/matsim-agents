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

"""Per-site starting moments across structure edits.

ASE gives atoms added to a structure that carries ``initial_magmoms`` a moment of 0, which a
magnetic model would read as a deliberate non-magnetic site. :func:`extend_with_moments`
refuses that (:class:`MagneticMomentsError`) and asks for the inserted atoms' moments;
:func:`set_species_with_moments` does the same for sites whose species changes.
Structures without per-site moments (the task's ``mlip.magnetic_moments`` map, or no
magnetism at all) are untouched.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

from matsim_agents.core.hashing import sha256_json


class MagneticMomentsError(ValueError):
    """A structure's moments are missing or unusable; a task must stop, not score it as failed."""


def without_default_moments(atoms: Atoms) -> Atoms:
    """Drop the moments ASE assigns to Fe, Co, Ni; only declared moments reach a model."""
    atoms.arrays.pop("initial_magmoms", None)
    return atoms


def site_moments_digest(atoms: Atoms) -> str:
    """``"none"`` without per-site ``initial_magmoms``; else a hash of the moments in site order."""
    moments = atoms.arrays.get("initial_magmoms")
    if moments is None:
        return "none"
    return sha256_json([round(float(v), 9) for v in np.ravel(moments)])


def extend_with_moments(atoms: Atoms, new: Atoms, moment=None) -> None:
    """``atoms.extend(new)``; the added atoms get ``moment`` (muB) if ``atoms`` has site moments.

    ``moment`` is a scalar, or one value per added atom for collinear moments, and a 3-vector
    or ``(len(new), 3)`` array when ``atoms`` carries vector moments.
    """
    existing = atoms.arrays.get("initial_magmoms")
    if existing is None:
        if moment is not None:
            raise MagneticMomentsError(
                "an inserted moment was given but the structure has no per-site initial_magmoms"
            )
        atoms.extend(new)
        return
    if moment is None:
        raise MagneticMomentsError(
            "the structure carries per-site initial_magmoms: give the inserted atoms' moment "
            "(0 for a non-magnetic atom) rather than letting it default to 0"
        )
    values = np.asarray(moment, dtype=float)
    try:
        values = np.broadcast_to(values, (len(new), *existing.shape[1:]))
    except ValueError as exc:
        raise ValueError(
            f"inserted moment shape {np.shape(moment)} does not fit {len(new)} atoms with "
            f"moments of shape {existing.shape[1:]}"
        ) from exc
    if not np.isfinite(values).all():
        raise ValueError("inserted moments must be finite")
    added = new.copy()
    added.set_initial_magnetic_moments(values)
    atoms.extend(added)


def set_species_with_moments(atoms: Atoms, symbols, moments=None) -> None:
    """``atoms.set_chemical_symbols(symbols)``; changed sites take ``moments[new species]``.

    Without per-site ``initial_magmoms`` only the species change. With them, a changed site
    would keep the old species' moment, so ``moments`` (species -> muB, a scalar or 3-vector to
    match the structure) must cover every new species on a changed site.
    """
    symbols = list(symbols)
    existing = atoms.arrays.get("initial_magmoms")
    if existing is None:
        if moments is not None:
            raise MagneticMomentsError(
                "species moments were given but the structure has no per-site initial_magmoms"
            )
        atoms.set_chemical_symbols(symbols)
        return
    old = atoms.get_chemical_symbols()
    if len(symbols) != len(old):
        raise ValueError(f"{len(symbols)} symbols for {len(old)} atoms")
    changed = [i for i, (a, b) in enumerate(zip(old, symbols, strict=True)) if a != b]
    if not changed:
        return
    missing = sorted({symbols[i] for i in changed} - set(moments or {}))
    if missing:
        raise MagneticMomentsError(
            f"the structure carries per-site initial_magmoms: give the moment of {missing} "
            "(0 for a non-magnetic species) rather than keeping the replaced atoms' moments"
        )
    values = existing.copy()
    for i in changed:
        value = np.asarray(moments[symbols[i]], dtype=float)
        if value.shape != existing.shape[1:] or not np.isfinite(value).all():
            raise ValueError(
                f"moment of {symbols[i]} must be finite with shape {existing.shape[1:]}, "
                f"got {moments[symbols[i]]!r}"
            )
        values[i] = value
    atoms.set_chemical_symbols(symbols)
    atoms.set_initial_magnetic_moments(values)


__all__ = [
    "MagneticMomentsError",
    "extend_with_moments",
    "set_species_with_moments",
    "site_moments_digest",
    "without_default_moments",
]
