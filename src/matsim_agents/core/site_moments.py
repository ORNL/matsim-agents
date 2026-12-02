"""Per-site starting moments across structure edits.

ASE gives atoms added to a structure that carries ``initial_magmoms`` a moment of 0, which a
magnetic model would read as a deliberate non-magnetic site. :func:`extend_with_moments`
refuses that (:class:`MagneticMomentsError`) and asks for the inserted atoms' moments.
Structures without per-site moments (the task's ``mlip.magnetic_moments`` map, or no
magnetism at all) are untouched.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms


class MagneticMomentsError(ValueError):
    """A structure's moments are missing or unusable; a task must stop, not score it as failed."""


def without_default_moments(atoms: Atoms) -> Atoms:
    """Drop the moments ASE assigns to Fe, Co, Ni; only declared moments reach a model."""
    atoms.arrays.pop("initial_magmoms", None)
    return atoms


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


__all__ = ["MagneticMomentsError", "extend_with_moments", "without_default_moments"]
