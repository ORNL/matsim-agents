"""Callable contracts and small result types shared by the extended-defect modules."""

from __future__ import annotations

from collections.abc import Callable

from ase import Atoms

EnergyFn = Callable[[Atoms], tuple[float, bool]]
"""Total energy (eV) of a structure as given, and whether the calculation converged."""

RelaxFn = Callable[[Atoms], tuple[Atoms, float, bool]]
"""Relaxed copy, its energy (eV), and whether the relaxation converged. Must honour
constraints attached to the structure (ASE ``FixAtoms``/``FixCartesian``)."""

EV_PER_A2_TO_J_PER_M2 = 16.021766208
"""1 eV/A^2 = 16.02 J/m^2."""


def j_per_m2(value_eV_per_A2: float) -> float:
    return value_eV_per_A2 * EV_PER_A2_TO_J_PER_M2


__all__ = ["EV_PER_A2_TO_J_PER_M2", "EnergyFn", "RelaxFn", "j_per_m2"]
