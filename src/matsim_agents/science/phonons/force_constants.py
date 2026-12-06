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

"""Force constants (the Hessian) by central finite differences of injected forces.

Every active atom is displaced by ``+/- h`` along x, y and z, and
``Phi[i a, j b] = -(F_j b(+h) - F_j b(-h)) / (2 h)``. The structure must be a stationary
point (a relaxed minimum or a converged saddle); the residual force is checked.

``active_atoms`` restricts the displaced atoms, giving the local Hessian commonly used for
defect migration prefactors. Rows and columns are then the active atoms only, and inactive
atoms are held fixed. That is an approximation; its effect must be checked by enlarging the
active region.

The supercell is sampled at its own Gamma point only: the phonons are those commensurate with
the supercell. Converge thermodynamic results with supercell size; that is not done here.
Units: eV, Angstrom, eV/Angstrom^2.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from pydantic import BaseModel, ConfigDict, Field, model_validator

ForcesFn = Callable[[Atoms], tuple[np.ndarray, bool]]
"""Forces (n_atoms, 3) in eV/Angstrom for a structure, and whether the calculation converged."""

GAMMA_ONLY_LIMITATION = (
    "Supercell Gamma-point phonons only: modes not commensurate with the supercell are missing; "
    "converge with supercell size."
)
LOCAL_HESSIAN_LIMITATION = (
    "Local Hessian: atoms outside the active region were held fixed; converge the active region."
)


class DisplacementSettings(BaseModel):
    """Numerical settings recorded with every result; not scientific thresholds."""

    model_config = ConfigDict(frozen=True)

    displacements_A: list[float] = Field(
        default_factory=lambda: [0.01],
        description="Displacement magnitudes; two or more measure anharmonicity (more cost).",
    )
    active_atoms: list[int] | None = Field(
        None, description="Indices of displaced atoms; None displaces every atom."
    )
    enforce_acoustic_sum_rule: bool = Field(
        True, description="Impose sum_j Phi_ij = 0 (only when every atom is active)."
    )
    max_residual_force_eV_A: float = Field(0.01, gt=0)
    max_asymmetry: float = Field(0.05, gt=0, description="Largest relative |Phi - Phi^T|.")
    max_amplitude_spread: float = Field(
        0.05, gt=0, description="Largest relative spread of Phi across displacement magnitudes."
    )

    @model_validator(mode="after")
    def _valid(self) -> DisplacementSettings:
        d = self.displacements_A
        if not d or len(set(d)) != len(d) or any(not 0 < h <= 0.1 for h in d):
            raise ValueError("displacements must be distinct and in (0, 0.1] Angstrom")
        if self.active_atoms is not None:
            if not self.active_atoms or len(set(self.active_atoms)) != len(self.active_atoms):
                raise ValueError("active_atoms must be a nonempty list of distinct indices")
            if any(i < 0 for i in self.active_atoms):
                raise ValueError("active_atoms must be nonnegative indices")
        return self


class ForceConstants(BaseModel):
    """Symmetrized force-constant matrix of the active atoms and the checks behind it."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    settings: DisplacementSettings
    n_atoms: int
    active_atoms: list[int]
    symbols: list[str]
    masses_amu: list[float]
    matrix_eV_A2: list[list[float]]
    full_system: bool
    acoustic_sum_rule_enforced: bool
    residual_force_eV_A: float
    converged: bool
    convergence: dict[str, Any]
    problems: list[str] = Field(default_factory=list)
    calculations: int
    limitations: list[str] = Field(default_factory=list)

    def array(self) -> np.ndarray:
        return np.asarray(self.matrix_eV_A2, float)


def displacement_count(n_active: int, settings: DisplacementSettings) -> int:
    """Number of force calculations: the reference plus 6 per active atom per magnitude."""
    return 1 + 6 * n_active * len(settings.displacements_A)


def plan_force_constants(
    atoms: Atoms,
    settings: DisplacementSettings | None = None,
    *,
    node_hours_per_calculation: float | None = None,
    remaining_node_hours: float | None = None,
) -> dict[str, Any]:
    """Count and cost the displaced calculations before running any."""
    cfg = settings or DisplacementSettings()
    n_active = len(cfg.active_atoms) if cfg.active_atoms is not None else len(atoms)
    n = displacement_count(n_active, cfg)
    blockers = []
    cost = None if node_hours_per_calculation is None else n * node_hours_per_calculation
    if cost is None:
        blockers.append("no measured node-hours per calculation: benchmark one first")
    elif remaining_node_hours is not None and cost > remaining_node_hours:
        blockers.append(f"{cost:.1f} node-hours exceed the remaining {remaining_node_hours:.1f}")
    return {
        "calculations": n,
        "estimated_node_hours": cost,
        "blockers": blockers,
        "status": "RESOURCE_BLOCKED" if blockers else "READY",
    }


def ase_forces_fn(calc_factory: Callable[[], Any]) -> ForcesFn:
    """Forces from a fresh ASE calculator per structure; convergence is assumed."""

    def forces(atoms: Atoms) -> tuple[np.ndarray, bool]:
        probe = atoms.copy()
        probe.calc = calc_factory()
        return np.asarray(probe.get_forces(), float), True

    return forces


def _checked_forces(forces_fn: ForcesFn, atoms: Atoms) -> tuple[np.ndarray, bool]:
    values, converged = forces_fn(atoms)
    f = np.asarray(values, float)
    if f.shape != (len(atoms), 3) or not np.all(np.isfinite(f)):
        raise ValueError("forces_fn must return finite forces of shape (n_atoms, 3)")
    return f, bool(converged)


def _enforce_asr(phi: np.ndarray, n: int, iterations: int = 20) -> np.ndarray:
    """Alternate the sum rule on diagonal blocks with symmetrization until both hold."""
    blocks = phi.reshape(n, 3, n, 3).copy()
    for _ in range(iterations):
        for i in range(n):
            off = blocks[i, :, :, :].sum(axis=1) - blocks[i, :, i, :]
            blocks[i, :, i, :] = -off
        flat = blocks.reshape(3 * n, 3 * n)
        flat = (flat + flat.T) / 2
        blocks = flat.reshape(n, 3, n, 3)
        if np.max(np.abs(blocks.sum(axis=2))) < 1e-10:
            break
    return blocks.reshape(3 * n, 3 * n)


def _estimate(
    atoms: Atoms, forces_fn: ForcesFn, active: Sequence[int], h: float
) -> tuple[np.ndarray, int, bool]:
    m = len(active)
    cols = np.array([3 * i + a for i in active for a in range(3)])
    phi = np.zeros((3 * m, 3 * m))
    ok = True
    count = 0
    for k, i in enumerate(active):
        for a in range(3):
            diffs = []
            for sign in (1.0, -1.0):
                moved = atoms.copy()
                positions = moved.get_positions()
                positions[i, a] += sign * h
                moved.set_positions(positions)
                f, converged = _checked_forces(forces_fn, moved)
                ok &= converged
                count += 1
                diffs.append(f.reshape(-1)[cols])
            phi[3 * k + a, :] = -(diffs[0] - diffs[1]) / (2 * h)
    return phi, count, ok


def compute_force_constants(
    atoms: Atoms,
    forces_fn: ForcesFn,
    settings: DisplacementSettings | None = None,
    *,
    masses_amu: Sequence[float] | None = None,
) -> ForceConstants:
    """Force constants of a stationary structure; the structure itself is not modified."""
    cfg = settings or DisplacementSettings()
    n = len(atoms)
    if n == 0:
        raise ValueError("structure has no atoms")
    active = list(range(n)) if cfg.active_atoms is None else list(cfg.active_atoms)
    if max(active) >= n:
        raise ValueError(f"active atom index {max(active)} is out of range for {n} atoms")
    masses = np.asarray(atoms.get_masses() if masses_amu is None else masses_amu, float)
    if masses.shape != (n,) or np.any(masses <= 0):
        raise ValueError("masses must be positive, one per atom")
    full = len(active) == n
    problems: list[str] = []

    f0, ok = _checked_forces(forces_fn, atoms)
    count = 1
    residual = float(np.max(np.linalg.norm(f0, axis=1)))
    if residual > cfg.max_residual_force_eV_A:
        problems.append(
            f"residual force {residual:.3g} eV/A exceeds {cfg.max_residual_force_eV_A} eV/A: "
            "relax (or converge the saddle) first"
        )
    estimates = []
    for h in cfg.displacements_A:
        phi, c, converged = _estimate(atoms, forces_fn, active, h)
        estimates.append(phi)
        count += c
        ok &= converged
    if not ok:
        problems.append("a force calculation did not converge")
    stack = np.array(estimates)
    mean = stack.mean(axis=0)
    scale = float(np.max(np.abs(mean))) or 1.0
    asymmetry = float(np.max(np.abs(mean - mean.T)) / scale)
    spread = float(np.max(stack.std(axis=0, ddof=1)) / scale) if len(stack) > 1 else None
    phi = (mean + mean.T) / 2
    asr = cfg.enforce_acoustic_sum_rule and full and bool(atoms.pbc.all())
    asr_violation = float(np.max(np.abs(phi.reshape(n, 3, n, 3).sum(axis=2)))) if full else None
    if asr:
        phi = _enforce_asr(phi, n)
    if asymmetry > cfg.max_asymmetry:
        problems.append(
            f"force constants are asymmetric by {asymmetry:.3g} (relative): the forces are not "
            "the gradient of a smooth energy here (a kinked model energy, e.g. from ReLU "
            "activations), or the reference structure is not at equilibrium"
        )
    if spread is not None and spread > cfg.max_amplitude_spread:
        problems.append(
            f"force constants vary {spread:.3g} (relative) across displacements: anharmonic, "
            "or a non-smooth model energy if the spread persists at small displacements"
        )
    limitations = [GAMMA_ONLY_LIMITATION]
    if not full:
        limitations.append(LOCAL_HESSIAN_LIMITATION)
    return ForceConstants(
        settings=cfg,
        n_atoms=n,
        active_atoms=active,
        symbols=[atoms.get_chemical_symbols()[i] for i in active],
        masses_amu=[float(masses[i]) for i in active],
        matrix_eV_A2=phi.tolist(),
        full_system=full,
        acoustic_sum_rule_enforced=asr,
        residual_force_eV_A=residual,
        converged=ok and not problems,
        convergence={
            "max_asymmetry": asymmetry,
            "max_amplitude_spread": spread,
            "acoustic_sum_rule_violation_eV_A2": asr_violation,
        },
        problems=problems,
        calculations=count,
        limitations=limitations,
    )


__all__ = [
    "GAMMA_ONLY_LIMITATION",
    "LOCAL_HESSIAN_LIMITATION",
    "DisplacementSettings",
    "ForceConstants",
    "ForcesFn",
    "ase_forces_fn",
    "compute_force_constants",
    "displacement_count",
    "plan_force_constants",
]
