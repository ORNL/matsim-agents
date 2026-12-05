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

"""Normal modes from force constants, and dynamical stability.

The mass-weighted dynamical matrix ``D = Phi / sqrt(m_i m_j)`` is diagonalized. Its
eigenvalues ``lambda`` give ``nu = sqrt(lambda) / (2 pi)``. Imaginary modes are reported as
negative frequencies, the usual convention. For a periodic full-system Hessian the three
rigid translations are projected out exactly, not identified by a small-frequency guess.

A structure is dynamically stable at the sampled wavevectors when no mode is imaginary
beyond ``imaginary_tol_THz``. A saddle point is expected to have exactly one.
"""

from __future__ import annotations

import math
from enum import StrEnum

import numpy as np
from ase import units
from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.science.phonons.force_constants import ForceConstants

HZ_PER_SQRT_EIGENVALUE = units.s / (2 * math.pi)
"""``nu [Hz] = sqrt(lambda [eV / (A^2 amu)]) * HZ_PER_SQRT_EIGENVALUE``."""
THZ = 1e12


class StationaryKind(StrEnum):
    MINIMUM = "minimum"
    SADDLE = "first_order_saddle"
    HIGHER_ORDER_SADDLE = "higher_order_saddle"


class ModeSettings(BaseModel):
    """Tolerances recorded with every analysis; finite-difference noise sets the scale."""

    model_config = ConfigDict(frozen=True)

    imaginary_tol_THz: float = Field(
        0.3, gt=0, description="Imaginary modes smaller than this are treated as numerical noise."
    )
    remove_translations: bool | None = Field(
        None, description="Project out rigid translations; default: when the Hessian is full."
    )


class ModeAnalysis(BaseModel):
    """Frequencies (Hz, negative = imaginary), sorted ascending, and their classification."""

    settings: ModeSettings
    frequencies_hz: list[float]
    translations_removed: int
    n_imaginary: int
    n_soft_imaginary: int
    kind: StationaryKind
    dynamically_stable: bool
    real_frequencies_hz: list[float]
    imaginary_frequencies_hz: list[float]
    eigenvectors: list[list[float]] | None = None
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def eigenvalues_to_hz(eigenvalues: np.ndarray) -> np.ndarray:
    """Signed frequencies in Hz from dynamical-matrix eigenvalues in eV / (A^2 amu)."""
    lam = np.asarray(eigenvalues, float)
    return np.sign(lam) * np.sqrt(np.abs(lam)) * HZ_PER_SQRT_EIGENVALUE


def _translation_basis(masses: np.ndarray) -> np.ndarray:
    """Orthonormal mass-weighted rigid-translation vectors, shape (3, 3n)."""
    n = len(masses)
    basis = np.zeros((3, 3 * n))
    for a in range(3):
        basis[a, a::3] = np.sqrt(masses)
    return basis / np.linalg.norm(basis, axis=1)[:, None]


def dynamical_matrix(fc: ForceConstants) -> np.ndarray:
    m = np.repeat(np.asarray(fc.masses_amu, float), 3)
    return fc.array() / np.sqrt(np.outer(m, m))


def analyze_modes(
    fc: ForceConstants,
    settings: ModeSettings | None = None,
    *,
    keep_eigenvectors: bool = False,
) -> ModeAnalysis:
    """Diagonalize, remove translations if requested, and classify the stationary point."""
    cfg = settings or ModeSettings()
    dyn = dynamical_matrix(fc)
    remove = fc.full_system if cfg.remove_translations is None else cfg.remove_translations
    problems = list(fc.problems)
    removed = 0
    if remove:
        if not fc.full_system:
            raise ValueError("translations can only be removed from a full-system Hessian")
        t = _translation_basis(np.asarray(fc.masses_amu, float))
        complement = np.linalg.svd(np.eye(dyn.shape[0]) - t.T @ t)[0][:, : dyn.shape[0] - 3]
        dyn = complement.T @ dyn @ complement
        removed = 3
    eigenvalues, vectors = np.linalg.eigh((dyn + dyn.T) / 2)
    if remove:
        vectors = complement @ vectors
    freqs = eigenvalues_to_hz(eigenvalues)
    tol = cfg.imaginary_tol_THz * THZ
    imaginary = freqs[freqs < -tol]
    soft = freqs[(freqs < 0) & (freqs >= -tol)]
    real = freqs[freqs >= 0]
    if len(soft):
        problems.append(
            f"{len(soft)} imaginary mode(s) below {cfg.imaginary_tol_THz} THz treated as "
            "numerical noise and dropped from the real modes"
        )
    if not remove and fc.full_system and fc.n_atoms > 1:
        problems.append("translations were not removed: three near-zero modes remain")
    if np.any(real[:1] < 1e-6 * THZ) and remove:
        problems.append("a zero-frequency mode remains after removing translations")
    n_imag = len(imaginary)
    kind = (
        StationaryKind.MINIMUM
        if n_imag == 0
        else StationaryKind.SADDLE
        if n_imag == 1
        else StationaryKind.HIGHER_ORDER_SADDLE
    )
    return ModeAnalysis(
        settings=cfg,
        frequencies_hz=freqs.tolist(),
        translations_removed=removed,
        n_imaginary=n_imag,
        n_soft_imaginary=len(soft),
        kind=kind,
        dynamically_stable=n_imag == 0,
        real_frequencies_hz=real.tolist(),
        imaginary_frequencies_hz=imaginary.tolist(),
        eigenvectors=vectors.T.tolist() if keep_eigenvectors else None,
        problems=problems,
        limitations=list(fc.limitations),
    )


def density_of_states(
    frequencies_hz: list[float], grid_THz: np.ndarray, sigma_THz: float
) -> np.ndarray:
    """Gaussian-smeared mode density (modes per THz); smearing is a display choice only."""
    if sigma_THz <= 0:
        raise ValueError("smearing must be positive")
    f = np.asarray(frequencies_hz, float) / THZ
    g = np.asarray(grid_THz, float)
    norm = 1.0 / (sigma_THz * math.sqrt(2 * math.pi))
    return norm * np.exp(-0.5 * ((g[:, None] - f[None, :]) / sigma_THz) ** 2).sum(axis=1)


__all__ = [
    "HZ_PER_SQRT_EIGENVALUE",
    "THZ",
    "ModeAnalysis",
    "ModeSettings",
    "StationaryKind",
    "analyze_modes",
    "density_of_states",
    "dynamical_matrix",
    "eigenvalues_to_hz",
]
