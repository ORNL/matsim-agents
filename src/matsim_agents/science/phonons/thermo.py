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

"""Harmonic vibrational thermodynamics of a set of real mode frequencies.

Per mode (quantum oscillator, ``x = h nu / kB T``):
``F = h nu / 2 + kB T ln(1 - e^-x)``, ``U = h nu / 2 + h nu / (e^x - 1)``,
``S = (U - F) / T``, ``Cv = kB x^2 e^x / (e^x - 1)^2``.
Values are totals for the structure the modes belong to; divide by the atom count for
per-atom quantities. Imaginary or zero modes are refused: removing translations and
deciding what to do with unstable modes belongs to the caller.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel

from matsim_agents.science.kinetics.harmonic_tst import H_EV_S
from matsim_agents.science.kinetics.rates import KB_EV_PER_K


class HarmonicThermo(BaseModel):
    """Harmonic functions at one temperature; energies in eV, entropy and Cv in eV/K."""

    temperature_K: float
    n_modes: int
    zero_point_energy_eV: float
    free_energy_eV: float
    internal_energy_eV: float
    entropy_eV_K: float
    heat_capacity_eV_K: float


def _modes(freqs_hz: Sequence[float]) -> np.ndarray:
    f = np.asarray(freqs_hz, float)
    if f.ndim != 1 or len(f) == 0:
        raise ValueError("no vibrational modes given")
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError(
            "frequencies must be finite and positive (remove translations and "
            "imaginary modes first)"
        )
    return f


def harmonic_thermo(freqs_hz: Sequence[float], temperature_K: float) -> HarmonicThermo:
    """Harmonic F, U, S and Cv; ``temperature_K = 0`` gives the zero-point limit."""
    f = _modes(freqs_hz)
    if not math.isfinite(temperature_K) or temperature_K < 0:
        raise ValueError("temperature must be finite and nonnegative")
    hv = H_EV_S * f
    zpe = float(0.5 * hv.sum())
    if temperature_K == 0:
        return HarmonicThermo(
            temperature_K=0.0,
            n_modes=len(f),
            zero_point_energy_eV=zpe,
            free_energy_eV=zpe,
            internal_energy_eV=zpe,
            entropy_eV_K=0.0,
            heat_capacity_eV_K=0.0,
        )
    kt = KB_EV_PER_K * temperature_K
    x = hv / kt
    occupation = 1.0 / np.expm1(x)
    free = zpe + kt * float(np.log(-np.expm1(-x)).sum())
    internal = zpe + float((hv * occupation).sum())
    with np.errstate(over="ignore"):
        cv_terms = np.where(x < 700, x**2 * np.exp(-x) / (-np.expm1(-x)) ** 2, 0.0)
    return HarmonicThermo(
        temperature_K=temperature_K,
        n_modes=len(f),
        zero_point_energy_eV=zpe,
        free_energy_eV=free,
        internal_energy_eV=internal,
        entropy_eV_K=(internal - free) / temperature_K,
        heat_capacity_eV_K=KB_EV_PER_K * float(cv_terms.sum()),
    )


def harmonic_free_energy_eV(freqs_hz: Sequence[float], temperature_K: float) -> float:
    return harmonic_thermo(freqs_hz, temperature_K).free_energy_eV


def classical_free_energy_eV(freqs_hz: Sequence[float], temperature_K: float) -> float:
    """``kB T sum ln(h nu / kB T)``: the classical limit, which MD-based estimates match."""
    f = _modes(freqs_hz)
    if not math.isfinite(temperature_K) or temperature_K <= 0:
        raise ValueError("temperature must be finite and positive")
    kt = KB_EV_PER_K * temperature_K
    return kt * float(np.log(H_EV_S * f / kt).sum())


def thermo_table(
    freqs_hz: Sequence[float], temperatures_K: Sequence[float]
) -> list[HarmonicThermo]:
    return [harmonic_thermo(freqs_hz, t) for t in temperatures_K]


def formation_free_energy_eV(
    defect_freqs_hz: Sequence[float],
    perfect_freqs_hz: Sequence[float],
    temperature_K: float,
    *,
    n_defect_atoms: int,
    n_perfect_atoms: int,
) -> tuple[float, float]:
    """Vibrational part of a defect formation free energy and entropy (eV, kB units).

    ``F_vib(defect) - (N_defect / N_perfect) F_vib(perfect)``, the standard bulk-reference
    scaling. Both mode sets must be from equally converged supercells of the same host.
    Returns ``(dF_eV, dS_kB)``.
    """
    if n_defect_atoms <= 0 or n_perfect_atoms <= 0:
        raise ValueError("atom counts must be positive")
    scale = n_defect_atoms / n_perfect_atoms
    d = harmonic_thermo(defect_freqs_hz, temperature_K)
    p = harmonic_thermo(perfect_freqs_hz, temperature_K)
    df = d.free_energy_eV - scale * p.free_energy_eV
    ds = (d.entropy_eV_K - scale * p.entropy_eV_K) / KB_EV_PER_K
    return df, ds


__all__ = [
    "H_EV_S",
    "KB_EV_PER_K",
    "HarmonicThermo",
    "classical_free_energy_eV",
    "formation_free_energy_eV",
    "harmonic_free_energy_eV",
    "harmonic_thermo",
    "thermo_table",
]
