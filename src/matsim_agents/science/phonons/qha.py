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

"""Quasi-harmonic approximation (QHA) from harmonic modes at several volumes.

For each temperature, ``F(V, T) = E_static(V) + F_vib(V, T)`` is fit with a third-order
Birch-Murnaghan form (linear least squares in ``x = V^(-2/3)``) and minimized. Reported:
equilibrium volume, free energy and isothermal bulk modulus versus T; volumetric thermal
expansion ``alpha = d ln V / dT`` by central differences on the temperature grid; and
``Cp = Cv + alpha^2 B V T``.

Limits: QHA neglects intrinsic anharmonicity (it degrades approaching melting), electronic
and magnetic free energies, and assumes the structure stays dynamically stable at every
volume. An equilibrium volume outside the sampled range is an extrapolation and is flagged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from ase import Atoms
from ase.units import GPa as ASE_GPA
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.science.phonons.thermo import harmonic_thermo

QHA_LIMITATION = (
    "Quasi-harmonic: no intrinsic anharmonicity, electronic or magnetic free energy; "
    "degrades approaching melting."
)


class VolumePoint(BaseModel):
    """One volume of the QHA: static energy and real modes (translations removed)."""

    model_config = ConfigDict(frozen=True)

    volume_A3: float = Field(gt=0)
    static_energy_eV: float = Field(allow_inf_nan=False)
    frequencies_hz: list[float] = Field(min_length=1)


class QHAPoint(BaseModel):
    temperature_K: float
    volume_A3: float
    free_energy_eV: float
    bulk_modulus_GPa: float
    heat_capacity_v_eV_K: float
    thermal_expansion_per_K: float | None = None
    heat_capacity_p_eV_K: float | None = None
    extrapolated: bool = False


class QHAResult(BaseModel):
    n_atoms: int
    points: list[QHAPoint]
    fit_rms_eV: list[float]
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=lambda: [QHA_LIMITATION])


class QHAInput(BaseModel):
    n_atoms: int = Field(gt=0)
    volumes: list[VolumePoint] = Field(min_length=5)

    @model_validator(mode="after")
    def _valid(self) -> QHAInput:
        v = [p.volume_A3 for p in self.volumes]
        if len(set(v)) != len(v):
            raise ValueError("volumes must be distinct")
        counts = {len(p.frequencies_hz) for p in self.volumes}
        if len(counts) != 1:
            raise ValueError("every volume must have the same number of modes")
        return self


def scaled_structures(atoms: Atoms, linear_strains: Sequence[float]) -> list[Atoms]:
    """Isotropically scaled copies, ``a' = a (1 + s)``; relax internal coordinates afterwards."""
    out = []
    for s in linear_strains:
        if not -0.1 < s < 0.1:
            raise ValueError("linear strains must be in (-0.1, 0.1)")
        scaled = atoms.copy()
        scaled.set_cell(np.asarray(atoms.cell) * (1 + s), scale_atoms=True)
        out.append(scaled)
    return out


def _bm_fit(volumes: np.ndarray, energies: np.ndarray) -> tuple[np.poly1d, float]:
    x = volumes ** (-2.0 / 3.0)
    poly = np.poly1d(np.polyfit(x, energies, 3))
    rms = float(np.sqrt(np.mean((poly(x) - energies) ** 2)))
    return poly, rms


def _minimum(poly: np.poly1d, v_lo: float, v_hi: float) -> tuple[float, float, float, bool]:
    """Volume, energy and bulk modulus at the fit minimum, searched in a widened range."""
    d1, d2 = poly.deriv(1), poly.deriv(2)
    margin = 0.1 * (v_hi - v_lo)
    lo, hi = (v_lo - margin) ** (-2 / 3), (v_hi + margin) ** (-2 / 3)
    candidates = [
        r.real
        for r in d1.roots
        if abs(r.imag) < 1e-12 and min(lo, hi) <= r.real <= max(lo, hi) and d2(r.real) > 0
    ]
    if not candidates:
        raise ValueError("no free-energy minimum within 10% of the sampled volume range")
    x = min(candidates, key=lambda r: poly(r))
    v = x ** (-1.5)
    # B = V d2F/dV2 with x = V^(-2/3): dx/dV = -2/3 V^(-5/3), d2x/dV2 = 10/9 V^(-8/3).
    d2f_dv2 = d2(x) * (2 / 3 * v ** (-5 / 3)) ** 2 + d1(x) * (10 / 9) * v ** (-8 / 3)
    b = v * d2f_dv2 / ASE_GPA
    return v, float(poly(x)), float(b), not (v_lo <= v <= v_hi)


def quasi_harmonic(qha_input: QHAInput, temperatures_K: Sequence[float]) -> QHAResult:
    """QHA on an increasing temperature grid (at least three points for expansion)."""
    temps = [float(t) for t in temperatures_K]
    if len(temps) < 3 or any(b <= a for a, b in zip(temps, temps[1:], strict=False)):
        raise ValueError("temperatures must be at least three strictly increasing values")
    if temps[0] < 0:
        raise ValueError("temperatures must be nonnegative")
    pts = sorted(qha_input.volumes, key=lambda p: p.volume_A3)
    volumes = np.array([p.volume_A3 for p in pts])
    static = np.array([p.static_energy_eV for p in pts])
    v_lo, v_hi = float(volumes[0]), float(volumes[-1])
    problems: list[str] = []
    results: list[QHAPoint] = []
    rms_all: list[float] = []
    for t in temps:
        thermo = [harmonic_thermo(p.frequencies_hz, t) for p in pts]
        free = static + np.array([h.free_energy_eV for h in thermo])
        poly, rms = _bm_fit(volumes, free)
        rms_all.append(rms)
        try:
            v, f, b, extrapolated = _minimum(poly, v_lo, v_hi)
        except ValueError as exc:
            problems.append(f"T = {t:g} K: {exc}; higher temperatures are not reported")
            break
        cv = float(np.interp(v, volumes, [h.heat_capacity_eV_K for h in thermo]))
        if extrapolated:
            problems.append(
                f"T = {t:g} K: equilibrium volume {v:.4g} A^3 outside the sampled range"
            )
        results.append(
            QHAPoint(
                temperature_K=t,
                volume_A3=v,
                free_energy_eV=f,
                bulk_modulus_GPa=b,
                heat_capacity_v_eV_K=cv,
                extrapolated=extrapolated,
            )
        )
    for k in range(1, len(results) - 1):
        lo, mid, hi = results[k - 1], results[k], results[k + 1]
        # Three-point d(ln V)/dT at mid's own temperature, exact for quadratics on any
        # spacing (a secant across the neighbours is centred on their midpoint instead).
        h1 = mid.temperature_K - lo.temperature_K
        h2 = hi.temperature_K - mid.temperature_K
        alpha = (
            -h2 / (h1 * (h1 + h2)) * math.log(lo.volume_A3)
            + (h2 - h1) / (h1 * h2) * math.log(mid.volume_A3)
            + h1 / (h2 * (h1 + h2)) * math.log(hi.volume_A3)
        )
        b_ev = mid.bulk_modulus_GPa * ASE_GPA
        cp = mid.heat_capacity_v_eV_K + alpha**2 * b_ev * mid.volume_A3 * mid.temperature_K
        results[k] = mid.model_copy(
            update={"thermal_expansion_per_K": alpha, "heat_capacity_p_eV_K": cp}
        )
    if results and max(rms_all[: len(results)]) > 1e-3 * qha_input.n_atoms:
        problems.append("Birch-Murnaghan fit residual exceeds 1 meV/atom at some temperature")
    return QHAResult(
        n_atoms=qha_input.n_atoms, points=results, fit_rms_eV=rms_all, problems=problems
    )


__all__ = [
    "QHA_LIMITATION",
    "QHAInput",
    "QHAPoint",
    "QHAResult",
    "VolumePoint",
    "quasi_harmonic",
    "scaled_structures",
]
