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

"""Arrhenius fits of diffusivities and cross-checks against jump-rate (NEB/TST) predictions.

``ln D = ln D0 - Ea / (kB T)`` is fit by weighted least squares in ``ln D`` with
``sigma_lnD = sigma_D / D``, so the parameter covariance is propagated to predictions.

A lattice random walk with jump rates ``Gamma_k`` (per jump), lengths ``lambda_k`` and
multiplicities ``z_k`` gives ``D = f * sum_k z_k Gamma_k lambda_k^2 / (2 d)``. For a vacancy,
``f = 1``. A tracer by the vacancy mechanism has the geometric correlation factor and is
weighted by the vacancy site fraction.

``compare_to_prediction`` returns z-scores in ``ln D`` between the MD Arrhenius fit and the
rate-based prediction at each temperature, plus the activation-energy z-score. Agreement
within ``max_abs_z`` means MD and NEB/TST describe the same mechanism. Disagreement points to
a missing mechanism, anharmonicity, a wrong correlation factor, or MLIP or barrier error.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import chi2 as chi2_dist

from matsim_agents.science.kinetics.rates import KB_EV_PER_K

# Vacancy-mechanism tracer correlation factors (Compaan and Haven; Le Claire).
TRACER_CORRELATION_FACTOR = {"sc": 0.6531, "bcc": 0.7272, "fcc": 0.7815, "diamond": 0.5}


class ArrheniusFit(BaseModel):
    activation_energy_eV: float
    activation_energy_sigma_eV: float
    prefactor_m2_s: float
    ln_prefactor_sigma: float
    covariance: list[list[float]]
    reduced_chi2: float
    temperatures_K: list[float]
    problems: list[str] = Field(default_factory=list)

    def ln_d(self, temperature_K: float) -> tuple[float, float]:
        """``ln D`` and its standard deviation from the parameter covariance."""
        x = np.array([1.0, -1.0 / (KB_EV_PER_K * temperature_K)])
        mean = math.log(self.prefactor_m2_s) + x[1] * self.activation_energy_eV
        var = float(x @ np.asarray(self.covariance) @ x)
        return mean, math.sqrt(max(var, 0.0))

    def predict_m2_s(self, temperature_K: float) -> float:
        return math.exp(self.ln_d(temperature_K)[0])


def fit_arrhenius(
    temperatures_K: Sequence[float],
    diffusivities_m2_s: Sequence[float],
    sigmas_m2_s: Sequence[float] | None = None,
    *,
    min_p_value: float = 0.01,
) -> ArrheniusFit:
    """Weighted fit; at least three temperatures. Without sigmas, unit weights in ln D and the
    covariance is scaled by the residual variance. With sigmas, the fit is flagged when the
    chi-square p-value falls below ``min_p_value``."""
    t = np.asarray(temperatures_K, float)
    d = np.asarray(diffusivities_m2_s, float)
    if t.shape != d.shape or len(t) < 3 or len(set(t.tolist())) < 3:
        raise ValueError("need at least three distinct temperatures with one D each")
    if np.any(t <= 0) or np.any(d <= 0):
        raise ValueError("temperatures and diffusivities must be positive")
    y = np.log(d)
    if sigmas_m2_s is None:
        sigma_ln = np.ones_like(y)
        scale_by_residual = True
    else:
        s = np.asarray(sigmas_m2_s, float)
        if s.shape != d.shape or np.any(s <= 0):
            raise ValueError("one positive sigma per diffusivity is required")
        sigma_ln = s / d
        scale_by_residual = False
    x = np.column_stack([np.ones_like(t), -1.0 / (KB_EV_PER_K * t)])
    w = 1.0 / sigma_ln**2
    normal = x.T @ (x * w[:, None])
    cov = np.linalg.inv(normal)
    beta = cov @ x.T @ (w * y)
    resid = y - x @ beta
    dof = len(t) - 2
    chi2 = float(np.sum(w * resid**2) / dof) if dof else float("nan")
    if scale_by_residual and dof:
        cov = cov * chi2
    problems = []
    p_value = float(chi2_dist.sf(chi2 * dof, dof)) if dof else float("nan")
    if not scale_by_residual and dof and p_value < min_p_value:
        problems.append(
            f"reduced chi^2 = {chi2:.1f} (p = {p_value:.2g}): scatter exceeds the stated "
            "errors, or the mechanism changes over the temperature range (non-Arrhenius)"
        )
    if t.max() / t.min() < 1.3:
        problems.append("temperature range below a factor 1.3: Ea is poorly constrained")
    return ArrheniusFit(
        activation_energy_eV=float(beta[1]),
        activation_energy_sigma_eV=float(math.sqrt(cov[1, 1])),
        prefactor_m2_s=float(math.exp(beta[0])),
        ln_prefactor_sigma=float(math.sqrt(cov[0, 0])),
        covariance=cov.tolist(),
        reduced_chi2=chi2,
        temperatures_K=t.tolist(),
        problems=problems,
    )


class Jump(BaseModel):
    rate_hz: float = Field(gt=0)
    length_A: float = Field(gt=0)
    multiplicity: int = Field(ge=1)


def random_walk_diffusivity_m2_s(
    jumps: Sequence[Jump],
    *,
    correlation_factor: float = 1.0,
    site_fraction: float = 1.0,
    dimension: int = 3,
) -> float:
    """``f * c * sum z Gamma lambda^2 / (2 d)`` in m^2/s (uncorrelated jumps between sites)."""
    if not jumps:
        raise ValueError("at least one jump is required")
    if not 0 < correlation_factor <= 1 or not 0 < site_fraction <= 1:
        raise ValueError("correlation factor and site fraction must be in (0, 1]")
    if dimension not in (1, 2, 3):
        raise ValueError("dimension must be 1, 2 or 3")
    total = sum(j.multiplicity * j.rate_hz * (j.length_A * 1e-10) ** 2 for j in jumps)
    return correlation_factor * site_fraction * total / (2 * dimension)


class TemperatureComparison(BaseModel):
    temperature_K: float
    md_ln_d: float
    md_sigma: float
    predicted_ln_d: float
    predicted_sigma: float
    z: float


class DiffusionComparison(BaseModel):
    points: list[TemperatureComparison]
    activation_energy_md_eV: float
    activation_energy_predicted_eV: float | None
    activation_energy_z: float | None
    max_abs_z: float
    consistent: bool
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def compare_to_prediction(
    md_fit: ArrheniusFit,
    temperatures_K: Sequence[float],
    predicted_m2_s: Sequence[float],
    predicted_ln_sigma: Sequence[float],
    *,
    predicted_activation_eV: float | None = None,
    predicted_activation_sigma_eV: float = 0.0,
    max_abs_z: float = 3.0,
) -> DiffusionComparison:
    """z-scores in ``ln D`` (and in ``Ea`` when given) between MD and a rate-based model.

    Temperatures outside the MD fit range are extrapolations; they are flagged.
    """
    if not (len(temperatures_K) == len(predicted_m2_s) == len(predicted_ln_sigma)):
        raise ValueError("one prediction and sigma per temperature")
    points = []
    problems = []
    lo, hi = min(md_fit.temperatures_K), max(md_fit.temperatures_K)
    for t, dp, sp in zip(temperatures_K, predicted_m2_s, predicted_ln_sigma, strict=True):
        if dp <= 0 or sp < 0:
            raise ValueError("predictions must be positive with non-negative sigma")
        mean, sigma = md_fit.ln_d(t)
        denom = math.hypot(sigma, sp)
        z = (mean - math.log(dp)) / denom if denom > 0 else math.inf
        points.append(
            TemperatureComparison(
                temperature_K=t,
                md_ln_d=mean,
                md_sigma=sigma,
                predicted_ln_d=math.log(dp),
                predicted_sigma=sp,
                z=z,
            )
        )
        if not lo <= t <= hi:
            problems.append(f"T={t:g} K is outside the MD range [{lo:g}, {hi:g}] K: extrapolated")
    ea_z = None
    if predicted_activation_eV is not None:
        denom = math.hypot(md_fit.activation_energy_sigma_eV, predicted_activation_sigma_eV)
        diff = md_fit.activation_energy_eV - predicted_activation_eV
        ea_z = diff / denom if denom > 0 else math.inf
    worst = max([abs(p.z) for p in points] + ([abs(ea_z)] if ea_z is not None else []))
    consistent = worst <= max_abs_z
    if not consistent:
        problems.append(
            f"MD and rate-based diffusion disagree (max |z| = {worst:.1f}): check for missing "
            "mechanisms, correlation factor, anharmonicity, or barrier/MLIP error"
        )
    return DiffusionComparison(
        points=points,
        activation_energy_md_eV=md_fit.activation_energy_eV,
        activation_energy_predicted_eV=predicted_activation_eV,
        activation_energy_z=ea_z,
        max_abs_z=worst,
        consistent=consistent,
        problems=problems,
        limitations=[
            "Statistical consistency only: agreement does not exclude compensating errors in "
            "barrier and prefactor.",
        ],
    )


__all__ = [
    "TRACER_CORRELATION_FACTOR",
    "ArrheniusFit",
    "DiffusionComparison",
    "Jump",
    "TemperatureComparison",
    "compare_to_prediction",
    "fit_arrhenius",
    "random_walk_diffusivity_m2_s",
]
