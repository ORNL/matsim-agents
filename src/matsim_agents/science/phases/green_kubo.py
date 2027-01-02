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

"""Green-Kubo lattice thermal conductivity from a supplied heat-current series.

``kappa_ab = V / (kB T^2) * integral_0^tau <J_a(0) J_b(t)> dt`` with ``J`` the volume-normalized
heat flux. The heat current itself must come from an estimator consistent with the many-body
potential (a message-passing MLIP needs the full-range form); this module does not construct it
and refuses to report a value unless the running integral plateaus and independent runs agree.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import units
from pydantic import BaseModel, Field

# eV / (A ps K) -> W / (m K)
EV_PER_A_PS_K_TO_W_PER_M_K = units._e / (1e-10 * 1e-12)


class GreenKuboResult(BaseModel):
    kappa_W_mK: float | None
    kappa_sigma_W_mK: float | None
    per_run_W_mK: list[float]
    plateau_ps: tuple[float, float]
    running_integral_W_mK: list[float]
    problems: list[str] = Field(default_factory=list)


def _acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    n = len(x)
    f = np.fft.rfft(x - 0.0, n=2 * n, axis=0)
    full = np.fft.irfft(f * np.conj(f), axis=0)[:max_lag]
    return (full / (n - np.arange(max_lag))[:, None]).sum(axis=1) / x.shape[1]


def green_kubo_conductivity(
    heat_flux_runs: Sequence[np.ndarray],
    *,
    volume_A3: float,
    temperature_K: float,
    sample_interval_fs: float,
    correlation_time_ps: float,
    plateau_fraction: tuple[float, float] = (0.5, 1.0),
    max_plateau_slope: float = 0.1,
    max_run_spread: float = 0.3,
) -> GreenKuboResult:
    """Isotropic ``kappa`` from runs of heat flux ``(steps, 3)`` in eV/(A^2 ps).

    Each run's plateau value is the mean running integral over ``plateau_fraction`` of the
    correlation time; the reported value is the mean over runs with its standard error.
    """
    if not heat_flux_runs:
        raise ValueError("need at least one heat-flux run")
    dt_ps = sample_interval_fs / 1000.0
    max_lag = round(correlation_time_ps / dt_ps)
    problems = []
    curves = []
    for k, run in enumerate(heat_flux_runs):
        j = np.asarray(run, float)
        if j.ndim != 2 or j.shape[1] != 3:
            raise ValueError(f"run {k}: heat flux must be (steps, 3)")
        if len(j) < 10 * max_lag:
            problems.append(f"run {k}: {len(j)} samples < 10x the correlation window")
        acf = _acf(j, min(max_lag, len(j) // 2))
        integral = np.concatenate([[0.0], np.cumsum((acf[1:] + acf[:-1]) / 2) * dt_ps])
        curves.append(
            integral * volume_A3 / (units.kB * temperature_K**2) * EV_PER_A_PS_K_TO_W_PER_M_K
        )
    n = min(len(c) for c in curves)
    curves = [c[:n] for c in curves]
    lo, hi = (round(f * (n - 1)) for f in plateau_fraction)
    per_run = []
    for k, c in enumerate(curves):
        window = c[lo : hi + 1]
        value = float(window.mean())
        per_run.append(value)
        drift = abs(window[-1] - window[0]) / abs(value) if value else float("inf")
        if drift > max_plateau_slope:
            problems.append(f"run {k}: running integral changes by {drift:.0%} over the plateau")
    mean = float(np.mean(per_run))
    sigma = float(np.std(per_run, ddof=1) / np.sqrt(len(per_run))) if len(per_run) > 1 else None
    if len(per_run) < 2:
        problems.append("a single run gives no run-to-run uncertainty")
    elif mean and np.ptp(per_run) / abs(mean) > max_run_spread:
        problems.append(f"runs spread by {np.ptp(per_run) / abs(mean):.0%} of the mean")
    if mean <= 0:
        problems.append("non-positive conductivity")
    ok = not problems
    return GreenKuboResult(
        kappa_W_mK=mean if ok else None,
        kappa_sigma_W_mK=sigma if ok else None,
        per_run_W_mK=per_run,
        plateau_ps=(lo * dt_ps, hi * dt_ps),
        running_integral_W_mK=np.mean(curves, axis=0).tolist(),
        problems=problems,
    )


__all__ = ["EV_PER_A_PS_K_TO_W_PER_M_K", "GreenKuboResult", "green_kubo_conductivity"]
