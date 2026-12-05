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

"""Tracer mean-squared displacement and diffusion coefficients from MD trajectories.

Positions are unwrapped through fractional coordinates, which assumes no atom moves more than
half a cell between stored frames. The centre-of-mass drift of the whole system is removed.
The MSD uses every time origin, and for each lag the average runs over origins and atoms in
the group.

``D`` comes from the Einstein relation ``MSD = 2 d D t`` fitted over a window of lags. Its
uncertainty is the spread of ``D`` over independent time blocks of the trajectory, so the
blocks share no origin. The fit is called diffusive only when the log-log slope of the MSD
in the window is close to one and the MSD there exceeds ``min_msd_A2``. That threshold is
of the order of a jump length squared; below it, the MSD is vibrational.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, Field

A2_PER_FS_TO_M2_PER_S = 1e-20 / 1e-15


def unwrap_positions(positions_A: np.ndarray, cells_A: np.ndarray) -> tuple[np.ndarray, float]:
    """Unwrapped Cartesian trajectory ``(T, N, 3)`` and the largest per-frame fractional step.

    ``cells_A`` is ``(3, 3)`` or ``(T, 3, 3)``. A largest step above about 0.25 means frames are
    too sparse for unwrapping to be trusted.
    """
    pos = np.asarray(positions_A, float)
    if pos.ndim != 3 or pos.shape[2] != 3 or len(pos) < 2:
        raise ValueError("positions must be (frames >= 2, atoms, 3)")
    cells = np.asarray(cells_A, float)
    if cells.shape == (3, 3):
        cells = np.broadcast_to(cells, (len(pos), 3, 3))
    if cells.shape != (len(pos), 3, 3):
        raise ValueError("cells must be (3, 3) or (frames, 3, 3)")
    frac = np.einsum("tni,tij->tnj", pos, np.linalg.inv(cells))
    step = np.diff(frac, axis=0)
    step -= np.round(step)
    max_step = float(np.abs(step).max()) if step.size else 0.0
    # Cartesian displacements accumulate with each frame's cell (correct under slow cell drift).
    out = np.empty_like(pos)
    out[0] = pos[0]
    disp = np.einsum("tnj,tjk->tnk", step, cells[1:])
    out[1:] = pos[0] + np.cumsum(disp, axis=0)
    return out, max_step


def remove_drift(unwrapped_A: np.ndarray, masses: Sequence[float] | None = None) -> np.ndarray:
    m = np.ones(unwrapped_A.shape[1]) if masses is None else np.asarray(masses, float)
    com = np.einsum("tni,n->ti", unwrapped_A, m) / m.sum()
    return unwrapped_A - (com - com[0])[:, None, :]


def msd_curve(unwrapped_A: np.ndarray, indices: Sequence[int], max_lag: int) -> np.ndarray:
    """MSD (A^2) for lags ``0..max_lag`` frames, averaged over all origins and the atoms."""
    x = unwrapped_A[:, list(indices), :]
    n_frames = len(x)
    if not 1 <= max_lag < n_frames:
        raise ValueError("max_lag must be between 1 and frames - 1")
    out = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        d = x[lag:] - x[:-lag]
        out[lag] = float(np.mean(np.sum(d * d, axis=2)))
    return out


class DiffusionEstimate(BaseModel):
    group: str
    n_atoms: int
    diffusivity_m2_s: float
    stderr_m2_s: float
    loglog_slope: float
    msd_at_window_end_A2: float
    fit_window_fs: tuple[float, float]
    n_blocks: int
    block_diffusivities_m2_s: list[float]
    diffusive: bool
    problems: list[str] = Field(default_factory=list)


# Beyond this per-frame fractional displacement, minimum-image unwrapping can miss a crossing.
MAX_FRACTIONAL_STEP = 0.25


class DiffusionAnalysis(BaseModel):
    timestep_fs: float
    n_frames: int
    max_fractional_step: float
    dimension: int
    estimates: dict[str, DiffusionEstimate]
    converged: bool
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    def usable(self, group: str) -> bool:
        """The group's D may enter a fit: diffusive, positive, and from unwrappable frames."""
        est = self.estimates[group]
        return (
            est.diffusive
            and est.diffusivity_m2_s > 0
            and est.stderr_m2_s > 0
            and self.max_fractional_step <= MAX_FRACTIONAL_STEP
        )


def _fit_d(lags_fs: np.ndarray, msd: np.ndarray, lo: int, hi: int, dimension: int) -> float:
    slope = np.polyfit(lags_fs[lo : hi + 1], msd[lo : hi + 1], 1)[0]
    return float(slope / (2 * dimension) * A2_PER_FS_TO_M2_PER_S)


def analyze_diffusion(
    positions_A: np.ndarray,
    cells_A: np.ndarray,
    frame_interval_fs: float,
    groups: Mapping[str, Sequence[int]],
    *,
    masses: Sequence[float] | None = None,
    n_blocks: int = 4,
    fit_window: tuple[float, float] = (0.2, 0.8),
    dimension: int = 3,
    min_msd_A2: float = 4.0,
    max_slope_error: float = 0.2,
) -> DiffusionAnalysis:
    """Tracer ``D`` per atom group with a block uncertainty and a diffusive-regime check.

    The MSD of each block is computed up to half the block length, and ``fit_window`` is the
    fraction of that lag range that is fitted.
    """
    if frame_interval_fs <= 0 or n_blocks < 2 or not 0 <= fit_window[0] < fit_window[1] <= 1:
        raise ValueError("invalid frame interval, block count or fit window")
    if dimension not in (1, 2, 3):
        raise ValueError("dimension must be 1, 2 or 3")
    unwrapped, max_step = unwrap_positions(positions_A, cells_A)
    unwrapped = remove_drift(unwrapped, masses)
    n_frames = len(unwrapped)
    block_len = n_frames // n_blocks
    max_lag = block_len // 2
    if max_lag < 5:
        raise ValueError("trajectory too short for this many blocks")
    lo = max(1, int(round(fit_window[0] * max_lag)))
    hi = max(lo + 2, int(round(fit_window[1] * max_lag)))
    hi = min(hi, max_lag)
    lags_fs = np.arange(max_lag + 1) * frame_interval_fs
    problems: list[str] = []
    if max_step > MAX_FRACTIONAL_STEP:
        problems.append(
            f"largest per-frame fractional step {max_step:.2f}: store frames more often"
        )
    estimates: dict[str, DiffusionEstimate] = {}
    for name, idx in groups.items():
        if not idx:
            raise ValueError(f"group {name!r} is empty")
        blocks = [
            msd_curve(unwrapped[b * block_len : (b + 1) * block_len], idx, max_lag)
            for b in range(n_blocks)
        ]
        ds = [_fit_d(lags_fs, m, lo, hi, dimension) for m in blocks]
        mean_msd = np.mean(blocks, axis=0)
        d_mean = float(np.mean(ds))
        stderr = float(np.std(ds, ddof=1) / math.sqrt(n_blocks))
        window = slice(lo, hi + 1)
        positive = mean_msd[window] > 0
        if positive.sum() >= 2:
            slope = float(
                np.polyfit(
                    np.log(lags_fs[window][positive]), np.log(mean_msd[window][positive]), 1
                )[0]
            )
        else:
            slope = float("nan")
        group_problems: list[str] = []
        if not abs(slope - 1.0) <= max_slope_error:
            group_problems.append(
                f"MSD log-log slope {slope:.2f} in the fit window: not in the diffusive regime"
            )
        if mean_msd[hi] < min_msd_A2:
            group_problems.append(
                f"MSD {mean_msd[hi]:.2f} A^2 < {min_msd_A2} A^2: vibrational, too few jumps"
            )
        estimates[name] = DiffusionEstimate(
            group=name,
            n_atoms=len(idx),
            diffusivity_m2_s=d_mean,
            stderr_m2_s=stderr,
            loglog_slope=slope,
            msd_at_window_end_A2=float(mean_msd[hi]),
            fit_window_fs=(float(lags_fs[lo]), float(lags_fs[hi])),
            n_blocks=n_blocks,
            block_diffusivities_m2_s=ds,
            diffusive=not group_problems,
            problems=group_problems,
        )
        problems.extend(f"{name}: {p}" for p in group_problems)
    return DiffusionAnalysis(
        timestep_fs=frame_interval_fs,
        n_frames=n_frames,
        max_fractional_step=max_step,
        dimension=dimension,
        estimates=estimates,
        converged=not problems,
        problems=problems,
        limitations=[
            "Tracer diffusivity from the Einstein relation; finite-size (periodic image) "
            "corrections are not applied.",
            "Thermostat friction perturbs dynamics; prefer NVE production after equilibration.",
        ],
    )


__all__ = [
    "A2_PER_FS_TO_M2_PER_S",
    "DiffusionAnalysis",
    "DiffusionEstimate",
    "analyze_diffusion",
    "msd_curve",
    "remove_drift",
    "unwrap_positions",
]
