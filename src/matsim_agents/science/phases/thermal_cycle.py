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

"""Heat -> hold -> cool molecular dynamics with a flexible cell, and residual strain.

A schedule is piecewise-linear segments of (start K, end K, steps). LangevinBAOAB runs NPT at the
given external pressure (anisotropic cell unless ``hydrostatic``), or NVT when ``pressure_GPa`` is
``None``. The thermostat target is updated every ``ramp_update_every`` steps along a ramp.

Residual strain compares the equilibrated cell at the start temperature before and after the
cycle: ``eps_i = (L_after_i - L_before_i) / L_before_i`` per cell vector, averaged over the first
and last ``reference_window`` frames of the reference-temperature segments.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from ase import Atoms, units
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.core.seeding import numpy_rng

CalcFactory = Callable[[], object]


class Segment(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    start_K: float = Field(gt=0)
    end_K: float = Field(gt=0)
    steps: int = Field(ge=1)


class ThermalSchedule(BaseModel):
    model_config = ConfigDict(frozen=True)

    segments: tuple[Segment, ...] = Field(min_length=2)
    timestep_fs: float = Field(default=1.0, gt=0, le=5)
    pressure_GPa: float | None = 0.0
    hydrostatic: bool = False
    thermostat_tau_fs: float = Field(default=100.0, gt=0)
    barostat_tau_fs: float = Field(default=1000.0, gt=0)
    ramp_update_every: int = Field(default=10, ge=1)
    sample_every: int = Field(default=50, ge=1)
    reference_window: int = Field(
        default=10, ge=1, description="Frames averaged for the before/after cell."
    )
    seed: int

    @model_validator(mode="after")
    def _closed(self) -> ThermalSchedule:
        first, last = self.segments[0], self.segments[-1]
        if first.start_K != first.end_K or last.start_K != last.end_K:
            raise ValueError("first and last segments must be constant-temperature holds")
        if abs(first.start_K - last.end_K) > 1e-9:
            raise ValueError("the cycle must return to its starting temperature")
        for a, b in zip(self.segments, self.segments[1:], strict=False):
            if abs(a.end_K - b.start_K) > 1e-9:
                raise ValueError(f"segment {b.label} does not start where {a.label} ends")
        return self

    @property
    def total_steps(self) -> int:
        return sum(s.steps for s in self.segments)

    @property
    def simulated_ps(self) -> float:
        return self.total_steps * self.timestep_fs / 1000.0


class CycleFrame(BaseModel):
    step: int
    segment: str
    target_K: float
    temperature_K: float
    potential_eV: float
    cell_A: list[list[float]]


class CycleTrajectory(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    frames: list[CycleFrame]
    positions_A: np.ndarray
    reference_positions_A: np.ndarray
    residual_strain: tuple[float, float, float]
    residual_volume_strain: float
    max_force_eV_A: float
    schedule: ThermalSchedule
    problems: list[str] = Field(default_factory=list)

    def window(self, segment: str, last: int | None = None) -> list[int]:
        idx = [i for i, f in enumerate(self.frames) if f.segment == segment]
        return idx[-last:] if last else idx


def _lengths(cells: list[list[list[float]]]) -> np.ndarray:
    return np.linalg.norm(np.asarray(cells), axis=2).mean(axis=0)


def run_thermal_cycle(
    atoms: Atoms, calc_factory: CalcFactory, schedule: ThermalSchedule
) -> CycleTrajectory:
    """Run ``schedule`` on a copy of ``atoms``; frames every ``sample_every`` steps."""
    work = atoms.copy()
    work.calc = calc_factory()
    t0 = schedule.segments[0].start_K
    rng = numpy_rng(schedule.seed, "thermal-cycle")
    MaxwellBoltzmannDistribution(work, temperature_K=t0, rng=rng)
    Stationary(work)
    dt = schedule.timestep_fs * units.fs
    kwargs = {}
    if schedule.pressure_GPa is not None:
        kwargs = {
            "externalstress": schedule.pressure_GPa * units.GPa,
            "hydrostatic": schedule.hydrostatic,
            "P_tau": schedule.barostat_tau_fs * units.fs,
        }
    dyn = LangevinBAOAB(
        work,
        timestep=dt,
        temperature_K=t0,
        T_tau=schedule.thermostat_tau_fs * units.fs,
        rng=rng,
        **kwargs,
    )
    frames: list[CycleFrame] = []
    positions: list[np.ndarray] = []
    max_force = 0.0
    problems: list[str] = []
    step = 0
    for seg in schedule.segments:
        done = 0
        while done < seg.steps:
            chunk = min(schedule.ramp_update_every, seg.steps - done)
            frac = (done + chunk / 2) / seg.steps
            dyn.set_temperature(seg.start_K + frac * (seg.end_K - seg.start_K))
            dyn.run(chunk)
            done += chunk
            step += chunk
            if step % schedule.sample_every < chunk or done == seg.steps:
                forces = work.get_forces()
                fmax = float(np.linalg.norm(forces, axis=1).max())
                max_force = max(max_force, fmax)
                if not np.isfinite(forces).all():
                    problems.append(f"non-finite forces at step {step}")
                    break
                frames.append(
                    CycleFrame(
                        step=step,
                        segment=seg.label,
                        target_K=seg.start_K + done / seg.steps * (seg.end_K - seg.start_K),
                        temperature_K=float(work.get_temperature()),
                        potential_eV=float(work.get_potential_energy()),
                        cell_A=work.cell.array.tolist(),
                    )
                )
                positions.append(work.get_positions().copy())
        if problems:
            break
    first, last = schedule.segments[0].label, schedule.segments[-1].label
    w = schedule.reference_window
    before = [
        frames[i].cell_A for i in [i for i, f in enumerate(frames) if f.segment == first][-w:]
    ]
    after = [frames[i].cell_A for i in [i for i, f in enumerate(frames) if f.segment == last][-w:]]
    if before and after and not problems:
        lb, la = _lengths(before), _lengths(after)
        strain = tuple(float(x) for x in (la - lb) / lb)
        vb = np.mean([abs(np.linalg.det(c)) for c in before])
        va = np.mean([abs(np.linalg.det(c)) for c in after])
        vol = float((va - vb) / vb)
    else:
        strain, vol = (float("nan"),) * 3, float("nan")
        problems.append("no reference-temperature frames before and after the cycle")
    return CycleTrajectory(
        frames=frames,
        positions_A=np.asarray(positions),
        reference_positions_A=atoms.get_positions().copy(),
        residual_strain=strain,
        residual_volume_strain=vol,
        max_force_eV_A=max_force,
        schedule=schedule,
        problems=problems,
    )


def mean_expansion_coefficient(
    trajectory: CycleTrajectory, segment: str
) -> tuple[float, float, float]:
    """Linear fit of per-vector length vs target temperature over a ramp: ``alpha_i`` in 1/K."""
    idx = trajectory.window(segment)
    if len(idx) < 3:
        raise ValueError(f"segment {segment!r} has fewer than 3 frames")
    temps = np.array([trajectory.frames[i].target_K for i in idx])
    if np.ptp(temps) == 0:
        raise ValueError(f"segment {segment!r} is not a ramp")
    lengths = np.linalg.norm(np.asarray([trajectory.frames[i].cell_A for i in idx]), axis=2)
    out = []
    for k in range(3):
        slope = np.polyfit(temps, lengths[:, k], 1)[0]
        out.append(float(slope / lengths[0, k]))
    return out[0], out[1], out[2]


__all__ = [
    "CycleFrame",
    "CycleTrajectory",
    "Segment",
    "ThermalSchedule",
    "mean_expansion_coefficient",
    "run_thermal_cycle",
]
