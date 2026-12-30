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

"""MD driver for diffusion runs and temperature series, with an injected ASE calculator.

Equilibration uses a Langevin thermostat with its own, strong friction
(``equilibration_friction_inv_ps``): a weak thermostat takes many picoseconds to absorb the
potential-energy share of the kinetic energy and leaves the crystal colder than the target.
The mean temperature over the last ``equilibration_window`` of equilibration is checked, and
equilibration is repeated up to ``max_equilibration_extensions`` times until it is within
``max_temperature_deviation``. Before NVE the velocities are rescaled so the total energy is
the window mean, not the last step's fluctuating value. Production is NVE by default, because
thermostat friction perturbs the dynamics that ``D`` measures; NVE needs a well-equilibrated
start and a stable integrator, and the mean production temperature is checked against the
target.
Positions are stored every ``sample_every`` steps. Choose it so no atom crosses half a cell
between frames; the unwrapping in ``msd`` checks that.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import numpy as np
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from pydantic import BaseModel, Field

from matsim_agents.core.seeding import numpy_rng
from matsim_agents.science.diffusion.arrhenius import ArrheniusFit, fit_arrhenius
from matsim_agents.science.diffusion.msd import DiffusionAnalysis, analyze_diffusion

CalcFactory = Callable[[], object]


class DiffusionMDSettings(BaseModel):
    model_config = {"frozen": True}

    timestep_fs: float = Field(default=2.0, gt=0, le=10)
    equilibration_steps: int = Field(default=2000, ge=0)
    production_steps: int = Field(default=20000, ge=10)
    sample_every: int = Field(default=10, ge=1)
    friction_inv_ps: float = Field(
        default=1.0, gt=0, description="Langevin friction of a Langevin production run."
    )
    equilibration_friction_inv_ps: float = Field(default=10.0, gt=0)
    equilibration_window: float = Field(
        default=0.25, gt=0, le=1, description="Final fraction of equilibration that is checked."
    )
    max_equilibration_extensions: int = Field(default=2, ge=0)
    production: Literal["nve", "langevin"] = "nve"
    max_temperature_deviation: float = Field(default=0.1, gt=0)
    seed: int = 0


class DiffusionTrajectory(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    target_temperature_K: float
    mean_temperature_K: float
    equilibration_temperature_K: float | None = None
    equilibration_steps_run: int = 0
    frame_interval_fs: float
    positions_A: np.ndarray
    cells_A: np.ndarray
    masses: list[float]
    settings: DiffusionMDSettings
    problems: list[str] = Field(default_factory=list)


def _record_state(atoms: Atoms, into: list[tuple[float, float]]) -> None:
    into.append(
        (float(atoms.get_temperature()), atoms.get_potential_energy() + atoms.get_kinetic_energy())
    )


def _match_total_energy(atoms: Atoms, target_eV: float) -> None:
    """Rescale velocities so the total energy is ``target_eV``, if kinetic energy allows it.

    In a small cell the instantaneous kinetic energy fluctuates by sqrt(2/3N) of its mean, so
    NVE started from the last thermostatted step lands on a random energy shell.
    """
    kinetic = atoms.get_kinetic_energy()
    wanted = target_eV - atoms.get_potential_energy()
    if kinetic > 0 and wanted > 0:
        atoms.set_velocities(atoms.get_velocities() * np.sqrt(wanted / kinetic))


def _pin_starting_moments(atoms: Atoms) -> None:
    """Fix the moments a magnetic calculator would start ``atoms`` at as per-site
    ``initial_magmoms``, so each atom keeps its moment as it moves: a pattern such as
    ``afm_sublattice`` is otherwise re-derived from every frame's geometry, and a hot frame
    has no clean two-sublattice order. A structure that already carries moments is kept."""
    getter = getattr(atoms.calc, "starting_moments", None)
    if getter is None or "initial_magmoms" in atoms.arrays:
        return
    moments = getter(atoms)
    if moments is not None and np.any(moments):
        atoms.set_initial_magnetic_moments(np.asarray(moments, dtype=float))


def run_diffusion_md(
    atoms: Atoms,
    calc_factory: CalcFactory,
    temperature_K: float,
    settings: DiffusionMDSettings | None = None,
) -> DiffusionTrajectory:
    """One NVT-equilibrated, NVE (or Langevin) production trajectory; ``atoms`` untouched."""
    settings = settings or DiffusionMDSettings()
    if temperature_K <= 0:
        raise ValueError("temperature must be positive")
    work = atoms.copy()
    work.calc = calc_factory()
    _pin_starting_moments(work)
    rng = numpy_rng(settings.seed, "diffusion-md", f"{temperature_K:g}")
    MaxwellBoltzmannDistribution(work, temperature_K=temperature_K, rng=rng)
    Stationary(work)
    dt = settings.timestep_fs * units.fs
    tol = settings.max_temperature_deviation * temperature_K
    eq_t: float | None = None
    eq_etot: float | None = None
    eq_steps = 0
    problems = []
    if settings.equilibration_steps:
        thermostat = Langevin(
            work,
            timestep=dt,
            temperature_K=temperature_K,
            friction=settings.equilibration_friction_inv_ps * 1e-3 / units.fs,
            rng=rng,
            fixcm=False,
        )
        window = max(1, round(settings.equilibration_window * settings.equilibration_steps))
        for _ in range(settings.max_equilibration_extensions + 1):
            thermostat.run(settings.equilibration_steps - window)
            states: list[tuple[float, float]] = []
            thermostat.attach(_record_state, 1, work, states)
            thermostat.run(window)
            thermostat.observers.clear()
            eq_steps += settings.equilibration_steps
            # ASE calls an attached observer before the first step too; drop that sample.
            window_states = np.asarray(states[1:] or states)
            eq_t = float(window_states[:, 0].mean())
            eq_etot = float(window_states[:, 1].mean())
            if abs(eq_t - temperature_K) <= tol:
                break
        else:
            problems.append(
                f"equilibration temperature {eq_t:.0f} K is off the {temperature_K:.0f} K target "
                f"after {eq_steps} steps: raise equilibration_steps or its friction"
            )
    if settings.production == "nve":
        Stationary(work)
        if eq_etot is not None:
            _match_total_energy(work, eq_etot)
        dyn = VelocityVerlet(work, timestep=dt)
    else:
        dyn = Langevin(
            work,
            timestep=dt,
            temperature_K=temperature_K,
            friction=settings.friction_inv_ps * 1e-3 / units.fs,
            rng=rng,
            fixcm=False,
        )
    frames: list[np.ndarray] = []
    cells: list[np.ndarray] = []
    temps: list[float] = []

    def record() -> None:
        frames.append(work.get_positions().copy())
        cells.append(np.asarray(work.cell).copy())
        temps.append(float(work.get_temperature()))

    record()
    dyn.attach(record, interval=settings.sample_every)
    dyn.run(settings.production_steps)
    mean_t = float(np.mean(temps[1:])) if len(temps) > 1 else float(temps[0])
    if abs(mean_t - temperature_K) > tol:
        problems.append(
            f"mean production temperature {mean_t:.0f} K deviates from {temperature_K:.0f} K: "
            "equilibrate longer or reduce the timestep"
        )
    # ASE calls the observer at step 0 as well; drop the duplicate first frame.
    if len(frames) > 1 and np.array_equal(frames[0], frames[1]):
        frames, cells = frames[1:], cells[1:]
    return DiffusionTrajectory(
        target_temperature_K=temperature_K,
        mean_temperature_K=mean_t,
        equilibration_temperature_K=eq_t,
        equilibration_steps_run=eq_steps,
        frame_interval_fs=settings.timestep_fs * settings.sample_every,
        positions_A=np.asarray(frames),
        cells_A=np.asarray(cells),
        masses=work.get_masses().tolist(),
        settings=settings,
        problems=problems,
    )


class DiffusionSeries(BaseModel):
    temperatures_K: list[float]
    analyses: dict[str, DiffusionAnalysis]
    arrhenius: dict[str, ArrheniusFit]
    excluded: dict[str, list[float]]
    # Per temperature: MD validity failures (temperature off target). Such temperatures are
    # excluded from every group's fit, since D was not measured at the nominal T.
    md_problems: dict[str, list[str]] = Field(default_factory=dict)
    problems: list[str] = Field(default_factory=list)


def diffusion_series(
    atoms: Atoms,
    calc_factory: CalcFactory,
    temperatures_K: Sequence[float],
    groups: Mapping[str, Sequence[int]],
    settings: DiffusionMDSettings | None = None,
    *,
    n_blocks: int = 4,
    min_msd_A2: float = 4.0,
) -> DiffusionSeries:
    """MD at each temperature, ``D`` per group, and an Arrhenius fit over diffusive points.

    Temperatures where a group is not diffusive, or where the MD missed its target
    temperature, are excluded from the fit and listed.
    """
    analyses: dict[str, DiffusionAnalysis] = {}
    problems: list[str] = []
    md_problems: dict[str, list[str]] = {}
    for t in temperatures_K:
        traj = run_diffusion_md(atoms, calc_factory, t, settings)
        md_problems[f"{t:g}"] = list(traj.problems)
        problems.extend(f"T={t:g} K: {p}" for p in traj.problems)
        analyses[f"{t:g}"] = analyze_diffusion(
            traj.positions_A,
            traj.cells_A,
            traj.frame_interval_fs,
            groups,
            masses=traj.masses,
            n_blocks=n_blocks,
            min_msd_A2=min_msd_A2,
        )
    fits: dict[str, ArrheniusFit] = {}
    excluded: dict[str, list[float]] = {}
    for name in groups:
        ts, ds, ss = [], [], []
        excluded[name] = []
        for t in temperatures_K:
            analysis = analyses[f"{t:g}"]
            if analysis.usable(name) and not md_problems[f"{t:g}"]:
                est = analysis.estimates[name]
                ts.append(t)
                ds.append(est.diffusivity_m2_s)
                ss.append(est.stderr_m2_s)
            else:
                excluded[name].append(t)
        if len(ts) >= 3:
            fits[name] = fit_arrhenius(ts, ds, ss)
        else:
            problems.append(f"{name}: only {len(ts)} usable temperatures; no Arrhenius fit")
    return DiffusionSeries(
        temperatures_K=list(temperatures_K),
        analyses=analyses,
        arrhenius=fits,
        excluded=excluded,
        md_problems=md_problems,
        problems=problems,
    )


__all__ = [
    "CalcFactory",
    "DiffusionMDSettings",
    "DiffusionSeries",
    "DiffusionTrajectory",
    "diffusion_series",
    "run_diffusion_md",
]
