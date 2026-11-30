"""MD driver for diffusion runs and temperature series, with an injected ASE calculator.

Equilibration uses a Langevin thermostat. Production is NVE by default, because thermostat
friction perturbs the dynamics that ``D`` measures; NVE needs a well-equilibrated start and
a stable integrator, and the mean production temperature is checked against the target.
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
    friction_inv_ps: float = Field(default=1.0, gt=0)
    production: Literal["nve", "langevin"] = "nve"
    max_temperature_deviation: float = Field(default=0.1, gt=0)
    seed: int = 0


class DiffusionTrajectory(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    target_temperature_K: float
    mean_temperature_K: float
    frame_interval_fs: float
    positions_A: np.ndarray
    cells_A: np.ndarray
    masses: list[float]
    settings: DiffusionMDSettings
    problems: list[str] = Field(default_factory=list)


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
    rng = numpy_rng(settings.seed, "diffusion-md", f"{temperature_K:g}")
    MaxwellBoltzmannDistribution(work, temperature_K=temperature_K, rng=rng)
    Stationary(work)
    dt = settings.timestep_fs * units.fs
    if settings.equilibration_steps:
        Langevin(
            work,
            timestep=dt,
            temperature_K=temperature_K,
            friction=settings.friction_inv_ps * 1e-3 / units.fs,
            rng=rng,
            fixcm=False,
        ).run(settings.equilibration_steps)
    if settings.production == "nve":
        Stationary(work)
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
    problems = []
    if abs(mean_t - temperature_K) > settings.max_temperature_deviation * temperature_K:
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

    Temperatures where a group is not diffusive are excluded from its fit and listed.
    """
    analyses: dict[str, DiffusionAnalysis] = {}
    problems: list[str] = []
    for t in temperatures_K:
        traj = run_diffusion_md(atoms, calc_factory, t, settings)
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
            est = analyses[f"{t:g}"].estimates[name]
            if est.diffusive and est.diffusivity_m2_s > 0 and est.stderr_m2_s > 0:
                ts.append(t)
                ds.append(est.diffusivity_m2_s)
                ss.append(est.stderr_m2_s)
            else:
                excluded[name].append(t)
        if len(ts) >= 3:
            fits[name] = fit_arrhenius(ts, ds, ss)
        else:
            problems.append(f"{name}: only {len(ts)} diffusive temperatures; no Arrhenius fit")
    return DiffusionSeries(
        temperatures_K=list(temperatures_K),
        analyses=analyses,
        arrhenius=fits,
        excluded=excluded,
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
