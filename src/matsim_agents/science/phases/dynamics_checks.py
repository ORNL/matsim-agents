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

"""Is a potential fit to drive dynamics? Force-energy consistency and NVE drift.

``force_energy_consistency`` compares reported forces with central finite differences of the
reported energy, ``F_i = -dE/dr_i``, on randomly chosen components. A force-only output head or a
non-conservative shortcut fails it even when its static force error is small.

``nve_energy_drift`` runs short constant-energy trajectories at each timestep and reports the
linear drift of the total energy per atom per picosecond and the RMS fluctuation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from pydantic import BaseModel, Field

from matsim_agents.core.seeding import numpy_rng

CalcFactory = Callable[[], object]


class ConsistencyResult(BaseModel):
    n_components: int
    displacement_A: float
    max_abs_error_eV_A: float
    rms_error_eV_A: float
    rms_force_eV_A: float
    relative_rms_error: float
    passed: bool


def force_energy_consistency(
    atoms: Atoms,
    calc_factory: CalcFactory,
    *,
    n_components: int,
    seed: int,
    displacement_A: float = 1e-3,
    tolerance_eV_A: float = 0.01,
) -> ConsistencyResult:
    work = atoms.copy()
    work.calc = calc_factory()
    forces = work.get_forces().copy()
    rng = numpy_rng(seed, "force-energy-consistency")
    flat = rng.choice(forces.size, size=min(n_components, forces.size), replace=False)
    errors = []
    for k in flat:
        i, c = divmod(int(k), 3)
        energies = []
        for sign in (1, -1):
            pos = atoms.get_positions()
            pos[i, c] += sign * displacement_A
            work.set_positions(pos)
            energies.append(work.get_potential_energy())
        numeric = -(energies[0] - energies[1]) / (2 * displacement_A)
        errors.append(forces[i, c] - numeric)
    err = np.asarray(errors)
    rms_force = float(np.sqrt((forces.ravel()[flat] ** 2).mean()))
    rms = float(np.sqrt((err**2).mean()))
    return ConsistencyResult(
        n_components=len(flat),
        displacement_A=displacement_A,
        max_abs_error_eV_A=float(np.abs(err).max()),
        rms_error_eV_A=rms,
        rms_force_eV_A=rms_force,
        relative_rms_error=rms / rms_force if rms_force > 0 else float("inf"),
        passed=bool(np.abs(err).max() <= tolerance_eV_A),
    )


class DriftResult(BaseModel):
    timestep_fs: float
    steps: int
    drift_meV_per_atom_ps: float
    rms_fluctuation_meV_per_atom: float
    max_force_eV_A: float
    passed: bool


class DriftReport(BaseModel):
    results: list[DriftResult]
    recommended_timestep_fs: float | None = None
    problems: list[str] = Field(default_factory=list)


def nve_energy_drift(
    atoms: Atoms,
    calc_factory: CalcFactory,
    *,
    temperature_K: float,
    timesteps_fs: Sequence[float],
    duration_fs: float,
    seed: int,
    max_drift_meV_per_atom_ps: float = 1.0,
) -> DriftReport:
    """Recommends the largest passing timestep; flags a pass above a failing one."""
    results = []
    for dt in sorted(timesteps_fs):
        work = atoms.copy()
        work.calc = calc_factory()
        MaxwellBoltzmannDistribution(
            work, temperature_K=temperature_K, rng=numpy_rng(seed, "nve-drift")
        )
        Stationary(work)
        steps = max(10, round(duration_fs / dt))
        dyn = VelocityVerlet(work, timestep=dt * units.fs)
        energies, fmax = [], [0.0]

        def record(work: Atoms = work, energies: list = energies, fmax: list = fmax) -> None:
            energies.append(work.get_potential_energy() + work.get_kinetic_energy())
            fmax[0] = max(fmax[0], float(np.linalg.norm(work.get_forces(), axis=1).max()))

        dyn.attach(record, interval=1)
        dyn.run(steps)
        e = np.asarray(energies) / len(work) * 1000.0
        t_ps = np.arange(len(e)) * dt / 1000.0
        finite = np.isfinite(e).all()
        slope = float(np.polyfit(t_ps, e, 1)[0]) if finite else float("inf")
        results.append(
            DriftResult(
                timestep_fs=dt,
                steps=steps,
                drift_meV_per_atom_ps=slope,
                rms_fluctuation_meV_per_atom=float(np.std(e)) if finite else float("inf"),
                max_force_eV_A=fmax[0],
                passed=bool(finite and abs(slope) <= max_drift_meV_per_atom_ps),
            )
        )
    problems = []
    passing = [r.timestep_fs for r in results if r.passed]
    failing = [r.timestep_fs for r in results if not r.passed]
    if passing and failing and min(failing) < max(passing):
        problems.append("a smaller timestep fails while a larger one passes: check the potential")
    recommended = max((t for t in passing if not failing or t < min(failing)), default=None)
    if recommended is None:
        problems.append("no tested timestep conserves energy within the limit")
    return DriftReport(results=results, recommended_timestep_fs=recommended, problems=problems)


__all__ = [
    "ConsistencyResult",
    "DriftReport",
    "DriftResult",
    "force_energy_consistency",
    "nve_energy_drift",
]
