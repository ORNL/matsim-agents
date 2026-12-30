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

"""Diffusion: MSD/unwrapping, Arrhenius fits, random-walk rates and the MD-vs-rate check."""

from __future__ import annotations

import math

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from matsim_agents.science.diffusion import md
from matsim_agents.science.diffusion.arrhenius import (
    TRACER_CORRELATION_FACTOR,
    Jump,
    compare_to_prediction,
    fit_arrhenius,
    random_walk_diffusivity_m2_s,
)
from matsim_agents.science.diffusion.md import (
    DiffusionMDSettings,
    _match_total_energy,
    run_diffusion_md,
)
from matsim_agents.science.diffusion.msd import (
    A2_PER_FS_TO_M2_PER_S,
    DiffusionAnalysis,
    DiffusionEstimate,
    analyze_diffusion,
    unwrap_positions,
)
from matsim_agents.science.kinetics.rates import KB_EV_PER_K

L = 10.0
CELL = np.eye(3) * L


def brownian(n_frames, n_atoms, step_sigma_A, seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, step_sigma_A, (n_frames - 1, n_atoms, 3))
    true = np.concatenate([np.zeros((1, n_atoms, 3)), np.cumsum(steps, axis=0)])
    true += rng.uniform(0, L, (1, n_atoms, 3))
    return true, true % L


def test_unwrap_recovers_true_trajectory_and_flags_sparse_frames():
    true, wrapped = brownian(200, 5, 0.3)
    unwrapped, step = unwrap_positions(wrapped, CELL)
    assert np.allclose(unwrapped, true)
    assert step < 0.25
    _, step_sparse = unwrap_positions(brownian(20, 5, 2.0)[1], CELL)
    assert step_sparse > 0.25


def test_brownian_diffusivity_and_uncertainty():
    sigma, dt = 0.2, 10.0  # A per frame, fs per frame
    _, wrapped = brownian(4000, 64, sigma, seed=1)
    res = analyze_diffusion(wrapped, CELL, dt, {"all": list(range(64))}, n_blocks=8)
    est = res.estimates["all"]
    exact = sigma**2 / (2 * dt) * A2_PER_FS_TO_M2_PER_S  # per Cartesian component
    # Drift removal over 64 particles reduces D by a factor (1 - 1/N).
    assert est.diffusivity_m2_s == pytest.approx(exact * (1 - 1 / 64), rel=0.05)
    assert est.stderr_m2_s < 0.05 * exact
    assert est.diffusive and res.converged
    assert abs(est.loglog_slope - 1) < 0.05


def test_vibrating_and_ballistic_motion_are_not_diffusive():
    rng = np.random.default_rng(2)
    base = rng.uniform(0, L, (1, 20, 3))
    vib = base + rng.normal(0, 0.1, (2000, 20, 3))
    res = analyze_diffusion(vib % L, CELL, 5.0, {"x": list(range(20))})
    assert not res.estimates["x"].diffusive
    t = np.arange(400)[:, None, None]
    velocity = rng.normal(0, 0.02, (1, 20, 3))
    velocity -= velocity.mean(axis=1, keepdims=True)
    ballistic = base + t * velocity
    res = analyze_diffusion(ballistic % L, CELL, 5.0, {"x": list(range(20))})
    assert res.estimates["x"].loglog_slope == pytest.approx(2.0, abs=0.1)
    assert not res.converged


def test_arrhenius_fit_recovers_parameters_and_flags_non_arrhenius():
    rng = np.random.default_rng(3)
    ea, d0 = 0.65, 2e-7
    temps = np.array([900, 1000, 1100, 1250, 1400], float)
    d = d0 * np.exp(-ea / (KB_EV_PER_K * temps))
    noisy = d * np.exp(rng.normal(0, 0.05, len(d)))
    fit = fit_arrhenius(temps, noisy, 0.05 * noisy)
    assert fit.activation_energy_eV == pytest.approx(ea, abs=3 * fit.activation_energy_sigma_eV)
    assert fit.activation_energy_sigma_eV < 0.05
    assert not fit.problems
    mean, sigma = fit.ln_d(1100)
    assert abs(mean - math.log(d[2])) < 3 * sigma + 0.05

    two_mechanisms = d + 1e-4 * np.exp(-1.6 / (KB_EV_PER_K * temps))
    bad = fit_arrhenius(temps, two_mechanisms, 0.01 * two_mechanisms)
    assert any("non-Arrhenius" in p for p in bad.problems)
    with pytest.raises(ValueError):
        fit_arrhenius([1000, 1100], [1e-9, 2e-9])


def test_random_walk_and_md_cross_check():
    a = 3.0
    nu, em = 1e13, 0.6
    lam = a * math.sqrt(3) / 2  # bcc nearest-neighbour vacancy jump

    def d_vac(t):
        rate = nu * math.exp(-em / (KB_EV_PER_K * t))
        return random_walk_diffusivity_m2_s([Jump(rate_hz=rate, length_A=lam, multiplicity=8)])

    assert d_vac(1000) == pytest.approx(
        8 * nu * math.exp(-em / (KB_EV_PER_K * 1000)) * (lam * 1e-10) ** 2 / 6
    )
    f = TRACER_CORRELATION_FACTOR["bcc"]
    tracer = random_walk_diffusivity_m2_s(
        [Jump(rate_hz=1e9, length_A=lam, multiplicity=8)], correlation_factor=f, site_fraction=1e-3
    )
    assert tracer == pytest.approx(f * 1e-3 * 8 * 1e9 * (lam * 1e-10) ** 2 / 6)

    temps = [800, 900, 1000, 1150, 1300]
    rng = np.random.default_rng(4)
    md = [d_vac(t) * math.exp(rng.normal(0, 0.08)) for t in temps]
    fit = fit_arrhenius(temps, md, [0.08 * x for x in md])
    good = compare_to_prediction(
        fit,
        temps,
        [d_vac(t) for t in temps],
        [0.1] * len(temps),
        predicted_activation_eV=em,
        predicted_activation_sigma_eV=0.03,
    )
    assert good.consistent, good.problems
    wrong = compare_to_prediction(
        fit,
        temps,
        [d_vac(t) * math.exp(-0.25 / (KB_EV_PER_K * t)) for t in temps],
        [0.1] * len(temps),
        predicted_activation_eV=em + 0.25,
        predicted_activation_sigma_eV=0.03,
    )
    assert not wrong.consistent
    extrapolated = compare_to_prediction(fit, [400], [d_vac(400)], [0.1])
    assert any("extrapolated" in p for p in extrapolated.problems)


def test_emt_md_driver_and_solid_is_vibrational():
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    settings = DiffusionMDSettings(
        timestep_fs=2.0,
        equilibration_steps=100,
        production_steps=800,
        sample_every=5,
        seed=1,
        max_temperature_deviation=0.3,
    )
    cold = run_diffusion_md(atoms, EMT, 300.0, settings)
    assert cold.positions_A.shape[1] == len(atoms)
    assert cold.frame_interval_fs == 10.0
    res = analyze_diffusion(
        cold.positions_A,
        cold.cells_A,
        cold.frame_interval_fs,
        {"Cu": list(range(len(atoms)))},
        masses=cold.masses,
    )
    assert not res.estimates["Cu"].diffusive
    assert res.max_fractional_step < 0.25


class _GeometryMoments(EMT):
    """EMT that, like a magnetic HydraGNN calculator, would sign moments from each frame's
    geometry; records the per-site moments of every evaluation."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def starting_moments(self, atoms):
        if "initial_magmoms" in atoms.arrays:
            return atoms.get_initial_magnetic_moments()
        m = np.sign(np.sin(atoms.positions[:, 0] * 7.0)) + 0.5
        return np.stack([np.zeros_like(m), np.zeros_like(m), m], axis=1)

    def calculate(self, atoms=None, properties=("energy",), system_changes=None):
        self.seen.append(self.starting_moments(atoms)[:, 2].copy())
        super().calculate(atoms, properties, system_changes or ["positions"])


def test_md_keeps_each_atoms_starting_moment():
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    calc = _GeometryMoments()
    settings = DiffusionMDSettings(
        equilibration_steps=20,
        production_steps=20,
        sample_every=5,
        seed=1,
        max_temperature_deviation=10.0,
        max_equilibration_extensions=0,
    )
    run_diffusion_md(atoms, lambda: calc, 3000.0, settings)
    expected = np.sign(np.sin(atoms.positions[:, 0] * 7.0)) + 0.5
    assert len(calc.seen) > 20 and all(np.array_equal(m, expected) for m in calc.seen)
    assert "initial_magmoms" not in atoms.arrays


def test_equilibration_reaches_target_or_is_extended_and_reported():
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    good = run_diffusion_md(
        atoms,
        EMT,
        600.0,
        DiffusionMDSettings(equilibration_steps=400, production_steps=50, seed=2),
    )
    assert good.equilibration_steps_run == 400
    assert abs(good.equilibration_temperature_K - 600.0) <= 60.0
    assert not any("equilibration" in p for p in good.problems)
    # A weak thermostat over a few steps cannot absorb equipartition: the crystal stays cold,
    # equilibration is repeated, and the miss is reported.
    weak = run_diffusion_md(
        atoms,
        EMT,
        600.0,
        DiffusionMDSettings(
            equilibration_steps=40,
            equilibration_friction_inv_ps=0.01,
            max_equilibration_extensions=2,
            max_temperature_deviation=0.05,
            production_steps=10,
            seed=2,
        ),
    )
    assert weak.equilibration_steps_run == 120
    assert weak.equilibration_temperature_K < 0.95 * 600.0
    assert any("equilibration temperature" in p for p in weak.problems)


def test_nve_start_is_rescaled_to_the_target_total_energy():
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    atoms.rattle(0.05, seed=3)
    atoms.calc = EMT()
    MaxwellBoltzmannDistribution(atoms, temperature_K=500.0, rng=np.random.default_rng(0))
    target = atoms.get_total_energy() + 0.05
    _match_total_energy(atoms, target)
    assert atoms.get_total_energy() == pytest.approx(target, abs=1e-9)
    # Not reachable with nonnegative kinetic energy: left unchanged.
    before = atoms.get_velocities().copy()
    _match_total_energy(atoms, atoms.get_potential_energy() - 1.0)
    np.testing.assert_array_equal(atoms.get_velocities(), before)


# Temperatures whose MD missed its target, or whose frames cannot be unwrapped, stay out
# of the Arrhenius fit and are listed as excluded.


def _gating_analysis(t: float, max_step: float = 0.05) -> DiffusionAnalysis:
    d = 1e-9 * math.exp(-0.5 / (8.617e-5 * t))
    est = DiffusionEstimate(
        group="all",
        n_atoms=2,
        diffusivity_m2_s=d,
        stderr_m2_s=0.05 * d,
        loglog_slope=1.0,
        msd_at_window_end_A2=10.0,
        fit_window_fs=(1.0, 2.0),
        n_blocks=4,
        block_diffusivities_m2_s=[d] * 4,
        diffusive=True,
    )
    return DiffusionAnalysis(
        timestep_fs=1.0,
        n_frames=10,
        max_fractional_step=max_step,
        dimension=3,
        estimates={"all": est},
        converged=True,
    )


def test_md_and_unwrapping_failures_are_excluded_from_the_fit(monkeypatch):
    temps = [800.0, 1000.0, 1200.0, 1400.0, 1600.0]
    off_target, coarse = 1000.0, 1400.0

    def fake_md(atoms, factory, t, settings=None):
        return md.DiffusionTrajectory(
            target_temperature_K=t,
            mean_temperature_K=t,
            frame_interval_fs=1.0,
            positions_A=np.zeros((10, 2, 3)),
            cells_A=np.zeros((10, 3, 3)),
            masses=[1.0, 1.0],
            settings=md.DiffusionMDSettings(),
            problems=["mean production temperature off target"] if t == off_target else [],
        )

    calls = iter(temps)
    monkeypatch.setattr(md, "run_diffusion_md", fake_md)
    monkeypatch.setattr(
        md,
        "analyze_diffusion",
        lambda *a, **k: (lambda t: _gating_analysis(t, 0.5 if t == coarse else 0.05))(next(calls)),
    )
    series = md.diffusion_series(bulk("Cu"), None, temps, {"all": [0, 1]})
    assert series.excluded["all"] == [off_target, coarse]
    assert series.md_problems["1000"] and not series.md_problems["800"]
    assert series.arrhenius["all"].temperatures_K == [800.0, 1200.0, 1600.0]
    assert abs(series.arrhenius["all"].activation_energy_eV - 0.5) < 1e-3
