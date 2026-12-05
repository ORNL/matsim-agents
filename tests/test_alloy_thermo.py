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

"""Alloy configurational thermodynamics: pair cluster expansion and lattice Monte Carlo."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from ase.build import bulk

from matsim_agents.core.site_moments import without_default_moments
from matsim_agents.science.alloy_thermo.hamiltonians import (
    CalculatorHamiltonian,
    PairHamiltonian,
    PairModel,
    fit_pair_model,
    species_index,
)
from matsim_agents.science.alloy_thermo.monte_carlo import (
    MCSettings,
    mc_energy_evaluations,
    run_monte_carlo,
)
from matsim_agents.science.kinetics.rates import KB_EV_PER_K
from matsim_agents.science.structures.alloys import shell_topology

A = 2.87
SPECIES = ("A", "B")
ELEMENTS = {"A": "Fe", "B": "Cr"}  # ASE needs real symbols; the model only sees labels


def lattice(repeat: int):
    return without_default_moments(bulk("Fe", "bcc", a=A, cubic=True)).repeat(repeat)


def binary_model(w1: float, w2: float = 0.0, mu_b: float = 0.0) -> PairModel:
    return PairModel(
        species=("Fe", "Cr"),
        lattice_parameter_A=A,
        e0_eV=-4.0,
        point_eV=[0.0, mu_b],
        pair_eV=[[[0, w1], [w1, 0]], [[0, w2], [w2, 0]]],
    )


def random_occupation(atoms, fractions, rng, species=("Fe", "Cr")):
    out = atoms.copy()
    counts = np.round(np.asarray(fractions) * len(out)).astype(int)
    counts[-1] = len(out) - counts[:-1].sum()
    symbols = np.repeat(species, counts)
    rng.shuffle(symbols)
    out.set_chemical_symbols(symbols.tolist())
    return out


def test_local_deltas_match_total_energy_differences():
    rng = np.random.default_rng(1)
    atoms = random_occupation(lattice(4), [0.4, 0.35, 0.25], rng, ("Fe", "Cr", "W"))
    w = rng.normal(0, 0.05, (2, 3, 3))
    w = (w + w.transpose(0, 2, 1)) / 2
    for s in range(2):
        np.fill_diagonal(w[s], 0.0)
    model = PairModel(
        species=("Fe", "Cr", "W"),
        lattice_parameter_A=A,
        e0_eV=-3.0,
        point_eV=[0.0, 0.3, -0.2],
        pair_eV=w.tolist(),
    )
    topo = shell_topology(atoms, A)
    ham = PairHamiltonian(model, topo)
    index = species_index(atoms, model.species)
    assert ham.total(index) == pytest.approx(model.predict(atoms))
    for _ in range(50):
        i, j = rng.integers(len(index), size=2)
        e0 = ham.total(index)
        d = ham.delta_swap(index, int(i), int(j))
        index[i], index[j] = index[j], index[i]
        assert ham.total(index) - e0 == pytest.approx(d, abs=1e-10)
        new = int(rng.integers(3))
        e0 = ham.total(index)
        d = ham.delta_flip(index, int(i), new)
        index[i] = new
        assert ham.total(index) - e0 == pytest.approx(d, abs=1e-10)


def test_fit_recovers_effective_pair_interactions_and_flags_fixed_composition():
    rng = np.random.default_rng(2)
    truth = binary_model(-0.025, 0.008, mu_b=0.15)
    structures = [random_occupation(lattice(3), [1 - c, c], rng) for c in rng.uniform(0.1, 0.9, 40)]
    energies = [truth.predict(s) + rng.normal(0, 1e-4) * len(s) for s in structures]
    fit = fit_pair_model(structures, energies, ("Fe", "Cr"), A)
    assert fit.converged, fit.problems
    epi = fit.model.effective_pair_interactions_eV["Fe-Cr"]
    assert epi == pytest.approx([-0.025, 0.008], abs=1e-3)
    assert fit.model.point_eV[1] == pytest.approx(0.15, abs=5e-3)
    assert fit.loo_rms_meV_atom < 0.5

    fixed = [random_occupation(lattice(3), [0.5, 0.5], rng) for _ in range(30)]
    e_fixed = [truth.predict(s) for s in fixed]
    fit_fixed = fit_pair_model(fixed, e_fixed, ("Fe", "Cr"), A)
    assert not fit_fixed.compositions_varied
    assert any("one composition" in p for p in fit_fixed.problems)
    probe = random_occupation(lattice(3), [0.5, 0.5], rng)
    assert fit_fixed.model.predict(probe) == pytest.approx(truth.predict(probe), abs=1e-6)


def test_canonical_mc_reproduces_exact_enumeration():
    atoms = lattice(2)  # 16 sites, 8 + 8: C(16, 8) = 12870 configurations
    model = binary_model(-0.02, 0.006)
    topo = shell_topology(atoms, A)
    ham = PairHamiltonian(model, topo)
    temperature = 600.0
    beta = 1 / (KB_EV_PER_K * temperature)
    energies = []
    for chosen in itertools.combinations(range(16), 8):
        index = np.zeros(16, dtype=np.int64)
        index[list(chosen)] = 1
        energies.append(ham.total(index))
    e = np.asarray(energies)
    weights = np.exp(-beta * (e - e.min()))
    weights /= weights.sum()
    exact_mean = float(weights @ e) / 16
    exact_cv = float(weights @ (e - weights @ e) ** 2) * beta**2 / 16

    start = atoms.copy()
    start.set_chemical_symbols(["Fe"] * 8 + ["Cr"] * 8)
    settings = MCSettings(
        temperatures_K=[temperature],
        equilibration_sweeps=200,
        production_sweeps=6000,
        n_blocks=20,
        seed=3,
        measure_sro=False,
    )
    res = run_monte_carlo(start, ham, settings, ("Fe", "Cr"))
    t = res.temperatures[0]
    assert res.converged, res.problems
    assert abs(t.energy_mean_eV_atom - exact_mean) < 4 * t.energy_stderr_eV_atom + 1e-5
    # One run's fluctuation Cv scatters by ~15% (checked over 50 seeds: unbiased within 1 sigma).
    assert t.heat_capacity_kB_atom == pytest.approx(exact_cv, rel=0.3)


@pytest.mark.parametrize(("w1", "ordering"), [(-0.03, True), (0.03, False)])
def test_annealing_orders_or_clusters(w1, ordering):
    rng = np.random.default_rng(4)
    atoms = random_occupation(lattice(5), [0.5, 0.5], rng)
    topo = shell_topology(atoms, A)
    ham = PairHamiltonian(binary_model(w1), topo)
    settings = MCSettings(
        temperatures_K=[3000, 1200, 300], equilibration_sweeps=30, production_sweeps=40, seed=5
    )
    res = run_monte_carlo(atoms, ham, settings, ("Fe", "Cr"), topology=topo)
    hot, cold = res.temperatures[0], res.temperatures[-1]
    alpha_cold = cold.sro_alpha_first[0][1]
    assert abs(hot.sro_alpha_first[0][1]) < abs(alpha_cold)
    if ordering:
        assert alpha_cold < -0.8  # B2 order: unlike first neighbours
    else:
        assert alpha_cold > 0.3  # phase separation
    assert cold.energy_mean_eV_atom < hot.energy_mean_eV_atom
    assert all(t.energy_drift_eV < 1e-8 for t in res.temperatures)


def test_semigrand_ideal_solution_composition():
    rng = np.random.default_rng(6)
    atoms = random_occupation(lattice(4), [0.5, 0.5], rng)
    ham = PairHamiltonian(binary_model(0.0), shell_topology(atoms, A))
    temperature = 800.0
    dmu = KB_EV_PER_K * temperature * math.log(3.0)  # ideal: c_Cr = 3 / (1 + 3)
    settings = MCSettings(
        temperatures_K=[temperature],
        ensemble="semigrand",
        chemical_potentials_eV={"Fe": 0.0, "Cr": dmu},
        equilibration_sweeps=20,
        production_sweeps=200,
        seed=7,
        measure_sro=False,
    )
    res = run_monte_carlo(atoms, ham, settings, ("Fe", "Cr"))
    assert res.temperatures[0].composition["Cr"] == pytest.approx(0.75, abs=0.01)


def test_semigrand_heat_capacity_is_the_fixed_mu_energy_response():
    # Non-interacting sites with point energy equal to the chemical potential: every
    # occupation has the same weight, <E> does not depend on T, so d<E>/dT = 0 even though
    # the composition (and hence E) fluctuates.
    rng = np.random.default_rng(10)
    atoms = random_occupation(lattice(3), [0.5, 0.5], rng)
    mu_b = 0.3
    ham = PairHamiltonian(binary_model(0.0, mu_b=mu_b), shell_topology(atoms, A))
    settings = MCSettings(
        temperatures_K=[600.0],
        ensemble="semigrand",
        chemical_potentials_eV={"Fe": 0.0, "Cr": mu_b},
        equilibration_sweeps=5,
        production_sweeps=100,
        seed=11,
        measure_sro=False,
    )
    t = run_monte_carlo(atoms, ham, settings, ("Fe", "Cr")).temperatures[0]
    assert 0.3 < t.composition["Cr"] < 0.7
    assert t.heat_capacity_kB_atom == pytest.approx(0.0, abs=1e-9)


def test_calculator_hamiltonian_matches_pair_model_and_counts_failures():
    rng = np.random.default_rng(8)
    atoms = random_occupation(lattice(2), [0.5, 0.5], rng)
    model = binary_model(-0.02, 0.005)
    topo = shell_topology(atoms, A)
    settings = MCSettings(
        temperatures_K=[900],
        equilibration_sweeps=2,
        production_sweeps=8,
        n_blocks=4,
        seed=9,
        measure_sro=False,
    )
    fast = run_monte_carlo(atoms, PairHamiltonian(model, topo), settings, ("Fe", "Cr"))
    calc = CalculatorHamiltonian(atoms, ("Fe", "Cr"), lambda a: (model.predict(a, topo), True))
    slow = run_monte_carlo(atoms, calc, settings, ("Fe", "Cr"))
    assert slow.final_symbols == fast.final_symbols
    assert slow.temperatures[0].energy_mean_eV_atom == pytest.approx(
        fast.temperatures[0].energy_mean_eV_atom, abs=1e-10
    )
    assert calc.evaluations == mc_energy_evaluations(len(atoms), settings)

    calls = {"n": 0}

    def flaky(a):
        calls["n"] += 1
        return model.predict(a, topo), calls["n"] % 5 != 0

    res = run_monte_carlo(
        atoms, CalculatorHamiltonian(atoms, ("Fe", "Cr"), flaky), settings, ("Fe", "Cr")
    )
    assert res.temperatures[0].failed_evaluations > 0
    assert not res.converged


def test_settings_validation():
    with pytest.raises(ValueError):
        MCSettings(temperatures_K=[300], ensemble="semigrand")
    with pytest.raises(ValueError):
        MCSettings(temperatures_K=[-1.0])
    with pytest.raises(ValueError):
        MCSettings(temperatures_K=[300], production_sweeps=4, n_blocks=8)


def test_ideal_solution_entropy_is_a_limitation_not_a_convergence_problem(monkeypatch):
    from types import SimpleNamespace

    from matsim_agents.workflows.materials_properties import alloy_stage
    from matsim_agents.workflows.materials_properties.config import AlloyStage, MaterialSpec

    class MCStub:
        settings = SimpleNamespace(
            ensemble="canonical",
            model_dump=lambda mode: {"ensemble": "canonical"},
        )
        temperatures = [
            SimpleNamespace(
                temperature_K=300.0,
                composition={"Fe": 0.5, "Cr": 0.5},
                energy_mean_eV_atom=0.0,
                energy_stderr_eV_atom=0.0,
            ),
            SimpleNamespace(
                temperature_K=600.0,
                composition={"Fe": 0.5, "Cr": 0.5},
                energy_mean_eV_atom=0.0,
                energy_stderr_eV_atom=0.0,
            ),
        ]
        problems = []
        limitations = []
        converged = True

        def final_atoms(self, template):
            return template.copy()

        def model_dump(self, mode, exclude):
            return {"converged": True}

    model = binary_model(0.0).model_copy(update={"e0_eV": 0.0})
    fit = SimpleNamespace(
        model=model,
        model_dump=lambda mode: {"converged": True},
        converged=True,
        problems=[],
        limitations=[],
    )
    monkeypatch.setattr(alloy_stage, "fit_pair_model", lambda *args, **kwargs: fit)
    monkeypatch.setattr(alloy_stage, "run_monte_carlo", lambda *args, **kwargs: MCStub())
    calls = SimpleNamespace(energy=lambda atoms: (0.0, True))
    material = MaterialSpec(symbol="Fe", lattice="bcc", lattice_parameter_A=2.87)
    stage = AlloyStage(
        species=["Fe", "Cr"],
        training_compositions=[[1.0, 0.0], [0.0, 1.0]],
        mc_composition=[0.5, 0.5],
        mc_temperatures_K=[300.0, 600.0],
        structures_per_composition=1,
        training_supercell=(1, 1, 1),
        mc_supercell=(1, 1, 1),
    )

    result = alloy_stage.run_alloy(material, 2.87, stage, calls)

    assert result["converged"] is True
    assert result["problems"] == []
    assert all(
        entry["free_energy_method"] == "thermodynamic_integration"
        for entry in result["finite_temperature_entries"]
    )
    assert any("thermodynamic integration" in item for item in result["limitations"])
