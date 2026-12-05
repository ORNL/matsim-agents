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

"""General cluster expansion: enumeration, fitting and Monte Carlo against analytic truth."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from ase.neighborlist import neighbor_list

from matsim_agents.core.site_moments import without_default_moments
from matsim_agents.science.alloy_thermo.cluster_expansion import (
    ClusterExpansionHamiltonian,
    ClusterExpansionModel,
    ClusterLattice,
    ClusterSpace,
    fit_cluster_expansion,
    point_functions,
    random_occupations,
)
from matsim_agents.science.alloy_thermo.monte_carlo import MCSettings, run_monte_carlo

A = 2.87


def supercell(repeat: int = 4):
    return without_default_moments(bulk("Fe", "bcc", a=A, cubic=True)).repeat(repeat)


def elements(species):
    return ("Fe", "Cr", "W")[: len(species)]


def test_point_functions_are_orthonormal():
    for k in (2, 3, 4):
        phi = point_functions(k)
        gram = phi @ phi.T / k
        assert np.allclose(gram, np.eye(k - 1))
        assert np.allclose(phi.mean(axis=1), 0)


def test_bcc_cluster_counts_match_geometry():
    sp = ClusterSpace(
        species=("A", "B"),
        lattice_parameter_A=A,
        pair_shells=4,
        triplet_shells=2,
        quadruplet_shells=2,
    )
    lat = ClusterLattice(sp, supercell())
    per_site = {(o.size, o.shells): o.clusters_per_site for o in lat.orbits}
    assert per_site[(1, ())] == 1
    # Pairs per site = coordination / 2: 8, 6, 12, 24 -> 4, 3, 6, 12 bonds per site; the
    # orbit report counts site incidences (bonds * 2 / N * ... = coordination).
    assert [per_site[(2, (s,))] for s in range(4)] == [8, 6, 12, 24]
    assert (3, (0, 0, 1)) in per_site
    assert all(o.n_clusters > 0 for o in lat.orbits)


def test_supercell_too_small_is_refused():
    sp = ClusterSpace(species=("A", "B"), lattice_parameter_A=A, pair_shells=4)
    with pytest.raises(ValueError, match="too small"):
        ClusterLattice(sp, supercell(3))


def analytic_binary_energy(atoms, index, j1, j2, j3, field):
    """Independent ground truth: spin Hamiltonian from raw neighbour lists (phi = +1 / -1)."""
    spin = np.where(index == 0, 1.0, -1.0)
    i, j, d = neighbor_list("ijd", atoms, 1.2 * A)
    near = d < 1.05 * A * np.sqrt(3) / 2
    e = j1 * 0.5 * np.sum(spin[i[near]] * spin[j[near]])
    e += j2 * 0.5 * np.sum(spin[i[~near]] * spin[j[~near]])
    nbr = [j[(i == s) & near] for s in range(len(atoms))]
    nn_set = {(a, b) for a, b in zip(i[near], j[near], strict=True)}
    far = {(a, b) for a, b in zip(i[~near], j[~near], strict=True)}
    triple = 0.0
    for a in range(len(atoms)):
        for x in nbr[a]:
            for y in nbr[a]:
                if x < y and (x, y) not in nn_set and (x, y) in far:
                    triple += spin[a] * spin[x] * spin[y]
    # Each (0,0,1) triplet has exactly one apex with both legs nearest-neighbour.
    return e + j3 * triple + field * spin.sum()


def test_recovers_known_pair_triplet_hamiltonian_from_analytic_energies():
    atoms = supercell()
    sp = ClusterSpace(species=("A", "B"), lattice_parameter_A=A, pair_shells=3, triplet_shells=2)
    lat = ClusterLattice(sp, atoms)
    j1, j2, j3, h = 0.030, -0.012, 0.008, 0.002
    occ = random_occupations(lat.n_sites, [0.5, 0.5], 120, seed=3, composition_spread=0.2)
    energies = [analytic_binary_energy(atoms, o, j1, j2, j3, h) for o in occ]
    fit = fit_cluster_expansion(lat, occ, energies, method="ridge", seed=0)
    assert fit.cv_rmse_meV_atom < 1e-3
    assert fit.train_rmse_meV_atom < 1e-3
    by = {(e["size"], tuple(e["shells"])): e["eci_eV"] for e in fit.model.nonzero_ecis()}
    assert by[(2, (0,))] == pytest.approx(j1, abs=1e-5)
    assert by[(2, (1,))] == pytest.approx(j2, abs=1e-5)
    assert by[(1, ())] == pytest.approx(h, abs=1e-5)
    assert by[(3, (0, 0, 1))] == pytest.approx(j3, abs=1e-5)
    assert by[(2, (2,))] == pytest.approx(0.0, abs=1e-5)
    # Prediction on an unseen configuration.
    test = random_occupations(lat.n_sites, [0.4, 0.6], 1, seed=99)[0]
    truth = analytic_binary_energy(atoms, test, j1, j2, j3, h)
    assert fit.model.energy_of_index(test, lat) == pytest.approx(truth, abs=1e-3)


def test_lasso_finds_sparse_ground_truth_and_noisy_cv_is_honest():
    atoms = supercell()
    sp = ClusterSpace(species=("A", "B"), lattice_parameter_A=A, pair_shells=3, triplet_shells=2)
    lat = ClusterLattice(sp, atoms)
    occ = random_occupations(lat.n_sites, [0.5, 0.5], 150, seed=4, composition_spread=0.2)
    clean = np.array([analytic_binary_energy(atoms, o, 0.03, 0.0, 0.0, 0.0) for o in occ])
    rng = np.random.default_rng(0)
    noise_meV_atom = 2.0
    noisy = clean + rng.normal(0, noise_meV_atom * 1e-3 * lat.n_sites, len(clean))
    fit = fit_cluster_expansion(lat, occ, noisy, method="lasso", seed=0)
    by = {(e["size"], tuple(e["shells"])): e["eci_eV"] for e in fit.model.nonzero_ecis(1e-9)}
    assert by[(2, (0,))] == pytest.approx(0.03, abs=3e-3)
    assert fit.n_nonzero < fit.n_parameters
    # The CV error must reflect the injected noise, not be near zero.
    assert 0.5 * noise_meV_atom < fit.cv_rmse_meV_atom < 2.0 * noise_meV_atom
    assert fit.status == "exploratory"


def test_ternary_recovery_and_delta_consistency():
    atoms = supercell()
    sp = ClusterSpace(
        species=("A", "B", "C"), lattice_parameter_A=A, pair_shells=2, triplet_shells=1
    )
    lat = ClusterLattice(sp, atoms)
    n_cols = len(lat.columns())
    rng = np.random.default_rng(5)
    eci = rng.normal(0, 0.01, n_cols)
    truth = ClusterExpansionModel(
        space=sp, intercept_eV_atom=-4.0, eci_eV=eci.tolist(), orbits=lat.orbits
    )
    ham = ClusterExpansionHamiltonian(truth, atoms)
    occ = random_occupations(lat.n_sites, [0.4, 0.35, 0.25], 90, seed=6, composition_spread=0.15)
    energies = [ham.total(o) for o in occ]
    # Table-based total must agree with the correlation-sum definition.
    assert energies[0] == pytest.approx(truth.energy_of_index(occ[0], lat), abs=1e-9)
    fit = fit_cluster_expansion(lat, occ, energies, method="ridge", seed=0)
    assert fit.cv_rmse_meV_atom < 1e-2
    assert np.allclose(fit.model.eci_eV, eci, atol=2e-4)
    # Incremental deltas equal total-energy differences for swaps and flips.
    index = occ[0].copy()
    for _ in range(60):
        i, j = rng.integers(lat.n_sites, size=2)
        e0 = ham.total(index)
        delta = ham.delta_swap(index, int(i), int(j))
        trial = index.copy()
        trial[i], trial[j] = trial[j], trial[i]
        assert delta == pytest.approx(ham.total(trial) - e0, abs=1e-10)
        new = int(rng.integers(3))
        flipped = index.copy()
        flipped[i] = new
        assert ham.delta_flip(index, int(i), new) == pytest.approx(
            ham.total(flipped) - e0, abs=1e-10
        )


def test_monte_carlo_orders_below_and_disorders_above_critical_temperature():
    atoms = supercell()
    sp = ClusterSpace(species=("A", "B"), lattice_parameter_A=A, pair_shells=2)
    lat = ClusterLattice(sp, atoms)
    # sigma_i sigma_j with J > 0 on nearest neighbours favours unlike pairs (B2); the
    # nearest-neighbour bcc Ising Tc is about 6.3 J / kB = 1.5e3 K for J = 0.02 eV.
    cols = lat.columns()
    eci = np.zeros(len(cols))
    for p, (o, _d) in enumerate(cols):
        if lat.orbits[o].size == 2 and lat.orbits[o].shells == (0,):
            eci[p] = 0.02
    model = ClusterExpansionModel(
        space=sp, intercept_eV_atom=0.0, eci_eV=eci.tolist(), orbits=lat.orbits
    )
    ham = ClusterExpansionHamiltonian(model, atoms)
    start = atoms.copy()
    symbols = np.array(["Fe", "Cr"] * (len(atoms) // 2))
    np.random.default_rng(0).shuffle(symbols)
    start.set_chemical_symbols(symbols.tolist())
    species = ("Fe", "Cr")
    settings = MCSettings(
        temperatures_K=[6000.0, 3000.0, 1500.0, 700.0, 300.0],
        equilibration_sweeps=150,
        production_sweeps=150,
        seed=1,
    )
    result = run_monte_carlo(start, ham, settings, species, lattice_parameter_A=A)
    alpha1 = {t.temperature_K: t.sro_alpha_first[0][1] for t in result.temperatures}
    energy = {t.temperature_K: t.energy_mean_eV_atom for t in result.temperatures}
    assert alpha1[6000.0] > -0.3  # disordered: weak SRO
    assert alpha1[300.0] < -0.8  # B2 order: nearly all nearest neighbours unlike
    assert energy[300.0] < energy[6000.0]
    # Ground state energy per atom: 4 nn bonds per atom, all unlike.
    assert energy[300.0] == pytest.approx(-4 * 0.02, abs=0.01)
    assert not any("drifted" in p for p in result.problems)


def test_quadruplet_shells_cannot_exceed_triplet_shells():
    with pytest.raises(ValueError, match="must not exceed triplet_shells"):
        ClusterSpace(
            species=("A", "B"), lattice_parameter_A=A, triplet_shells=1, quadruplet_shells=2
        )


def test_orbits_do_not_depend_on_supercell_size_and_wrapped_triangles_are_refused():
    sp = ClusterSpace(species=("A", "B"), lattice_parameter_A=A, pair_shells=2, triplet_shells=2)
    # 3 repeats would wrap sites 0, a, 2a into a spurious (1, 1, 1) triangle.
    with pytest.raises(ValueError, match="triplets"):
        ClusterLattice(sp, supercell(3))
    per_site = []
    for repeat in (4, 5):
        lat = ClusterLattice(sp, supercell(repeat))
        per_site.append({(o.size, o.shells): o.clusters_per_site for o in lat.orbits})
    assert per_site[0] == per_site[1]
    assert (3, (1, 1, 1)) not in per_site[0]


def test_ternary_apex_and_base_triplet_terms_are_distinct_and_recovered():
    from matsim_agents.science.alloy_thermo.cluster_expansion import orbit_decorations

    # 8 assignments of 2 functions to 3 vertices; only the base swap preserves the geometry.
    assert len(orbit_decorations(3, (0, 0, 1), 3)) == 6
    atoms = supercell()
    sp = ClusterSpace(
        species=("A", "B", "C"), lattice_parameter_A=A, pair_shells=2, triplet_shells=2
    )
    lat = ClusterLattice(sp, atoms)
    rng = np.random.default_rng(11)
    eci = rng.normal(0, 0.01, len(lat.columns()))
    truth = ClusterExpansionModel(
        space=sp, intercept_eV_atom=-3.0, eci_eV=eci.tolist(), orbits=lat.orbits
    )
    ham = ClusterExpansionHamiltonian(truth, atoms)
    occ = random_occupations(lat.n_sites, [0.4, 0.35, 0.25], 160, seed=8, composition_spread=0.15)
    fit = fit_cluster_expansion(lat, occ, [ham.total(o) for o in occ], method="ridge", seed=0)
    assert fit.cv_rmse_meV_atom < 1e-2
    assert np.allclose(fit.model.eci_eV, eci, atol=5e-4)
    assert not fit.problems


def test_cv_alphas_keep_distinct_keys_and_selected_alpha_matches_reported_error():
    atoms = supercell()
    sp = ClusterSpace(species=("A", "B"), lattice_parameter_A=A, pair_shells=2)
    lat = ClusterLattice(sp, atoms)
    occ = random_occupations(lat.n_sites, [0.5, 0.5], 30, seed=1, composition_spread=0.2)
    energies = [analytic_binary_energy(atoms, o, 0.03, 0.0, 0.0, 0.0) for o in occ]
    alphas = [1.0001e-6, 1.0004e-6, 1e-3]
    fit = fit_cluster_expansion(lat, occ, energies, alphas=alphas, seed=0)
    assert len(fit.cv_by_alpha) == 3
    assert fit.alpha in alphas
    assert fit.cv_rmse_meV_atom == pytest.approx(fit.cv_by_alpha[repr(fit.alpha)])
    assert fit.cv_rmse_meV_atom == pytest.approx(min(fit.cv_by_alpha.values()))


def test_random_occupations_survive_all_fractions_clipping_to_zero():
    occ = random_occupations(16, [0.25] * 4, 400, seed=2, composition_spread=0.49)
    assert occ.shape == (400, 16)
    assert occ.min() >= 0 and occ.max() <= 3
