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

"""Phonons: finite-difference force constants, modes, harmonic thermo, QHA and TST bridge."""

from __future__ import annotations

import math

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from matsim_agents.science.kinetics.contracts import BarrierEvidence, TransitionEvent
from matsim_agents.science.kinetics.harmonic_tst import vibrational_free_energy_eV
from matsim_agents.science.kinetics.rates import KB_EV_PER_K
from matsim_agents.science.phonons.force_constants import (
    DisplacementSettings,
    ase_forces_fn,
    compute_force_constants,
    displacement_count,
    plan_force_constants,
)
from matsim_agents.science.phonons.modes import (
    HZ_PER_SQRT_EIGENVALUE,
    THZ,
    StationaryKind,
    analyze_modes,
    density_of_states,
)
from matsim_agents.science.phonons.qha import QHAInput, VolumePoint, quasi_harmonic
from matsim_agents.science.phonons.thermo import (
    classical_free_energy_eV,
    formation_free_energy_eV,
    harmonic_thermo,
)
from matsim_agents.science.phonons.transition import (
    ModePairError,
    computed_event_rates,
    computed_tst_rate,
    transition_modes,
)


def spring_hessian(atoms, k=2.0, cutoff=3.0):
    """ASR-satisfying, symmetric Hessian of nearest-neighbour central springs."""
    n = len(atoms)
    phi = np.zeros((n, 3, n, 3))
    from ase.neighborlist import neighbor_list

    i_list, j_list, d_list = neighbor_list("ijD", atoms, cutoff)
    for i, j, d in zip(i_list, j_list, d_list, strict=True):
        u = d / np.linalg.norm(d)
        block = k * np.outer(u, u)
        phi[i, :, j, :] -= block
        phi[i, :, i, :] += block
    return phi.reshape(3 * n, 3 * n)


def linear_forces(atoms0, phi, calls=None):
    x0 = atoms0.get_positions().ravel()

    def forces(atoms):
        if calls is not None:
            calls.append(1)
        return -(phi @ (atoms.get_positions().ravel() - x0)).reshape(-1, 3), True

    return forces


def exact_freqs(phi, masses, drop_zero=3):
    m = np.repeat(masses, 3)
    lam = np.linalg.eigvalsh(phi / np.sqrt(np.outer(m, m)))
    return np.sort(np.sqrt(np.abs(lam[drop_zero:])) * HZ_PER_SQRT_EIGENVALUE)


@pytest.fixture
def cu():
    return bulk("Cu", "fcc", a=3.6, cubic=True)


def test_recovers_exact_force_constants_and_frequencies(cu):
    phi = spring_hessian(cu)
    calls = []
    fc = compute_force_constants(cu, linear_forces(cu, phi, calls))
    assert np.allclose(fc.array(), phi, atol=1e-8)
    assert fc.converged and fc.full_system and fc.acoustic_sum_rule_enforced
    assert fc.calculations == len(calls) == displacement_count(len(cu), fc.settings)
    modes = analyze_modes(fc)
    assert modes.translations_removed == 3
    assert modes.kind == StationaryKind.MINIMUM and modes.dynamically_stable
    expected = exact_freqs(phi, cu.get_masses())
    assert np.allclose(sorted(modes.real_frequencies_hz), expected, rtol=1e-6)


def test_emt_copper_is_dynamically_stable_with_physical_frequencies(cu):
    atoms = cu.repeat(2)
    fc = compute_force_constants(atoms, ase_forces_fn(EMT))
    modes = analyze_modes(fc)
    assert fc.converged, fc.problems
    assert modes.dynamically_stable
    assert len(modes.real_frequencies_hz) == 3 * len(atoms) - 3
    # Cu phonons extend to about 7 THz; EMT is close.
    assert 5 * THZ < max(modes.real_frequencies_hz) < 10 * THZ


def test_residual_force_and_anharmonic_spread_are_flagged(cu):
    phi = spring_hessian(cu)
    base = linear_forces(cu, phi)

    def shifted(atoms):
        f, ok = base(atoms)
        return f + 0.05, ok

    fc = compute_force_constants(cu, shifted)
    assert not fc.converged and any("residual force" in p for p in fc.problems)

    x0 = cu.get_positions().ravel()

    def cubic(atoms):
        u = atoms.get_positions().ravel() - x0
        return (-(phi @ u) - 50.0 * np.sign(u) * u**2).reshape(-1, 3), True

    cfg = DisplacementSettings(displacements_A=[0.005, 0.05])
    fc2 = compute_force_constants(cu, cubic, cfg)
    assert fc2.convergence["max_amplitude_spread"] > fc2.settings.max_amplitude_spread
    assert any("anharmonic" in p for p in fc2.problems)


def test_local_hessian_has_no_translations_and_is_labelled(cu):
    phi = spring_hessian(cu)
    cfg = DisplacementSettings(active_atoms=[0, 1])
    fc = compute_force_constants(cu, linear_forces(cu, phi), cfg)
    assert not fc.full_system and not fc.acoustic_sum_rule_enforced
    assert fc.array().shape == (6, 6)
    modes = analyze_modes(fc)
    assert modes.translations_removed == 0 and len(modes.real_frequencies_hz) == 6
    assert any("Local Hessian" in s for s in modes.limitations)
    with pytest.raises(ValueError):
        DisplacementSettings(active_atoms=[0, 0])


def _saddle_from(phi, masses):
    """A Hessian with exactly one negative curvature, built from the true one."""
    m = np.repeat(masses, 3)
    dyn = phi / np.sqrt(np.outer(m, m))
    lam, vec = np.linalg.eigh(dyn)
    k = 3  # first non-translational mode
    lam = lam.copy()
    lam[k] = -abs(lam[k])
    dyn_s = (vec * lam) @ vec.T
    return dyn_s * np.sqrt(np.outer(m, m))


def test_saddle_classification_and_transition_bridge(cu):
    phi = spring_hessian(cu)
    fc_min = compute_force_constants(cu, linear_forces(cu, phi))
    phi_s = _saddle_from(phi, cu.get_masses())
    fc_sad = compute_force_constants(cu, linear_forces(cu, phi_s))
    m_min, m_sad = analyze_modes(fc_min), analyze_modes(fc_sad)
    assert m_sad.kind == StationaryKind.SADDLE and m_sad.n_imaginary == 1
    assert not m_sad.dynamically_stable and m_sad.imaginary_frequencies_hz[0] < 0
    nu_min, nu_sad = transition_modes(m_min, m_sad, minimum_fc=fc_min, saddle_fc=fc_sad)
    assert len(nu_sad) == len(nu_min) - 1
    rate = computed_tst_rate(0.5, m_min, m_sad, 600.0)
    assert rate.rate_per_s > 0 and rate.vineyard_prefactor_hz > 0
    with pytest.raises(ModePairError):
        transition_modes(m_sad, m_min)
    flagged = m_sad.model_copy(update={"problems": ["a force calculation did not converge"]})
    with pytest.raises(ModePairError, match="saddle mode analysis has problems"):
        transition_modes(m_min, flagged)
    with pytest.raises(ModePairError, match="did not converge"):
        computed_tst_rate(0.5, m_min, flagged, 600.0)

    event = TransitionEvent(
        transition_id="t1",
        source_id="a",
        target_id="b",
        mechanism="vacancy_hop",
        moving_atom_ids=(0,),
        attempt_frequency_hz=1e13,
        qualification="unqualified",
        evidence=BarrierEvidence(
            method_id="fixture",
            neb_state="converged_unqualified",
            forward_barrier_eV=0.5,
            reverse_barrier_eV=0.5,
            n_images=5,
            synthetic=True,
        ),
    )
    rates = computed_event_rates(event, m_min, m_sad, [500.0, 1000.0], require="exploratory")
    assert rates[1][0].rate_per_s > rates[0][0].rate_per_s
    assert any("replaced" in a for a in rates[0][0].assumptions)
    assert any("Gamma-point" in a for a in rates[0][0].assumptions)
    with pytest.raises(Exception, match="not qualified"):
        computed_event_rates(event, m_min, m_sad, [500.0])


def test_harmonic_thermo_limits():
    f = [3e12, 5e12, 7e12]
    t0 = harmonic_thermo(f, 0.0)
    assert t0.free_energy_eV == pytest.approx(t0.zero_point_energy_eV)
    hot = harmonic_thermo(f, 5000.0)
    assert hot.heat_capacity_eV_K == pytest.approx(3 * KB_EV_PER_K, rel=1e-3)
    assert hot.free_energy_eV == pytest.approx(classical_free_energy_eV(f, 5000.0), abs=2e-3)
    assert hot.free_energy_eV == pytest.approx(vibrational_free_energy_eV(f, 5000.0))
    mid = harmonic_thermo(f, 300.0)
    assert mid.entropy_eV_K == pytest.approx((mid.internal_energy_eV - mid.free_energy_eV) / 300.0)
    with pytest.raises(ValueError):
        harmonic_thermo([-1e12, 2e12], 300.0)


def test_formation_free_energy_scales_bulk_reference():
    # A 64-site host and a vacancy (63 atoms), translations removed from both.
    perfect = [5e12] * (3 * 64 - 3)
    defect = [4.8e12] * (3 * 63 - 3)  # softer modes: positive formation entropy
    df, ds = formation_free_energy_eV(
        defect, perfect, 1000.0, n_defect_atoms=63, n_perfect_atoms=64
    )
    assert ds > 0 and df < 0
    same, s0 = formation_free_energy_eV(
        perfect, perfect, 1000.0, n_defect_atoms=64, n_perfect_atoms=64
    )
    assert same == pytest.approx(0.0) and s0 == pytest.approx(0.0)


def _qha_input(gamma):
    v0, b0_ev, bp, n = 16.0, 1.0, 4.0, 1  # 1 eV/A^3 is about 160 GPa
    pts = []
    for v in np.linspace(0.94 * v0, 1.08 * v0, 9):
        eta = (v0 / v) ** (2 / 3) - 1  # third-order Birch-Murnaghan static energy
        e = 9 * v0 * b0_ev / 16 * (eta**3 * bp + eta**2 * (6 - 4 * (v0 / v) ** (2 / 3)))
        nu = 6e12 * (v0 / v) ** gamma
        pts.append(VolumePoint(volume_A3=v, static_energy_eV=e, frequencies_hz=[nu] * 3))
    return QHAInput(n_atoms=n, volumes=pts), v0, b0_ev


def test_qha_without_volume_dependence_has_no_expansion():
    inp, v0, b0 = _qha_input(gamma=0.0)
    res = quasi_harmonic(inp, [0.0, 300.0, 600.0, 900.0])
    for p in res.points:
        assert p.volume_A3 == pytest.approx(v0, rel=1e-3)
        assert p.bulk_modulus_GPa == pytest.approx(b0 * 160.21766, rel=0.05)
    assert all(abs(p.thermal_expansion_per_K) < 1e-7 for p in res.points[1:-1])


def test_qha_positive_gruneisen_expands_and_softens():
    inp, v0, _ = _qha_input(gamma=1.8)
    res = quasi_harmonic(inp, [0.0, 300.0, 600.0, 900.0, 1200.0])
    vols = [p.volume_A3 for p in res.points]
    assert vols[0] > v0  # zero-point expansion
    assert all(b > a for a, b in zip(vols, vols[1:], strict=False))
    inner = res.points[1:-1]
    assert all(p.thermal_expansion_per_K > 0 for p in inner)
    assert all(p.heat_capacity_p_eV_K > p.heat_capacity_v_eV_K for p in inner)
    assert res.points[-1].bulk_modulus_GPa < res.points[0].bulk_modulus_GPa


def test_qha_thermal_expansion_is_taken_at_each_temperature_on_an_uneven_grid():
    inp, _, _ = _qha_input(gamma=1.8)
    reference = quasi_harmonic(inp, [0.0, 95.0, 100.0, 105.0, 600.0]).points[2]
    uneven = quasi_harmonic(inp, [0.0, 80.0, 100.0, 160.0, 600.0]).points
    volumes = {p.temperature_K: p.volume_A3 for p in uneven}
    secant = (math.log(volumes[160.0]) - math.log(volumes[80.0])) / 80.0
    alpha = uneven[2].thermal_expansion_per_K
    # alpha rises steeply here: the neighbours' secant (centred on 120 K) is 17% high.
    assert abs(secant / reference.thermal_expansion_per_K - 1) > 0.15
    assert alpha == pytest.approx(reference.thermal_expansion_per_K, rel=0.05)


def test_qha_requires_enough_volumes():
    inp, _, _ = _qha_input(0.0)
    with pytest.raises(ValueError):
        QHAInput(n_atoms=1, volumes=inp.volumes[:4])


def test_plan_and_dos(cu):
    plan = plan_force_constants(cu, node_hours_per_calculation=0.1, remaining_node_hours=1.0)
    assert plan["calculations"] == 1 + 6 * 4 and plan["status"] == "RESOURCE_BLOCKED"
    grid = np.linspace(0, 10, 2001)
    dos = density_of_states([2e12, 5e12], grid, 0.1)
    assert np.trapezoid(dos, grid) == pytest.approx(2.0, rel=1e-3)
    assert math.isfinite(dos.max())
