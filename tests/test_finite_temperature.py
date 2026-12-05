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

"""Finite-temperature phase ranking contracts."""

from types import SimpleNamespace

import pytest
from pymatgen.core import Composition

from matsim_agents.science.thermodynamics.finite_temperature import (
    FiniteTemperatureEntry,
    finite_temperature_entries_from_mc,
    finite_temperature_hull,
    ideal_solution_configurational_entropy_eV_per_atom_K,
    rank_finite_temperature_phases,
)


def _entry(phase_id, static, entropy=0.0, frequencies=()):
    return FiniteTemperatureEntry(
        phase_id=phase_id,
        formula="Fe",
        method_signature="mlip:test",
        temperature_K=0.0,
        static_energy_eV_per_atom=static,
        n_atoms=1,
        vibrational_frequencies_hz=tuple(frequencies),
        configurational_entropy_eV_per_atom_K=entropy,
    )


def test_finite_temperature_ranking_is_method_consistent():
    entries = (
        _entry("A", -1.0),
        _entry("B", -0.9, entropy=5e-4),
    )
    ranking = rank_finite_temperature_phases(entries, (0.0, 300.0))

    assert ranking.method_signature == "mlip:test"
    assert ranking.ground_state_by_temperature[0] == pytest.approx((0.0, "A", -1.0), abs=1e-12)
    assert ranking.ground_state_by_temperature[1][1] == "B"
    assert ranking.free_energy_by_temperature


def test_finite_temperature_hull_returns_target_decomposition():
    entries = (
        _entry("A", -1.0),
        _entry("B", -0.9),
    )
    hull = finite_temperature_hull(entries, (0.0, 300.0), "Fe")
    assert hull.target_formula == "Fe"
    assert len(hull.points) == 2
    assert hull.points[0].target_free_energy_eV_per_atom == pytest.approx(-1.0)


def test_ideal_solution_and_mc_entries_are_generated():
    entropy = ideal_solution_configurational_entropy_eV_per_atom_K({"Fe": 0.5, "Cr": 0.5})
    assert entropy > 0
    mc = SimpleNamespace(
        temperatures=[
            SimpleNamespace(
                temperature_K=800.0,
                composition={"Fe": 0.5, "Cr": 0.5},
                energy_mean_eV_atom=-3.75,
            )
        ]
    )
    entries = finite_temperature_entries_from_mc(
        mc,
        phase_id="FeCr",
        formula="Fe0.5Cr0.5",
        method_signature="pair-model:test",
    )
    assert entries[0].temperature_K == 800.0
    assert entries[0].configurational_entropy_eV_per_atom_K == pytest.approx(entropy)
    assert (
        Composition(entries[0].formula).fractional_composition
        == Composition({"Fe": 0.5, "Cr": 0.5}).fractional_composition
    )
    assert entries[0].temperature_sampled


def test_mc_entries_keep_measured_composition_and_reject_wrong_formula():
    mc = SimpleNamespace(
        temperatures=[
            SimpleNamespace(
                temperature_K=300.0,
                composition={"Fe": 0.2, "Cr": 0.8},
                energy_mean_eV_atom=-3.0,
            )
        ]
    )
    entry = finite_temperature_entries_from_mc(
        mc,
        phase_id="semi-grand",
        method_signature="pair-model:test",
    )[0]
    assert (
        Composition(entry.formula).fractional_composition
        == Composition({"Fe": 0.2, "Cr": 0.8}).fractional_composition
    )
    with pytest.raises(ValueError, match="does not match the measured MC composition"):
        finite_temperature_entries_from_mc(
            mc,
            phase_id="semi-grand",
            formula="FeCr",
            method_signature="pair-model:test",
        )


def test_mc_samples_are_not_relabelled_at_other_temperatures():
    mc = SimpleNamespace(
        temperatures=[
            SimpleNamespace(
                temperature_K=300.0,
                composition={"Fe": 0.5, "Cr": 0.5},
                energy_mean_eV_atom=-1.0,
            ),
            SimpleNamespace(
                temperature_K=600.0,
                composition={"Fe": 0.5, "Cr": 0.5},
                energy_mean_eV_atom=-0.5,
            ),
        ]
    )
    sampled = finite_temperature_entries_from_mc(
        mc,
        phase_id="mix",
        method_signature="pair-model:test",
    )
    endmembers = tuple(
        _entry(phase, -0.6).model_copy(
            update={"formula": phase, "method_signature": "pair-model:test"}
        )
        for phase in ("Fe", "Cr")
    )

    ranking = rank_finite_temperature_phases((*sampled, *endmembers), (300.0, 600.0))
    energy_300 = dict(ranking.free_energy_by_temperature[0][1])["mix"]
    energy_600 = dict(ranking.free_energy_by_temperature[1][1])["mix"]
    assert energy_300 != energy_600
    assert energy_300 == pytest.approx(sampled[0].free_energy_eV_per_atom)
    assert energy_600 == pytest.approx(sampled[1].free_energy_eV_per_atom)

    hull = finite_temperature_hull((*sampled, *endmembers), (300.0, 600.0), "FeCr")
    assert hull.points[0].target_free_energy_eV_per_atom != pytest.approx(
        hull.points[1].target_free_energy_eV_per_atom
    )
    with pytest.raises(ValueError, match="expected one Monte Carlo sample"):
        rank_finite_temperature_phases((*sampled, *endmembers), (450.0,))


def test_canonical_monte_carlo_thermodynamic_integration():
    composition = {"Fe": 0.5, "Cr": 0.5}
    entropy = ideal_solution_configurational_entropy_eV_per_atom_K(composition)
    mc = SimpleNamespace(
        settings=SimpleNamespace(ensemble="canonical"),
        temperatures=[
            SimpleNamespace(
                temperature_K=500.0,
                composition=composition,
                energy_mean_eV_atom=0.0,
                energy_stderr_eV_atom=0.01,
            ),
            SimpleNamespace(
                temperature_K=1000.0,
                composition=composition,
                energy_mean_eV_atom=0.0,
                energy_stderr_eV_atom=0.01,
            ),
        ],
    )

    entries = finite_temperature_entries_from_mc(
        mc,
        phase_id="ideal",
        method_signature="pair-model:test",
        free_energy_method="thermodynamic_integration",
    )

    assert all(entry.free_energy_method == "thermodynamic_integration" for entry in entries)
    for entry in entries:
        assert entry.free_energy_eV_per_atom == pytest.approx(-entry.temperature_K * entropy)
        assert entry.free_energy_uncertainty_eV_per_atom >= 0
    mc.settings = SimpleNamespace(ensemble="semigrand")
    with pytest.raises(ValueError, match="requires canonical Monte Carlo"):
        finite_temperature_entries_from_mc(
            mc,
            phase_id="semi-grand",
            method_signature="pair-model:test",
            free_energy_method="thermodynamic_integration",
        )


def test_negative_configurational_entropy_is_rejected():
    with pytest.raises(ValueError, match="nonnegative"):
        _entry("A", -1.0, entropy=-1e-4)


def test_mixed_method_signatures_are_rejected():
    entries = (
        _entry("A", -1.0),
        _entry("B", -0.9).model_copy(update={"method_signature": "mlip:other"}),
    )
    with pytest.raises(ValueError, match="method mismatch"):
        rank_finite_temperature_phases(entries, (300.0,))


def test_vibrational_mode_validation_and_zero_temperature():
    entry = _entry("A", -1.0, frequencies=(1e12, 2e12))
    assert entry.free_energy_eV_per_atom > -1.0
    with pytest.raises(ValueError, match="finite positive"):
        _entry("B", -1.0, frequencies=(-1e12,))
