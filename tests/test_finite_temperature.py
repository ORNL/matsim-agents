"""Finite-temperature phase ranking contracts."""

import pytest

from matsim_agents.science.thermodynamics.finite_temperature import (
    FiniteTemperatureEntry,
    finite_temperature_hull,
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
