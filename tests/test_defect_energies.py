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

import pytest

from matsim_agents.science.defects.bcc import generate_bcc_interstitial, generate_frenkel_pair
from matsim_agents.science.defects.charged import (
    ChargedDefectEvidence,
    freysoldt_potential_alignment_from_profiles,
)
from matsim_agents.science.defects.classification import classify_defect_outcome
from matsim_agents.science.defects.energies import classified_defect_formation_energy
from matsim_agents.science.defects.finite_size import FiniteSizeExtrapolation
from matsim_agents.science.defects.point_defects import generate_vacancy
from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy

SPEC = AlloySpec(counts={"Mo": 18, "Ta": 18, "W": 18}, repeats=(3, 3, 3), seed=2)
A = SPEC.lattice_parameter
PARENT = generate_alloy(SPEC)
MU = {
    "v1": {"Mo": -10.0, "Ta": -11.0, "W": -12.333333333333334},
    "v2": {"Mo": -10.5, "Ta": -11.5, "W": -11.333333333333334},
}
CHEMICAL_POTENTIAL_REFERENCES = [
    {"phase_id": "Mo", "method_id": "mlip-x", "composition": {"Mo": 1}, "energy_eV": -9.5},
    {"phase_id": "Ta", "method_id": "mlip-x", "composition": {"Ta": 1}, "energy_eV": -10.5},
    {"phase_id": "W", "method_id": "mlip-x", "composition": {"W": 1}, "energy_eV": -11.0},
]


def _prepare(relaxed, config, converged=True, **kwargs):
    outcome = classify_defect_outcome(
        PARENT, relaxed, config, A, relaxation_converged=converged, **kwargs
    )
    return outcome


def _energy(relaxed, config, outcome, **overrides):
    arguments = {
        "host_energy_eV": -600.0,
        "defect_energy_eV": -585.0,
        "host_method": "mlip-x",
        "defect_method": "mlip-x",
        "chemical_potentials": MU,
        "chemical_potential_references": CHEMICAL_POTENTIAL_REFERENCES,
    } | overrides
    return classified_defect_formation_energy(PARENT, relaxed, config, outcome, **arguments)


def test_vacancy_energy_subtracts_the_removed_atoms_chemical_potential_at_each_vertex():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    species = PARENT.symbols[10]
    outcome = _prepare(relaxed, config)
    result = _energy(relaxed, config, outcome)
    # E_f = E_d - E_h - (-1) * mu = 15 + mu  (units eV)
    expected = {v: 15.0 + mu[species] for v, mu in MU.items()}
    assert dict(result.formation_energy_eV_by_vertex) == pytest.approx(expected)
    assert result.stoichiometry_change == ((species, -1),)
    assert not result.stoichiometry_conserving
    assert result.formation_energy_min_eV == pytest.approx(min(expected.values()))
    assert result.formation_energy_max_eV == pytest.approx(max(expected.values()))
    assert result.classification == "persisted" and result.config_id == config.config_id
    assert any("Magnetism" in text for text in result.limitations)
    assert any("neutral" in text for text in result.limitations)
    assert any("supplied reference phases" in text for text in result.limitations)


def test_interstitial_energy_adds_the_inserted_atoms_chemical_potential():
    relaxed, config = generate_bcc_interstitial(PARENT, "p", 0, "Ta", "tetrahedral", A)
    result = _energy(relaxed, config, _prepare(relaxed, config), defect_energy_eV=-590.0)
    expected = {v: 10.0 - mu["Ta"] for v, mu in MU.items()}
    assert dict(result.formation_energy_eV_by_vertex) == pytest.approx(expected)
    assert result.stoichiometry_change == (("Ta", 1),)


def test_interstitial_can_introduce_a_reservoir_species_absent_from_host():
    relaxed, config = generate_bcc_interstitial(PARENT, "p", 0, "Fe", "tetrahedral", A)
    chemical_potentials = {vertex: {**values, "Fe": -8.0} for vertex, values in MU.items()}
    references = [
        *CHEMICAL_POTENTIAL_REFERENCES,
        {"phase_id": "Fe", "method_id": "mlip-x", "composition": {"Fe": 1}, "energy_eV": -7.5},
    ]
    result = _energy(
        relaxed,
        config,
        _prepare(relaxed, config),
        defect_energy_eV=-590.0,
        chemical_potentials=chemical_potentials,
        chemical_potential_references=references,
    )
    assert result.stoichiometry_change == (("Fe", 1),)
    assert dict(result.formation_energy_eV_by_vertex) == pytest.approx({"v1": 18.0, "v2": 18.0})


def test_explicit_defect_corrections_are_applied_and_reported():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    result = _energy(
        relaxed,
        config,
        outcome,
        finite_size_correction_eV=0.20,
        electronic_smearing_correction_eV=-0.03,
    )
    static = dict(result.formation_energy_eV_by_vertex)
    corrected = dict(result.formation_free_energy_eV_by_vertex)
    assert result.finite_size_correction_eV == pytest.approx(0.20)
    assert result.electronic_smearing_correction_eV == pytest.approx(-0.03)
    assert all(corrected[vertex] == static[vertex] + 0.17 for vertex in static)
    assert all("neutral-defect energies use" not in text.lower() for text in result.limitations)
    assert all("smearing" not in text.lower() for text in result.limitations)


def test_finite_size_extrapolation_is_consistent_with_scalar_correction():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    base = _energy(relaxed, config, outcome)
    evaluated_energy = dict(base.formation_energy_eV_by_vertex)["v1"]
    length = PARENT.get_volume() ** (1.0 / 3.0)
    extrapolation = FiniteSizeExtrapolation.fit(
        (length, 2.0 * length, 3.0 * length),
        (evaluated_energy, evaluated_energy - 0.15, evaluated_energy - 0.2),
    ).model_dump(mode="json")
    result = _energy(
        relaxed,
        config,
        outcome,
        finite_size_extrapolation=extrapolation,
    )
    assert result.finite_size_extrapolation is not None
    assert result.finite_size_correction_eV == pytest.approx(-0.3)

    with pytest.raises(ValueError, match="disagrees"):
        _energy(
            relaxed,
            config,
            outcome,
            finite_size_correction_eV=-0.2,
            finite_size_extrapolation=extrapolation,
        )

    unrelated = FiniteSizeExtrapolation.fit(
        (length, 2.0 * length, 3.0 * length),
        (evaluated_energy + 5.0, evaluated_energy + 2.5, evaluated_energy + 5.0 / 3.0),
    )
    with pytest.raises(ValueError, match="sample energy does not match"):
        _energy(relaxed, config, outcome, finite_size_extrapolation=unrelated)


def test_explicit_vibrational_free_energies_and_reservoir_terms_are_added():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    species = PARENT.symbols[10]
    result = _energy(
        relaxed,
        config,
        outcome,
        temperature_K=300.0,
        host_vibrational_free_energy_eV=-10.0,
        defect_vibrational_free_energy_eV=-9.5,
        reservoir_vibrational_free_energy_eV_by_species={species: -0.1},
        host_vibrational_entropy_eV_K=0.01,
        defect_vibrational_entropy_eV_K=0.02,
        reservoir_vibrational_entropy_eV_K_by_species={species: 0.002},
    )
    assert result.vibrational_free_energy_correction_eV == pytest.approx(0.4)
    assert result.vibrational_entropy_correction_eV_K == pytest.approx(0.012)
    assert all("vibrational" not in text.lower() for text in result.limitations)


def test_partial_vibrational_spectrum_is_rejected():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    with pytest.raises(ValueError, match="expected .* real 3D bulk modes"):
        _energy(
            relaxed,
            config,
            outcome,
            temperature_K=300.0,
            host_vibrational_frequencies_hz=(1e12,) * len(PARENT),
            defect_vibrational_frequencies_hz=(1e12,) * len(relaxed),
        )


def test_charged_defect_evidence_is_added_and_validated():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    charged = {
        "charge": 1,
        "method_id": "mlip-x",
        "valence_band_max_eV": -6.0,
        "conduction_band_min_eV": -4.0,
        "fermi_level_from_vbm_eV": 0.5,
        "dielectric_constant": 10.0,
        "supercell_volume_A3": float(relaxed.get_volume()),
        "potential_alignment_eV": -0.1,
    }
    result = _energy(relaxed, config, outcome, charge=1, charged_evidence=charged)
    assert result.charge == 1
    assert result.charged_formation_correction_eV != 0.0
    assert all("charged defects need" not in text.lower() for text in result.limitations)

    with pytest.raises(ValueError, match="charge evidence has q"):
        _energy(
            relaxed,
            config,
            outcome,
            charge=-1,
            charged_evidence=charged,
        )
    with pytest.raises(ValueError, match="method mismatch"):
        _energy(
            relaxed,
            config,
            outcome,
            charge=1,
            charged_evidence={**charged, "method_id": "dft-y"},
        )


def test_charged_evidence_must_match_the_evaluated_defect_cell():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    evidence = {
        "charge": 1,
        "method_id": "mlip-x",
        "valence_band_max_eV": -6.0,
        "conduction_band_min_eV": -4.0,
        "fermi_level_from_vbm_eV": 0.5,
        "dielectric_constant": 10.0,
        "supercell_length_A": 2.0 * (relaxed.get_volume() ** (1.0 / 3.0)),
    }

    with pytest.raises(ValueError, match="does not match the evaluated defect cell"):
        _energy(relaxed, config, outcome, charge=1, charged_evidence=evidence)


def test_complete_spectrum_accepts_reservoir_entropy():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    species = PARENT.symbols[10]

    result = _energy(
        relaxed,
        config,
        outcome,
        temperature_K=300.0,
        host_vibrational_frequencies_hz=(1e12,) * (3 * len(PARENT) - 3),
        defect_vibrational_frequencies_hz=(1e12,) * (3 * len(relaxed) - 3),
        reservoir_vibrational_free_energy_eV_by_species={species: -0.1},
        reservoir_vibrational_entropy_eV_K_by_species={species: 0.002},
    )

    assert result.vibrational_entropy_correction_eV_K != 0.0


def test_charged_evidence_can_be_built_from_potential_profiles():
    alignment = freysoldt_potential_alignment_from_profiles(
        (1.0, 1.1, 0.9, 1.0),
        (0.8, 0.9, 0.7, 0.8),
        (0, 1, 2, 3),
    )
    evidence = ChargedDefectEvidence.from_potential_profiles(
        charge=1,
        method_id="mlip-x",
        valence_band_max_eV=-6.0,
        conduction_band_min_eV=-4.0,
        fermi_level_from_vbm_eV=0.5,
        dielectric_constant=10.0,
        host_potential_profile_eV=(1.0, 1.1, 0.9, 1.0),
        defect_potential_profile_eV=(0.8, 0.9, 0.7, 0.8),
        bulk_grid_indices=(0, 1, 2, 3),
        supercell_length_A=10.0,
    )
    assert alignment == pytest.approx(0.2)
    assert evidence.potential_alignment_eV == pytest.approx(0.2)
    assert evidence.makov_payne_correction_eV() > 0


def test_charged_and_incomplete_vibrational_evidence_are_rejected():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    with pytest.raises(ValueError, match="charged defects"):
        _energy(relaxed, config, outcome, charge=1)
    with pytest.raises(ValueError, match="temperature_K requires complete host and defect"):
        _energy(relaxed, config, outcome, temperature_K=300.0)


def test_thermal_free_energy_inputs_require_complete_finite_evidence():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    species = PARENT.symbols[10]
    common = {
        "temperature_K": 300.0,
        "reservoir_vibrational_free_energy_eV_by_species": {species: -0.1},
    }
    with pytest.raises(ValueError, match="finite number"):
        _energy(
            relaxed,
            config,
            outcome,
            **common,
            host_vibrational_free_energy_eV=float("nan"),
            defect_vibrational_free_energy_eV=-9.5,
        )
    with pytest.raises(ValueError, match="nonnegative"):
        _energy(
            relaxed,
            config,
            outcome,
            **{**common, "temperature_K": -1.0},
            host_vibrational_free_energy_eV=-10.0,
            defect_vibrational_free_energy_eV=-9.5,
        )
    with pytest.raises(ValueError, match="host and defect vibrational entropies"):
        _energy(
            relaxed,
            config,
            outcome,
            **common,
            host_vibrational_free_energy_eV=-10.0,
            defect_vibrational_free_energy_eV=-9.5,
            host_vibrational_entropy_eV_K=0.01,
        )


def test_frenkel_pair_is_stoichiometry_conserving_and_vertex_independent():
    relaxed, config = generate_frenkel_pair(PARENT, "p", 5, 0, A)
    result = _energy(relaxed, config, _prepare(relaxed, config), defect_energy_eV=-596.5)
    assert result.stoichiometry_conserving and result.stoichiometry_change == ()
    values = [value for _, value in result.formation_energy_eV_by_vertex]
    assert values == pytest.approx([3.5, 3.5])
    assert result.formation_energy_min_eV == result.formation_energy_max_eV == pytest.approx(3.5)


def test_unconverged_unresolved_or_restored_outcomes_are_rejected():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    for converged, match in ((False, "converge"), (None, "converge")):
        outcome = _prepare(relaxed, config, converged=converged)
        with pytest.raises(ValueError, match=match):
            _energy(relaxed, config, outcome)
    clash = relaxed.copy()
    clash.positions[1] = PARENT.positions[0] + 0.05
    outcome = _prepare(clash, config)
    assert outcome.classification == "unresolved"
    with pytest.raises(ValueError, match="unresolved"):
        _energy(clash, config, outcome)
    frenkel, fconfig = generate_frenkel_pair(PARENT, "p", 5, 0, A)
    restored = PARENT.copy()
    outcome = _prepare(restored, fconfig)
    assert outcome.classification == "recombined_restored"
    with pytest.raises(ValueError, match="no defect to score"):
        _energy(restored, fconfig, outcome)


def test_evidence_from_another_configuration_structure_or_method_is_rejected():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    other_relaxed, other_config = generate_vacancy(PARENT, "p", 11)
    outcome = _prepare(relaxed, config)
    with pytest.raises(ValueError, match="different defect configuration"):
        _energy(relaxed, other_config, outcome)
    with pytest.raises(ValueError, match="does not match the classified outcome"):
        _energy(other_relaxed, config, outcome)
    with pytest.raises(ValueError, match="method mismatch"):
        _energy(relaxed, config, outcome, defect_method="dft-y")
    with pytest.raises(ValueError, match="method"):
        _energy(relaxed, config, outcome, host_method="", defect_method="")


def test_missing_or_nonfinite_references_and_energies_are_rejected():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    species = PARENT.symbols[10]
    incomplete = {"v1": {k: v for k, v in MU["v1"].items() if k != species}}
    with pytest.raises(ValueError, match="no chemical potential"):
        _energy(relaxed, config, outcome, chemical_potentials=incomplete)
    with pytest.raises(ValueError, match="at least one"):
        _energy(relaxed, config, outcome, chemical_potentials={})
    with pytest.raises(ValueError, match="do not reproduce the host energy"):
        _energy(
            relaxed,
            config,
            outcome,
            chemical_potentials={"bad": {"Mo": -10.0, "Ta": -11.0, "W": -12.0}},
        )
    with pytest.raises(ValueError, match="destabilize reference phase"):
        _energy(
            relaxed,
            config,
            outcome,
            chemical_potentials={"v1": MU["v1"]},
            chemical_potential_references=[
                *CHEMICAL_POTENTIAL_REFERENCES,
                {
                    "phase_id": "MoTa",
                    "method_id": "mlip-x",
                    "composition": {"Mo": 1, "Ta": 1},
                    "energy_eV": -30.0,
                },
            ],
        )
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite"):
            _energy(relaxed, config, outcome, defect_energy_eV=bad)
        with pytest.raises(ValueError, match="finite"):
            _energy(relaxed, config, outcome, host_energy_eV=bad)
    with pytest.raises(ValueError, match="finite"):
        _energy(
            relaxed,
            config,
            outcome,
            chemical_potentials={"v1": {**MU["v1"], species: float("nan")}},
        )


def test_energy_evaluation_is_deterministic():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    outcome = _prepare(relaxed, config)
    assert _energy(relaxed, config, outcome) == _energy(relaxed.copy(), config, outcome)
