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

"""Magnetic consistency carried into NEB evidence, kinetics, defect energies and references."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk

from matsim_agents.science.defects.point_defects import generate_vacancy
from matsim_agents.science.kinetics import evidence as kinetics_evidence
from matsim_agents.science.kinetics.evidence import attach_neb_result
from matsim_agents.science.kinetics.rates import RateError, event_rate
from matsim_agents.science.magnetism import generators as gen
from matsim_agents.science.magnetism.consistency import (
    MagneticEvidence,
    NebMagneticAssessment,
    assess_neb_magnetism,
)
from matsim_agents.science.magnetism.results import result_from_moments
from matsim_agents.workflows.multi_formula.formula_references import (
    _require_matching_spin,
    _spin_treatment,
)
from matsim_agents.workflows.neb import workflow as neb_workflow
from tests.test_defect_energies import MU, PARENT, _energy, _prepare
from tests.test_kinetics_evidence import _result, _setup

IDS = [0, 1, 2, 3]


def _image(moment, sign=1.0):
    return result_from_moments([sign * moment] * len(IDS), IDS)


def _assess(results, species=("Fe", "Fe"), spin_polarized=True):
    return assess_neb_magnetism(results, species=species, spin_polarized=spin_polarized)


def test_nonmagnetic_species_make_the_check_not_applicable():
    verdict = _assess(None, species=("Mo", "W"), spin_polarized=False)
    assert verdict.verdict == "consistent" and not verdict.applicable


def test_unpolarized_run_with_magnetic_species_is_inconsistent():
    assert _assess([_image(2.0)] * 3, spin_polarized=False).verdict == "inconsistent"


def test_missing_or_absent_image_results_are_insufficient():
    assert _assess(None).verdict == "insufficient_evidence"
    assert _assess([_image(2.0), None, _image(2.0)]).verdict == "insufficient_evidence"


def test_collapse_and_sign_switch_are_inconsistent_and_a_clean_path_is_consistent():
    clean = _assess([_image(2.0)] * 4)
    assert clean.verdict == "consistent" and clean.applicable
    collapsed = _assess([_image(2.0), _image(2.0), _image(0.0), _image(0.0)])
    assert collapsed.verdict == "inconsistent"
    assert any("collapse" in reason for reason in collapsed.reasons)
    switched = _assess([_image(2.0), _image(2.0, sign=-1.0)])
    assert switched.verdict == "inconsistent"


def test_assessment_round_trips_through_a_dictionary():
    verdict = _assess([_image(2.0), _image(0.0)])
    assert NebMagneticAssessment.from_dict(verdict.as_dict()) == verdict


@pytest.fixture
def magnetic_species(monkeypatch):
    monkeypatch.setattr(kinetics_evidence, "magnetic_elements", lambda species: ["Fe"])


def test_unassessed_magnetic_path_cannot_be_a_qualified_barrier(magnetic_species):
    net, transition = _setup()
    forward, _ = attach_neb_result(net, transition, _result(), attempt_frequency_hz=1e13)
    assert forward.qualification == "unqualified"
    assert forward.evidence.magnetic_verdict == "not_assessed"
    assert any("magnetic state" in w for w in forward.evidence.warnings)
    with pytest.raises(RateError):
        event_rate(forward, 600.0)
    rate = event_rate(forward, 600.0, require="exploratory")
    assert any("magnetic state not assessed" in a for a in rate.assumptions)


@pytest.mark.parametrize("verdict", ["inconsistent", "insufficient_evidence"])
def test_failed_magnetic_assessment_demotes_a_qualified_result(magnetic_species, verdict):
    net, transition = _setup()
    assessment = NebMagneticAssessment(verdict, ("reason",))
    forward, back = attach_neb_result(
        net, transition, _result(), attempt_frequency_hz=1e13, magnetic=assessment
    )
    assert forward.qualification == back.qualification == "unqualified"
    assert forward.evidence.magnetic_verdict == verdict


def test_consistent_magnetic_assessment_keeps_the_event_qualified(magnetic_species):
    net, transition = _setup()
    assessment = NebMagneticAssessment("consistent", ())
    forward, _ = attach_neb_result(
        net, transition, _result(), attempt_frequency_hz=1e13, magnetic=assessment
    )
    assert forward.qualification == "qualified"
    assert forward.evidence.magnetic_verdict == "consistent"
    assert event_rate(forward, 600.0).rate_per_s > 0


def test_nonmagnetic_transition_is_unaffected_by_the_magnetic_check():
    net, transition = _setup()
    forward, _ = attach_neb_result(net, transition, _result(), attempt_frequency_hz=1e13)
    assert forward.qualification == "qualified"
    assert forward.evidence.magnetic_verdict is None


def _evidence(label, moment, method="m"):
    atoms = PARENT.copy()
    atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
    config = gen.ferromagnetic(atoms, "p", {"Mo": 2.0})
    return MagneticEvidence(
        label=label,
        method_hash=method,
        config=config,
        result=result_from_moments([moment] * len(PARENT), list(range(len(PARENT)))),
    )


def _vacancy():
    relaxed, config = generate_vacancy(PARENT, "p", 10)
    return relaxed, config, _prepare(relaxed, config)


def test_formation_energy_without_magnetic_evidence_is_marked_not_assessed():
    relaxed, config, outcome = _vacancy()
    result = _energy(relaxed, config, outcome)
    assert result.magnetic_verdict == "not_assessed"
    assert any("Magnetism" in text for text in result.limitations)


def test_matching_magnetic_states_are_recorded_with_a_narrower_limitation():
    relaxed, config, outcome = _vacancy()
    result = _energy(
        relaxed,
        config,
        outcome,
        host_magnetic=_evidence("host", 2.0),
        defect_magnetic=_evidence("defect", 2.0),
    )
    assert result.magnetic_verdict == "consistent"
    assert not any(text.startswith("Magnetism") for text in result.limitations)
    assert any("not searched" in text for text in result.limitations)


def test_host_and_defect_in_different_magnetic_classes_are_rejected():
    relaxed, config, outcome = _vacancy()
    with pytest.raises(ValueError, match="not comparable"):
        _energy(
            relaxed,
            config,
            outcome,
            host_magnetic=_evidence("host", 2.0),
            defect_magnetic=_evidence("defect", 0.0),
        )
    with pytest.raises(ValueError, match="different numerical methods"):
        _energy(
            relaxed,
            config,
            outcome,
            host_magnetic=_evidence("host", 2.0, method="a"),
            defect_magnetic=_evidence("defect", 2.0, method="b"),
        )


def test_only_one_magnetic_evidence_argument_is_rejected():
    relaxed, config, outcome = _vacancy()
    with pytest.raises(ValueError, match="together"):
        _energy(relaxed, config, outcome, host_magnetic=_evidence("host", 2.0))
    assert MU


def test_spin_treatment_is_read_from_qe_and_vasp_settings():
    assert _spin_treatment({"extra_system": {"nspin": 2}}) == "polarized"
    assert _spin_treatment({"extra_system": {"starting_magnetization(1)": 0.5}}) == "polarized"
    assert _spin_treatment({"ispin": 2}) == "polarized"
    assert _spin_treatment({"extra_incar": {"MAGMOM": "2 2"}}) == "polarized"
    assert _spin_treatment({}) == "unpolarized"


def _references(treatment):
    entry = SimpleNamespace(provenance={"spin_treatment": treatment})
    return SimpleNamespace(elemental_entries={"Fe": entry})


def test_compound_with_a_magnetic_element_must_match_the_elemental_reference_spin():
    _require_matching_spin(_references("polarized"), {"Fe": 1, "O": 1}, "polarized", "FeO")
    with pytest.raises(ValueError, match="mix magnetic treatments"):
        _require_matching_spin(_references("polarized"), {"Fe": 1, "O": 1}, "unpolarized", "FeO")
    _require_matching_spin(_references("polarized"), {"Mo": 1, "O": 1}, "unpolarized", "MoO")


def _fe_images(count):
    images = []
    for _ in range(count):
        atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
        atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
        images.append(atoms)
    return images


def _write_image_output(config, number, moment):
    path = neb_workflow._image_output(config, number)
    path.parent.mkdir(parents=True, exist_ok=True)
    sites = "".join(
        f"     atom{i + 1:4d} (R=0.168)  charge= 15.4309  magn={moment:8.4f}\n" for i in range(2)
    )
    path.write_text(
        "     Magnetic moment per site  (integrated on atomic sphere of radius R)\n"
        + sites
        + "convergence has been achieved in 9 iterations\nJOB DONE.\n"
    )


def test_neb_image_outputs_are_read_from_the_per_image_directories(tmp_path):
    config = SimpleNamespace(outdir="./tmp", workdir=str(tmp_path), prefix="pw", nspin=2)
    images = _fe_images(3)
    assert neb_workflow._image_output(config, 2) == tmp_path / "tmp" / "pw_2" / "PW.out"
    assert neb_workflow.discover_image_magnetic_results(config, images) == [None] * 3
    assert neb_workflow.assess_path_magnetism(config, images).verdict == "insufficient_evidence"

    for number in (1, 2, 3):
        _write_image_output(config, number, 2.0)
    assert neb_workflow.assess_path_magnetism(config, images).verdict == "consistent"

    _write_image_output(config, 3, 0.0)
    collapsed = neb_workflow.assess_path_magnetism(config, images)
    assert collapsed.verdict == "inconsistent"
    assert any("collapse" in reason for reason in collapsed.reasons)


def test_explicit_magnetic_results_override_discovery(tmp_path):
    config = SimpleNamespace(outdir="./tmp", workdir=str(tmp_path), prefix="pw", nspin=2)
    supplied = [result_from_moments([2.0, 2.0], [0, 1])] * 3
    verdict = neb_workflow.assess_path_magnetism(config, _fe_images(3), supplied)
    assert verdict.verdict == "consistent"


def test_explicit_magnetic_results_must_cover_every_image_and_atom(tmp_path):
    config = SimpleNamespace(outdir="./tmp", workdir=str(tmp_path), prefix="pw", nspin=2)
    images = _fe_images(3)
    good = result_from_moments([2.0, 2.0], [0, 1])
    assert neb_workflow.assess_path_magnetism(config, images, [good]).verdict == (
        "insufficient_evidence"
    )
    wrong_atoms = result_from_moments([2.0, 2.0], [0, 3])
    assert (
        neb_workflow.assess_path_magnetism(config, images, [good, wrong_atoms, good]).verdict
        == "insufficient_evidence"
    )
    nan_moment = result_from_moments([float("nan"), 2.0], [0, 1])
    assert (
        neb_workflow.assess_path_magnetism(config, images, [good, nan_moment, good]).verdict
        == "insufficient_evidence"
    )
