"""Magnetic-state labelling in the AL loop: survey states, candidate expansion and config."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from pydantic import ValidationError

from matsim_agents.backends.mlip.config import HydraGNNConfig, HydraGNNMagneticFineTune
from matsim_agents.science.magnetism.generators import bcc_nn_cutoff
from matsim_agents.science.magnetism.survey import (
    ElementStart,
    MagneticSurvey,
    survey_configurations,
)
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.config import ALMagnetismConfig
from matsim_agents.workflows.active_learning.magnetic_states import expand_magnetic_states

A = 2.88
SURVEY = MagneticSurvey(
    elements={"Cr": ElementStart(moment_muB=1.0, qe_starting_magnetization=0.1)}
)
ALL_STATES = ["nonmagnetic", "ferromagnetic", "antiferromagnetic"]


def _cell(symbols):
    atoms = bulk("W", "bcc", a=A, cubic=True).repeat((2, 1, 1))
    atoms.set_chemical_symbols(symbols)
    return atoms


def _cfg(states=ALL_STATES):
    return ALMagnetismConfig(survey=SURVEY, states=states, nn_cutoff_A=bcc_nn_cutoff(A))


def test_expansion_labels_each_state_with_its_moments():
    # Sites 0, 2 are one bcc sublattice and 1, 3 the other.
    atoms = _cell(["Cr", "Cr", "W", "W"])
    atoms.arrays["initial_magmoms"] = np.ones((4, 3))  # vector seed moments are replaced
    out = expand_magnetic_states([Candidate(candidate_id="c0", atoms=atoms)], _cfg())
    assert [c.candidate_id for c in out] == [
        "c0-nonmagnetic",
        "c0-ferromagnetic",
        "c0-antiferromagnetic",
    ]
    moments = {c.metadata["magnetic_state"]: c.atoms.get_initial_magnetic_moments() for c in out}
    np.testing.assert_array_equal(moments["nonmagnetic"], np.zeros(4))
    np.testing.assert_array_equal(moments["ferromagnetic"], [1.0, 1.0, 0.0, 0.0])
    assert moments["antiferromagnetic"][0] == -moments["antiferromagnetic"][1] != 0
    for candidate in out:
        assert candidate.magnetic_config.mode == candidate.metadata["magnetic_state"]
        assert candidate.metadata["magnetic_parent_candidate_id"] == "c0"
        np.testing.assert_array_equal(candidate.atoms.arrays["atom_id"], np.arange(4))
        candidate.magnetic_config.validate_against(candidate.atoms)
    assert "atom_id" not in atoms.arrays  # the parent candidate is not modified


def test_one_sublattice_has_no_antiferromagnetic_state():
    atoms = _cell(["Cr", "W", "Cr", "W"])
    atoms.arrays["atom_id"] = np.arange(4)
    with pytest.raises(ValueError, match="both sublattices"):
        survey_configurations(atoms, "s", SURVEY, nn_cutoff_A=bcc_nn_cutoff(A))
    out = expand_magnetic_states([Candidate(candidate_id="c1", atoms=atoms)], _cfg())
    assert [c.metadata["magnetic_state"] for c in out] == ["nonmagnetic", "ferromagnetic"]
    assert out[0].metadata["magnetic_states_unavailable"] == ["antiferromagnetic"]


def test_requested_states_only_in_configured_order():
    atoms = _cell(["Cr", "Cr", "W", "W"])
    out = expand_magnetic_states(
        [Candidate(candidate_id="c2", atoms=atoms)], _cfg(["antiferromagnetic", "nonmagnetic"])
    )
    assert [c.metadata["magnetic_state"] for c in out] == ["antiferromagnetic", "nonmagnetic"]


def test_candidate_with_a_magnetic_state_is_not_expanded_again():
    atoms = _cell(["Cr", "Cr", "W", "W"])
    (first, *_) = expand_magnetic_states([Candidate(candidate_id="c3", atoms=atoms)], _cfg())
    with pytest.raises(ValueError, match="already has a magnetic configuration"):
        expand_magnetic_states([first], _cfg())


def test_magnetism_config_validation():
    with pytest.raises(ValidationError, match="repeats"):
        _cfg(["ferromagnetic", "ferromagnetic"])
    with pytest.raises(ValidationError):
        _cfg([])
    with pytest.raises(ValidationError):
        ALMagnetismConfig(survey=SURVEY, states=["ferromagnetic"], nn_cutoff_A=0.0)


def test_magnetic_fine_tune_flags(tmp_path):
    magnetic = HydraGNNMagneticFineTune(cutoff=5.0)
    assert magnetic.fine_tune_args() == [
        "--magnetic-cutoff", "5.0",
        "--magnetic-num-radial", "8",
        "--magnetic-hidden-dim", "64",
        "--magnetic-moment-scale", "1.0",
    ]  # fmt: skip
    logdir = tmp_path / "logdir"
    logdir.mkdir()
    run = dict(
        dataset=tmp_path / "d.extxyz",
        out_dir=tmp_path / "out",
        epochs=1,
        references=tmp_path / "refs.json",
        finetune_mode="newhead",
        seed=0,
    )
    args = HydraGNNConfig(logdir=logdir, magnetic=magnetic).fine_tune_args(**run)
    assert args[-8:] == magnetic.fine_tune_args()
    assert "--magnetic-cutoff" not in HydraGNNConfig(logdir=logdir).fine_tune_args(**run)
    with pytest.raises(ValidationError):
        HydraGNNMagneticFineTune(cutoff=0.0)
