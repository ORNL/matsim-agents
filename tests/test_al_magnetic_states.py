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


def test_requested_collinear_alternatives_are_labeled_and_metadata_matches():
    atoms = _cell(["Cr", "Cr", "W", "W"])
    survey = SURVEY.model_copy(update={"alternative_states": 2})
    cfg = ALMagnetismConfig(
        survey=survey,
        states=["nonmagnetic"],
        nn_cutoff_A=bcc_nn_cutoff(A),
    )

    out = expand_magnetic_states([Candidate(candidate_id="c-alt", atoms=atoms)], cfg)

    assert len(out) == 3
    assert [candidate.metadata["magnetic_state"] for candidate in out] == [
        "nonmagnetic",
        "custom_collinear",
        "custom_collinear",
    ]
    assert all(candidate.metadata["magnetic_alternative_states_labeled"] == 2 for candidate in out)
    assert all(candidate.metadata["magnetic_enumeration_complete"] for candidate in out)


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
    magnetic = HydraGNNMagneticFineTune(cutoff=5.0, magnetizable_elements=["Cr", "Fe"])
    assert magnetic.fine_tune_args() == [
        "--magnetic-cutoff", "5.0",
        "--magnetic-elements", "Cr", "Fe",
        "--magnetic-num-radial", "8",
        "--magnetic-hidden-dim", "64",
        "--magnetic-moment-scale", "1.0",
        "--magnetic-induced-tolerance", "0.5",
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
    assert args[-len(magnetic.fine_tune_args()) :] == magnetic.fine_tune_args()
    assert "--magnetic-cutoff" not in HydraGNNConfig(logdir=logdir).fine_tune_args(**run)
    with pytest.raises(ValidationError):
        HydraGNNMagneticFineTune(cutoff=0.0, magnetizable_elements=["Cr"])
    with pytest.raises(ValidationError):
        HydraGNNMagneticFineTune(cutoff=5.0)  # magnetizable_elements is required


def test_magnetic_moments_are_optional_and_validated(tmp_path):
    logdir = tmp_path / "logdir"
    logdir.mkdir()
    assert HydraGNNConfig(logdir=logdir).magnetic_moments is None
    assert HydraGNNConfig(logdir=logdir, magnetic_moments={"Cr": 2.0}).magnetic_moments == {
        "Cr": 2.0
    }
    with pytest.raises(ValidationError):
        HydraGNNConfig(logdir=logdir, magnetic_moments={"Cr": float("nan")})


@pytest.mark.parametrize("method", ["e3_geometry_optimization", "cascade", "neb"])
def test_states_of_one_geometry_share_its_trajectory_and_split_partition(tmp_path, method):
    from types import SimpleNamespace

    from matsim_agents.workflows.active_learning.labelling import _record_provenance
    from matsim_agents.workflows.active_learning.training import (
        _split_training_validation_frames,
    )

    parents = [
        Candidate(candidate_id=f"g{k}", atoms=_cell(["Cr", "Cr", "W", "W"]), sampling_method=method)
        for k in range(4)
    ]
    selected = expand_magnetic_states(parents, _cfg())
    frames = [
        SimpleNamespace(atoms=c.atoms.copy(), source_work_dir=str(tmp_path / c.candidate_id))
        for c in selected
    ]
    cfg = SimpleNamespace(
        loop=SimpleNamespace(out_dir=tmp_path),
        md=None,
        dft=SimpleNamespace(backend="mock", qe=None),
    )
    _record_provenance(cfg, frames, selected, 0)

    by_parent = {}
    for frame in frames:
        info = frame.atoms.info
        assert info["config_id"] == f"iteration-0000/{info['candidate_id']}"
        by_parent.setdefault(info["magnetic_parent_candidate_id"], set()).add(info["trajectory_id"])
    assert by_parent == {f"g{k}": {f"iteration-0000/g{k}"} for k in range(4)}

    training, validation = _split_training_validation_frames(
        frames, validation_fraction=0.5, seed=0
    )
    assert validation
    held_out = {f.atoms.info["magnetic_parent_candidate_id"] for f in validation}
    assert held_out.isdisjoint(f.atoms.info["magnetic_parent_candidate_id"] for f in training)


@pytest.mark.parametrize(
    "dft_moments, expected",
    [
        (
            {"ferromagnetic": [1.1, 1.0, 0.0, 0.0], "antiferromagnetic": [-1.1, 1.0, 0.0, 0.0]},
            {
                "nonmagnetic": ("same_arrangement", "nonmagnetic"),
                "ferromagnetic": ("same_arrangement", "fm_like"),
                "antiferromagnetic": ("same_up_to_global_reversal", "afm_like"),
            },
        ),
        (
            {"ferromagnetic": [0.02, 0.01, 0.0, 0.0], "antiferromagnetic": [1.0, 1.0, 0.0, 0.0]},
            {
                "nonmagnetic": ("same_arrangement", "nonmagnetic"),
                "ferromagnetic": ("collapsed_to_nonmagnetic", "nonmagnetic"),
                "antiferromagnetic": ("different_arrangement", "fm_like"),
            },
        ),
    ],
)
def test_labels_record_whether_dft_kept_the_requested_state(
    tmp_path, caplog, dft_moments, expected
):
    from types import SimpleNamespace

    from matsim_agents.workflows.active_learning.labelling import _record_provenance

    selected = expand_magnetic_states(
        [
            Candidate(
                candidate_id="g", atoms=_cell(["Cr", "Cr", "W", "W"]), sampling_method="cascade"
            )
        ],
        _cfg(),
    )
    frames = [
        SimpleNamespace(
            atoms=c.atoms.copy(),
            source_work_dir=str(tmp_path / c.candidate_id),
            magmoms_muB=dft_moments.get(c.metadata["magnetic_state"], [0.0] * 4),
        )
        for c in selected
    ]
    cfg = SimpleNamespace(
        loop=SimpleNamespace(out_dir=tmp_path),
        md=None,
        dft=SimpleNamespace(backend="mock", qe=None),
    )
    with caplog.at_level("WARNING"):
        _record_provenance(cfg, frames, selected, 0)
    got = {
        f.atoms.info["magnetic_state_requested"]: (
            f.atoms.info["magnetic_state_relation"],
            f.atoms.info["magnetic_state_converged"],
        )
        for f in frames
    }
    assert got == expected
    left = {
        mode
        for mode, (relation, _) in expected.items()
        if relation.startswith(("collapsed", "different"))
    }
    assert {mode for mode in expected if f"g-{mode}: requested" in caplog.text} == left


def test_label_without_dft_moments_is_indeterminate(tmp_path):
    from types import SimpleNamespace

    from matsim_agents.workflows.active_learning.labelling import _record_provenance

    selected = expand_magnetic_states(
        [
            Candidate(
                candidate_id="g", atoms=_cell(["Cr", "Cr", "W", "W"]), sampling_method="cascade"
            )
        ],
        _cfg(["ferromagnetic"]),
    )
    frame = SimpleNamespace(
        atoms=selected[0].atoms.copy(),
        source_work_dir=str(tmp_path / selected[0].candidate_id),
        magmoms_muB=None,
    )
    cfg = SimpleNamespace(
        loop=SimpleNamespace(out_dir=tmp_path),
        md=None,
        dft=SimpleNamespace(backend="mock", qe=None),
    )
    _record_provenance(cfg, [frame], selected, 0)
    assert frame.atoms.info["magnetic_state_relation"] == "indeterminate"


def test_new_states_of_a_persisted_geometry_join_its_partition():
    from matsim_agents.data.governance import structure_identity
    from matsim_agents.workflows.active_learning.training import (
        _split_training_validation_frames,
    )

    held, trained, fresh = (
        _cell(symbols) for symbols in (["Cr", "Cr", "W", "W"], ["Cr", "W", "W", "W"], ["W"] * 4)
    )
    new = []
    for name, atoms in (("held", held), ("trained", trained), ("fresh", fresh)):
        for state in ("ferromagnetic", "antiferromagnetic"):
            frame = atoms.copy()
            frame.info["trajectory_id"] = f"iteration-0001/{name}"  # a new trajectory id
            frame.info["state"] = state
            new.append(Candidate(candidate_id=f"{name}-{state}", atoms=frame))
    for seed in range(10):
        training, validation = _split_training_validation_frames(
            new,
            validation_fraction=0.5,
            seed=seed,
            existing_training_count=1,
            existing_validation_count=1,
            existing_training_geometries={structure_identity(trained)},
            existing_validation_geometries={structure_identity(held)},
        )
        assert {c.candidate_id for c in validation} >= {
            "held-ferromagnetic",
            "held-antiferromagnetic",
        }
        assert {c.candidate_id for c in training} >= {
            "trained-ferromagnetic",
            "trained-antiferromagnetic",
        }
    with pytest.raises(ValueError, match="both persisted partitions"):
        _split_training_validation_frames(
            new,
            validation_fraction=0.5,
            seed=0,
            existing_training_geometries={structure_identity(held)},
            existing_validation_geometries={structure_identity(held)},
        )


def test_expanded_states_pass_the_dft_moment_consistency_check():
    atoms = _cell(["Cr", "Cr", "W", "W"])
    for candidate in expand_magnetic_states([Candidate(candidate_id="c0", atoms=atoms)], _cfg()):
        candidate.magnetic_config.check_site_moments(candidate.atoms)


def test_site_moments_that_differ_from_the_dft_state_are_refused():
    from matsim_agents.core.site_moments import MagneticMomentsError

    atoms = _cell(["Cr", "Cr", "W", "W"])
    states = {
        c.metadata["magnetic_state"]: c
        for c in expand_magnetic_states([Candidate(candidate_id="c0", atoms=atoms)], _cfg())
    }
    afm = states["antiferromagnetic"]
    flipped = afm.atoms.copy()
    flipped.set_initial_magnetic_moments(-flipped.get_initial_magnetic_moments())
    with pytest.raises(MagneticMomentsError, match="differ"):
        afm.magnetic_config.check_site_moments(flipped)
    ferro = states["ferromagnetic"]
    with pytest.raises(MagneticMomentsError, match="differ"):
        ferro.magnetic_config.check_site_moments(afm.atoms)
    with pytest.raises(MagneticMomentsError, match="nspin=1"):
        states["nonmagnetic"].magnetic_config.check_site_moments(ferro.atoms)
    nonfinite = states["nonmagnetic"].atoms.copy()
    nonfinite.set_initial_magnetic_moments([np.nan, 0.0, 0.0, 0.0])
    with pytest.raises(MagneticMomentsError, match="finite"):
        states["nonmagnetic"].magnetic_config.check_site_moments(nonfinite)
    bare = ferro.atoms.copy()
    del bare.arrays["initial_magmoms"]
    with pytest.raises(MagneticMomentsError, match="initial_magmoms"):
        ferro.magnetic_config.check_site_moments(bare)


def test_polarization_only_configuration_checks_signs():
    from matsim_agents.core.site_moments import MagneticMomentsError
    from matsim_agents.science.magnetism.config import MagneticConfiguration

    atoms = _cell(["Cr", "Cr", "W", "W"])
    atoms.arrays["atom_id"] = np.arange(4)
    config = MagneticConfiguration(
        structure_id="s",
        config_id="s-afm",
        mode="antiferromagnetic",
        atom_ids=(0, 1, 2, 3),
        species=("Cr", "Cr", "W", "W"),
        group_labels=("a", "b", "c", "c"),
        spin_polarized=True,
        qe_starting_magnetization=(0.1, -0.1, 0.0, 0.0),
        generation_method="test",
    )
    atoms.set_initial_magnetic_moments([2.0, -1.0, 0.0, 0.0])
    config.check_site_moments(atoms)
    atoms.set_initial_magnetic_moments([2.0, 1.0, 0.0, 0.0])
    with pytest.raises(MagneticMomentsError, match="signs"):
        config.check_site_moments(atoms)
    atoms.set_initial_magnetic_moments([2.0, -1.0, np.nan, 0.0])
    with pytest.raises(MagneticMomentsError, match="finite"):
        config.check_site_moments(atoms)


def _cr_alloy(n_cr=16):
    atoms = bulk("W", "bcc", a=A, cubic=True).repeat((3, 3, 3))  # 54 sites
    symbols = atoms.get_chemical_symbols()
    for i in range(0, 3 * n_cr, 3):
        symbols[i] = "Cr"
    atoms.set_chemical_symbols(symbols)
    return atoms


def _dlm_cfg(n):
    return ALMagnetismConfig(
        survey=SURVEY, states=ALL_STATES, nn_cutoff_A=bcc_nn_cutoff(A), dlm_patterns=n
    )


def test_dlm_patterns_add_seeded_random_sign_labels():
    out = expand_magnetic_states([Candidate(candidate_id="c0", atoms=_cr_alloy())], _dlm_cfg(5))
    dlm = [c for c in out if c.metadata["magnetic_dlm"]]
    assert len(out) == 3 + 5 and len(dlm) == 5
    assert all(c.candidate_id.startswith("c0-dlm-") for c in dlm)
    cr = np.array(_cr_alloy().get_chemical_symbols()) == "Cr"
    patterns = []
    for c in dlm:
        m = c.atoms.get_initial_magnetic_moments()
        assert np.all(m[~cr] == 0) and np.allclose(np.abs(m[cr]), 1.0)
        assert m[cr].sum() == 0  # half up, half down
        qe = c.magnetic_config.qe_starting_magnetization
        qe = np.asarray(qe)
        assert np.allclose(np.abs(qe[cr]), 0.1) and np.all(qe[~cr] == 0)
        assert np.array_equal(np.sign(qe[cr]), np.sign(m[cr]))  # QE gets the signed start
        assert c.metadata["magnetic_parent_candidate_id"] == "c0"  # budgeted with its geometry
        patterns.append(tuple(np.sign(m[cr])))
    assert len(set(patterns)) == 5
    again = expand_magnetic_states([Candidate(candidate_id="c0", atoms=_cr_alloy())], _dlm_cfg(5))
    assert [c.candidate_id for c in again] == [c.candidate_id for c in out]  # resumable
    other = expand_magnetic_states([Candidate(candidate_id="c1", atoms=_cr_alloy())], _dlm_cfg(5))
    other_patterns = {
        tuple(np.sign(c.atoms.get_initial_magnetic_moments()[cr]))
        for c in other
        if c.metadata["magnetic_dlm"]
    }
    assert other_patterns != set(patterns)  # the seed depends on the candidate


def test_dlm_patterns_stop_when_the_cell_has_no_more_distinct_patterns(monkeypatch):
    import matsim_agents.science.magnetism.generators as gen

    draws = []

    class _Counting:
        def __init__(self, rng):
            self.rng = rng

        def choice(self, *args, **kwargs):
            draws.append(1)
            return self.rng.choice(*args, **kwargs)

    real = gen.numpy_rng
    monkeypatch.setattr(gen, "numpy_rng", lambda *a: _Counting(real(*a)))
    atoms = _cr_alloy(2)
    atoms.arrays["atom_id"] = np.arange(len(atoms))
    out = gen.seeded_collinear_alternatives(atoms, "two", {"Cr": 1.0}, n=1000, seed=3)
    assert len(out) == 2  # C(2, 1): up-down and down-up
    assert len(draws) < 100  # stops once both are found, not after 20 * 1000 draws


def test_dlm_patterns_skip_cells_without_two_magnetic_sites():
    cfg = _dlm_cfg(4)
    single = expand_magnetic_states([Candidate(candidate_id="s", atoms=_cr_alloy(1))], cfg)
    assert not any(c.metadata["magnetic_dlm"] for c in single)
    plain = expand_magnetic_states([Candidate(candidate_id="w", atoms=_cr_alloy(0))], cfg)
    assert [c.metadata["magnetic_state"] for c in plain] == ["nonmagnetic"]
    with pytest.raises(ValidationError):
        _dlm_cfg(-1)


def _md_dlm_candidate():
    atoms = _cr_alloy(4)
    signs = np.zeros(len(atoms))
    cr = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "Cr"]
    signs[cr] = [1.0, -1.0, -1.0, 1.0]
    atoms.set_initial_magnetic_moments(0.7 * signs)  # the pattern MD sampled the frame at
    return Candidate(candidate_id="md0", atoms=atoms, metadata={"dlm_spin_flip_fs": 5.0}), signs


def test_md_dlm_frames_are_labelled_in_their_sampled_pattern():
    cand, signs = _md_dlm_candidate()
    out = expand_magnetic_states([cand], _cfg())
    first = out[0]
    assert first.candidate_id == "md0-md-dlm"
    assert first.metadata["magnetic_md_dlm_pattern"] and first.metadata["magnetic_dlm"]
    np.testing.assert_array_equal(np.sign(first.atoms.get_initial_magnetic_moments()), signs)
    # QE starts from the survey polarization with the sampled signs.
    np.testing.assert_allclose(
        first.magnetic_config.polarizations_for_atoms(first.atoms), 0.1 * signs
    )
    first.magnetic_config.check_site_moments(first.atoms)
    assert [c.metadata["magnetic_state"] for c in out[1:]] == ALL_STATES


def test_second_start_runs_each_polarized_state_twice_and_keeps_the_lower_energy():
    from types import SimpleNamespace

    from matsim_agents.workflows.active_learning.magnetic_states import keep_lower_energy_starts

    cfg = ALMagnetismConfig(
        survey=SURVEY,
        states=ALL_STATES,
        nn_cutoff_A=bcc_nn_cutoff(A),
        second_start_qe_magnetization=0.3,
    )
    out = expand_magnetic_states(
        [Candidate(candidate_id="c0", atoms=_cell(["Cr", "Cr", "W", "W"]))], cfg
    )
    ids = [c.candidate_id for c in out]
    assert ids == [
        "c0-nonmagnetic",
        "c0-ferromagnetic",
        "c0-ferromagnetic-start2",
        "c0-antiferromagnetic",
        "c0-antiferromagnetic-start2",
    ]
    by_id = {c.candidate_id: c for c in out}
    for state in ("ferromagnetic", "antiferromagnetic"):
        one, two = by_id[f"c0-{state}"], by_id[f"c0-{state}-start2"]
        p1 = one.magnetic_config.polarizations_for_atoms(one.atoms)
        p2 = two.magnetic_config.polarizations_for_atoms(two.atoms)
        np.testing.assert_array_equal(np.sign(p1), np.sign(p2))
        assert np.max(np.abs(p1)) == 0.1 and np.max(np.abs(p2)) == 0.3
        two.magnetic_config.check_site_moments(two.atoms)
        assert two.metadata["magnetic_parent_candidate_id"] == "c0"

    def frame(cid, energy):
        atoms = by_id[cid].atoms.copy()
        return SimpleNamespace(
            atoms=atoms,
            energy_eV=energy,
            forces_eV_per_A=np.zeros((len(atoms), 3)),
            magmoms_muB=np.zeros(len(atoms)),
            source_work_dir=f"/x/{cid}",
        )

    frames = [
        frame("c0-nonmagnetic", -1.0),
        frame("c0-ferromagnetic", -2.0),
        frame("c0-ferromagnetic-start2", -2.5),  # the larger start wins
        frame("c0-antiferromagnetic", -3.0),  # its second start did not converge
    ]
    kept = keep_lower_energy_starts(frames, out)
    assert [f.source_work_dir.rsplit("/", 1)[1] for f in kept] == [
        "c0-nonmagnetic",
        "c0-ferromagnetic-start2",
        "c0-antiferromagnetic",
    ]
    assert kept[1].atoms.info["magnetic_start_energies_eV"] == {
        "c0-ferromagnetic": -2.0,
        "c0-ferromagnetic-start2": -2.5,
    }
    assert kept[2].atoms.info["magnetic_start_kept"] == "c0-antiferromagnetic"
    assert "magnetic_start_kept" not in kept[0].atoms.info

    # A lower energy without usable moments does not win; both finite energies are recorded.
    broken = frame("c0-ferromagnetic-start2", -9.0)
    broken.magmoms_muB = np.zeros(2)
    kept = keep_lower_energy_starts([frame("c0-ferromagnetic", -2.0), broken], out)
    assert [f.source_work_dir for f in kept] == ["/x/c0-ferromagnetic"]
    assert kept[0].atoms.info["magnetic_start_energies_eV"] == {
        "c0-ferromagnetic": -2.0,
        "c0-ferromagnetic-start2": -9.0,
    }


def test_a_tiny_second_start_is_refused_at_load():
    with pytest.raises(ValidationError):
        ALMagnetismConfig(
            survey=SURVEY,
            states=ALL_STATES,
            nn_cutoff_A=bcc_nn_cutoff(A),
            second_start_qe_magnetization=1e-10,
        )


def test_md_dlm_moments_on_an_unsurveyed_element_are_refused():
    cand, signs = _md_dlm_candidate()
    m = cand.atoms.get_initial_magnetic_moments()
    m[np.flatnonzero(signs == 0)[0]] = 0.2  # a W site with a moment, W not in the survey
    cand.atoms.set_initial_magnetic_moments(m)
    with pytest.raises(ValueError, match=r"\['W'\].*magnetism.survey.elements"):
        expand_magnetic_states([cand], _cfg())


def test_md_dlm_pattern_matching_a_requested_state_is_run_once():
    atoms = _cell(["Cr", "Cr", "W", "W"])
    afm = [c for c in expand_magnetic_states([Candidate("a", atoms.copy())], _cfg())][-1]
    m = afm.atoms.get_initial_magnetic_moments() * 0.7  # same signs, MD sizes
    atoms.set_initial_magnetic_moments(m)
    out = expand_magnetic_states(
        [Candidate("md1", atoms, metadata={"dlm_spin_flip_fs": 5.0})], _cfg()
    )
    ids = [c.candidate_id for c in out]
    assert ids == ["md1-nonmagnetic", "md1-ferromagnetic", "md1-antiferromagnetic"]
    assert out[-1].metadata["magnetic_state_tags"] == ["md1-antiferromagnetic", "md1-md-dlm"]
    assert out[-1].metadata["magnetic_md_dlm_pattern"]
