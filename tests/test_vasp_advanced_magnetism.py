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

"""Spin-spiral and DLM requests executed by the VASP backend, with the VASP run replaced."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.units import kB

from matsim_agents.backends.dft.base import DFTResult
from matsim_agents.backends.dft.config import VASPConfig
from matsim_agents.backends.dft.vasp_advanced_magnetism import (
    VASPAdvancedMagnetismBackend,
    dlm_sign_patterns,
    spiral_initial_vectors,
)
from matsim_agents.execution.placement import ProcessLaunch
from matsim_agents.science.magnetism.advanced import (
    DLMEnsembleRequest,
    SpinSpiralRequest,
    execute_dlm,
    execute_spin_spiral,
)

LAUNCH = ProcessLaunch(hosts=("node",), devices=(), ranks_per_node=1, threads_per_rank=1)


def _cell():
    """O first in the file, so POSCAR order (Fe Fe Fe Fe O) differs from input order."""
    atoms = Atoms(
        "OFe4",
        scaled_positions=((0.5, 0.5, 0.5), (0, 0, 0), (0, 0.5, 0), (0.5, 0, 0), (0.5, 0.5, 0)),
        cell=(4.0, 4.0, 4.0),
        pbc=True,
    )
    atoms.set_array("atom_id", np.asarray((50, 10, 20, 30, 40), dtype=int))
    return atoms


def _result(spec, *, energy=-1.0, converged=True, magmoms=None, vectors=None):
    return DFTResult(
        backend="vasp",
        work_dir=spec.work_dir,
        return_code=0,
        converged=converged,
        energy_eV=energy,
        forces_eV_per_A=None,
        stress_eV_per_A3=None,
        n_atoms=len(spec.atoms),
        wall_time_sec=1.0,
        final_atoms=None,
        magmoms_muB=magmoms,
        magmom_vectors_muB=vectors,
    )


def _backend(tmp_path, run_job):
    cfg = VASPConfig(
        vasp_bin=tmp_path / "vasp_std",
        vasp_wrapper=tmp_path / "wrapper.sh",
        incar_template=tmp_path / "INCAR",
        potcar_dir=tmp_path,
    )
    return VASPAdvancedMagnetismBackend(
        cfg, structures={"s1": _cell()}, work_root=tmp_path / "runs", launch=LAUNCH, run_job=run_job
    )


def _spiral(**changes):
    fields = {
        "structure_id": "s1",
        "method_signature": "vasp:test",
        "atom_ids": (10, 20, 30, 40, 50),
        "moment_magnitudes_muB": (2.0, 2.0, 2.0, 2.0, 0.1),
        "q_vector_reciprocal_lattice": (0.0, 0.25, 0.0),
        "rotation_axis": (0.0, 0.0, 2.0),
    }
    return SpinSpiralRequest(**{**fields, **changes})


def _dlm(**changes):
    fields = {
        "structure_id": "s1",
        "method_signature": "vasp:test",
        "atom_ids": (10, 20, 30, 40, 50),
        "species": ("Fe", "Fe", "Fe", "Fe", "O"),
        "moment_magnitudes_muB": (2.0, 2.0, 2.0, 2.0, 0.1),
        "temperature_K": 600.0,
        "n_configurations": 3,
        "seed": 7,
    }
    return DLMEnsembleRequest(**{**fields, **changes})


def test_spiral_initial_vectors_rotate_in_plane_with_q_dot_tau():
    request = _spiral(phase_origin_rad=math.pi / 2)
    vectors = np.asarray(spiral_initial_vectors(_cell(), request))
    # atom 20 and 40 sit at fractional y = 0.5: an eighth of a turn further for q = (0, 1/4, 0).
    expected = np.asarray(
        ((0, 2, 0), (-math.sqrt(2), math.sqrt(2), 0), (0, 2, 0), (-math.sqrt(2), math.sqrt(2), 0))
    )
    assert np.allclose(vectors[:4], expected)
    assert np.allclose(np.linalg.norm(vectors, axis=1), request.moment_magnitudes_muB)
    assert np.all(vectors[:, 2] == 0.0)


def test_spin_spiral_runs_one_generalized_bloch_job(tmp_path):
    calls = []
    # Moments as VASP would return them after restoring input order: O, Fe, Fe, Fe, Fe.
    returned = np.asarray(((0, 0, 0.0), (2.2, 0, 0), (1.5, 1.5, 0), (2.1, 0, 0), (1.4, 1.4, 0)))

    def run_job(spec, incar):
        calls.append((spec, incar))
        return _result(spec, energy=-41.5, vectors=returned)

    request = _spiral()
    backend = _backend(tmp_path, run_job)
    evidence = execute_spin_spiral(request, backend)

    ((spec, incar),) = calls
    directory = Path(spec.work_dir)
    assert directory.name == "run" and directory.parent.parent == tmp_path / "runs"
    assert directory.parent.name.startswith("spin_spiral-")
    # Another request never reuses the directory of this one.
    backend.execute_spin_spiral(_spiral(q_vector_reciprocal_lattice=(0.0, 0.5, 0.0)))
    assert calls[-1][0].work_dir != spec.work_dir
    del calls[-1]
    assert spec.magnetic_config.magnetism_model == "noncollinear"
    assert (incar["LSPIRAL"], incar["LNONCOLLINEAR"], incar["LSORBIT"]) == (
        ".TRUE.",
        ".TRUE.",
        ".FALSE.",
    )
    assert (incar["QSPIRAL"], incar["LZEROZ"], incar["ISYM"]) == ("0 0.25 0", ".TRUE.", -1)
    # POSCAR order Fe(10) Fe(20) Fe(30) Fe(40) O(50); every atom at fractional y = 0.5 is
    # an eighth of a turn on for q = (0, 1/4, 0).
    magmom = np.asarray(incar["MAGMOM"].split(), dtype=float).reshape(5, 3)
    root2 = math.sqrt(2)
    phased = (
        (2, 0, 0),
        (root2, root2, 0),
        (2, 0, 0),
        (root2, root2, 0),
        (0.05 * root2,) * 2 + (0,),
    )
    assert np.allclose(magmom, phased, atol=1e-9)

    assert json.loads(json.dumps(evidence)) == evidence
    assert evidence["energy_eV"] == -41.5
    assert evidence["q_vector_reciprocal_lattice"] == [0.0, 0.25, 0.0]
    assert evidence["spin_frame"]["z_axis"] == [0.0, 0.0, 1.0]
    assert evidence["atom_ids"] == [10, 20, 30, 40, 50]
    assert evidence["site_moment_vectors_rotating_frame_muB"] == returned[[1, 2, 3, 4, 0]].tolist()
    assert np.allclose(evidence["initial_moment_vectors_muB"], phased, atol=1e-9)
    # VASP prints the rotating frame; the moment at an atom is that turned by 2*pi*q.tau.
    assert np.allclose(
        evidence["site_moment_vectors_muB"],
        ((2.2, 0, 0), (0, 1.5 * root2, 0), (2.1, 0, 0), (0, 1.4 * root2, 0), (0, 0, 0)),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("result", "match"),
    [
        ({"converged": False, "vectors": np.zeros((5, 3))}, "did not converge"),
        ({"vectors": None}, "printed no site moments"),
    ],
)
def test_spin_spiral_refuses_an_unusable_run(tmp_path, result, match):
    backend = _backend(tmp_path, lambda spec, incar: _result(spec, **result))
    with pytest.raises(RuntimeError, match=match):
        execute_spin_spiral(_spiral(), backend)


def test_requests_must_match_the_registered_structure(tmp_path):
    backend = _backend(tmp_path, lambda spec, incar: pytest.fail("must not run"))
    with pytest.raises(ValueError, match="no structure registered"):
        backend.execute_spin_spiral(_spiral(structure_id="other"))
    with pytest.raises(ValueError, match="atom_ids do not match"):
        backend.execute_spin_spiral(
            _spiral(atom_ids=(10, 20, 30, 40), moment_magnitudes_muB=(2.0,) * 4)
        )
    with pytest.raises(ValueError, match="species do not match"):
        backend.execute_dlm(_dlm(species=("Fe", "Fe", "Fe", "O", "Fe")))


def test_dlm_sign_patterns_are_seeded_balanced_and_distinct():
    request = _dlm()
    patterns = dlm_sign_patterns(request)
    assert patterns == dlm_sign_patterns(request)
    assert patterns != dlm_sign_patterns(_dlm(seed=8))
    assert len(patterns) == 3
    for pattern in patterns:
        assert sum(pattern[:4]) == 0  # two up, two down on the Fe sublattice
        assert pattern[4] in (1, -1)  # the unpaired atom of a species takes a drawn sign
    distinct = {pattern for pattern in patterns} | {tuple(-s for s in p) for p in patterns}
    assert len(distinct) == 6
    with pytest.raises(ValueError, match="distinct balanced DLM patterns"):
        dlm_sign_patterns(_dlm(n_configurations=50))


def test_dlm_sign_patterns_draw_the_majority_sign_of_odd_groups():
    """One atom of each of two species: parallel and antiparallel are both sampled."""
    request = _dlm(
        atom_ids=(1, 2), species=("Fe", "Co"), moment_magnitudes_muB=(2.0, 1.5), n_configurations=2
    )
    assert {pattern[0] * pattern[1] for pattern in dlm_sign_patterns(request)} == {1, -1}


def test_dlm_runs_the_ensemble_and_reports_a_free_energy(tmp_path):
    calls = []
    energies = iter((-40.0, -40.4, -40.2))

    def run_job(spec, incar):
        calls.append((spec, incar))
        by_id = dict(
            zip(
                spec.magnetic_config.atom_ids,
                spec.magnetic_config.initial_moments_muB,
                strict=True,
            )
        )
        # Input order of the structure is O(50), Fe(10), Fe(20), Fe(30), Fe(40).
        moments = np.asarray([1.1 * by_id[atom_id] for atom_id in (50, 10, 20, 30, 40)])
        return _result(spec, energy=next(energies), magmoms=moments)

    request = _dlm()
    evidence = execute_dlm(request, _backend(tmp_path, run_job))

    patterns = dlm_sign_patterns(request)
    assert [spec.job_id for spec, _ in calls] == ["dlm_0000", "dlm_0001", "dlm_0002"]
    parents = {Path(spec.work_dir).parent for spec, _ in calls}
    assert len(parents) == 1 and parents.pop().name.startswith("dlm-")
    assert [Path(spec.work_dir).name for spec, _ in calls] == ["dlm_0000", "dlm_0001", "dlm_0002"]
    for (spec, incar), pattern, entry in zip(
        calls, patterns, evidence["configurations"], strict=True
    ):
        assert spec.magnetic_config.magnetism_model == "collinear"
        assert incar["ISPIN"] == 2
        signed = [m * s for m, s in zip(request.moment_magnitudes_muB, pattern, strict=True)]
        assert np.allclose(np.asarray(str(incar["MAGMOM"]).split(), dtype=float), signed)
        assert entry["initial_signs"] == list(pattern)
        assert np.allclose(entry["site_moments_muB"], 1.1 * np.asarray(signed))

    entropy = 5 * kB * math.log(2.0)
    assert json.loads(json.dumps(evidence)) == evidence
    assert evidence["mean_energy_eV"] == pytest.approx(-40.2)
    assert evidence["energy_std_eV"] == pytest.approx(0.2)
    assert evidence["magnetic_entropy_eV_per_K"] == pytest.approx(entropy)
    assert evidence["free_energy_eV"] == pytest.approx(-40.2 - 600.0 * entropy)


def test_dlm_refuses_a_configuration_that_did_not_converge(tmp_path):
    backend = _backend(tmp_path, lambda spec, incar: _result(spec, converged=False))
    with pytest.raises(RuntimeError, match="dlm_0000 did not converge"):
        execute_dlm(_dlm(), backend)


@pytest.mark.parametrize("collapsed", [(1.0, 1.0, 1.0, 1.0, 1.0), (0.0,) * 5])
def test_dlm_refuses_a_configuration_that_left_its_sampled_pattern(tmp_path, collapsed):
    """MAGMOM only starts the spins; a ferromagnetic or nonmagnetic collapse is not a sample."""
    backend = _backend(tmp_path, lambda spec, incar: _result(spec, magmoms=np.asarray(collapsed)))
    with pytest.raises(RuntimeError, match="dlm_0000 left its sampled moment pattern"):
        execute_dlm(_dlm(), backend)


def test_dlm_accepts_a_globally_flipped_configuration(tmp_path):
    def run_job(spec, incar):
        by_id = dict(
            zip(
                spec.magnetic_config.atom_ids,
                spec.magnetic_config.initial_moments_muB,
                strict=True,
            )
        )
        return _result(spec, magmoms=np.asarray([-by_id[i] for i in (50, 10, 20, 30, 40)]))

    assert len(execute_dlm(_dlm(), _backend(tmp_path, run_job))["configurations"]) == 3
