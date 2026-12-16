import json

import numpy as np
from ase import Atoms
from ase.io import read

from matsim_agents.core.hashing import sha256_file
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.sampling import archive_candidates


def test_archive_roundtrips_predictions_and_preserves_previous_exports(tmp_path):
    candidate = Candidate(
        candidate_id="seed-step1",
        atoms=Atoms("W", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True),
        predicted_energy_eV=-2.0,
        predicted_forces_eV_per_A=[[0.1, 0.2, 0.3]],
        predicted_stress_eV_per_A3=[0.01, 0.02, 0.03, 0, 0, 0],
        predicted_magmoms_muB=[0.4],
        model_id="checkpoint-sha",
        provenance={"sampling_strategy_index": 0},
    )
    first = archive_candidates([candidate], tmp_path, 2)
    original = (first / "structures.extxyz").read_bytes()
    restored = read(first / "structures.extxyz")
    assert restored.get_potential_energy() == -2.0
    np.testing.assert_allclose(restored.get_forces(), [[0.1, 0.2, 0.3]])
    np.testing.assert_allclose(restored.get_stress(), [0.01, 0.02, 0.03, 0, 0, 0])
    np.testing.assert_allclose(restored.get_magnetic_moments(), [0.4])
    assert restored.info["workflow_iteration"] == 2
    assert restored.info["label_source"] == "mlip_prediction"
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["sha256"] == sha256_file(first / "structures.extxyz")
    assert manifest["frames"][0]["model_id"] == "checkpoint-sha"
    from matsim_agents.workflows.active_learning.md_sampler import iter_candidates_from_extxyz

    reloaded = list(iter_candidates_from_extxyz(first / "structures.extxyz"))[0]
    assert reloaded.candidate_id == candidate.candidate_id
    assert reloaded.model_id == candidate.model_id
    assert reloaded.predicted_energy_eV == -2.0
    np.testing.assert_allclose(reloaded.predicted_forces_eV_per_A, [[0.1, 0.2, 0.3]])
    second = archive_candidates([candidate], tmp_path, 2)
    assert first != second
    assert (first / "structures.extxyz").read_bytes() == original


def test_archive_records_missing_predictions_without_inventing_labels(tmp_path):
    candidate = Candidate(candidate_id="geometry-only", atoms=Atoms("W"))
    destination = archive_candidates([candidate], tmp_path, 0)
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["frames"][0]["properties"] == []


def test_scientific_output_is_recognized_as_prior_run_evidence(tmp_path):
    from matsim_agents.workflows.active_learning.resume import _prior_run_artifacts

    archive_candidates([], tmp_path, 0)
    assert "scientific-output" in _prior_run_artifacts(tmp_path)


def test_archive_survives_incomplete_iteration_cleanup(tmp_path):
    from matsim_agents.workflows.active_learning.resume import _scan_resume

    candidate = Candidate(candidate_id="retained", atoms=Atoms("W"))
    destination = archive_candidates([candidate], tmp_path, 0)
    iteration = tmp_path / "iteration_0000"
    iteration.mkdir()
    (iteration / "partial.txt").write_text("interrupted")
    _scan_resume(tmp_path)
    assert not iteration.exists()
    assert (destination / "manifest.json").is_file()
    assert len(read(destination / "structures.extxyz", index=":")) == 1
