import json
from types import SimpleNamespace

import pytest

from matsim_agents.workflows.active_learning.labelling import _time_deferred
from matsim_agents.workflows.active_learning.resume import _scan_resume


def test_pending_selection_preserves_geometry_and_metadata(tmp_path):
    from ase import Atoms

    from matsim_agents.workflows.active_learning.candidates import Candidate
    from matsim_agents.workflows.active_learning.labelling import (
        _load_pending_selection,
        _save_pending_selection,
    )

    candidate = Candidate(
        candidate_id="saved",
        atoms=Atoms("H", positions=[[1, 2, 3]]),
        metadata={"source": "original"},
        uncertainty=0.3,
    )
    path = tmp_path / "pending-selection.json"
    _save_pending_selection(path, [candidate])
    restored = _load_pending_selection(path)[0]
    assert restored.candidate_id == "saved"
    assert restored.atoms.positions.tolist() == [[1, 2, 3]]
    assert restored.metadata == candidate.metadata
    assert restored.uncertainty == 0.3


@pytest.mark.parametrize(
    "notes,code,deferred",
    [
        ("checkpoint refused: only -10 s left for a segment (min_seconds)", -1, True),
        ("checkpoint segment 1 (from scratch, max_seconds 50): stopped", 0, True),
        (
            "checkpoint refused: the input differs from the one its checkpoint was written for",
            -1,
            False,
        ),
        ("S matrix not positive definite", 192, False),
    ],
)
def test_deferred_is_not_a_qe_failure(notes, code, deferred):
    result = SimpleNamespace(converged=False, notes=notes, return_code=code)
    assert _time_deferred(result) is deferred


@pytest.mark.parametrize("status", ["deferred", "running"])
def test_resume_keeps_deferred_iteration_and_archived_work(tmp_path, status):
    iteration = tmp_path / "iteration_0000"
    iteration.mkdir()
    (iteration / "state.json").write_text(json.dumps({"iteration": 0, "status": status}))
    (iteration / "pending-selection.json").write_text("[]")
    checkpoint = iteration / "sampling-evidence"
    checkpoint.write_text("preserve")
    assert _scan_resume(tmp_path) == (0, None)
    assert checkpoint.read_text() == "preserve"


def test_deferred_resume_retains_prior_promoted_model(tmp_path):
    previous = tmp_path / "iteration_0000"
    previous.mkdir()
    (previous / "state.json").write_text(
        json.dumps(
            {
                "iteration": 0,
                "status": "complete",
                "new_logdir": "/saved/model",
            }
        )
    )
    deferred = tmp_path / "iteration_0001"
    deferred.mkdir()
    (deferred / "state.json").write_text(json.dumps({"iteration": 1, "status": "deferred"}))
    from pathlib import Path

    assert _scan_resume(tmp_path) == (1, Path("/saved/model"))


@pytest.mark.parametrize("interrupted", [False, True])
def test_deferred_attempt_reuses_checkpoint_without_spending_budget(
    tmp_path, monkeypatch, interrupted
):
    from ase import Atoms

    from matsim_agents.workflows.active_learning import labelling
    from matsim_agents.workflows.active_learning.candidates import Candidate
    from matsim_agents.workflows.active_learning.iteration_state import IterationState

    iteration = tmp_path / "iteration_0000"
    iteration.mkdir()
    cfg = SimpleNamespace(dft=SimpleNamespace(backend="qe"), loop=SimpleNamespace(fail_fast=True))
    candidate = Candidate(candidate_id="saved", atoms=Atoms("H"))
    monkeypatch.setattr(labelling, "make_backend", lambda cfg: SimpleNamespace(name="qe"))
    monkeypatch.setattr(labelling, "_dft_method_signature", lambda *args: "same-method")
    directories = []

    def stop_at_checkpoint(specs, backend, pool, on_complete):
        for spec in specs:
            directory = Path(spec.work_dir)
            directory.mkdir(parents=True, exist_ok=True)
            if directories:
                assert (directory / "checkpoint").read_text() == "saved"
            (directory / "checkpoint").write_text("saved")
            directories.append(directory)
            result = SimpleNamespace(
                converged=False,
                return_code=0,
                notes="checkpoint segment 1 (from scratch, max_seconds 50): stopped",
            )
            on_complete(spec, result)

    from pathlib import Path

    monkeypatch.setattr(labelling, "run_dft_batch", stop_at_checkpoint)
    placement = SimpleNamespace(pool=lambda name: None)
    for _ in range(2):
        state = IterationState(iteration=0)
        with pytest.raises(labelling.DFTDeferred):
            labelling._label_with_dft(
                cfg, [candidate], iteration, 0, state, placement, attempt_budget=1
            )
        assert state.n_dft_deferred == 1
        assert state.n_dft_failed == 0
        if interrupted:
            from matsim_agents.workflows.active_learning.dft_attempts import update_attempt

            update_attempt(directories[-1].parent, status="running")
    assert directories[0] == directories[1]
    assert len(list((tmp_path / "dft_attempts").glob("*/attempt.json"))) == 1
