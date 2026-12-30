import pytest

from matsim_agents.workflows.radiation import cascade_workers


def test_cascade_pool_selects_rocr_mask(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = []
    monkeypatch.setattr(cascade_workers, "worker_count", lambda: 2)
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(
        cascade_workers,
        "child_mask_environment",
        lambda env, **_: seen.append(dict(env)) or dict(env),
    )
    with cascade_workers.pool() as workers:
        assert workers.concurrency == 2
    assert seen == [{"ROCR_VISIBLE_DEVICES": "0"}, {"ROCR_VISIBLE_DEVICES": "1"}]


def test_cascade_pool_selects_cuda_mask(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = []
    monkeypatch.setattr(cascade_workers, "worker_count", lambda: 2)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        cascade_workers,
        "child_mask_environment",
        lambda env, **_: seen.append(dict(env)) or dict(env),
    )
    with cascade_workers.pool() as workers:
        assert workers.concurrency == 2
    assert seen == [{"CUDA_VISIBLE_DEVICES": "0"}, {"CUDA_VISIBLE_DEVICES": "1"}]


def test_cpu_model_uses_serial_pool(monkeypatch):
    potential = type(
        "Potential",
        (),
        {"backend": "mlip", "mlip": type("MLIP", (), {"device": "cpu"})()},
    )()
    monkeypatch.setattr(
        cascade_workers,
        "pool",
        lambda: (_ for _ in ()).throw(AssertionError("parallel pool built")),
    )
    assert cascade_workers.pool_for(potential).uses_workers is False
