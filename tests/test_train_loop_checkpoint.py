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
"""A fine-tune killed mid-run and resumed from its epoch checkpoint ends with the same weights."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import matsim_agents.backends.mlip.training.train_loop as tl  # noqa: E402


class _Batch:
    def __init__(self, x, y):
        self.x, self.y, self.num_graphs = x, y, len(x)

    def to(self, dev):
        return self


def _data(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, generator=g)
    return [_Batch(x[i : i + 8], x[i : i + 8].sum(1, keepdim=True)) for i in range(0, n, 8)]


def _loss(model, batch):
    return ((model(batch.x) - batch.y) ** 2).mean()


def _make(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    return model, opt, torch.optim.lr_scheduler.StepLR(opt, 3, 0.5)


KW = dict(dev="cpu", n_train=64, n_val=16, train_mode=True, epochs=10)


def test_completed_training_keeps_readable_epoch_history(tmp_path):
    import json

    model, optimizer, scheduler = _make()
    training, validation = _data(64, 0), _data(16, 1)
    checkpoint = tmp_path / "train-checkpoint.pt"
    tl.train_keep_best(
        model,
        training,
        validation,
        optimizer,
        _loss,
        scheduler=scheduler,
        checkpoint_path=checkpoint,
        checkpoint_key={"run": "history"},
        **KW,
    )
    history = json.loads((tmp_path / "training-history.json").read_text())
    assert history["status"] == "completed"
    health = history["training_health"]
    assert health["epochs_completed"] == KW["epochs"]
    assert health["initial_validation_loss"] > health["best_validation_loss"]
    assert health["improvement_over_initializer"] > 0
    assert history["checkpoint_key"]["run"] == "history"
    assert [row["epoch"] for row in history["epochs"]] == list(range(1, KW["epochs"] + 1))
    assert all("learning_rate" in row and "training_loss" in row for row in history["epochs"])


def test_killed_and_resumed_run_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    tr, va = _data(64, 0), _data(16, 1)
    m, o, s = _make()
    tl.train_keep_best(m, tr, va, o, _loss, scheduler=s, **KW)
    reference = m.weight.detach().clone()
    ckpt = tmp_path / "train-checkpoint.pt"
    real = tl._save_checkpoint
    saved = {"n": 0}

    def kill_after_four(path, payload):
        real(path, payload)
        saved["n"] += 1
        if saved["n"] == 4:
            raise KeyboardInterrupt

    monkeypatch.setattr(tl, "_save_checkpoint", kill_after_four)
    m, o, s = _make()
    with pytest.raises(KeyboardInterrupt):
        tl.train_keep_best(
            m, tr, va, o, _loss, scheduler=s, checkpoint_path=ckpt, checkpoint_key={"run": 1}, **KW
        )
    assert ckpt.is_file()
    monkeypatch.setattr(tl, "_save_checkpoint", real)
    m, o, s = _make(seed=123)  # another init: the resume must take everything from the checkpoint
    tl.train_keep_best(
        m, tr, va, o, _loss, scheduler=s, checkpoint_path=ckpt, checkpoint_key={"run": 1}, **KW
    )
    assert torch.allclose(m.weight, reference, atol=1e-7)
    history = json.loads((tmp_path / "training-history.json").read_text())
    assert [row["epoch"] for row in history["epochs"]] == list(range(1, KW["epochs"] + 1))


def test_checkpoint_of_another_run_is_refused(tmp_path):
    tr, va = _data(64, 0), _data(16, 1)
    ckpt = tmp_path / "train-checkpoint.pt"
    m, o, s = _make()
    tl.train_keep_best(
        m, tr, va, o, _loss, scheduler=s, checkpoint_path=ckpt, checkpoint_key={"run": 1}, **KW
    )
    with pytest.raises(ValueError, match="belongs to another run"):
        tl.train_keep_best(
            m, tr, va, o, _loss, scheduler=s, checkpoint_path=ckpt, checkpoint_key={"run": 2}, **KW
        )


def test_validation_plateau_stops_early_and_records_trial_report():
    class ConstantModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return self.weight * x

    class PlateauScheduler:
        def __init__(self):
            self.values = []

        def step(self, value):
            self.values.append(float(value))

    model = ConstantModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = PlateauScheduler()
    report = SimpleNamespace(extra={})
    batch = _Batch(torch.zeros(1, 1), torch.ones(1, 1))

    def constant_loss(model, batch):
        return model.weight * 0 + 1

    tl.train_keep_best(
        model,
        [batch],
        [batch],
        optimizer,
        constant_loss,
        dev="cpu",
        epochs=10,
        n_train=1,
        n_val=1,
        train_mode=True,
        scheduler=scheduler,
        scheduler_step_on_validation=True,
        early_stopping_patience=2,
        min_delta=1e-4,
        report=report,
    )

    assert scheduler.values == [1.0, 1.0, 1.0]
    assert report.extra["best_validation_loss"] == 1.0
    assert report.extra["best_epoch"] == 1
    assert report.extra["epochs_completed"] == 3
    assert report.extra["stop_reason"] == "validation_loss_plateau"
    assert report.extra["validation_history"] == [1.0, 1.0, 1.0]


def _plateau_run(tmp_path, **kw):
    m, o, _ = _make()
    va = _data(16, 1)
    return (
        m,
        o,
        dict(
            train_loader=_data(64, 0),
            val_loader=va,
            checkpoint_path=tmp_path / "train-checkpoint.pt",
            checkpoint_key={"run": 1},
            early_stopping_patience=1,
            min_delta=1e9,  # nothing counts as an improvement after epoch 1
            **KW,
            **kw,
        ),
    )


def test_resume_after_an_early_stop_does_not_train_further(tmp_path):
    m, o, kw = _plateau_run(tmp_path)
    tr, va = kw.pop("train_loader"), kw.pop("val_loader")
    r1 = SimpleNamespace(extra={})
    tl.train_keep_best(m, tr, va, o, _loss, report=r1, **kw)
    assert r1.extra["stop_reason"] == "validation_loss_plateau"
    stopped = m.weight.detach().clone()
    r2 = SimpleNamespace(extra={})
    tl.train_keep_best(
        m, tr, va, o, _loss, report=r2, **kw
    )  # job killed before the checkpoint was removed
    assert r2.extra["epochs_completed"] == r1.extra["epochs_completed"]
    assert torch.equal(m.weight, stopped)


def test_diverged_run_is_not_saved():
    m, o, _ = _make()

    def nan_loss(model, batch):
        return _loss(model, batch) * float("nan")

    with pytest.raises(RuntimeError, match="diverged"):
        tl.train_keep_best(m, _data(64, 0), _data(16, 1), o, nan_loss, **KW)


def test_older_checkpoint_format_is_refused_by_version(tmp_path):
    ckpt = tmp_path / "train-checkpoint.pt"
    torch.save({"version": 1, "key": {}}, ckpt)
    m, o, s = _make()
    with pytest.raises(ValueError, match="format version 1"):
        tl.train_keep_best(
            m, _data(64, 0), _data(16, 1), o, _loss, scheduler=s, checkpoint_path=ckpt, **KW
        )


def test_warmup_then_plateau_ramps_and_resumes():
    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import _WarmupThenPlateau

    def make():
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=1.0)
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=0)
        return opt, _WarmupThenPlateau(opt, 4, plateau)

    opt, s = make()
    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(4):
        s.batch_step()
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs == [0.25, 0.5, 0.75, 1.0, 1.0]
    s.step(1.0)
    s.step(1.0)
    assert opt.param_groups[0]["lr"] == 0.5
    opt2, s2 = make()
    opt2.load_state_dict(opt.state_dict())
    s2.load_state_dict(s.state_dict())
    s2.step(1.0)
    assert s2.steps == 4 and opt2.param_groups[0]["lr"] == 0.25


def test_resumed_run_reports_the_wall_time_of_every_segment(tmp_path, monkeypatch):
    from matsim_agents.backends.mlip.training.cost import CostReport, track_cost

    tr, va = _data(64, 0), _data(16, 1)
    ckpt = tmp_path / "train-checkpoint.pt"
    real = tl._save_checkpoint
    saved = {"n": 0}

    def kill_after_four(path, payload):
        payload["wall_time_s"] = 100.0  # pretend the first segment ran for 100 s
        real(path, payload)
        saved["n"] += 1
        if saved["n"] == 4:
            raise KeyboardInterrupt

    monkeypatch.setattr(tl, "_save_checkpoint", kill_after_four)
    m, o, s = _make()
    with pytest.raises(KeyboardInterrupt):
        tl.train_keep_best(m, tr, va, o, _loss, scheduler=s, checkpoint_path=ckpt, **KW)
    monkeypatch.setattr(tl, "_save_checkpoint", real)
    report = CostReport(model_backend="hydragnn", dataset_label="test")
    with track_cost(report):
        tl.train_keep_best(
            m, tr, va, o, _loss, scheduler=s, checkpoint_path=ckpt, report=report, **KW
        )
    assert report.extra["resumed_wall_time_s"] == 100.0
    assert report.wall_time_s >= 100.0
