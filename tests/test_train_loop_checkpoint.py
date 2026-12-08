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
