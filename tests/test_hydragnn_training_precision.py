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

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("bf16", [False, True])
def test_training_loss_uses_requested_autocast_and_preserves_force_gradients(bf16):
    import torch

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _batch_loss_single_head,
    )

    model = torch.nn.Linear(3, 1)
    seen = []
    batch = SimpleNamespace(
        num_graphs=1,
        pos=torch.randn(3, 3),
        batch=torch.zeros(3, dtype=torch.long),
        energy=torch.tensor([-3.0]),
        forces=torch.zeros(3, 3),
        chemical_composition=torch.zeros(1, 118),
    )

    def forward(graph):
        seen.append(torch.is_autocast_enabled("cpu"))
        output = model(graph.pos.square())
        assert output.dtype == (torch.bfloat16 if bf16 else torch.float32)
        return output.sum().reshape(1, 1)

    dtype = torch.bfloat16 if bf16 else None
    loss = _batch_loss_single_head(forward, batch, 1, 1, autocast_dtype=dtype)
    loss.backward()
    assert seen == [bf16]
    assert torch.isfinite(loss)
    assert torch.isfinite(model.weight.grad).all()
    assert model.weight.grad.abs().sum() > 0
    assert not torch.is_autocast_enabled("cpu")
