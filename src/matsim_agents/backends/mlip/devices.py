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

"""Accelerator selection shared by HydraGNN inference and fine-tuning."""

from __future__ import annotations

ACCELERATOR_TYPES = frozenset({"cuda", "xpu"})


def default_torch_device() -> str:
    """Return ``"cuda"``, then ``"xpu"`` (Intel GPUs), else ``"cpu"``."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cpu"
