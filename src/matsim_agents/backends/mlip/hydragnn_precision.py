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

"""Use the model's resolved autocast dtype without changing master parameters."""

from contextlib import nullcontext


def hydragnn_autocast(device, autocast_dtype):
    if autocast_dtype is None:
        return nullcontext()
    import torch

    return torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype)
