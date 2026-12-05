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

"""Install Aurora's TorchComms rank compatibility in every Python worker."""

import os

if os.environ.get("TORCH_DISTRIBUTED_USE_TORCHCOMMS") == "1":
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d
    from torchcomms_rank_patch import install_torchcomms_group_rank_patch

    install_torchcomms_group_rank_patch(c10d, dist)