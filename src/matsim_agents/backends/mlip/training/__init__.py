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

"""Standalone MLIP fine-tuning programs (UMA, MACE, HydraGNN) and their cost tracking.

Each ``finetune_*`` module is both an importable function and a CLI
(``python -m matsim_agents.backends.mlip.training.finetune_<model>``) invoked by
:mod:`matsim_agents.workflows.active_learning.trainer` or the facility launchers.
"""
