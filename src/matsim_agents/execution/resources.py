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

"""Portable descriptions of resources requested by a scientific task."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ResourceRequest:
    """Scheduler-neutral resources required by one execution step."""

    nodes: int = 1
    tasks_per_node: int = 1
    gpus_per_node: int = 0
    walltime: str | None = None
    queue: str | None = None
    account: str | None = None
