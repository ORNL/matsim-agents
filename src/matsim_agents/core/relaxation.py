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

"""Backend-neutral result of an atomistic structure relaxation."""

from __future__ import annotations

from pydantic import BaseModel


class RelaxationResult(BaseModel):
    """Outcome of a single atomistic structure relaxation."""

    structure_path: str
    optimized_structure_path: str
    trajectory_path: str
    log_csv_path: str
    final_energy_eV: float
    final_max_force_eV_per_A: float
    num_steps: int
    converged: bool
    termination_reason: str | None = None
    notes: str | None = None
