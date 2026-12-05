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

"""HPC-neutral execution, scientific-contract, and provenance interfaces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from matsim_agents.core.contracts import (
    ApprovalPolicy,
    ComputeBudget,
    EvidenceLevel,
    ProvenanceRecord,
    ValidationRecord,
    WorkflowResult,
    WorkflowStatus,
)
from matsim_agents.execution.allocation import Allocation, discover_allocation
from matsim_agents.execution.iri import IRIError, IRIFacility, IRIPlatform, IRIWaitTimeout
from matsim_agents.execution.provenance import RunStore, append_jsonl_record
from matsim_agents.execution.resources import ResourceRequest
from matsim_agents.execution.run_directory import ScientificRunDirectory, make_run_id


@runtime_checkable
class ExecutionPlatform(Protocol):
    """Scheduler-neutral contract for an HPC deployment target.

    Each concrete platform (Perlmutter/SLURM, Frontier/PBS, Aurora/PBS, …)
    provides a :meth:`submit` that dispatches a command and returns an
    opaque job identifier.  The platform is also the source of truth for
    what resources are actually available to the current allocation.
    """

    name: str

    def submit(
        self,
        command: Sequence[str],
        *,
        resources: ResourceRequest,
        workdir: str,
        env: dict[str, str] | None = None,
    ) -> str:
        """Submit *command* and return an opaque job identifier."""
        ...

    def available_resources(self) -> ResourceRequest:
        """Return the resources visible to the current allocation."""
        ...


__all__ = [
    "ApprovalPolicy",
    "Allocation",
    "ComputeBudget",
    "EvidenceLevel",
    "ExecutionPlatform",
    "IRIError",
    "IRIFacility",
    "IRIPlatform",
    "IRIWaitTimeout",
    "ProvenanceRecord",
    "ResourceRequest",
    "RunStore",
    "ScientificRunDirectory",
    "ValidationRecord",
    "WorkflowResult",
    "WorkflowStatus",
    "append_jsonl_record",
    "discover_allocation",
    "make_run_id",
]
