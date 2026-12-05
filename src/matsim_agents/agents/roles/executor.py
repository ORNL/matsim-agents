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

"""Executor agent.

Pops the next task from ``pending_tasks`` and dispatches it to the
appropriate tool: "relax" runs an MLIP relaxation, "properties" runs a
materials-properties config with the run's MLIP, and "mcp_tool" /
"mcp_resource" go to the run's MCP session manager, which authorizes them
before any external call. MCP tasks need no MLIP selection.
"""

from __future__ import annotations

import os

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from matsim_agents.agents.state import MatSimState
from matsim_agents.backends.mcp.tasks import MCP_TASK_KINDS, execute_mcp_task
from matsim_agents.backends.mlip.config import MLIPConfig, load_mlip_config, parse_mlip_config
from matsim_agents.backends.mlip.relaxation import RelaxStructureInput, relax_with_mlip


def _mlip_config(cfg: dict) -> MLIPConfig:
    """The run's MLIP selection, or the mlip block named by MATSIM_MLIP_CONFIG."""
    if cfg.get("mlip") is not None:
        return parse_mlip_config(cfg["mlip"])
    path = os.environ.get("MATSIM_MLIP_CONFIG")
    if path:
        return load_mlip_config(path)
    raise ValueError(
        "Missing MLIP selection. Pass --mlip-config or set MATSIM_MLIP_CONFIG to a YAML "
        "file with an mlip block."
    )


def executor_node(state: MatSimState, config: RunnableConfig = None) -> dict:
    if not state.pending_tasks:
        return {}

    task = state.pending_tasks[0]
    remaining = state.pending_tasks[1:]
    cfg = (config or {}).get("configurable", {}) if config else {}

    if task.kind in MCP_TASK_KINDS:
        record = execute_mcp_task(cfg.get("mcp_client"), task)
        return {
            "pending_tasks": remaining,
            "mcp_results": [record],
            "iteration": state.iteration + 1,
            "messages": [AIMessage(content=f"[executor] {record.summary_line()}")],
        }

    mlip = _mlip_config(cfg)

    if task.kind == "properties":
        return _run_properties(task, mlip, remaining, state.iteration)

    if task.kind != "relax":
        return {
            "pending_tasks": remaining,
            "messages": [AIMessage(content=f"[executor] skipping unsupported task: {task.kind}")],
        }

    args = RelaxStructureInput(
        structure_path=task.structure_path,
        mlip=mlip,
        optimizer=task.optimizer,
        maxiter=task.maxiter,
        maxstep=task.maxstep,
        charge=task.charge,
        spin=task.spin,
        random_displacement=task.random_displacement,
        displacement_seed=task.displacement_seed,
        output_dir=cfg.get("output_dir"),
    )

    result = relax_with_mlip(args)
    msg = (
        f"[executor] relaxed {result.structure_path} -> "
        f"E={result.final_energy_eV:.4f} eV, |F|max={result.final_max_force_eV_per_A:.4f} eV/Å, "
        f"{result.num_steps} step(s)."
    )
    return {
        "pending_tasks": remaining,
        "results": [result],
        "iteration": state.iteration + 1,
        "messages": [AIMessage(content=msg)],
    }


def _run_properties(task, mlip: MLIPConfig, remaining: list, iteration: int) -> dict:
    """Run a materials-properties config; the run's MLIP replaces the file's own block."""
    from matsim_agents.workflows.materials_properties import (
        load_materials_properties_config,
        run_properties,
    )

    if not task.config_path:
        return {
            "pending_tasks": remaining,
            "messages": [AIMessage(content="[executor] properties task without config_path")],
        }
    cfg = load_materials_properties_config(task.config_path, mlip=mlip.model_dump(mode="json"))
    summary = run_properties(cfg, log=lambda _line: None)
    stages = ", ".join(
        f"{s['name']}={s['status']}" + ("" if s["converged"] is not False else " (unconverged)")
        for s in summary["stages"]
    )
    return {
        "pending_tasks": remaining,
        "property_runs": [{"config_path": task.config_path, **summary}],
        "iteration": iteration + 1,
        "messages": [
            AIMessage(
                content=f"[executor] properties {task.config_path}: {stages}; "
                f"results in {cfg.output_dir}"
            )
        ],
    }
