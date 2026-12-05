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

"""Planner agent.

Turns a free-form objective into a concrete list of :class:`TaskSpec`
items. Uses an LLM with structured output for robustness; falls back to a
deterministic plan when no LLM is configured: one relax task per structure file and one
properties task per materials-properties YAML config named in the objective.
"""

from __future__ import annotations

import os

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from matsim_agents.agents.state import MatSimState, TaskSpec
from matsim_agents.backends.mcp.tasks import planner_catalog


class _Plan(BaseModel):
    tasks: list[TaskSpec] = Field(default_factory=list)
    rationale: str = ""


_TASKS_PROMPT = """You are the planning agent of a materials-discovery system.
Decompose the user's objective into an ordered list of atomistic tasks.
Available task kinds:
  - "relax": run HydraGNN-driven structure relaxation on a structure file
  - "properties": run a materials-properties YAML config (config_path): model lattice
    parameter, phonons/QHA, surfaces, stacking faults, grain boundaries, loops, alloy
    Monte Carlo and MD diffusion, with the run's MLIP
  - "analyze": summarize results so far
  - "report": produce the final report
"""
_RELAX_RULE = """Always emit at least one "relax" task pointing at a real structure path
mentioned in the objective, or a "properties" task when the objective names a
materials-properties config file."""
_SYSTEM_PROMPT = _TASKS_PROMPT + _RELAX_RULE


def _system_prompt(mcp_catalog: str | None) -> str:
    if mcp_catalog is None:
        return _SYSTEM_PROMPT
    # With approved MCP tools an objective may need no relaxation at all, so the
    # relax rule is replaced by the MCP section's own rule for relax tasks.
    return _TASKS_PROMPT.rstrip() + "\n" + mcp_catalog


def _fallback_tasks(objective: str) -> tuple[list[TaskSpec], list[str]]:
    """Tasks for the file paths in the objective, and notes on YAML files that were skipped."""
    from matsim_agents.workflows.materials_properties import load_materials_properties_config

    tasks: list[TaskSpec] = []
    notes: list[str] = []
    for tok in objective.split():
        ext = os.path.splitext(tok)[1].lower()
        if ext in _STRUCTURE_EXTENSIONS:
            tasks.append(TaskSpec(kind="relax", structure_path=tok))
        elif ext in {".yaml", ".yml"}:
            try:
                # The executor replaces the file's mlip block with the run's selection.
                load_materials_properties_config(tok, mlip={})
            except Exception as exc:  # noqa: BLE001 - any failure means "not runnable"
                notes.append(f"{tok} is not a loadable materials-properties config ({exc!s})")
                continue
            tasks.append(TaskSpec(kind="properties", config_path=tok))
    return tasks, notes


_STRUCTURE_EXTENSIONS = {".vasp", ".cif", ".xyz", ".extxyz", ".poscar", ".pdb"}


def planner_node(state: MatSimState, config: RunnableConfig = None) -> dict:
    if not state.objective:
        return {"plan": [], "pending_tasks": []}
    cfg = (config or {}).get("configurable", {}) if config else {}
    mcp_catalog = planner_catalog(cfg.get("mcp_client"))

    try:
        from matsim_agents.backends.llm.provider import get_chat_model

        llm = get_chat_model(
            provider=state.llm_provider,
            model=state.llm_model,
            base_url=state.llm_base_url,
        ).with_structured_output(_Plan)
        plan: _Plan = llm.invoke(
            [
                SystemMessage(content=_system_prompt(mcp_catalog)),
                AIMessage(content=f"Objective: {state.objective}"),
            ]
        )
        tasks = plan.tasks
        rationale = plan.rationale
    except Exception as exc:  # pragma: no cover - LLM is optional
        tasks, notes = _fallback_tasks(state.objective)
        rationale = f"LLM unavailable ({exc!s}); falling back to default plan."
        if notes:
            rationale += " Skipped: " + "; ".join(notes) + "."

    return {
        "plan": tasks,
        "pending_tasks": list(tasks),
        "messages": [
            AIMessage(content=f"[planner] {rationale or f'{len(tasks)} task(s) queued.'}")
        ],
    }
