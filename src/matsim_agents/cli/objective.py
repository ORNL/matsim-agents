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

"""``objective``: a natural-language objective through the planner -> executor -> analyst graph."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.panel import Panel

from matsim_agents.cli._app import app, console
from matsim_agents.cli.options import (
    load_mlip_option,
    opt_mlip_config,
    path_or_none,
)

if TYPE_CHECKING:
    from matsim_agents.backends.mcp.session import MCPSessionManager
    from matsim_agents.backends.mlip.config import MLIPConfig


def _start_mcp(
    mcp_config: Path | None, output_dir: Path | None, audit_path: Path | None
) -> MCPSessionManager | None:
    """Connect to the configured MCP servers, or return None when none are configured."""
    if mcp_config is None:
        return None
    from matsim_agents.backends.mcp.config import load_mcp_config
    from matsim_agents.backends.mcp.records import MCPAuditLog

    try:
        config = load_mcp_config(mcp_config)
    except (OSError, ValueError) as error:
        raise typer.BadParameter(str(error), param_hint="--mcp-config") from error
    try:
        from matsim_agents.backends.mcp.session import MCPSessionManager
    except ImportError as error:
        raise typer.BadParameter(
            f"MCP support needs the optional extra: pip install 'matsim-agents[mcp]' ({error})",
            param_hint="--mcp-config",
        ) from error
    mcp_dir = (output_dir or Path("./outputs")) / "mcp"
    audit = MCPAuditLog(audit_path or mcp_dir / "mcp_audit.jsonl", secrets=config.secret_values())
    manager = MCPSessionManager(config, audit=audit, log_dir=mcp_dir)
    manager.start()
    for name, status in manager.server_status().items():
        state = "connected" if status["connected"] else f"unavailable ({status['error']})"
        console.print(f"MCP server {name} [{status['transport']}]: {state}", markup=False)
    return manager


def _build_run_config(
    *,
    thread_id: str,
    mlip: MLIPConfig | None,
    output_dir: Path | None,
    mcp_client: MCPSessionManager | None = None,
) -> dict:
    config = {
        "configurable": {
            "thread_id": thread_id,
            "mlip": mlip.model_dump(mode="json") if mlip is not None else None,
            "output_dir": path_or_none(output_dir),
        }
    }
    if mcp_client is not None:
        config["configurable"]["mcp_client"] = mcp_client
    from matsim_agents.agents.monitor_callback import monitor_callbacks

    callbacks = monitor_callbacks()
    if callbacks:
        config["callbacks"] = callbacks
    return config


@app.command(name="objective")
def objective_command(
    objective: str = typer.Argument(..., help="Free-form objective for the agent system."),
    plan_only: bool = typer.Option(
        False, "--plan-only", help="Print the planner's task list and execute nothing."
    ),
    as_json: bool = typer.Option(False, "--json", help="With --plan-only, print JSON."),
    runs_dir: Path = typer.Option("runs", "--runs-dir", help="Directory for the run record."),
    mlip_config: Path | None = opt_mlip_config(),
    output_dir: Path | None = typer.Option(None, help="Where to write artifacts."),
    max_iterations: int = typer.Option(5, help="Maximum executor iterations."),
    llm_provider: str = typer.Option(
        "ollama",
        "--llm-provider",
        help="LLM backend: ollama | vllm | mag | copilot | openai | anthropic | huggingface.",
        case_sensitive=False,
    ),
    llm_model: str | None = typer.Option(
        None, "--llm-model", help="Model identifier (provider-specific)."
    ),
    llm_base_url: str | None = typer.Option(
        None,
        "--llm-base-url",
        help="Override server URL (Ollama or vLLM /v1 endpoint).",
    ),
    mcp_config: Path | None = typer.Option(
        None,
        "--mcp-config",
        help="YAML file with an mcp block naming external MCP servers and allowed tools.",
    ),
    mcp_audit_path: Path | None = typer.Option(
        None,
        "--mcp-audit-path",
        help="JSONL path for MCP audit records (default: <output-dir>/mcp/mcp_audit.jsonl).",
    ),
):
    """Plan and execute a written objective, and record the run.

    When to use: you have a goal in words rather than a config file. Use `--plan-only` to preview.
    """
    from matsim_agents.agents.objective_graph import build_graph
    from matsim_agents.agents.state import MatSimState
    from matsim_agents.workflows import run_records

    if plan_only:
        _print_plan(objective, as_json)
        return
    mlip = load_mlip_option(mlip_config)
    run_dir, record = run_records.start_run(runs_dir, kind="objective", objective=objective)
    graph = build_graph()
    state = MatSimState(
        objective=objective,
        max_iterations=max_iterations,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
    )
    mcp_client = _start_mcp(mcp_config, output_dir, mcp_audit_path)
    try:
        config = _build_run_config(
            thread_id=str(uuid.uuid4()),
            mlip=mlip,
            output_dir=output_dir,
            mcp_client=mcp_client,
        )

        final = graph.invoke(state, config=config)
    except BaseException as error:
        record.state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        record.failure_reason = f"{type(error).__name__}: {error}"
        run_records.write_record(run_dir, record)
        raise
    finally:
        if mcp_client is not None:
            mcp_client.close()

    property_runs = final.get("property_runs") or []
    record.state = "complete"
    record.summary = {
        "tasks_executed": len(final["results"]) + len(property_runs),
        "structures": [r.optimized_structure_path for r in final["results"]],
        "property_runs": [_property_run_summary(run) for run in property_runs],
    }
    run_records.write_record(run_dir, record)
    console.print(f"Run {record.run_id}: {record.state}", markup=False)
    console.print(Panel.fit("matsim-agents objective summary", style="bold cyan"))
    console.print(f"Objective: {final['objective']}")
    console.print(f"Tasks executed: {len(final['results']) + len(property_runs)}")
    for r in final["results"]:
        console.print(f"  • {r.optimized_structure_path}  E={r.final_energy_eV:.4f} eV")
    for run in property_runs:
        stages = ", ".join(f"{s['name']}={s['status']}" for s in run.get("stages", []))
        console.print(f"  • properties {run.get('config_path')}: {stages}", markup=False)
    if final.get("mcp_results"):
        console.print(f"MCP calls: {len(final['mcp_results'])}")
        for record in final["mcp_results"]:
            console.print(f"  • {record.summary_line()}", markup=False, soft_wrap=True)
    console.print(Panel(final.get("analysis") or "(no analysis)", title="Analyst"))


def _property_run_summary(run: dict) -> dict:
    keys = ("name", "status", "converged", "error")
    return {
        "config_path": run.get("config_path"),
        "aborted": run.get("aborted"),
        "stages": [{k: stage.get(k) for k in keys} for stage in run.get("stages", [])],
    }


def _print_plan(objective: str, as_json: bool) -> None:
    from matsim_agents.agents.roles.planner import planner_node
    from matsim_agents.agents.state import MatSimState

    state = MatSimState(objective=objective)
    out = planner_node(state)
    if as_json:
        console.print_json(json.dumps([t.model_dump() for t in out["plan"]]))
        return
    console.print(f"Planned {len(out['plan'])} task(s) for: {objective}", markup=False)
    for index, task in enumerate(out["plan"], 1):
        if task.kind in {"mcp_tool", "mcp_resource"}:
            target = task.mcp_tool if task.kind == "mcp_tool" else task.mcp_resource_uri
            detail = f"{task.mcp_server}/{target}"
        elif task.kind == "properties":
            detail = str(task.config_path)
        else:
            detail = f"{task.structure_path} ({task.optimizer}, maxiter={task.maxiter})"
        console.print(
            f"  {index}. {task.kind} {detail}",
            markup=False,
            soft_wrap=True,
        )
    console.print("Nothing was executed. Drop --plan-only to execute the objective.")
