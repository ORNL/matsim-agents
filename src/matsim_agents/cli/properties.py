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

"""Materials-properties subcommands: ``matsim-agents properties plan|run CONFIG``."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from matsim_agents.cli._app import app, console

properties_app = typer.Typer(
    add_completion=False,
    help="MLIP lattice, phonon/QHA, extended-defect, alloy Monte Carlo and diffusion stages.",
)
app.add_typer(properties_app, name="properties")

CONFIG_ARGUMENT = typer.Argument(
    ..., exists=True, dir_okay=False, help="Materials-properties YAML config."
)


def _load(config: Path):
    from pydantic import ValidationError

    from matsim_agents.workflows.materials_properties import load_materials_properties_config

    try:
        return load_materials_properties_config(config)
    except (ValidationError, ValueError, OSError, KeyError) as exc:
        console.print(f"[red]error[/red]: {config}: {exc}")
        raise typer.Exit(code=1) from None


@properties_app.command("plan")
def properties_plan(config: Path = CONFIG_ARGUMENT):
    """Validate the config and list the stages and model-call counts; runs nothing."""
    from matsim_agents.workflows.materials_properties import plan_properties

    console.print_json(json.dumps(plan_properties(_load(config))))


@properties_app.command("run")
def properties_run(config: Path = CONFIG_ARGUMENT):
    """Run the enabled stages (resumes finished ones); writes one JSON per stage."""
    from matsim_agents.workflows.materials_properties import run_properties

    cfg = _load(config)
    summary = run_properties(cfg, log=lambda line: console.print(line, markup=False))
    failed = [s for s in summary["stages"] if s["status"] == "error"]
    unconverged = [s["name"] for s in summary["stages"] if s["converged"] is False]
    console.print(f"summary: {Path(cfg.output_dir) / 'summary.json'}")
    if unconverged:
        console.print(f"[yellow]not converged[/yellow]: {', '.join(unconverged)}")
    if summary["aborted"] or failed:
        raise typer.Exit(code=1)
