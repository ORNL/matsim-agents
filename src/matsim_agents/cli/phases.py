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

"""``matsim-agents phases``: matched-recipe phase-retention screens."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from matsim_agents.cli._app import app, console, fail

phases_app = typer.Typer(
    help="Screen dopant recipes for phase retention through heat-hold-cool MD.",
    no_args_is_help=True,
)
app.add_typer(phases_app, name="phases")


@phases_app.command("retention")
def retention_command(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="YAML configuration."),
    out: Path = typer.Option(..., "--out", help="Output directory."),
    resume: bool = typer.Option(False, "--resume", help="Skip finished trajectories."),
):
    """Build matched arrangements, run thermal cycles and rank recipes by retention."""

    from matsim_agents.workflows.phase_retention import load_retention_config, run_retention_screen

    try:
        path = run_retention_screen(load_retention_config(config), out, resume=resume)
    except (ValueError, OSError) as exc:
        fail(str(exc))
    report = json.loads(path.read_text(encoding="utf-8"))
    console.print_json(json.dumps({"report": str(path), "ranking": report["ranking"]}))
