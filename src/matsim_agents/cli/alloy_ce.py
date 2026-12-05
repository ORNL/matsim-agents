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

"""``matsim-agents alloy-ce``: cluster expansion of a BCC alloy, fit and Monte Carlo."""

from __future__ import annotations

from pathlib import Path

import typer

from matsim_agents.cli._app import app, console

alloy_ce_app = typer.Typer(
    help="Cluster expansion (pair, triplet, quadruplet) fit and Monte Carlo; exploratory.",
    no_args_is_help=True,
)
app.add_typer(alloy_ce_app, name="alloy-ce")


@alloy_ce_app.command("run")
def run_command(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="YAML configuration."),
    out: Path = typer.Option(..., "--out", help="Output directory."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Write the plan and cost only; evaluate nothing."
    ),
):
    """Plan the training set, then fit and sample if reference energies are configured."""
    from matsim_agents.workflows.alloy_cluster_expansion import load_config, run_workflow

    summary = run_workflow(load_config(config), out, dry_run=dry_run)
    console.print_json(data=summary)
