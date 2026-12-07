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

"""DFT calculation-directory subcommands: ``matsim-agents dft ...``."""

from __future__ import annotations

from pathlib import Path

import typer

from matsim_agents.cli._app import app

dft_app = typer.Typer(
    add_completion=False,
    help="Write workload.json and outcome.json sidecars for QE calculation directories.",
)
app.add_typer(dft_app, name="dft")

CALC_DIR = typer.Argument(..., exists=True, file_okay=False, help="Calculation directory.")


@dft_app.command("write-outcome")
def dft_write_outcome(
    calc_dir: Path = CALC_DIR,
    calc_id: str | None = typer.Option(None, "--calc-id", help="Default: the directory name."),
    return_code: int | None = typer.Option(
        None, "--return-code", help="Exit code of the pw.x launch, if known."
    ),
    wall_time_sec: float | None = typer.Option(
        None, "--wall-time-sec", help="Used only when pw.out printed no wall time."
    ),
    node_hours: float | None = typer.Option(
        None, "--node-hours", min=0.0, help="Node-hours the job consumed, if known."
    ),
    ledger: Path | None = typer.Option(
        None,
        "--ledger",
        exists=True,
        dir_okay=False,
        help="Budget ledger JSON; reports the node-hours it recorded for the calculation "
        "(--calc-id, default the directory name). --node-hours wins when both are given.",
    ),
) -> None:
    """Write outcome.json next to pw.out, for example after a scheduler job has finished.

    The file is written whether or not the run converged; read ``converged`` and
    ``error_text`` in it. A missing or empty pw.out gives an unconverged record.
    """
    from matsim_agents.backends.dft.qe_sidecars import write_outcome
    from matsim_agents.execution.budget import BudgetLedger

    try:
        path = write_outcome(
            calc_dir,
            calc_id=calc_id,
            return_code=return_code,
            wall_time_sec=wall_time_sec,
            node_hours=node_hours,
            node_hours_source="caller" if node_hours is not None else None,
            ledger=BudgetLedger.load(ledger) if ledger is not None else None,
        )
    except ValueError as exc:  # an unusable MATSIM_MAX_NODE_HOURS or ledger file
        raise typer.BadParameter(str(exc)) from None
    typer.echo(str(path))


@dft_app.command("write-workload")
def dft_write_workload(
    calc_dir: Path = CALC_DIR,
    calc_id: str | None = typer.Option(None, "--calc-id", help="Default: the directory name."),
) -> None:
    """Write workload.json next to pw.in; the input is read and never modified."""
    from matsim_agents.backends.dft.qe_sidecars import write_workload

    path = write_workload(calc_dir, calc_id=calc_id)
    if path is None:
        typer.echo(f"{calc_dir}: no pw.in", err=True)
        raise typer.Exit(code=1)
    typer.echo(str(path))
