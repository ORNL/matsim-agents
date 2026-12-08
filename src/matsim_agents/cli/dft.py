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

import json
from pathlib import Path

import typer

from matsim_agents.cli._app import app

dft_app = typer.Typer(
    add_completion=False,
    help="Prepare QE calculations and write workload.json / outcome.json sidecars.",
)
app.add_typer(dft_app, name="dft")
prepare_app = typer.Typer(
    add_completion=False,
    help="Write QE inputs for a campaign or a k-point scan and return a manifest of them.",
)
dft_app.add_typer(prepare_app, name="prepare")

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


APPLICATION = typer.Option(
    None,
    "--application",
    exists=True,
    dir_okay=False,
    help="Application YAML; its workflow_config is used. Give this or --workflow-config.",
)
WORKFLOW_CONFIG = typer.Option(
    None,
    "--workflow-config",
    exists=True,
    dir_okay=False,
    help="Campaign configuration YAML. Give this or --application.",
)
SCF_PROFILE = typer.Option(
    None, "--scf-profile", help="Named SCF-solver profile (same as --set qe.scf_profile=NAME)."
)
OUTPUT_DIR = typer.Option(..., "--output-dir", help="Directory to write the calculations into.")
SET_OPTION = typer.Option(
    None,
    "--set",
    metavar="KEY=VALUE",
    help="Override one allow-listed key (repeatable); ${VAR} and ${VAR:-default} are resolved. "
    "Applied overrides are recorded in the manifest.",
)
STRICT = typer.Option(
    False, "--strict", help="Exit 1 when any calculation is INPUT_BLOCKED (no input written)."
)


def _finish(manifest: dict, strict: bool) -> None:
    from matsim_agents.workflows.campaign_prepare import blocked_calculations

    typer.echo(json.dumps(manifest, indent=2, sort_keys=True))
    blocked = blocked_calculations(manifest)
    if blocked:
        typer.echo(f"blocked, no input written: {', '.join(blocked)}", err=True)
        if strict:
            raise typer.Exit(code=1)


def _config_path(application: Path | None, workflow_config: Path | None) -> Path:
    from matsim_agents.workflows.campaign_prepare import resolve_workflow_config

    try:
        return resolve_workflow_config(application, workflow_config)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@prepare_app.command("campaign")
def dft_prepare_campaign(
    application: Path | None = APPLICATION,
    workflow_config: Path | None = WORKFLOW_CONFIG,
    output_dir: Path = OUTPUT_DIR,
    scf_profile: str | None = SCF_PROFILE,
    overrides: list[str] | None = SET_OPTION,
    git_revision: str | None = typer.Option(
        None,
        "--git-revision",
        help="Revision recorded in the campaign manifest; default: the engine checkout's HEAD.",
    ),
    strict: bool = STRICT,
) -> None:
    """Write the full-supercell campaign inputs (SCF cells and NEB endpoint records).

    Nothing is submitted. Prints a JSON manifest (also written to
    OUTPUT_DIR/prepared_manifest.json) listing each calculation's directory, pw.in path and
    sha256, workload.json path, kind and status.
    """
    from matsim_agents.workflows.campaign_prepare import prepare_campaign_calculations

    config = _config_path(application, workflow_config)
    try:
        manifest = prepare_campaign_calculations(
            config,
            output_dir,
            set_values=overrides or [],
            scf_profile=scf_profile,
            git_revision=git_revision,
        )
    except ValueError as exc:  # overlay errors and configuration validation errors
        raise typer.BadParameter(str(exc)) from None
    _finish(manifest, strict)


@prepare_app.command("kconv")
def dft_prepare_kconv(
    application: Path | None = APPLICATION,
    workflow_config: Path | None = WORKFLOW_CONFIG,
    output_dir: Path = OUTPUT_DIR,
    scf_profile: str | None = SCF_PROFILE,
    overrides: list[str] | None = SET_OPTION,
    strict: bool = STRICT,
) -> None:
    """Write the k-point convergence scan inputs on the 128-atom test cell.

    One SCF input per mesh (equal k-spacing to 2x2x2, 3x3x3 and 4x4x4 of the full cell).
    Prints and writes the same kind of JSON manifest as ``prepare campaign``.
    """
    from matsim_agents.workflows.campaign_prepare import prepare_kconv_calculations

    config = _config_path(application, workflow_config)
    try:
        manifest = prepare_kconv_calculations(
            config, output_dir, set_values=overrides or [], scf_profile=scf_profile
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    _finish(manifest, strict)
