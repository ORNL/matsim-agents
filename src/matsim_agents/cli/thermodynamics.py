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

"""Thermodynamic evidence subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from matsim_agents.cli._app import app, console

thermodynamics_app = typer.Typer(
    add_completion=False,
    help="Evaluate method-matched finite-temperature phase evidence.",
)
app.add_typer(thermodynamics_app, name="thermodynamics")


@thermodynamics_app.command("finite-temperature")
def finite_temperature(
    bundle: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Finite-temperature JSON evidence bundle."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Report path; defaults beside the evidence bundle."
    ),
) -> None:
    """Rank phases and optionally calculate a target-composition hull."""
    from matsim_agents.workflows.finite_temperature import evaluate_finite_temperature_bundle

    report = evaluate_finite_temperature_bundle(bundle, output)
    ranking = report["ranking"]
    if ranking["ground_state_by_temperature"]:
        temperature, phase_id, energy = ranking["ground_state_by_temperature"][0]
        console.print(
            f"{phase_id} is lowest at {temperature:g} K ({energy:.6g} eV/atom).",
            markup=False,
        )
    if "hull" in report:
        console.print(f"Hull target: {report['hull']['target_formula']}", markup=False)
    console.print(f"report: {report['output_path']}", markup=False)


def _load_competing_phases(config: Path):
    from pydantic import ValidationError

    from matsim_agents.workflows.competing_phases import load_competing_phases_config

    try:
        return load_competing_phases_config(config)
    except (ValidationError, ValueError, OSError, KeyError) as exc:
        console.print(f"error: {config}: {exc}", markup=False)
        raise typer.Exit(code=1) from None


@thermodynamics_app.command("competing-phases-plan")
def competing_phases_plan(
    config: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Competing-phases YAML config."
    ),
) -> None:
    """List the targets and competing prototypes that would be relaxed; relaxes nothing."""
    from matsim_agents.workflows.competing_phases import plan_competing_phases

    console.print_json(json.dumps(plan_competing_phases(_load_competing_phases(config))))


@thermodynamics_app.command("competing-phases-run")
def competing_phases_run(
    config: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Competing-phases YAML config."
    ),
) -> None:
    """Relax targets and competing phases with the MLIP and report hull-based phase stability."""
    from matsim_agents.workflows.competing_phases import run_competing_phases

    report = run_competing_phases(
        _load_competing_phases(config), log=lambda line: console.print(line, markup=False)
    )
    for target in report["targets"]:
        console.print(
            f"{target['label']}: phase_stability={target['phase_stability']} "
            f"E_hull={target.get('energy_above_hull_eV_per_atom')}",
            markup=False,
        )
    console.print(f"report: {report['output_path']}", markup=False)
