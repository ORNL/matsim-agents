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
