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

"""Read-only inventory commands for retained scientific runs."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from matsim_agents.cli._app import app, console

inventory_app = typer.Typer(add_completion=False, help="Inventory retained run artifacts.")
app.add_typer(inventory_app, name="inventory")


@inventory_app.command("dft")
def inventory_dft(
    root: Path = typer.Argument(..., exists=True, file_okay=False, help="Run tree to scan."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write JSON report here."),
    accounting_csv: Path | None = typer.Option(
        None,
        "--accounting-csv",
        exists=True,
        dir_okay=False,
        help="Optional CSV: run_directory,elapsed_seconds,nodes,gpus.",
    ),
):
    """Report native DFT application timers and explicitly supplied allocations."""

    from matsim_agents.execution.dft_inventory import inventory_dft_runs

    try:
        report = inventory_dft_runs(root, accounting_csv)
    except (OSError, ValueError) as exc:
        console.print(f"[red]inventory error[/red]: {exc}")
        raise typer.Exit(code=2) from None
    rendered = json.dumps(report, indent=2)
    if output is None:
        console.print(rendered, markup=False)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        console.print(f"Wrote {report['run_count']} DFT run record(s) to {output}")


@inventory_app.command("transmutation-timeline")
def inventory_transmutation_timeline(
    inventory_json: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="OpenMC inventory.json (several irradiation steps)."
    ),
    spectrum_kind: str = typer.Option(
        "unknown", "--spectrum-kind", help="Declared spectrum kind: hard to accept a chain."
    ),
    citation: str = typer.Option("", "--citation", help="Citation for the chain and spectrum."),
    elements: str = typer.Option("", "--elements", help="Comma-separated elements to report."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write the JSON table here."),
    depletion_output: Path | None = typer.Option(
        None, "--depletion-output", help="Write a DepletionInput JSON for build-sources."
    ),
    depletion_elements: str = typer.Option(
        "", "--depletion-elements", help="Comma-separated solutes for --depletion-output."
    ),
    n_target_atoms: float = typer.Option(
        0.0, "--n-target-atoms", help="Atoms of the cluster-dynamics cell (--depletion-output)."
    ),
    reservoir: str = typer.Option(
        "bulk", "--reservoir", help="Reservoir of the depletion sources."
    ),
):
    """Element atoms versus irradiation time from a stored OpenMC inventory (no OpenMC run)."""

    from matsim_agents.backends.external.openmc_activation.inventory import read_inventory
    from matsim_agents.core.fileio import atomic_write_text
    from matsim_agents.science.irradiation.nuclear_evidence import NuclearEvidenceError
    from matsim_agents.science.kinetics.cluster_dynamics import ClusterState
    from matsim_agents.workflows.radiation.transmutation_inventory import (
        ChainDeclaration,
        ChainError,
    )
    from matsim_agents.workflows.radiation.transmutation_timeline import (
        build_depletion_input,
        build_timeline,
    )

    chosen = [e.strip() for e in elements.split(",") if e.strip()] or None
    try:
        timeline = build_timeline(
            read_inventory(inventory_json),
            ChainDeclaration(spectrum_kind, citation),
            elements=chosen,
        )
        depletion = None
        if depletion_output is not None:
            solutes = [e.strip() for e in depletion_elements.split(",") if e.strip()]
            if not solutes or n_target_atoms <= 0:
                raise ChainError(
                    "--depletion-output needs --depletion-elements and --n-target-atoms"
                )
            targets = {
                e: {
                    "state": ClusterState(
                        n_vacancies=0,
                        n_helium=0,
                        n_hydrogen=0,
                        environment="bulk",
                        solutes={e: 1},
                    ),
                    "n_target_atoms": n_target_atoms,
                    "reservoir": reservoir,
                }
                for e in solutes
            }
            depletion = build_depletion_input(
                timeline,
                targets,
                provenance=(
                    f"{inventory_json.name}: mean rate over the irradiated span, "
                    f"declared spectrum {spectrum_kind!r}: {citation}"
                ),
            )
    except (ChainError, NuclearEvidenceError, ValueError) as exc:
        console.print(f"[red]timeline error[/red]: {exc}")
        raise typer.Exit(code=2) from None
    rendered = json.dumps(timeline, indent=2)
    if output is None:
        console.print(rendered, markup=False)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(output, rendered + "\n")
        console.print(f"Wrote timeline ({len(timeline['timeline'])} rows) to {output}")
    if depletion is not None and depletion_output is not None:
        depletion_output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(depletion_output, depletion.model_dump_json(indent=2) + "\n")
        console.print(f"Wrote depletion input to {depletion_output}")
