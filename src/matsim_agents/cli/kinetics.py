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

"""``matsim-agents kinetics``: NEB records -> transition network -> exploratory KMC."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from matsim_agents.cli._app import app, console, fail

kinetics_app = typer.Typer(
    help="Build transition networks from NEB records and run exploratory KMC.",
    no_args_is_help=True,
)
app.add_typer(kinetics_app, name="kinetics")

CONFIG = typer.Argument(..., exists=True, dir_okay=False, help="YAML configuration.")


@kinetics_app.command("build-network")
def build_network_command(
    config: Path = CONFIG,
    out: Path = typer.Option(Path("network.json"), "--out", help="Network JSON to write."),
):
    """Fold neb-mlip records into a TransitionNetwork JSON (exploratory)."""

    from matsim_agents.workflows.kinetics_run import KineticsError, build_network, load_build_config

    try:
        path, info = build_network(load_build_config(config), out)
    except (KineticsError, ValueError, OSError) as exc:
        fail(str(exc))
    console.print_json(json.dumps({"network": str(path), **info}))


@kinetics_app.command("build-sources")
def build_sources_command(
    spectrum: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Labelled PKASpectrum JSON."
    ),
    yields: Path = typer.Option(..., "--yields", exists=True, dir_okay=False),
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    out: Path = typer.Option(..., "--out", help="Output JSON with SourceTerm records."),
    depletion: Path | None = typer.Option(None, "--depletion", exists=True, dir_okay=False),
):
    """Build cluster SourceTerms from a PKA spectrum, cascade yields and explicit mappings."""

    from matsim_agents.workflows.radiation.build_sources import BuildSourcesError, run_build_sources

    try:
        path = run_build_sources(spectrum, yields, config, out, depletion)
    except (BuildSourcesError, ValueError, OSError, KeyError) as exc:
        fail(str(exc))
    console.print(f"Wrote {path} (exploratory)")


@kinetics_app.command("write-yields")
def write_yields_command(
    report: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="report.json of the integrated cascade run."
    ),
    spectrum: Path = typer.Option(
        ..., "--spectrum", exists=True, dir_okay=False, help="Spectrum file the cascades sampled."
    ),
    out: Path = typer.Option(..., "--out", help="Yields JSON for build-sources."),
    observable: list[str] = typer.Option(
        None,
        "--observable",
        help="vacancies or interstitials (repeatable); both, where present, by default.",
    ),
):
    """Write the build-sources yields file from cascade yields, with the spectrum identity."""

    from matsim_agents.workflows.radiation.build_sources import (
        BuildSourcesError,
        write_yield_tables,
    )

    try:
        path = write_yield_tables(report, spectrum, out, observable or None)
    except (BuildSourcesError, ValueError, OSError, KeyError) as exc:
        fail(str(exc))
    console.print(f"Wrote {path} (exploratory)")


@kinetics_app.command("kmc")
def kmc_command(
    config: Path = CONFIG,
    out: Path = typer.Option(..., "--out", help="Directory for ensemble and summary JSON."),
):
    """Run ensemble KMC over a temperature list; qualified mode needs qualified evidence."""

    from matsim_agents.workflows.kinetics_run import KineticsError, load_kmc_config, run_kmc

    try:
        summary = run_kmc(load_kmc_config(config), out)
    except (KineticsError, ValueError, OSError) as exc:
        fail(str(exc))
    console.print(f"Wrote {summary} (exploratory)")


@kinetics_app.command("validate")
def validate_command(
    network: Path = typer.Argument(..., exists=True, dir_okay=False),
    initial_state: str = typer.Option(..., "--initial-state", help="State id or config label."),
):
    """Report evidence coverage and reachability of a network."""

    from matsim_agents.workflows.kinetics_run import KineticsError, validate_network_file

    try:
        report = validate_network_file(network, initial_state)
    except (KineticsError, ValueError, OSError) as exc:
        fail(str(exc))
    console.print_json(json.dumps(report))


@kinetics_app.command("cluster-dynamics")
def cluster_dynamics_command(
    config: Path = CONFIG,
    out: Path = typer.Option(None, "--out", help="Directory for cluster-dynamics.json."),
    validate_only: bool = typer.Option(
        False, "--validate", "--dry-run", help="Build and check the network; do not solve."
    ),
):
    """Solve the linear cluster-dynamics master equation (exploratory; never qualified)."""

    from matsim_agents.science.kinetics.cluster_dynamics import ClusterError
    from matsim_agents.workflows.cluster_dynamics_run import (
        load_cluster_config,
        run_cluster_dynamics,
    )
    from matsim_agents.workflows.kinetics_run import KineticsError

    if out is None and not validate_only:
        fail("--out is required unless --validate/--dry-run is given")
    try:
        summary = run_cluster_dynamics(
            load_cluster_config(config), out, validate_only=validate_only
        )
    except (ClusterError, KineticsError, ValueError, OSError) as exc:
        fail(str(exc))
    if validate_only:
        console.print_json(json.dumps(summary))
    else:
        console.print(f"Wrote {summary['path']} (exploratory)")
