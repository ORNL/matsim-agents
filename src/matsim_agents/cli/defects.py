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

"""Point-defect evidence and formation-energy commands."""

from __future__ import annotations

from pathlib import Path

import typer

from matsim_agents.cli._app import app, console, fail

defects_app = typer.Typer(add_completion=False, help="Assess classified point-defect evidence.")
app.add_typer(defects_app, name="defects")

catalog_app = typer.Typer(
    add_completion=False,
    help="Build a catalog of point defects and small clusters (exploratory, unrelaxed).",
)
defects_app.add_typer(catalog_app, name="catalog")


@defects_app.command("formation-energy")
def formation_energy(
    evidence: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="JSON bundle of energies and classified structures."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Report path; defaults beside the evidence bundle."
    ),
) -> None:
    """Evaluate an explicitly classified defect against host and chemical-potential evidence."""
    from matsim_agents.workflows.defect_energy import evaluate_defect_energy_bundle

    report = evaluate_defect_energy_bundle(evidence, output)
    result = report["result"]
    console.print(
        f"{result['config_id']}: formation energy "
        f"{result['formation_energy_min_eV']:.6g}.."
        f"{result['formation_energy_max_eV']:.6g} eV; "
        f"magnetic_verdict={result['magnetic_verdict']}",
        markup=False,
    )
    console.print("Calculation inputs are supplied evidence; no DFT or relaxation was run.")


@defects_app.command("charged-evidence")
def charged_evidence(
    manifest: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="QE band-edge and potential-cube manifest."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Report path; defaults beside the manifest."
    ),
) -> None:
    """Produce charged-defect correction evidence from QE host output and potential cubes."""
    from matsim_agents.workflows.defect_electrostatics import produce_charged_defect_evidence

    report = produce_charged_defect_evidence(manifest, output)
    console.print(
        f"q={report['evidence']['charge']}: correction "
        f"{report['formation_correction_eV']:.6g} eV; report {report['output_path']}",
        markup=False,
    )


@defects_app.command("finite-size-evidence")
def finite_size_evidence(
    samples: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Method-matched neutral DFT sample bundle."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Report path; defaults beside the samples."
    ),
) -> None:
    """Fit a neutral ``E_inf + A/L`` model from converged DFT defect samples."""
    from matsim_agents.workflows.defect_finite_size import produce_finite_size_evidence

    report = produce_finite_size_evidence(samples, output)
    fit = report["finite_size_extrapolation"]
    console.print(
        f"E_inf={fit['corrected_formation_energy_eV']:.6g} eV; "
        f"RMS={fit['rms_residual_eV']:.4g} eV; report {report['output_path']}",
        markup=False,
    )


CATALOG_CONFIG = typer.Argument(..., exists=True, dir_okay=False, help="Catalog YAML config.")


def _catalog_config(path: Path):
    from pydantic import ValidationError

    from matsim_agents.workflows.defect_catalog import load_catalog_config

    try:
        return load_catalog_config(path)
    except (ValueError, ValidationError, OSError) as exc:
        fail(f"{path}: {exc}")


@catalog_app.command("plan")
def catalog_plan(config: Path = CATALOG_CONFIG) -> None:
    """Dry plan: list how many structures each defect family would produce."""
    from matsim_agents.workflows.defect_catalog import plan_catalog

    plan = plan_catalog(_catalog_config(config))
    console.print(
        f"{plan['n_entries']} structures on {plan['parent_id']} "
        f"({plan['n_parent_atoms']} parent atoms); status={plan['status']}",
        markup=False,
    )
    for family, count in plan["counts"].items():
        console.print(f"  {family}: {count}", markup=False)
    for item in plan["skipped"]:
        console.print(f"  skipped {item['label']}: {item['reason']}", markup=False)
    console.print("Nothing was written or relaxed.")


@catalog_app.command("generate")
def catalog_generate(
    config: Path = CATALOG_CONFIG,
    out: Path = typer.Option(..., "--out", help="Output directory (created)."),
    relax: bool = typer.Option(
        False, "--relax", help="Relax every structure with the config's MLIP and add energies."
    ),
) -> None:
    """Write one extxyz per defect plus manifest.json; optionally relax with the MLIP."""
    from matsim_agents.workflows.defect_catalog import generate_catalog, relax_catalog

    cfg = _catalog_config(config)
    if relax and cfg.relax is None:
        fail(f"{config}: --relax needs a `relax:` block with an mlip configuration")
    manifest = generate_catalog(cfg, out)
    console.print(f"wrote {manifest}", markup=False)
    if relax:
        manifest = relax_catalog(cfg, out)
        console.print(
            f"relaxed; energies added to {manifest} (exploratory MLIP values)", markup=False
        )
