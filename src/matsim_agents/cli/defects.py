"""Point-defect evidence and formation-energy commands."""

from __future__ import annotations

from pathlib import Path

import typer

from matsim_agents.cli._app import app, console

defects_app = typer.Typer(add_completion=False, help="Assess classified point-defect evidence.")
app.add_typer(defects_app, name="defects")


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
