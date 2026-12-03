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
