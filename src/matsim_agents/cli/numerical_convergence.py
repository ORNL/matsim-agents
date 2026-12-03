"""Numerical convergence workflow subcommands."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import typer

from matsim_agents.cli._app import app

convergence_app = typer.Typer(
    add_completion=False,
    help="Plan, submit, collect and analyse restartable QE convergence scans.",
)
app.add_typer(convergence_app, name="numerical-convergence")


@convergence_app.command("run")
def convergence_run(
    config: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Convergence YAML config."
    ),
    stage: Literal["plan", "submit", "retry", "collect", "analyse"] = typer.Option(
        "plan", "--stage", help="Workflow stage to execute."
    ),
    job_manifest: Path | None = typer.Option(
        None,
        "--job-manifest",
        help="Scheduler manifest; required for submit, retry and collect stages.",
    ),
) -> None:
    """Run one stage of the configured QE convergence scan."""
    from matsim_agents.workflows.numerical_convergence import main

    if stage in ("submit", "retry", "collect") and job_manifest is None:
        raise typer.BadParameter("--job-manifest is required for this stage")
    args = [str(config), stage]
    if job_manifest is not None:
        args.extend(("--job-manifest", str(job_manifest)))
    code = main(args)
    if code:
        raise typer.Exit(code=code)
