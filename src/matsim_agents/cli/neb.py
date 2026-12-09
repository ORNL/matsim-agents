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

"""NEB subcommand group: ``matsim-agents neb ...`` (dry run unless told otherwise)."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from matsim_agents.cli._app import app, console, fail

neb_app = typer.Typer(
    add_completion=False,
    help="Prepare, validate and inspect Quantum ESPRESSO NEB calculations for defect migration.",
)
app.add_typer(neb_app, name="neb")

CONFIG_ARGUMENT = typer.Argument(..., exists=True, dir_okay=False, help="NEB YAML config.")
DIRECTORY_ARGUMENT = typer.Argument(..., exists=True, file_okay=False, help="NEB workflow dir.")


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]error[/red]: {message}")
    return typer.Exit(code=1)


def _load(config: Path):
    import yaml

    from matsim_agents.backends.dft.qe_neb import QENebConfig
    from matsim_agents.science.defects.point_defects import generate_vacancy
    from matsim_agents.science.neb.endpoints import generate_vacancy_hop, vacancy_neighbors
    from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy

    try:
        data = yaml.safe_load(config.read_text())
        if not isinstance(data, dict):
            raise ValueError("the config must be a mapping")
        unknown = set(data) - {
            "parent",
            "defect",
            "hop_distance",
            "qe",
            "images",
            "method_id",
            "magnetism",
        }
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}")
        parent = generate_alloy(AlloySpec(**data["parent"]))
        hop = None if data.get("hop_distance") is None else float(data["hop_distance"])
        defect = data["defect"]
        kind = defect["mechanism"]
        initial, defect_config = generate_vacancy(parent, "parent", int(defect["site"]))
        if kind == "vacancy_hop":
            neighbors = vacancy_neighbors(initial, defect_config, hop)
            if not neighbors:
                raise ValueError("the vacancy has no nearest neighbours")
            mover = int(defect.get("mover", neighbors[0]))
            pair = generate_vacancy_hop(initial, defect_config, parent, mover, hop)
        elif kind == "frenkel_recombination":
            raise ValueError(
                "frenkel_recombination needs an interstitial start; build the pair in Python"
            )
        else:
            raise ValueError(f"unsupported mechanism {kind!r}")
        qe = QENebConfig(**data["qe"])
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise _fail(f"{config}: {exc}") from None
    return data, pair, qe


def _campaign_handoff(selection_path: Path, key: str, pair, qe):
    """The magnetic state the full-supercell campaign selected for one NEB entry."""
    from matsim_agents.science.magnetism.config import MagneticConfiguration

    selection = json.loads(selection_path.read_text())
    if not isinstance(selection, dict):
        raise ValueError("magnetic selection JSON must be an object")
    handoffs = selection.get("neb_magnetic_handoffs")
    if not isinstance(handoffs, dict):
        raise ValueError("magnetic selection has no neb_magnetic_handoffs object")
    handoff = handoffs.get(key)
    if not isinstance(handoff, dict):
        raise ValueError(f"magnetic handoff {key!r} is missing or invalid")
    if handoff.get("ready_for_review") is not True:
        raise ValueError(f"magnetic handoff {key!r} is not ready for review")
    raw = handoff.get("magnetic_config")
    if not isinstance(raw, dict):
        raise ValueError(f"magnetic handoff {key!r} has no magnetic config")
    selected = MagneticConfiguration.model_validate(raw)
    selected.validate_against(pair.initial)
    selected.validate_against(pair.final)
    hubbard = handoff.get("hubbard", {})
    if not isinstance(hubbard, dict):
        raise ValueError(f"magnetic handoff {key!r} has invalid Hubbard settings")
    expected_hubbard = {
        "hubbard_u_eV": hubbard.get("u_eV", {}),
        "hubbard_manifold": hubbard.get("manifold", {}),
        "hubbard_projector": hubbard.get("projector", "ortho-atomic"),
    }
    if any(getattr(qe, setting) != value for setting, value in expected_hubbard.items()):
        raise ValueError("NEB QE Hubbard settings do not match the campaign magnetic handoff")
    return selected


MAGNETIC_STATES = ("nonmagnetic", "ferromagnetic", "antiferromagnetic")


def _surveyed_state(data: dict, pair, mode: str):
    """One NM/FM/AFM survey state of the parent, carried to the path by ``atom_id``.

    Uses the same survey as the full-supercell campaign (``magnetism.elements`` starting values,
    two-sublattice AFM on the parent's nearest-neighbour graph, removed atoms dropped); DFT
    decides the final moments, so each state gives its own barrier.
    """
    import numpy as np

    from matsim_agents.science.magnetism.generators import bcc_nn_cutoff
    from matsim_agents.science.magnetism.survey import (
        MagneticSurvey,
        derive_survey_for_defect,
        survey_configurations,
    )
    from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy

    if mode not in MAGNETIC_STATES:
        raise ValueError(f"magnetic state must be one of {', '.join(MAGNETIC_STATES)}")
    if not isinstance(data.get("magnetism"), dict):
        raise ValueError("--magnetic-state needs a magnetism: {elements: ...} block in the config")
    survey = MagneticSurvey(**data["magnetism"])
    spec = AlloySpec(**data["parent"])
    if spec.crystal_structure != "bcc":
        raise ValueError("the magnetic survey's sublattices are defined for bcc parents only")
    parent = generate_alloy(spec)
    # Same identities as the defect generators: parent atoms keep atom_id == parent index.
    parent.set_array("atom_id", np.arange(len(parent), dtype=np.int64))
    states = survey_configurations(
        parent,
        "parent",
        survey,
        nn_cutoff_A=bcc_nn_cutoff(spec.lattice_parameter),
        omit_impossible_antiferromagnetic=mode != "antiferromagnetic",
    )
    chosen = [state for state in states if state.mode == mode]
    if not chosen:
        raise ValueError(f"the parent has no {mode} state (no surveyed element present)")
    (selected,) = derive_survey_for_defect(chosen, pair.initial, "neb_initial", "vacancy", survey)
    selected.validate_against(pair.initial)
    selected.validate_against(pair.final)
    return selected


@neb_app.command("prepare")
def neb_prepare(
    config: Path = CONFIG_ARGUMENT,
    out: Path = typer.Option(..., "--out", help="New workflow directory."),
    magnetic_selection: Path | None = typer.Option(
        None, "--magnetic-selection", help="magnetic_selection.json produced by the campaign."
    ),
    magnetic_handoff: str | None = typer.Option(
        None, "--magnetic-handoff", help="NEB calc_id key in neb_magnetic_handoffs."
    ),
    magnetic_state: str | None = typer.Option(
        None,
        "--magnetic-state",
        help="Survey state for the path: nonmagnetic, ferromagnetic or antiferromagnetic "
        "(needs a magnetism block in the config).",
    ),
    dispatch: bool = typer.Option(
        False, "--dispatch", help="Actually run neb.x. Default is a dry run."
    ),
    allow_unrelaxed_endpoints: bool = typer.Option(
        False, "--allow-unrelaxed-endpoints", help="Permit dispatch with generated endpoints."
    ),
    ledger: Path | None = typer.Option(None, "--ledger", help="Evidence ledger to append to."),
):
    """Generate endpoints and images, write QE input and plan; run only with --dispatch."""

    from matsim_agents.execution.ledger import EvidenceLedger
    from matsim_agents.workflows.neb.workflow import NebWorkflowError, run_neb_workflow

    data, pair, qe = _load(config)
    if (magnetic_selection is None) != (magnetic_handoff is None):
        raise _fail("--magnetic-selection and --magnetic-handoff must be supplied together")
    if magnetic_state is not None and magnetic_selection is not None:
        raise _fail("--magnetic-state and --magnetic-selection are mutually exclusive")
    selected = None
    if magnetic_selection is not None and magnetic_handoff is not None:
        try:
            selected = _campaign_handoff(magnetic_selection, magnetic_handoff, pair, qe)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise _fail(f"magnetic handoff: {exc}") from None
    elif magnetic_state is not None:
        try:
            selected = _surveyed_state(data, pair, magnetic_state)
        except (KeyError, TypeError, ValueError) as exc:
            raise _fail(f"magnetic state: {exc}") from None
    if selected is not None:
        from matsim_agents.backends.dft.qe_neb import QENebMagnetism

        try:
            qe = qe.model_copy(
                update={
                    "magnetic_config": QENebMagnetism(
                        spin_polarized=selected.spin_polarized,
                        atom_ids=selected.atom_ids,
                        species=selected.species,
                        group_labels=selected.group_labels,
                        qe_starting_magnetization=selected.qe_starting_magnetization,
                    ),
                    "nspin": (2 if selected.spin_polarized else 1),
                    "starting_magnetization": {},
                }
            )
        except ValueError as exc:
            raise _fail(f"magnetic configuration: {exc}") from None
    images = data.get("images", {})
    try:
        outcome = run_neb_workflow(
            pair,
            qe,
            out,
            dispatch=dispatch,
            allow_unrelaxed_endpoints=allow_unrelaxed_endpoints,
            ledger=EvidenceLedger(ledger) if ledger else None,
            method_id=data.get("method_id"),
            **{k: float(v) for k, v in images.items() if k in ("min_distance", "max_step")},
        )
    except NebWorkflowError as exc:
        raise _fail(str(exc)) from None
    plan = outcome.plan
    if plan.status == "rejected":
        for reason in plan.reasons:
            console.print(f"[red]rejected[/red]: {reason}")
        raise typer.Exit(code=1)
    mode = "dry run" if plan.dry_run else "dispatched"
    console.print(f"[green]{mode}[/green]: pathway {plan.pathway_id} ({plan.pathway_state})")
    console.print(f"input: {plan.input_path}")
    if outcome.result is not None:
        console.print(f"result: {outcome.result.state}")


@neb_app.command("validate")
def neb_validate(directory: Path = DIRECTORY_ARGUMENT):
    """Re-read a workflow's pathway with hash and validation checks."""

    from matsim_agents.science.neb.serialization import read_pathway

    try:
        pathway = read_pathway(directory / "pathway")
    except ValueError as exc:
        raise _fail(str(exc)) from None
    console.print(f"pathway {pathway.pathway_id}: {pathway.assessment.state}")
    for check in pathway.assessment.failed:
        console.print(f"[red]failed[/red]: {check.name}: {check.detail}")
    if pathway.assessment.state == "rejected":
        raise typer.Exit(code=1)


@neb_app.command("inspect")
def neb_inspect(
    directory: Path = DIRECTORY_ARGUMENT,
    ledger: Path | None = typer.Option(None, "--ledger", help="Evidence ledger to append to."),
    magnetic_results: Path | None = typer.Option(
        None,
        "--magnetic-results",
        help="JSON array with one MagneticResult object per NEB image.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the result as JSON."),
):
    """Parse the latest run stage and write neb-result.json."""

    from matsim_agents.execution.ledger import EvidenceLedger
    from matsim_agents.science.magnetism.results import MagneticResult
    from matsim_agents.workflows.neb.workflow import NebWorkflowError, ingest_neb_results

    try:
        supplied = None
        if magnetic_results is not None:
            data = json.loads(magnetic_results.read_text())
            if not isinstance(data, list):
                raise ValueError("magnetic-results JSON must be an array")
            supplied = [None if item is None else MagneticResult(**item) for item in data]
        outcome = ingest_neb_results(
            directory,
            ledger=EvidenceLedger(ledger) if ledger else None,
            magnetic_results=supplied,
        )
    except (NebWorkflowError, ValueError, TypeError, OSError) as exc:
        raise _fail(str(exc)) from None
    if as_json:
        console.print_json(
            json.dumps(
                {
                    "result": outcome.result.model_dump(mode="json"),
                    "magnetic": json.loads((directory / "neb-result.json").read_text())["magnetic"],
                    "qualification_blockers": outcome.qualification_blockers,
                }
            )
        )
        return
    result = outcome.result
    console.print(f"state: {result.state}")
    console.print(f"forward barrier (eV): {result.forward_barrier_eV}")
    console.print(f"reverse barrier (eV): {result.reverse_barrier_eV}")
    for blocker in outcome.qualification_blockers:
        console.print(f"not qualified: {blocker}")


@neb_app.command("resume")
def neb_resume(
    directory: Path = DIRECTORY_ARGUMENT,
    kind: str = typer.Option("continue", "--kind", help="continue or ci."),
    nstep_path: int = typer.Option(..., "--nstep-path", help="Total path steps; above done."),
    run: bool = typer.Option(False, "--run", help="Run the prepared stage. Default prepares only."),
):
    """Explicitly prepare (and optionally run) a continue or climbing-image stage."""

    from matsim_agents.backends.dft.qe_neb import QENebConfig
    from matsim_agents.backends.dft.qe_neb_stages import (
        StageError,
        derive_stage_config,
        load_history,
        prepare_stage,
        run_stage,
    )
    from matsim_agents.science.neb.serialization import read_pathway

    if kind not in ("continue", "ci"):
        raise _fail(f"--kind must be continue or ci, not {kind!r}")
    try:
        workdir = directory / "qe"
        first = load_history(workdir).stages
        if not first:
            raise StageError("no stage exists; run `neb prepare` first")
        base = QENebConfig.model_validate(first[0].config)
        config = derive_stage_config(base, kind, nstep_path=nstep_path)
        entry = prepare_stage(config, read_pathway(directory / "pathway").images, kind=kind)
        console.print(f"prepared stage {entry.index} ({kind}): {entry.input_path}")
        if run:
            done = run_stage(workdir)
            console.print(f"stage {done.index}: {done.outcome}")
    except (StageError, ValueError) as exc:
        raise _fail(str(exc)) from None


@neb_app.command("mlip")
def neb_mlip(
    config: Path = CONFIG_ARGUMENT,
    out: Path | None = typer.Option(
        None, "--out", help="Output directory (needed with --dispatch)."
    ),
    dispatch: bool = typer.Option(False, "--dispatch", help="Run the NEBs; default is a dry plan."),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Continue an existing --out: keep transitions finished with the same model.",
    ),
):
    """Plan (default) or run (--dispatch) exploratory MLIP climbing-image NEBs."""

    from matsim_agents.workflows.neb_mlip import (
        NebMlipError,
        load_neb_mlip_config,
        plan_neb_mlip,
        run_neb_mlip,
    )

    try:
        cfg = load_neb_mlip_config(config)
        plan = plan_neb_mlip(cfg)
        if not dispatch:
            console.print_json(json.dumps({"dry_run": True, **plan}))
            console.print(
                "Dry run only; pass --dispatch --out DIR to run. Results stay exploratory."
            )
            return
        if out is None:
            fail("--dispatch needs --out")
        summary = run_neb_mlip(cfg, out, resume=resume)
    except (NebMlipError, ValueError, OSError) as exc:
        fail(str(exc))
    console.print(f"Wrote {summary} (exploratory, magnetic_verdict not_assessed)")
    failed = [
        t["label"]
        for t in json.loads(Path(summary).read_text())["transitions"]
        if t.get("state") == "failed"
    ]
    if failed:
        fail(f"{len(failed)} transition(s) failed: {', '.join(failed)} (see {summary})")
