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

"""Run any maintained config file through the Python API and record what happened.

Every file kind has a preflight (static validation plus blocker detection) and an executor
that calls the native workflow. The CLI and agents are thin callers of this module.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.execution.capabilities import check, get_capability
from matsim_agents.execution.run_directory import ScientificRunDirectory
from matsim_agents.execution.variables import unset_variables
from matsim_agents.workflows.run_records import (
    RunRecord,
    RunState,
    find_run,
    load_record,
    start_run,
    write_record,
)

if TYPE_CHECKING:
    from matsim_agents.workflows.radiation.integrated import IntegratedCascadeConfig

log = logging.getLogger(__name__)


class UnrunnableInput(ValueError):
    """The file is an auxiliary input (policy, model config, manifest), not a run request."""


@dataclass(frozen=True)
class RunOptions:
    """Caller decisions that a config file must not make for itself."""

    mlip_config: Path | None = None
    allow_template: bool = False
    dispatch: bool = False
    approved_by: str | None = None
    neb_approved_by: str | None = None


@dataclass
class Preflight:
    summary: dict[str, Any]
    blockers: list[str] = field(default_factory=list)


@dataclass
class Outcome:
    state: RunState
    native_run_directory: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    failure_reason: str | None = None


@dataclass(frozen=True)
class Handler:
    preflight: Callable[[Path, RunOptions], Preflight]
    execute: Callable[[Path, ScientificRunDirectory, RunOptions], Outcome]
    resume: Callable[[RunRecord], Outcome] | None = None
    # The native workflow skips its completed work, so running the same source again resumes it.
    rerun_resumes: bool = False

    @property
    def resumable(self) -> bool:
        return self.resume is not None or self.rerun_resumes


def load_yaml(path: Path) -> dict[str, Any]:
    return load_yaml_mapping(path)


def load_workflow_config(path: Path) -> dict[str, Any]:
    """Read a workflow config; its resources: block gets ${VAR} expansion."""
    from matsim_agents.execution.placement import ResourcePlan

    raw = load_yaml(path)
    # Saved resolved configs carry "resources": null once their servers are resolved.
    if raw.get("resources") is not None:
        plan = ResourcePlan.from_mapping(raw, source=path)
        raw = {key: value for key, value in raw.items() if key != "vars"}
        raw["resources"] = plan
    return raw


def backend_blockers(names: Iterable[str]) -> list[str]:
    """Why each named backend cannot run here, from the capability registry."""
    blockers = []
    for name in dict.fromkeys(names):
        try:
            result = check(get_capability(name))
        except KeyError:
            continue
        if not result.available:
            blockers.append(f"backend {name} unavailable: missing {', '.join(result.missing)}")
    return blockers


_WORKFLOW_STATE: dict[str, RunState] = {
    "complete": "complete",
    "partial": "partial",
    "failed": "failed",
    "rejected": "failed",
    "planned": "blocked",
    "running": "interrupted",
}


# --- relaxation -------------------------------------------------------------------------


def _relax_config(path: Path):
    from matsim_agents.backends.mlip.config import resolve_mlip_block
    from matsim_agents.workflows.relaxation import ScientificRelaxationConfig

    raw = load_yaml(path)
    resolve_mlip_block(raw, path.resolve().parent)
    return ScientificRelaxationConfig.model_validate(raw)


def relaxation_blockers(cfg) -> list[str]:
    """Missing structure, backend, or approval for a relaxation config."""
    blockers = []
    if not Path(cfg.structure_path).is_file():
        blockers.append(f"structure_path {cfg.structure_path} does not exist")
    if cfg.mlip is not None:
        blockers += backend_blockers([cfg.mlip.backend])
    if cfg.dft is not None:
        blockers += backend_blockers([cfg.dft.backend])
        if cfg.approvals.before_dft and not cfg.dft_approved:
            blockers.append("DFT needs approval: set dft_approved: true after review")
    return blockers


def _relax_preflight(path: Path, options: RunOptions) -> Preflight:
    cfg = _relax_config(path)
    return Preflight(
        {"mode": cfg.mode.value, "structure_path": cfg.structure_path},
        relaxation_blockers(cfg),
    )


def _relax_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.relaxation import run_relaxation

    result = run_relaxation(_relax_config(path))
    return Outcome(
        _WORKFLOW_STATE[result.status.value],
        result.run_directory,
        {
            "mode": result.mode.value,
            "final_structure_path": result.final_structure_path,
            "stages": [
                {"stage": s.stage, "converged": s.converged, "energy_eV": s.energy_eV}
                for s in result.stages
            ],
        },
        result.failure_reason,
    )


# --- debate and LLM check ---------------------------------------------------------------


def _debate_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.workflows.debate import ScientificDebateConfig

    cfg = ScientificDebateConfig.model_validate(load_workflow_config(path))
    providers = [p.provider for p in cfg.participants if p.provider]
    return Preflight(
        {"hypothesis": cfg.hypothesis, "rounds": cfg.rounds}, backend_blockers(providers)
    )


def _debate_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.debate import ScientificDebateConfig, run_scientific_debate

    result = run_scientific_debate(
        ScientificDebateConfig.model_validate(load_workflow_config(path))
    )
    return Outcome(
        _WORKFLOW_STATE[result.status.value],
        result.run_directory,
        {"rounds_completed": result.rounds_completed, "verdicts": len(result.verdicts)},
    )


def _llm_check_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.workflows.llm_check import LLMCheckConfig

    cfg = LLMCheckConfig.model_validate(load_workflow_config(path))
    if cfg.uses_plan_server:
        # The plan's server, not a provider backend, is what the check qualifies.
        return Preflight({"server": cfg.server or "(only server of the plan)"})
    return Preflight(
        {"provider": cfg.provider, "model": cfg.model}, backend_blockers([cfg.provider])
    )


def _llm_check_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.llm_check import LLMCheckConfig, run_llm_check

    result = run_llm_check(LLMCheckConfig.model_validate(load_workflow_config(path)))
    return Outcome(
        _WORKFLOW_STATE[result.status.value],
        result.run_directory,
        {"provider": result.provider, "model": result.model, "stages": result.stages},
        result.failure_reason,
    )


# --- characterization -------------------------------------------------------------------


def _characterize_preflight(path: Path, options: RunOptions) -> Preflight:
    from pydantic import ValidationError

    from matsim_agents.workflows.characterization import load_contract

    try:
        contract = load_contract(path)
    except ValidationError as error:
        # A user-supplied reference file that is absent is a blocker; any other error is invalid.
        if all("needs a reference_energies file" in item["msg"] for item in error.errors()):
            reference = load_yaml(path).get("reference_energies")
            return Preflight(
                {"contract_id": load_yaml(path).get("contract_id")},
                [f"reference_energies file {reference} does not exist; supply it (see docs)"],
            )
        raise
    return Preflight({"contract_id": contract.contract_id, "recipe": contract.recipe})


def _characterize_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.characterization import load_contract, run_characterization

    report = run_characterization(load_contract(path))
    failed = report.status in {"invalid_protocol", "failed_infrastructure"}
    return Outcome(
        "failed" if failed else ("complete" if report.status == "complete" else "partial"),
        None,
        {"status": report.status, "conclusion": report.conclusion, "missing": list(report.missing)},
        report.conclusion if failed else None,
    )


# --- exploration ------------------------------------------------------------------------


def _explore_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.workflows.exploration import api

    cfg = api.load_exploration_config(path)
    result = api.check_exploration(cfg)
    return Preflight({"formula": cfg.formula}, [] if result.ready else list(result.errors))


def _explore_outcome(summary) -> Outcome:
    return Outcome(
        "complete" if summary.status == "completed" else "failed",
        str(summary.run_directory),
        {"outcome": summary.outcome, "counts": dict(summary.counts)},
        "; ".join(summary.errors) or None,
    )


def _explore_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.exploration import api

    return _explore_outcome(api.run_exploration(api.load_exploration_config(path)))


def _explore_resume(record: RunRecord) -> Outcome:
    from matsim_agents.workflows.exploration import api

    if not record.native_run_directory:
        raise ValueError("the run has no exploration directory to resume")
    return _explore_outcome(api.resume_exploration(record.native_run_directory))


# --- structure generation ---------------------------------------------------------------


def _alloy_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.science.structures.alloys import AlloySpec

    spec = AlloySpec.model_validate(load_yaml(path))
    return Preflight(
        {"crystal_structure": spec.crystal_structure, "counts": dict(spec.counts or {})}
    )


def _alloy_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from ase.io import write

    from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy

    atoms = generate_alloy(AlloySpec.model_validate(load_yaml(path)))
    target = run.path / "structure.extxyz"
    write(target, atoms)
    formula = atoms.get_chemical_formula()
    return Outcome(
        "complete",
        str(run.path),
        {"structure": str(target), "formula": formula, "atoms": len(atoms)},
    )


# --- active learning --------------------------------------------------------------------

TEMPLATE_ENV = "MATSIM_ALLOW_TEMPLATE_CONFIG"
REPO = Path(__file__).resolve().parents[3]


def _mlip_override(options: RunOptions):
    if options.mlip_config is None:
        return None
    from matsim_agents.backends.mlip.config import load_mlip_config

    return load_mlip_config(options.mlip_config)


def _al_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.workflows.active_learning import ALConfig
    from matsim_agents.workflows.active_learning.campaign_init import is_repo_template

    cfg = ALConfig.from_yaml(path, mlip=_mlip_override(options))
    blockers = backend_blockers([cfg.mlip.backend, cfg.dft.backend])
    if cfg.sampling is not None:
        for strategy in cfg.sampling.strategies:
            if strategy.method == "neb":
                for endpoint in (
                    strategy.parameters.initial_path,
                    strategy.parameters.final_path,
                ):
                    if not endpoint.is_file():
                        blockers.append(f"NEB endpoint {endpoint} does not exist")
    if is_repo_template(path, REPO) and not (
        options.allow_template or os.environ.get(TEMPLATE_ENV) == "1"
    ):
        blockers.append(
            f"{path} is a repository example, not your campaign; create one with "
            f"`matsim-agents al init-campaign` or opt in with {TEMPLATE_ENV}=1"
        )
    return Preflight({"mlip": cfg.mlip.backend, "dft": cfg.dft.backend}, blockers)


def _al_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.active_learning import ALConfig
    from matsim_agents.workflows.active_learning.loop import run_active_learning

    cfg = ALConfig.from_yaml(path, mlip=_mlip_override(options))
    if not cfg.loop.resume:
        # Without it the loop refuses an out_dir that already holds iterations.
        log.warning("loop.resume is false; this AL run cannot be resumed")
    run_active_learning(cfg)
    return Outcome(
        "complete", str(cfg.loop.out_dir), {"note": "see the active-learning run directory"}
    )


def _sampling_config(path: Path, options: RunOptions):
    from matsim_agents.workflows.active_learning import SamplingRunConfig

    return SamplingRunConfig.from_yaml(path, mlip=_mlip_override(options))


def _sampling_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.workflows.active_learning.config import (
        MDSamplingStrategy,
        NEBSamplingStrategy,
    )

    cfg = _sampling_config(path, options)
    blockers = backend_blockers([cfg.mlip.backend])
    for strategy in cfg.sampling.strategies:
        if isinstance(strategy, NEBSamplingStrategy):
            for endpoint in (strategy.parameters.initial_path, strategy.parameters.final_path):
                if not endpoint.is_file():
                    blockers.append(f"NEB endpoint {endpoint} does not exist")
        elif isinstance(strategy, MDSamplingStrategy):
            source = strategy.parameters.seed_source
            if source.kind == "paths":
                blockers.extend(
                    f"MD seed structure {seed} does not exist"
                    for seed in source.paths
                    if not seed.is_file()
                )
    return Preflight(
        {
            "mlip": cfg.mlip.backend,
            "sampling_methods": [strategy.method for strategy in cfg.sampling.strategies],
            "active_learning": False,
        },
        blockers,
    )


def _sampling_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.active_learning.standalone_sampling import run_sampling

    result = run_sampling(_sampling_config(path, options), run.path / "sampling")
    return Outcome(
        "complete",
        str(run.path / "sampling"),
        {
            "n_candidates": result["n_candidates"],
            "n_neb_pathways": len(result["neb_pathways"]),
            "candidate_file": result["candidate_file"],
            "note": "MLIP sampling only; no DFT labels or active-learning updates were run",
        },
    )


# --- NEB --------------------------------------------------------------------------------

_NEB_KEYS = {"parent", "defect", "hop_distance", "qe", "images", "method_id"}


def _neb_inputs(path: Path):
    from matsim_agents.backends.dft.qe_neb import QENebConfig
    from matsim_agents.science.defects.point_defects import generate_vacancy
    from matsim_agents.science.neb.endpoints import generate_vacancy_hop, vacancy_neighbors
    from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy

    data = load_yaml(path)
    if unknown := set(data) - _NEB_KEYS:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    parent = generate_alloy(AlloySpec(**data["parent"]))
    hop = None if data.get("hop_distance") is None else float(data["hop_distance"])
    defect = data["defect"]
    if defect["mechanism"] != "vacancy_hop":
        raise ValueError(f"unsupported mechanism {defect['mechanism']!r}; build the pair in Python")
    initial, defect_config = generate_vacancy(parent, "parent", int(defect["site"]))
    neighbors = vacancy_neighbors(initial, defect_config, hop)
    if not neighbors:
        raise ValueError("the vacancy has no nearest neighbours")
    mover = int(defect.get("mover", neighbors[0]))
    pair = generate_vacancy_hop(initial, defect_config, parent, mover, hop)
    return data, pair, QENebConfig(**data["qe"])


def _neb_preflight(path: Path, options: RunOptions) -> Preflight:
    data, pair, _ = _neb_inputs(path)
    blockers = []
    if options.dispatch:
        blockers += backend_blockers(["qe"])
    return Preflight(
        {"mechanism": data["defect"]["mechanism"], "dispatch": options.dispatch}, blockers
    )


def _neb_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.neb.workflow import run_neb_workflow

    data, pair, qe = _neb_inputs(path)
    images = {
        k: float(v) for k, v in data.get("images", {}).items() if k in ("min_distance", "max_step")
    }
    outcome = run_neb_workflow(
        pair,
        qe,
        run.path / "neb",
        dispatch=options.dispatch,
        method_id=data.get("method_id"),
        **images,
    )
    plan = outcome.plan
    if plan.status == "rejected":
        return Outcome("failed", str(run.path / "neb"), failure_reason="; ".join(plan.reasons))
    summary = {
        "pathway_id": plan.pathway_id,
        "dry_run": plan.dry_run,
        "input": str(plan.input_path),
    }
    return Outcome("complete", str(run.path / "neb"), summary)


# --- external tools ---------------------------------------------------------------------


def _external_campaign(path: Path):
    from matsim_agents.backends.external.spectra_pka.config import load_config_file

    parsed = load_config_file(path)
    if parsed.campaign is None:
        raise ValueError(f"{path} has no 'campaign' section")
    return parsed


def _external_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.backends.external.spectra_pka.availability import check_availability

    parsed = _external_campaign(path)
    result = check_availability(parsed.external_tools.spectra_pka, parsed.campaign, invoke=False)
    blockers = (
        []
        if result.status.value == "READY"
        else [
            f"SPECTRA-PKA {result.status.value}: "
            + "; ".join(f"{c.name} ({c.detail})" for c in result.checks if c.ok is False)
        ]
    )
    return Preflight(
        {"tool": "spectra-pka", "status": result.status.value}, blockers if options.dispatch else []
    )


def _external_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.backends.external.spectra_pka import adapter

    parsed = _external_campaign(path)
    result = adapter.run(
        parsed.external_tools.spectra_pka, parsed.campaign, execute=options.dispatch
    )
    failed = result.status in {"EXECUTION_FAILED", "PARSE_FAILED", "STRUCTURALLY_INVALID"}
    return Outcome(
        "failed" if failed else "complete",
        str(result.run_dir),
        {
            "status": result.status,
            "command": list(result.command),
            "numerical_validation": "NOT_VALIDATED",
        },
        result.message or None if failed else None,
    )


# --- application ------------------------------------------------------------------------


def _application_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.workflows import application_runner

    return application_runner.preflight(path, options)


def _application_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows import application_runner

    return application_runner.execute(path, run, options)


# --- investigation ----------------------------------------------------------------------

INVESTIGATION_SEED = 0


def _investigation_config(path: Path):
    from matsim_agents.workflows.investigation import InvestigationConfig

    return InvestigationConfig.model_validate(load_workflow_config(path))


def _investigation_blockers(cfg, options: RunOptions) -> list[str]:
    discussion = cfg.hypothesis_discussion
    if discussion is None:
        return ["configure hypothesis_discussion: no model proposes the hypothesis"]
    if discussion.mode == "single_llm":
        providers = [discussion.single_llm.provider]
    else:
        providers = [p.provider for p in discussion.multi_llm_debate.participants if p.provider]
    blockers = backend_blockers(providers)
    policy = cfg.phase_policy
    if policy.relax_structures and options.mlip_config is None:
        blockers.append("relax_structures needs an MLIP: pass --mlip-config")
    if policy.active_learning:
        blockers.append(
            "active_learning inside an investigation needs a dispatching runner; "
            "run an active-learning config with `matsim-agents run` instead"
        )
    return blockers


def _investigation_preflight(path: Path, options: RunOptions) -> Preflight:
    cfg = _investigation_config(path)
    discussion = cfg.hypothesis_discussion
    return Preflight(
        {
            "objective": cfg.objective,
            "discussion": discussion.mode if discussion else None,
            "relax_structures": cfg.phase_policy.relax_structures,
        },
        _investigation_blockers(cfg, options),
    )


def _investigation_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.workflows.exploration.phase import run_phase_exploration
    from matsim_agents.workflows.investigation import run_investigation

    cfg = _investigation_config(path)
    mlip = _mlip_override(options)

    def phase_runner(composition, policy, output_dir):
        kwargs = {"random_seed": INVESTIGATION_SEED}
        if mlip is not None:
            kwargs["mlip"] = mlip
        return run_phase_exploration(
            composition, policy=policy, output_dir=output_dir, exploration_kwargs=kwargs
        )

    result = run_investigation(cfg, phase_runner=phase_runner)
    return Outcome(
        _WORKFLOW_STATE[result.status.value],
        result.run_directory,
        {
            "hypothesis": result.hypothesis.hypothesis,
            "compositions": result.hypothesis.proposed_compositions,
            "explorations": len(result.explorations),
            "random_seed": INVESTIGATION_SEED,
        },
    )


# --- integrated cascade -----------------------------------------------------------------


def _cascade_preflight(path: Path, options: RunOptions) -> Preflight:
    from matsim_agents.workflows.radiation.integrated import (
        GateRefusal,
        IntegratedCascadeConfig,
        classify,
        resolve_gate,
    )

    cfg = IntegratedCascadeConfig.from_yaml(path)
    resolution = resolve_gate(cfg)
    blockers = []
    if options.neb_approved_by:
        if not options.dispatch:
            blockers.append("NEB approval requires --dispatch")
        if cfg.defect_discovery is None or cfg.defect_discovery.neb_execution is None:
            blockers.append("NEB approval requires defect_discovery.neb_execution")
    try:
        classify(cfg, resolution)
    except GateRefusal as refusal:
        blockers.append(str(refusal))
    if cfg.defect_discovery is not None and options.dispatch:
        if options.mlip_config is not None:
            blockers.append(
                "cascade discovery uses the MLIP declared in its active-learning config"
            )
        if not options.approved_by or not options.approved_by.strip():
            blockers.append("cascade DFT dispatch requires --approved-by")
        blockers.extend(
            _al_preflight(cfg.defect_discovery.active_learning_config_file, options).blockers
        )
    return Preflight(
        {
            "campaign_id": cfg.campaign_id,
            "classification": cfg.classification,
            "qualification_level": resolution.level.name,
            "element": cfg.material.element,
            "pka_energy_eV": cfg.pka.energy_eV,
            "pka_source": (
                "nuclear"
                if cfg.pka.nuclear is not None
                else "spectrum"
                if cfg.pka.spectrum_file is not None
                else "imposed"
            ),
            "max_realizations": cfg.ensemble.max_realizations,
        },
        blockers,
    )


def _cascade_execute(path: Path, run: ScientificRunDirectory, options: RunOptions) -> Outcome:
    from matsim_agents.execution.locking import exclusive_lock
    from matsim_agents.workflows.radiation.integrated import IntegratedCascadeConfig

    cfg = IntegratedCascadeConfig.from_yaml(path)
    if cfg.pka.nuclear is not None and options.dispatch:
        with exclusive_lock(Path(run.path) / "cascade" / ".nuclear-campaign.lock", timeout=0):
            return _cascade_execute_unlocked(path, run, options, cfg)
    return _cascade_execute_unlocked(path, run, options, cfg)


def _cascade_execute_unlocked(
    path: Path,
    run: ScientificRunDirectory,
    options: RunOptions,
    cfg: IntegratedCascadeConfig,
) -> Outcome:
    from matsim_agents.workflows.radiation.integrated import (
        GateRefusal,
        read_discovery_approval,
    )
    from matsim_agents.workflows.radiation.integrated import (
        run_investigation as run_cascade_investigation,
    )

    out = Path(run.path) / "cascade"
    if cfg.defect_discovery is not None and options.dispatch:
        if not options.approved_by:
            prior = read_discovery_approval(out)
            if prior is not None:
                options = replace(options, approved_by=prior["approved_by"])
        preflight = _cascade_preflight(path, options)
        if preflight.blockers:
            return Outcome("blocked", str(out), {}, failure_reason="; ".join(preflight.blockers))
    nuclear_report = None
    if cfg.pka.nuclear is not None:
        if not options.dispatch:
            return Outcome(
                "partial",
                str(out),
                {"nuclear": {"state": "awaiting_dispatch"}},
            )
        from matsim_agents.workflows.radiation.nuclear import prepare_nuclear_source

        spectrum_path, nuclear_report = prepare_nuclear_source(
            cfg.pka.nuclear, out / "nuclear", cfg.potential
        )
        if spectrum_path is None:
            return Outcome("partial", str(out), {"nuclear": nuclear_report})
        cfg = cfg.model_copy(
            update={
                "pka": cfg.pka.model_copy(update={"nuclear": None, "spectrum_file": spectrum_path})
            }
        )
    try:
        report = run_cascade_investigation(
            cfg,
            out,
            dispatch=options.dispatch,
            approved_by=options.approved_by,
            neb_approved_by=options.neb_approved_by,
        )
    except GateRefusal as refusal:
        return Outcome("blocked", str(out), {}, failure_reason=str(refusal))
    summary = {
        "classification": report["classification"],
        "qualification_level": report["gate"]["level"],
        "n_usable": report["statistics"]["n_usable"],
        "mean_surviving_frenkel_pairs": report["statistics"]["mean"],
        "stopping": report["statistics"]["stopping"],
        "hypothesis_status": report["hypothesis_status"],
    }
    state = "complete" if report["statistics"]["n_usable"] else "partial"
    if nuclear_report is not None:
        report["nuclear"] = nuclear_report
        atomic_write_text(out / "report.json", json.dumps(report, indent=2, sort_keys=True))
        summary["nuclear"] = nuclear_report
        if nuclear_report["state"] != "complete":
            state = "partial"
    if report.get("cascade_sources", {}).get("status") == "unavailable":
        summary["cascade_sources"] = report["cascade_sources"]
        state = "partial"
    elif cfg.cascade_sources is not None and (
        (cfg.spectrum_coverage is not None and cfg.spectrum_coverage.strategy == "rate_first")
        or cfg.cascade_sources.species_interstitial_sources
        or cfg.cascade_sources.species_substitutional_sources
    ):
        fractions = [
            item["source"]["excluded_rate_fraction"]
            for item in report["cascade_sources"]["observables"].values()
        ]
        excluded_fraction = max(fractions, default=0.0)
        if excluded_fraction > 0:
            summary["cascade_source_coverage"] = {"excluded_rate_fraction": excluded_fraction}
            state = "partial"
    if "defect_discovery" in report:
        summary["defect_discovery"] = report["defect_discovery"]
        if report["defect_discovery"]["state"] in {"awaiting_approval", "partial"}:
            state = "partial"
    if "cluster_kinetics" in report:
        summary["cluster_kinetics"] = report["cluster_kinetics"]
        if report["cluster_kinetics"]["state"] != "complete":
            state = "partial"
    return Outcome(state, str(out), summary)


# --- registry ---------------------------------------------------------------------------

HANDLERS: dict[str, Handler] = {
    "application": Handler(_application_preflight, _application_execute),
    "al": Handler(_al_preflight, _al_execute, rerun_resumes=True),
    "sampling": Handler(_sampling_preflight, _sampling_execute),
    "neb": Handler(_neb_preflight, _neb_execute),
    "external": Handler(_external_preflight, _external_execute),
    "relax": Handler(_relax_preflight, _relax_execute),
    "debate": Handler(_debate_preflight, _debate_execute),
    "llm-check": Handler(_llm_check_preflight, _llm_check_execute),
    "characterize": Handler(_characterize_preflight, _characterize_execute, rerun_resumes=True),
    "explore": Handler(_explore_preflight, _explore_execute, _explore_resume),
    "alloy-spec": Handler(_alloy_preflight, _alloy_execute),
    "investigation": Handler(_investigation_preflight, _investigation_execute),
    "cascade": Handler(_cascade_preflight, _cascade_execute, rerun_resumes=True),
}

# Files that configure something else; `run` explains what to use instead.
AUXILIARY: dict[str, str] = {
    "mlip": "an MLIP model config; reference it from a relaxation, exploration or AL config",
    "policy": "an application ranking policy; reference it from an application config",
    "mcp": "an MCP server config; use it with `matsim-agents objective --mcp-config`",
    "supercell-campaign": "a campaign config; run it through its application.yaml",
    "hierarchy-campaign": "a campaign config; run it through its application.yaml",
    "manifest": "a data manifest referenced by a campaign config",
    "finetune-eval": (
        "an evaluation protocol; pass it as --evaluation-config to "
        "`matsim-agents tools run finetune-eval`"
    ),
    "selection-example": (
        "a synthetic multi-property selection input for matsim_agents.science.acquisition"
    ),
}


def detect_kind(path: str | Path) -> str:
    """The kind of a config file, from its top-level keys."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    raw = load_yaml(path)
    keys = set(raw)
    if "paradigm" in keys and "workflow" in keys:
        return "application"
    if isinstance(raw.get("workflow"), str) and "config" in keys:
        return "workflow"
    rules: list[tuple[Callable[[set[str]], bool], str]] = [
        (lambda k: "phase_policy" in k, "investigation"),
        (lambda k: {"material", "pka", "ensemble", "potential"} <= k, "cascade"),
        (lambda k: "external_tools" in k, "external"),
        (lambda k: k == {"evaluation"}, "finetune-eval"),
        (lambda k: {"selection", "candidates", "reference_alloy"} <= k, "selection-example"),
        (lambda k: {"hypothesis", "rounds"} <= k, "debate"),
        (lambda k: {"provider", "model"} <= k or "server" in k, "llm-check"),
        (lambda k: "contract_id" in k, "characterize"),
        (lambda k: {"mode", "structure_path"} <= k, "relax"),
        (lambda k: {"parent", "defect"} <= k, "neb"),
        (
            lambda k: {"random_seed", "mlip", "sampling"} <= k and "dft" not in k,
            "sampling",
        ),
        (
            lambda k: {"random_seed", "acquisition"} <= k and ("md" in k or "sampling" in k),
            "al",
        ),
        (lambda k: {"formula", "mlip"} <= k, "explore"),
        (lambda k: {"crystal_structure", "counts"} <= k, "alloy-spec"),
        (lambda k: k == {"mlip"}, "mlip"),
        (lambda k: "policy_version" in k, "policy"),
        (lambda k: k == {"mcp"}, "mcp"),
        (lambda k: "parent_supercell" in k, "supercell-campaign"),
        (lambda k: {"campaign", "target", "data"} <= k, "hierarchy-campaign"),
        (lambda k: {"library", "files"} <= k, "manifest"),
    ]
    for matches, kind in rules:
        if matches(keys):
            return kind
    raise UnrunnableInput(f"{path}: not a recognized run configuration (keys: {sorted(keys)})")


def _resolve(path: Path) -> tuple[str, Path]:
    """Follow a workflow wrapper to the config it names."""
    kind = detect_kind(path)
    if kind == "workflow":
        inner = (path.parent / str(load_yaml(path)["config"])).resolve()
        return _resolve(inner)
    return kind, path


def _handler(kind: str, path: Path) -> Handler:
    if kind in AUXILIARY:
        raise UnrunnableInput(f"{path} is {AUXILIARY[kind]}; it is not run directly")
    if kind not in HANDLERS:
        raise UnrunnableInput(f"{path}: no runner for kind {kind!r}")
    return HANDLERS[kind]


def _preflight(handler: Handler, target: Path, options: RunOptions) -> Preflight:
    """Run a preflight; a config that cannot load for unset ${VAR}s is blocked, not invalid."""
    try:
        preflight = handler.preflight(target, options)
        if options.neb_approved_by and handler is not HANDLERS["cascade"]:
            preflight.blockers.append("NEB approval applies only to integrated cascade runs")
        return preflight
    except ValueError:
        missing = unset_variables(load_yaml(target))
        if not missing:
            raise
        blockers = [
            f"environment variable {name} is not set" + (f": {hint}" if hint else "")
            for name, hint in missing.items()
        ]
        return Preflight({}, blockers)


def validate(path: str | Path, options: RunOptions | None = None) -> tuple[str, Preflight]:
    """Validate statically and report blockers; no side effects. Raises on invalid input."""
    kind, target = _resolve(Path(path))
    return kind, _preflight(_handler(kind, target), target, options or RunOptions())


def run(
    path: str | Path, *, runs_dir: str | Path = "runs", options: RunOptions | None = None
) -> tuple[Path, RunRecord]:
    """Execute a config file; blocked, failed and interrupted runs are recorded, not lost."""
    source = Path(path)
    kind, target = _resolve(source)
    handler = _handler(kind, target)
    options = options or RunOptions()
    try:
        pre = _preflight(handler, target, options)
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as error:
        run_dir, record = start_run(runs_dir, kind=kind, source=source)
        record.state = "failed"
        record.failure_reason = f"invalid or incomplete configuration: {error}"
        write_record(run_dir, record)
        return run_dir.path, record
    run_dir, record = start_run(runs_dir, kind=kind, source=source, resolved_config=pre.summary)
    record.summary = pre.summary
    if options.mlip_config is not None:
        record.mlip_config = str(Path(options.mlip_config).resolve())
    if pre.blockers:
        record.state, record.blockers = "blocked", pre.blockers
        write_record(run_dir, record)
        return run_dir.path, record
    try:
        outcome = handler.execute(target, run_dir, options)
    except KeyboardInterrupt:
        record.state, record.resumable = "interrupted", handler.resumable
        write_record(run_dir, record)
        raise
    except Exception as error:  # noqa: BLE001 - recorded with its type, then reported
        record.state, record.failure_reason = "failed", f"{type(error).__name__}: {error}"
        record.resumable = handler.rerun_resumes
        write_record(run_dir, record)
        return run_dir.path, record
    _apply(record, outcome, handler)
    write_record(run_dir, record)
    return run_dir.path, record


def _apply(record: RunRecord, outcome: Outcome, handler: Handler) -> None:
    record.state = outcome.state
    record.native_run_directory = outcome.native_run_directory
    record.summary = {**record.summary, **outcome.summary}
    record.failure_reason = outcome.failure_reason
    record.resumable = handler.resumable and outcome.state in {"partial", "failed"}


def resume(
    reference: str | Path,
    *,
    runs_dir: str | Path | None = None,
    options: RunOptions | None = None,
) -> tuple[Path, RunRecord]:
    """Continue a resumable run, or re-run a blocked one once its blockers are resolved."""
    roots = [runs_dir] if runs_dir else None
    directory = find_run(reference, roots)
    record = load_record(directory)
    options = options or RunOptions()
    handler = HANDLERS.get(record.kind)
    if options.neb_approved_by and handler is not HANDLERS["cascade"]:
        raise ValueError("NEB approval applies only to integrated cascade runs")
    if record.state == "complete":
        return directory, record
    options = RunOptions(
        mlip_config=Path(record.mlip_config) if record.mlip_config else None,
        allow_template=options.allow_template,
        dispatch=options.dispatch,
        approved_by=options.approved_by,
        neb_approved_by=options.neb_approved_by,
    )
    if (
        record.state == "blocked"
        and record.source
        and not (handler is not None and handler.rerun_resumes and record.native_run_directory)
    ):
        return run(record.source, runs_dir=directory.parent, options=options)
    if handler is None or not handler.resumable:
        raise ValueError(f"{record.kind} runs cannot be resumed; start a new run instead")
    if handler.rerun_resumes:
        _check_source_unchanged(record)
    run_dir = ScientificRunDirectory.open(directory)
    try:
        if handler.rerun_resumes:
            outcome = handler.execute(_resolve(Path(record.source))[1], run_dir, options)
        else:
            outcome = handler.resume(record)
    except KeyboardInterrupt:
        record.state, record.resumable = "interrupted", True
        write_record(run_dir, record)
        raise
    except Exception as error:  # noqa: BLE001
        record.state, record.failure_reason = "failed", f"{type(error).__name__}: {error}"
        record.resumable = handler.rerun_resumes
    else:
        _apply(record, outcome, handler)
    write_record(run_dir, record)
    return directory, record


def _check_source_unchanged(record: RunRecord) -> None:
    """Resuming from an edited config would mix two campaigns in one native directory."""
    if not record.source or not Path(record.source).is_file():
        raise ValueError(f"cannot resume: the run's config {record.source} no longer exists")
    if record.source_sha256 and sha256_file(Path(record.source)) != record.source_sha256:
        raise ValueError(
            f"cannot resume: {record.source} changed since the run started; "
            "start a new run with a new output directory instead"
        )


def exit_code(record: RunRecord) -> int:
    """0 finished, 1 failed or interrupted, 3 blocked on a missing resource or approval."""
    return {"complete": 0, "partial": 0, "blocked": 3}.get(record.state, 1)


__all__ = [
    "HANDLERS",
    "Outcome",
    "Preflight",
    "RunOptions",
    "UnrunnableInput",
    "backend_blockers",
    "detect_kind",
    "exit_code",
    "load_workflow_config",
    "relaxation_blockers",
    "resume",
    "run",
    "validate",
]
