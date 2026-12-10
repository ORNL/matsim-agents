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

"""Executable, deterministic scientific portability checks.

These checks exercise the production workflow contracts without requiring a
licensed DFT code or downloading a model. Optional live LLM inference is
enabled explicitly; numerical facility qualification remains a separate run
with the installed production backends.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch


def relaxation_contract(structure: Path, output: Path) -> dict[str, Any]:
    """Exercise the complete relaxation workflow with a deterministic backend."""

    from matsim_agents.core.relaxation import RelaxationResult
    from matsim_agents.workflows.relaxation import ScientificRelaxationConfig, run_relaxation

    def fake_runner(args):
        destination = Path(args.output_dir) / "optimized.vasp"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.structure_path, destination)
        return RelaxationResult(
            structure_path=args.structure_path,
            optimized_structure_path=str(destination),
            trajectory_path=str(Path(args.output_dir) / "trajectory.traj"),
            log_csv_path=str(Path(args.output_dir) / "relaxation.csv"),
            final_energy_eV=-5.40,
            final_max_force_eV_per_A=0.01,
            num_steps=3,
            converged=True,
        )

    cfg = ScientificRelaxationConfig(
        mode="mlip",
        structure_path=str(structure),
        output_root=str(output / "runs"),
        mlip={"backend": "uma", "model_name": "portability-deterministic"},
    )
    result = run_relaxation(cfg, mlip_runner=fake_runner)
    return {
        "status": result.status,
        "run_directory": result.run_directory,
        "converged": bool(result.stages and result.stages[-1].converged),
        "stage_count": len(result.stages),
    }


def active_learning_contract(output: Path) -> dict[str, Any]:
    """Validate a fixed 4-to-2 acquisition and immutable dataset manifest."""

    import numpy as np
    from ase import Atoms

    from matsim_agents.data.governance import (
        validate_labelled_frames,
        write_dataset_manifest,
    )
    from matsim_agents.workflows.active_learning.trainer import (
        LabelledFrame,
        append_frames_to_extxyz,
    )

    candidates = []
    for index in range(4):
        atoms = Atoms("Si2", positions=[[0, 0, 0], [1.30 + index * 0.01, 1.30, 1.30]])
        atoms.set_cell([5.5, 5.5, 5.5])
        atoms.set_pbc(True)
        candidates.append(
            LabelledFrame(
                atoms=atoms,
                energy_eV=-10.0 + index * 0.1,
                forces_eV_per_A=np.zeros((2, 3)),
                stress_eV_per_A3=None,
                source_work_dir=f"candidate-{index}",
                iteration=0,
                backend="qe",
                magmoms_muB=None,
            )
        )
    # Fixed scores make candidate identity portable across accelerator stacks.
    scores = [0.1, 0.9, 0.4, 0.8]
    selected_ids = sorted(range(4), key=lambda index: (-scores[index], index))[:2]
    accepted, validation = validate_labelled_frames(candidates[index] for index in selected_ids)
    dataset = output / "datasets" / "dataset.extxyz"
    appended = append_frames_to_extxyz(accepted, dataset)
    manifest = write_dataset_manifest(
        dataset,
        dft_backend="qe",
        energy_reference="portability-deterministic",
        validation=validation,
    )
    return {
        "status": "complete",
        "candidate_count": len(candidates),
        "selected_candidate_ids": selected_ids,
        "accepted": validation.accepted,
        "appended": appended,
        "retrain": False,
        "promote_model": False,
        "dataset_manifest": str(manifest),
    }


def active_learning_loop_contract(structure: Path, output: Path) -> dict[str, Any]:
    """Execute one production AL iteration with deterministic numerical adapters."""

    import socket

    import numpy as np
    from ase.io import read

    from matsim_agents.backends.dft.base import DFTResult
    from matsim_agents.execution.allocation import Allocation
    from matsim_agents.workflows.active_learning.config import ALConfig
    from matsim_agents.workflows.active_learning.loop import run_active_learning
    from matsim_agents.workflows.active_learning.md_sampler import Candidate

    atoms = read(structure)
    candidates = [
        Candidate(f"candidate-{index}", atoms.copy(), str(structure), index) for index in range(4)
    ]
    # Labels are stamped with a hash of the pseudopotential directory, so it must exist.
    pseudo_dir = output / "pseudo"
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    (pseudo_dir / "Si.synthetic.UPF").write_text("synthetic pseudopotential")

    def fake_batch(specs, backend, pool, on_complete):
        results = []
        for index, spec in enumerate(specs):
            work = Path(spec.work_dir)
            work.mkdir(parents=True, exist_ok=True)
            (work / "pw.in").write_text("synthetic input")
            (work / "pw.out").write_text("synthetic output")
            result = DFTResult(
                backend="qe",
                work_dir=str(work),
                return_code=0,
                converged=True,
                energy_eV=-10.0 + index * 0.1,
                forces_eV_per_A=np.zeros((len(atoms), 3)),
                stress_eV_per_A3=None,
                n_atoms=len(atoms),
                wall_time_sec=0.01,
                final_atoms=atoms.copy(),
                magmoms_muB=None,
            )
            on_complete(spec, result)
            results.append(result)
        return results

    cfg = ALConfig.model_validate(
        {
            "random_seed": 0,
            "mlip": {
                "backend": "hydragnn",
                "logdir": str(output / "model"),
                "inference_head": "OMat24",
                "device": "cpu",
            },
            "md": {"seed_source": {"kind": "paths", "paths": [str(structure)]}},
            "acquisition": {"strategy": "random", "n_select": 2},
            "dft": {
                "backend": "qe",
                "qe": {
                    "pw_bin": "/portability/pw.x",
                    "pw_wrapper": "/portability/qe-wrapper.sh",
                    "pseudo_dir": str(pseudo_dir),
                },
            },
            "trainer": {"enabled": False},
            "resources": {
                "geometry": {"vendor": "cpu", "devices_per_node": 0, "cores_per_node": 1},
                "pools": {"dft": {"nodes": "all"}},
            },
            "loop": {
                "n_iterations": 1,
                "out_dir": str(output / "production-loop"),
                "resume": True,
            },
        }
    )
    with (
        patch(
            "matsim_agents.workflows.active_learning.loop.resolve_seed_structures",
            return_value=[structure],
        ),
        patch(
            "matsim_agents.workflows.active_learning.surrogate.make_mlip_calculator",
            return_value=object(),
        ),
        patch(
            "matsim_agents.workflows.active_learning.loop.sample_md_candidates",
            return_value=candidates,
        ),
        patch(
            "matsim_agents.workflows.active_learning.labelling.select_candidates",
            return_value=(candidates[:2], np.asarray([0.9, 0.8, 0.2, 0.1])),
        ),
        patch(
            "matsim_agents.workflows.active_learning.labelling.make_backend",
            return_value=SimpleNamespace(name="qe"),
        ),
        patch(
            "matsim_agents.workflows.active_learning.labelling.run_dft_batch",
            side_effect=fake_batch,
        ),
        # The loop is mocked; resolve its CPU-only plan on a local allocation so a real
        # Slurm/PBS GPU allocation around the benchmark does not contradict it.
        patch(
            "matsim_agents.execution.allocation.discover_allocation",
            return_value=Allocation("local", (socket.gethostname(),)),
        ),
    ):
        run_active_learning(cfg)
        # Running a second time must resume rather than duplicate iteration 0.
        run_active_learning(cfg)
    state_path = output / "production-loop" / "iteration_0000" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    dataset = output / "production-loop" / "dataset.extxyz"
    return {
        "status": state["status"],
        "candidate_count": state["n_candidates"],
        "selected_count": state["n_selected"],
        "labelled_count": state["n_dft_converged"],
        "dataset": str(dataset),
        "dataset_manifest": str(dataset.with_suffix(dataset.suffix + ".manifest.json")),
        "resume_avoided_duplicate_iteration": not (
            output / "production-loop" / "iteration_0001"
        ).exists(),
        "retrain": False,
        "promote_model": False,
    }


def dft_allocation_contract(output: Path) -> dict[str, Any]:
    """Exercise the real concurrent dispatcher and prove node groups are disjoint."""

    import numpy as np
    from ase import Atoms

    from matsim_agents.backends.dft.base import DFTJobSpec, DFTResult
    from matsim_agents.backends.dft.runner import run_dft_batch
    from matsim_agents.execution.placement import ResourcePlan

    assignments: list[tuple[str, ...]] = []

    class Backend:
        name = "qe"
        timeout_sec = 30

        def run_one(self, spec):
            assignments.append(spec.require_launch().hosts)
            return DFTResult(
                backend="qe",
                work_dir=spec.work_dir,
                return_code=0,
                converged=True,
                energy_eV=-1.0,
                forces_eV_per_A=np.zeros((1, 3)),
                stress_eV_per_A3=None,
                n_atoms=1,
                wall_time_sec=0.01,
                final_atoms=spec.atoms,
                magmoms_muB=None,
            )

    specs = [
        DFTJobSpec(str(index), Atoms("Si"), str(output / "allocation" / str(index)))
        for index in range(4)
    ]
    environment = {
        "SLURM_JOB_ID": "portability",
        "SLURM_JOB_NUM_NODES": "4",
        "SLURM_JOB_NODELIST": "node0,node1,node2,node3",
        "SLURM_GPUS_ON_NODE": "1",
    }
    plan = ResourcePlan.model_validate(
        {"preset": "perlmutter-gpu", "pools": {"dft": {"nodes": "all", "devices": "all"}}}
    )
    with patch.dict(os.environ, environment, clear=False):
        results = run_dft_batch(specs, Backend(), plan.place().pool("dft"))
    unique = {group for group in assignments}
    return {
        "status": "complete",
        "job_count": len(results),
        "assigned_node_groups": [list(group) for group in sorted(unique)],
        "disjoint_node_groups": len(unique) == 4 and all(len(group) == 1 for group in unique),
    }


def phase_exploration_contract(output: Path) -> dict[str, Any]:
    """Execute the independent phase workflow rather than the LLM investigation."""

    from matsim_agents.science.structures.seed_structures import PhaseCandidate
    from matsim_agents.workflows.exploration.phase import (
        PhaseExplorationPolicy,
        run_phase_exploration,
    )

    candidate_path = output / "phases" / "Si" / "seeds" / "Si-diamond.vasp"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text("deterministic Si phase candidate\n", encoding="utf-8")
    candidates = [
        PhaseCandidate(
            formula="Si",
            structure_path=str(candidate_path),
            prototype_id="portability-diamond",
            num_atoms=8,
        )
    ]

    with patch(
        "matsim_agents.workflows.exploration.composition.generate_seeds", return_value=candidates
    ):
        result = run_phase_exploration(
            "Si",
            policy=PhaseExplorationPolicy(relax_structures=False),
            output_dir=str(output / "phases"),
            exploration_kwargs={"n_random": 0, "random_seed": None},
        )
    return {
        "status": "complete",
        "composition": result.composition,
        "candidate_count": len(result.initial.phase_candidates),
        "relaxation_count": len(result.initial.relaxations),
        "used_llm_investigation": False,
    }


def _phase_result(composition: str, output_dir: str):
    from matsim_agents.core.composition import parse_composition
    from matsim_agents.science.structures.seed_structures import PhaseCandidate
    from matsim_agents.workflows.exploration.composition import CompositionExplorationResult
    from matsim_agents.workflows.exploration.phase import PhaseExplorationWorkflowResult

    parsed = parse_composition(composition)
    if parsed is None:
        raise ValueError(f"invalid benchmark composition: {composition}")
    candidate_path = Path(output_dir) / "Si-portability.vasp"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text("deterministic benchmark candidate\n", encoding="utf-8")
    initial = CompositionExplorationResult(
        composition=parsed,
        phase_candidates=[
            PhaseCandidate(
                formula=parsed.formula,
                structure_path=str(candidate_path),
                prototype_id="portability-diamond",
                num_atoms=8,
            )
        ],
    )
    return PhaseExplorationWorkflowResult(composition=parsed.formula, initial=initial)


def investigation_contract(output: Path, *, live_llm: bool = False) -> dict[str, Any]:
    """Run hypothesis, critique/revision, and phase-dispatch persistence."""

    from matsim_agents.workflows.investigation import (
        InvestigationConfig,
        PropertyTask,
        ScientificHypothesis,
        run_investigation,
    )

    transcript: list[dict[str, str]] = []

    def hypothesis_builder(objective, previous):
        if live_llm:
            from langchain_core.messages import HumanMessage

            from matsim_agents.backends.llm.provider import get_chat_model
            from matsim_agents.backends.llm.replies import invoke_model

            model = get_chat_model(
                provider=os.environ.get("MATSIM_LLM_PROVIDER", "vllm"),
                model=os.environ.get("MATSIM_LLM_MODEL"),
                base_url=os.environ.get("MATSIM_VLLM_BASE_URL"),
                temperature=0.0,
            )
            proposal = invoke_model(model, [HumanMessage(content=objective)]).text
            critique_prompt = f"Critique this materials hypothesis concisely:\n{proposal}"
            critique = invoke_model(model, [HumanMessage(content=critique_prompt)]).text
        else:
            proposal = "Diamond Si should remain the lowest-energy candidate in this fixed set."
            critique = (
                "Compare identical inputs and energy references before accepting the ranking."
            )
        transcript.extend(
            [
                {"role": "proposer", "content": proposal},
                {"role": "critic", "content": critique},
                {
                    "role": "revision",
                    "content": "Test Si with a fixed phase exploration and retain provenance.",
                },
            ]
        )
        return ScientificHypothesis(
            objective=objective,
            hypothesis=proposal,
            proposed_compositions=["Si"],
            scientific_rationale=critique,
            property_tasks=[
                PropertyTask(
                    property_name="relative phase energy",
                    method="fixed portability exploration",
                    success_criterion="one persisted ranked candidate",
                    required_fidelity="mlip_relaxation",
                    rationale="exercise the complete investigation handoff",
                )
            ],
        )

    cfg = InvestigationConfig(
        objective="Identify a stable elemental silicon phase.",
        output_root=str(output / "investigations"),
    )
    result = run_investigation(
        cfg,
        hypothesis_builder=hypothesis_builder,
        phase_runner=lambda composition, _policy, directory: _phase_result(composition, directory),
    )
    transcript_path = Path(result.run_directory) / "llm_discussion.json"
    transcript_path.write_text(json.dumps(transcript, indent=2) + "\n", encoding="utf-8")
    return {
        "status": result.status,
        "run_directory": result.run_directory,
        "discussion_turns": len(transcript),
        "composition_count": len(result.explorations),
        "live_llm": live_llm,
        "transcript": str(transcript_path),
    }


def execute_contract_suite(
    suite: str, *, structure: Path, output: Path, live_llm: bool = False
) -> dict[str, Any]:
    if suite == "relaxation":
        return relaxation_contract(structure, output)
    if suite == "active-learning":
        governance = active_learning_contract(output / "governance")
        production = active_learning_loop_contract(structure, output)
        allocation = dft_allocation_contract(output)
        return {
            "status": "complete",
            "governance": governance,
            "production": production,
            "allocation": allocation,
            **production,
        }
    if suite == "phase-exploration":
        return phase_exploration_contract(output)
    if suite == "llm-discussion":
        return investigation_contract(output, live_llm=live_llm)
    raise ValueError(f"unsupported contract suite: {suite}")


__all__ = [
    "active_learning_contract",
    "active_learning_loop_contract",
    "dft_allocation_contract",
    "execute_contract_suite",
    "investigation_contract",
    "phase_exploration_contract",
    "relaxation_contract",
]
