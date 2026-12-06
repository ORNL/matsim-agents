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

import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from matsim_agents.backends.mlip.config import UMAConfig
from matsim_agents.core.composition import parse_composition
from matsim_agents.core.contracts import ComputeBudget
from matsim_agents.core.relaxation import RelaxationResult
from matsim_agents.data.governance import (
    structure_identity,
    validate_labelled_frames,
)
from matsim_agents.science.structures.seed_structures import PhaseCandidate
from matsim_agents.science.thermodynamics.stability import RankingMode, score_stability
from matsim_agents.workflows.active_learning.config import TrainerConfig
from matsim_agents.workflows.active_learning.trainer import LabelledFrame
from matsim_agents.workflows.exploration.composition import CompositionExplorationResult
from matsim_agents.workflows.exploration.phase import PhaseExplorationPolicy, run_phase_exploration
from matsim_agents.workflows.relaxation import ScientificRelaxationConfig


def test_completion_callback_failure_does_not_double_count_candidates(
    tmp_path, monkeypatch, caplog
):
    from matsim_agents.workflows.exploration.composition import explore_composition

    candidates = [
        PhaseCandidate(
            formula="Si",
            structure_path=str(tmp_path / f"seed-{index}.extxyz"),
            prototype_id=f"phase-{index}",
        )
        for index in range(3)
    ]
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seeds",
        lambda *_args, **_kwargs: candidates,
    )
    ranked = []
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.score_stability",
        lambda _formula, results, **_kwargs: ranked.extend(results),
    )
    completed = []

    def relax(request):
        if request.structure_path == candidates[2].structure_path:
            raise RuntimeError("relaxation failed")
        return RelaxationResult(
            structure_path=request.structure_path,
            optimized_structure_path=request.structure_path,
            trajectory_path="",
            log_csv_path="",
            final_energy_eV=-1.0,
            final_max_force_eV_per_A=0.0,
            num_steps=0,
            converged=True,
        )

    def callback(candidate, result):
        completed.append(candidate)
        if candidate == candidates[0]:
            raise RuntimeError("progress callback failed")

    result = explore_composition(
        "Si",
        output_dir=str(tmp_path),
        mlip=UMAConfig(),
        relax_fn=relax,
        on_phase_done=callback,
        random_seed=0,
    )
    assert result.candidate_counts == {
        "generated": 3,
        "attempted": 3,
        "completed": 2,
        "converged": 2,
        "failed": 1,
        "backend_errors": 1,
        "nonconverged": 0,
    }
    assert completed == candidates[:2]
    assert ranked == result.relaxations
    assert "relaxation failed" in result.failures[0]
    assert len(result.callback_failures) == 1
    assert "progress callback failed" in result.callback_failures[0]
    assert "Completion callback failed" in caplog.text


def test_candidate_counts_include_nonconverged_relaxations():
    result = CompositionExplorationResult(
        composition=parse_composition("Si"),
        phase_candidates=[],
        relaxations=[
            RelaxationResult(
                structure_path="seed.extxyz",
                optimized_structure_path="relaxed.extxyz",
                trajectory_path="trajectory.traj",
                log_csv_path="log.csv",
                final_energy_eV=-1.0,
                final_max_force_eV_per_A=0.1,
                num_steps=200,
                converged=False,
            )
        ],
        failures=["worker crashed"],
    )

    assert result.candidate_counts == {
        "generated": 0,
        "attempted": 2,
        "completed": 1,
        "converged": 0,
        "failed": 2,
        "backend_errors": 1,
        "nonconverged": 1,
    }


def test_active_learning_defaults_to_label_collection_without_retraining():
    trainer = TrainerConfig()
    assert trainer.enabled is False
    assert trainer.promote_model is False


def test_deferred_training_skips_reevaluation_without_claiming_promotion(
    tmp_path, monkeypatch, caplog
):
    initial = CompositionExplorationResult(composition=parse_composition("Si"), phase_candidates=[])
    calls = []
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.phase.explore_composition",
        lambda *_args, **_kwargs: calls.append(True) or initial,
    )
    policy = PhaseExplorationPolicy(
        active_learning=True,
        retrain_mlip=True,
        promote_model=True,
        reevaluate_after_retraining=True,
        dft_approved=True,
        retraining_approved=True,
        promotion_approved=True,
    )
    result = run_phase_exploration(
        "Si",
        policy=policy,
        output_dir=str(tmp_path),
        active_learning_runner=lambda *_: {
            "model_promoted": False,
            "training_deferred": True,
        },
    )
    assert calls == [True]
    assert result.initial == initial
    assert result.after_retraining is None
    assert not result.model_promoted
    assert "training deferred" in caplog.text


@pytest.mark.parametrize("allowance", [0, 1, 3])
def test_relaxation_allowance_preserves_generation_and_counts_failures(
    tmp_path, monkeypatch, allowance
):
    from matsim_agents.workflows.exploration.composition import explore_composition

    candidates = [
        PhaseCandidate(formula="Si", structure_path=str(tmp_path / f"seed-{index}"))
        for index in range(5)
    ]
    generation = []
    attempts = []
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seeds",
        lambda *_args, **kwargs: generation.append(kwargs["n_random"]) or candidates,
    )

    def fail(request):
        attempts.append(request.structure_path)
        raise RuntimeError("test failure consumes an attempt")

    result = explore_composition(
        "Si",
        output_dir=str(tmp_path),
        mlip=UMAConfig(),
        n_random=50,
        max_relaxations=allowance,
        relax_fn=fail,
        random_seed=0,
    )
    assert generation == [50]
    assert len(result.phase_candidates) == 5
    assert len(attempts) == allowance
    assert result.candidate_counts["attempted"] == allowance
    assert result.relaxation_budget_exhausted
    assert result.unrelaxed_candidate_paths == [
        item.structure_path for item in candidates[allowance:]
    ]


def test_phase_budget_shared_with_reevaluation(tmp_path, monkeypatch):
    parsed = parse_composition("Si")
    calls = []

    def explore(*_args, **kwargs):
        calls.append(kwargs)
        return CompositionExplorationResult(
            composition=parsed,
            phase_candidates=[],
            failures=["failed attempt"] if len(calls) == 1 else [],
        )

    monkeypatch.setattr("matsim_agents.workflows.exploration.phase.explore_composition", explore)
    policy = PhaseExplorationPolicy(
        active_learning=True,
        retrain_mlip=True,
        promote_model=True,
        reevaluate_after_retraining=True,
        dft_approved=True,
        retraining_approved=True,
        promotion_approved=True,
        budget=ComputeBudget(max_mlip_relaxations=1),
    )
    run_phase_exploration(
        "Si",
        policy=policy,
        output_dir=str(tmp_path),
        exploration_kwargs={"n_random": 50},
        active_learning_runner=lambda *_: {
            "model_promoted": True,
            "exploration_kwargs": {"max_relaxations": 100},
        },
    )
    assert [call["max_relaxations"] for call in calls] == [1, 0]
    assert [call["n_random"] for call in calls] == [50, 50]


def test_molecular_identity_distinguishes_geometry_and_species():
    molecule = Atoms("OH2", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.92, 0]])
    changed = molecule.copy()
    changed.positions[1, 0] += 0.05
    assert structure_identity(molecule) != structure_identity(changed)
    changed = molecule.copy()
    changed.numbers[1] = 9
    assert structure_identity(molecule) != structure_identity(changed)


def test_model_promotion_requires_retraining():
    with pytest.raises(ValueError, match="requires trainer.enabled"):
        TrainerConfig(promote_model=True)


def _training_inputs(tmp_path):
    references = tmp_path / "elemental-references.json"
    references.touch()
    return {"enabled": True, "validation_reference_set": references}


def test_training_requires_elemental_references(tmp_path):
    inputs = _training_inputs(tmp_path)
    del inputs["validation_reference_set"]
    with pytest.raises(ValueError, match="requires trainer.training_references"):
        TrainerConfig(**inputs)


def test_model_promotion_requires_explicit_approval(tmp_path):
    with pytest.raises(ValueError, match="promotion_approved"):
        TrainerConfig(**_training_inputs(tmp_path), promote_model=True)


def test_model_promotion_requires_held_out_validation(tmp_path):
    with pytest.raises(ValueError, match="validation_set"):
        TrainerConfig(
            **_training_inputs(tmp_path),
            promote_model=True,
            promotion_approved=True,
        )


def test_external_validation_paths_must_exist_before_training(tmp_path):
    with pytest.raises(ValueError, match="trainer.validation_set must be an existing file"):
        TrainerConfig(validation_set=tmp_path / "missing.extxyz")
    with pytest.raises(
        ValueError, match="trainer.validation_reference_set must be an existing file"
    ):
        TrainerConfig(validation_reference_set=tmp_path / "missing-references.extxyz")


def test_phase_reevaluation_requires_retraining():
    with pytest.raises(ValueError, match="requires retrain_mlip"):
        PhaseExplorationPolicy(reevaluate_after_retraining=True)


@pytest.mark.parametrize("ranking_mode", ["convex_hull_ranking", "relative_phase_rankng"])
def test_phase_ranking_mode_rejects_unsupported_values(ranking_mode):
    policy = PhaseExplorationPolicy()
    assert policy.ranking_mode == "relative_phase_ranking"
    assert PhaseExplorationPolicy(ranking_mode="relative_phase_ranking").ranking_mode == (
        "relative_phase_ranking"
    )

    with pytest.raises(ValueError, match="use thermodynamic_stability characterization"):
        PhaseExplorationPolicy(ranking_mode=ranking_mode)


def test_phase_model_promotion_requires_retraining():
    with pytest.raises(ValueError, match="promote_model requires retrain_mlip"):
        PhaseExplorationPolicy(promote_model=True)


def test_phase_reevaluation_requires_requested_promotion():
    with pytest.raises(ValueError, match="reevaluate_after_retraining requires promote_model"):
        PhaseExplorationPolicy(
            active_learning=True,
            retrain_mlip=True,
            reevaluate_after_retraining=True,
        )
    policy = PhaseExplorationPolicy(
        active_learning=True,
        retrain_mlip=True,
        promote_model=True,
        reevaluate_after_retraining=True,
    )
    assert policy.reevaluate_after_retraining


def test_phase_active_learning_requires_dft_approval(tmp_path):
    policy = PhaseExplorationPolicy(active_learning=True)
    with pytest.raises(PermissionError, match="DFT approval"):
        run_phase_exploration(
            "Si",
            policy=policy,
            output_dir=str(tmp_path),
            active_learning_runner=lambda *_: {},
        )


@pytest.mark.parametrize("continue_on_rejection", [False, True])
def test_phase_rejected_promotion_retains_incumbent_only_when_requested(
    tmp_path, monkeypatch, caplog, continue_on_rejection
):
    parsed = parse_composition("Si")
    assert parsed is not None
    initial = CompositionExplorationResult(composition=parsed, phase_candidates=[])
    calls = []

    def explore(*args, **kwargs):
        calls.append(kwargs)
        return initial

    monkeypatch.setattr("matsim_agents.workflows.exploration.phase.explore_composition", explore)
    policy = PhaseExplorationPolicy(
        active_learning=True,
        retrain_mlip=True,
        promote_model=True,
        reevaluate_after_retraining=True,
        continue_on_promotion_rejection=continue_on_rejection,
        dft_approved=True,
        retraining_approved=True,
        promotion_approved=True,
    )

    def run():
        return run_phase_exploration(
            "Si",
            policy=policy,
            output_dir=str(tmp_path),
            active_learning_runner=lambda *_: {"model_promoted": False},
        )

    if continue_on_rejection:
        result = run()
        assert result.initial == initial
        assert result.after_retraining is None
        assert not result.model_promoted
        assert "retaining incumbent" in caplog.text
    else:
        with pytest.raises(RuntimeError, match="did not promote"):
            run()
    assert len(calls) == 1


def test_phase_retraining_requires_approval(tmp_path):
    policy = PhaseExplorationPolicy(
        active_learning=True,
        retrain_mlip=True,
        dft_approved=True,
    )
    with pytest.raises(PermissionError, match="retraining requires explicit approval"):
        run_phase_exploration(
            "Si",
            policy=policy,
            output_dir=str(tmp_path),
            active_learning_runner=lambda *_: {},
        )


def test_phase_model_promotion_requires_approval(tmp_path, monkeypatch):
    parsed = parse_composition("Si")
    assert parsed is not None
    called = False

    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.phase.explore_composition",
        lambda *args, **kwargs: CompositionExplorationResult(
            composition=parsed,
            phase_candidates=[],
        ),
    )
    policy = PhaseExplorationPolicy(
        active_learning=True,
        retrain_mlip=True,
        promote_model=True,
        dft_approved=True,
        retraining_approved=True,
    )

    def active_learning_runner(*_args):
        nonlocal called
        called = True
        return {"model_promoted": True}

    with pytest.raises(PermissionError, match="model promotion requires explicit approval"):
        run_phase_exploration(
            "Si",
            policy=policy,
            output_dir=str(tmp_path),
            active_learning_runner=active_learning_runner,
        )
    assert called is False


@pytest.mark.parametrize("controls", [(False, False), (False, True), (True, True)])
def test_phase_passes_promotion_controls_before_al(tmp_path, monkeypatch, controls):
    parsed = parse_composition("Si")
    assert parsed is not None
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.phase.explore_composition",
        lambda *args, **kwargs: CompositionExplorationResult(
            composition=parsed, phase_candidates=[]
        ),
    )
    promote_model, promotion_approved = controls
    calls = []

    def active_learning_runner(composition, output_dir, retrain, promote, approved):
        calls.append((composition, output_dir, retrain, promote, approved))
        return {"model_promoted": False}

    result = run_phase_exploration(
        "Si",
        policy=PhaseExplorationPolicy(
            active_learning=True,
            retrain_mlip=True,
            promote_model=promote_model,
            promotion_approved=promotion_approved,
            dft_approved=True,
            retraining_approved=True,
        ),
        output_dir=str(tmp_path),
        active_learning_runner=active_learning_runner,
    )
    assert calls == [("Si", str(tmp_path / result.run_id / "calculations"), True, *controls)]
    assert not result.model_promoted


def test_seed_only_phase_is_not_a_usable_minimum(tmp_path, monkeypatch):
    parsed = parse_composition("Si")
    assert parsed is not None
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seeds",
        lambda *args, **kwargs: [
            {"formula": "Si", "source": "prototype", "structure_path": "Si.vasp"}
        ],
    )

    result = run_phase_exploration(
        "Si",
        policy=PhaseExplorationPolicy(relax_structures=False),
        output_dir=str(tmp_path),
        exploration_kwargs={"random_seed": 0},
    )

    assert result.initial.outcome_class == "seed_only"


def test_seed_only_phase_runs_the_campaign_generation_action(tmp_path, monkeypatch):
    from matsim_agents.science.structures.seed_structures import SeedGenerationAction

    action = SeedGenerationAction(
        action_id="attempt", formula="Si", formula_units=1, pyxtal_count=2, random_seed=77
    )
    calls = []

    def generate(requested, output_dir):
        calls.append((requested, output_dir))
        return [PhaseCandidate(formula="Si", structure_path="Si.vasp")]

    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seed_action", generate
    )
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seeds",
        lambda *a, **k: pytest.fail("the default 50-structure search ran"),
    )

    result = run_phase_exploration(
        "Si",
        policy=PhaseExplorationPolicy(relax_structures=False),
        output_dir=str(tmp_path),
        exploration_kwargs={"random_seed": None, "generation_action": action},
    )

    assert result.initial.outcome_class == "seed_only"
    assert calls[0][0] == action and calls[0][1].endswith("Si/seeds/attempt")
    wrong = action.model_copy(update={"formula": "Ge"})
    with pytest.raises(ValueError, match="does not match"):
        run_phase_exploration(
            "Si",
            policy=PhaseExplorationPolicy(relax_structures=False),
            output_dir=str(tmp_path / "wrong"),
            exploration_kwargs={"random_seed": None, "generation_action": wrong},
        )


def test_phase_run_persists_hull_follow_up_evidence_without_starting_campaign(
    tmp_path, monkeypatch
):
    parsed = parse_composition("Si")
    assert parsed is not None
    candidate_path = tmp_path / "random-seed.extxyz"
    relaxed_path = tmp_path / "relaxed.extxyz"
    write(candidate_path, Atoms("Si", positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True))
    write(relaxed_path, Atoms("Si", positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True))
    candidate = PhaseCandidate(
        formula="Si",
        candidate_id="Si-R0000",
        structure_path=str(candidate_path),
        source="random",
        random_seed=12,
        needs_dft_verification=True,
    )
    initial = CompositionExplorationResult(
        composition=parsed,
        phase_candidates=[candidate],
        relaxations=[
            RelaxationResult(
                structure_path=str(candidate_path),
                optimized_structure_path=str(relaxed_path),
                trajectory_path="",
                log_csv_path="",
                final_energy_eV=-5.0,
                final_max_force_eV_per_A=0.01,
                num_steps=5,
                converged=True,
            )
        ],
        outcome_class="usable_minimum",
    )
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.phase.explore_composition",
        lambda *_args, **_kwargs: initial,
    )
    policy = PhaseExplorationPolicy(
        study_context={
            "objective": "Assess whether Si is stable against decomposition",
            "thermodynamic_stability_required": True,
            "known_competing_phases": ["SiO2"],
        }
    )

    result = run_phase_exploration("Si", policy=policy, output_dir=str(tmp_path / "runs"))

    assert result.run_id
    assert result.record_path == str(tmp_path / "runs" / result.run_id / "results.json")
    assert result.hull_follow_up is not None
    assert result.hull_follow_up.status == "review_required"
    assert result.hull_follow_up.campaign_started is False
    assert any("pyXtal" in reason for reason in result.hull_follow_up.reasons)
    record = json.loads((tmp_path / "runs" / result.run_id / "results.json").read_text())
    assert record["result"]["initial"]["phase_candidates"][0]["candidate_id"] == "Si-R0000"
    assert record["structure_sha256"][str(candidate_path)]
    assert record["structure_sha256"][str(relaxed_path)]
    assert record["exploration_options"]["n_random"] == 50
    assert record["exploration_options"]["optimizer"] == "FIRE"
    assert record["status"] == "complete"


def test_phase_exploration_persists_failure_after_registration(tmp_path, monkeypatch):
    parsed = parse_composition("Si")
    assert parsed is not None
    initial = CompositionExplorationResult(composition=parsed, phase_candidates=[])
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.phase.explore_composition",
        lambda *_args, **_kwargs: initial,
    )

    with pytest.raises(ValueError, match="requires active_learning_runner"):
        run_phase_exploration(
            "Si",
            policy=PhaseExplorationPolicy(active_learning=True, dft_approved=True),
            output_dir=str(tmp_path / "runs"),
        )

    run_directories = list((tmp_path / "runs").iterdir())
    assert len(run_directories) == 1
    record = json.loads((run_directories[0] / "results.json").read_text())
    events = [
        json.loads(line) for line in (run_directories[0] / "events.jsonl").read_text().splitlines()
    ]
    assert record["status"] == "failed"
    assert record["failure_type"] == "ValueError"
    assert record["result"]["initial"]["composition"]
    assert events[-1]["event"] == "run_finished"
    assert events[-1]["payload"]["status"] == "failed"


def test_formula_budget_does_not_truncate_random_structure_quota(tmp_path, monkeypatch):
    observed = {}

    def fake_explore(composition, *, output_dir, **kwargs):
        observed.update(kwargs)
        parsed = parse_composition(composition)
        assert parsed is not None
        return CompositionExplorationResult(composition=parsed, phase_candidates=[])

    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.phase.explore_composition",
        fake_explore,
    )
    run_phase_exploration(
        "Si",
        policy=PhaseExplorationPolicy(budget=ComputeBudget(max_candidates=3)),
        output_dir=str(tmp_path),
        exploration_kwargs={"n_random": 50},
    )

    assert observed["n_random"] == 50


def test_dft_relaxation_requires_dft_configuration():
    with pytest.raises(ValueError, match="requires dft configuration"):
        ScientificRelaxationConfig(mode="dft", structure_path="Si.vasp")


def test_label_validation_rejects_duplicates_and_nonfinite_values():
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    valid = LabelledFrame(atoms, -1.0, np.zeros((1, 3)), None, "job", 0, "qe", None)
    invalid = LabelledFrame(atoms, float("nan"), np.zeros((1, 3)), None, "job2", 0, "qe", None)
    accepted, summary = validate_labelled_frames([valid, valid, invalid])
    assert accepted == [valid]
    assert summary.duplicate == 1
    assert summary.rejected == 1


def test_label_validation_checks_existing_dataset_and_element_scope():
    existing_atoms = Atoms("Nb", positions=[[0.0, 0.0, 0.0]])
    existing = LabelledFrame(
        existing_atoms,
        -1.0,
        np.zeros((1, 3)),
        None,
        "existing",
        0,
        "qe",
        None,
    )
    duplicate = LabelledFrame(
        existing_atoms.copy(),
        -2.0,
        np.zeros((1, 3)),
        None,
        "duplicate",
        1,
        "qe",
        None,
    )
    wrong_atoms = Atoms("Ta", positions=[[0.0, 0.0, 0.0]])
    wrong_element = LabelledFrame(
        wrong_atoms,
        -3.0,
        np.zeros((1, 3)),
        None,
        "wrong",
        1,
        "qe",
        None,
    )

    accepted, summary = validate_labelled_frames(
        [duplicate, wrong_element],
        existing_frames=[existing],
        expected_atomic_numbers={41},
    )

    assert accepted == []
    assert summary.duplicate == 1
    assert summary.rejected == 1
    assert "outside the campaign element set" in summary.rejection_reasons[0]


def test_label_validation_rejects_reordered_translated_periodic_duplicate():
    existing_atoms = Atoms(
        "NbO",
        scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    duplicate_atoms = existing_atoms[[1, 0]]
    duplicate_atoms.translate([4.5, -3.5, 0.5])
    existing = LabelledFrame(
        existing_atoms, -3.0, np.zeros((2, 3)), None, "existing", 0, "qe", None
    )
    duplicate = LabelledFrame(
        duplicate_atoms, -3.0, np.zeros((2, 3)), None, "duplicate", 1, "qe", None
    )

    accepted, summary = validate_labelled_frames([duplicate], existing_frames=[existing])

    assert accepted == []
    assert summary.duplicate == 1


def test_convex_hull_claim_requires_reference_energies(tmp_path):
    structure = tmp_path / "H.xyz"
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    atoms.write(structure)
    relaxation = RelaxationResult(
        structure_path=str(structure),
        optimized_structure_path=str(structure),
        trajectory_path="unused",
        log_csv_path="unused",
        final_energy_eV=-1.0,
        final_max_force_eV_per_A=0.0,
        num_steps=1,
        converged=True,
    )
    with pytest.raises(ValueError, match="reference-energy set"):
        score_stability("H", [relaxation], ranking_mode=RankingMode.CONVEX_HULL)


def test_stability_keeps_candidate_provenance_across_path_spellings(tmp_path, monkeypatch):
    from ase.build import bulk
    from ase.io import write

    monkeypatch.chdir(tmp_path)
    (tmp_path / "seeds").mkdir()
    candidates = [
        PhaseCandidate(formula="Si", structure_path="seeds/proto.vasp", prototype_id="A_cF8"),
        PhaseCandidate(
            formula="Si",
            structure_path="seeds/random.vasp",
            source="random",
            space_group=164,
            needs_dft_verification=True,
        ),
    ]
    relaxations = []
    for index, candidate in enumerate(candidates):
        optimized = tmp_path / f"optimized-{index}.vasp"
        write(optimized, bulk("Si", "diamond", a=5.43))
        relaxations.append(
            RelaxationResult(
                structure_path=str(tmp_path / candidate.structure_path),
                optimized_structure_path=str(optimized),
                trajectory_path="",
                log_csv_path="",
                final_energy_eV=-10.0 - index,
                final_max_force_eV_per_A=0.01,
                num_steps=5,
                converged=True,
            )
        )

    report = score_stability("Si", relaxations, candidates=candidates)

    assert sorted(item.source for item in report.ranking) == ["prototype", "random"]
    assert report.ground_state.needs_dft_verification
    assert "(1 prototype + 1 random)" in report.summary
    with pytest.raises(ValueError, match="matches no generated candidate"):
        score_stability("Si", relaxations, candidates=candidates[:1])


def test_label_identity_keeps_distinct_spin_arrangements_on_one_geometry():
    from matsim_agents.data.governance import label_identity

    base = Atoms(
        "Fe4",
        scaled_positions=[[0.0, 0.0, 0.0], [0.27, 0.1, 0.0], [0.1, 0.55, 0.2], [0.6, 0.3, 0.7]],
        cell=[5.0, 5.3, 5.7],
        pbc=True,
    )

    def state(moments, atoms=base):
        frame = atoms.copy()
        frame.arrays["magmoms"] = np.asarray(moments, dtype=float)
        return frame

    paired = state([1.0, 1.0, -1.0, -1.0])
    crossed = state([1.0, -1.0, 1.0, -1.0])
    # Same element/moment multiset, different arrangement: distinct labels.
    assert label_identity(paired) != label_identity(crossed)
    assert structure_identity(paired) == structure_identity(crossed)

    # The same arrangement after reordering and translating the atoms is a duplicate.
    order = [2, 0, 3, 1]
    moved = base[order]
    moved.translate([0.4, -0.3, 1.1])
    assert label_identity(state(np.asarray([1.0, 1.0, -1.0, -1.0])[order], moved)) == (
        label_identity(paired)
    )
    # A nonmagnetic label keys by geometry alone.
    assert label_identity(state([0.0, 0.0, 0.0, 0.0])) == structure_identity(base)
    assert label_identity(paired) != structure_identity(base)


def test_label_identity_with_start_pattern_separates_a_collapsed_start_from_nm():
    from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY
    from matsim_agents.data.governance import label_identity, validate_labelled_frames

    base = Atoms("Cr2", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=[2.9] * 3, pbc=True)
    nm = base.copy()
    nm.arrays["magmoms"] = np.zeros(2)
    collapsed = nm.copy()
    collapsed.arrays[STARTING_MOMENTS_ARRAY] = np.array([0.1, -0.1])
    # The label alone is the NM label; only the moment-head key keeps the start apart.
    assert label_identity(collapsed) == label_identity(nm)
    assert label_identity(collapsed, start_pattern=True) != label_identity(nm, start_pattern=True)
    # Without a start the moment-head key is the plain key; magnitudes of the start do not count.
    assert label_identity(nm, start_pattern=True) == label_identity(nm)
    rescaled = nm.copy()
    rescaled.arrays[STARTING_MOMENTS_ARRAY] = np.array([0.3, -0.3])
    assert label_identity(rescaled, start_pattern=True) == label_identity(
        collapsed, start_pattern=True
    )

    def labelled(atoms):
        return SimpleNamespace(atoms=atoms, energy_eV=-1.0, forces_eV_per_A=np.zeros((2, 3)))

    frames = [labelled(nm), labelled(collapsed)]
    assert validate_labelled_frames(frames)[1].duplicate == 1
    assert validate_labelled_frames(frames, start_pattern=True)[1].duplicate == 0
    # existing_frames use the same key.
    _, summary = validate_labelled_frames([labelled(collapsed)], existing_frames=[nm])
    assert summary.duplicate == 1


def test_label_validation_rejects_malformed_or_nonfinite_moments():
    atoms = Atoms("Nb2", positions=[[0, 0, 0], [2, 0, 0]], cell=[4, 4, 4], pbc=True)

    def frame(moments, job):
        return LabelledFrame(atoms, -1.0, np.zeros((2, 3)), None, job, 0, "qe", moments)

    good = frame([1.0, -1.0], "good")
    vector = frame([[0, 0, 1.0], [0, 0, -1.0]], "vector")
    accepted, summary = validate_labelled_frames(
        [good, vector, frame([[1.0, 0.0], [0.0, 1.0]], "n2"), frame([np.nan, 1.0], "nan")]
    )
    assert accepted == [good, vector]
    assert summary.rejected == 2
    assert all("DFT magmoms must be finite" in reason for reason in summary.rejection_reasons)
