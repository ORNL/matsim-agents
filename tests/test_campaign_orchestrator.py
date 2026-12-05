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

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import write

from matsim_agents.core.composition import parse_composition
from matsim_agents.core.contracts import ComputeBudget, EvidenceLevel, WorkflowStatus
from matsim_agents.core.relaxation import RelaxationResult
from matsim_agents.core.seeding import stream_seed
from matsim_agents.execution.ledger import (
    REVIEW_ACTION,
    CostRecord,
    EvidenceLedger,
    HypothesisRecord,
    HypothesisStatus,
)
from matsim_agents.science.acquisition.acquisition import (
    CampaignAcquisitionPolicy,
    FormulaAcquisitionMetrics,
    select_formula_batch,
)
from matsim_agents.science.structures.formula import FormulaCandidate, FormulaGenerationPolicy
from matsim_agents.science.thermodynamics.stability import (
    RankingMode,
    ReferenceEnergySet,
    ReferencePhaseEntry,
    score_stability,
)
from matsim_agents.workflows.exploration.composition import CompositionExplorationResult
from matsim_agents.workflows.exploration.phase import PhaseExplorationWorkflowResult
from matsim_agents.workflows.multi_formula.formula_execution import latest_promoted_model
from matsim_agents.workflows.multi_formula.orchestrator import (
    CampaignReviewDecision,
    CampaignRunPolicy,
    run_campaign,
)
from matsim_agents.workflows.multi_formula.state import CampaignState, FormulaRunRecord


def _hypothesis_revisions(campaign):
    history = campaign.ledger.history("oxide-ordering")
    return [
        HypothesisRecord(
            hypothesis_id="oxide-ordering",
            prior_revision_id=history[-1].revision_id if history else None,
            status=HypothesisStatus.PROPOSED,
            scientific_claim="Oxide prototypes may differ in energy",
            falsifiable_prediction="Distinct prototypes will relax to distinct MLIP energies",
            scientific_rationale="This is a proposal, not stability validation",
            agent_model_id="test-model",
        )
    ]


@pytest.mark.parametrize("final_only", [False, True])
def test_tracked_campaign_records_initial_round_and_final_without_resume_calls(
    tmp_path, final_only
):
    stages = []

    def review(campaign, records):
        stages.append((campaign.iteration, len(records)))
        revisions = _hypothesis_revisions(campaign)
        return CampaignReviewDecision(
            debate_run_id=f"stage-{len(stages)}",
            hypothesis_revisions=revisions,
        )

    review.requires_hypothesis_tracking = True
    campaign = _campaign(max_candidates=1)
    reviewers = {"final_review_runner": review} if final_only else {"review_runner": review}
    result = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=_result,
        **reviewers,
    )
    assert stages == [(0, 0), (0, 1), (1, 1)]
    folder = tmp_path / "hypothesis-reviews"
    assert sorted(path.name for path in folder.glob("*.json")) == [
        "final-0001.json",
        "initial.json",
        "round-0000.json",
    ]
    for path in folder.glob("*.json"):
        record = json.loads(path.read_text())
        assert record["status"] == "accepted"
        assert record["revision_ids"]
    run_campaign(campaign, output_dir=tmp_path, formula_runner=_result, **reviewers)
    assert len(stages) == 3
    assert len(result.campaign.ledger.history("oxide-ordering")) == 3
    initial = folder / "initial.json"
    record = json.loads(initial.read_text())
    record["revision_ids"] = []
    initial.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="lacks ledger revisions"):
        run_campaign(campaign, output_dir=tmp_path, formula_runner=_result, **reviewers)
    assert len(stages) == 3


def test_tracked_campaign_cannot_skip_rejected_initial_hypotheses_on_resume(tmp_path):
    calls = []

    def review(campaign, records):
        calls.append(True)
        return CampaignReviewDecision(debate_run_id="invalid-no-hypotheses")

    review.requires_hypothesis_tracking = True
    campaign = _campaign(max_candidates=1)
    with pytest.raises(ValueError, match="requires scientific hypothesis revisions"):
        run_campaign(campaign, output_dir=tmp_path, formula_runner=_result, review_runner=review)
    saved = json.loads((tmp_path / "hypothesis-reviews" / "initial.json").read_text())
    assert saved["status"] == "rejected" and saved["decision"]
    with pytest.raises(RuntimeError, match="interrupted or rejected"):
        run_campaign(campaign, output_dir=tmp_path, formula_runner=_result, review_runner=review)
    assert calls == [True]


def _campaign(*, max_candidates: int | None = None) -> CampaignState:
    policy = FormulaGenerationPolicy(
        elements=["Nb", "O"],
        maximum_coefficient=4,
        require_charge_balance=False,
    )
    formulas = {
        "NbO": FormulaCandidate(
            formula_id="det-NbO",
            reduced_formula="NbO",
            elements={"Nb": 1, "O": 1},
            charge_balanced=True,
        ),
        "NbO2": FormulaCandidate(
            formula_id="llm-NbO2",
            reduced_formula="NbO2",
            elements={"Nb": 1, "O": 2},
            charge_balanced=True,
            generation_source="llm",
            llm_contributors=["qwen"],
        ),
        "Nb2O3": FormulaCandidate(
            formula_id="det-Nb2O3",
            reduced_formula="Nb2O3",
            elements={"Nb": 2, "O": 3},
            charge_balanced=True,
        ),
    }
    return CampaignState(
        campaign_id="nb-o-campaign",
        element_set=["Nb", "O"],
        formula_policy=policy,
        formulas=formulas,
        budget=ComputeBudget(max_candidates=max_candidates),
    )


def _result(formula: str, output_dir: str) -> PhaseExplorationWorkflowResult:
    composition = parse_composition(formula)
    assert composition is not None
    return PhaseExplorationWorkflowResult(
        composition=formula,
        initial=CompositionExplorationResult(
            composition=composition,
            phase_candidates=[],
            relaxations=[],
            outcome_class="generation_failure",
        ),
        active_learning_result={
            "n_dft_converged": 2,
            "iteration_states": [{"status": "complete", "score_mean": 0.5}],
        },
    )


def test_campaign_enforces_budget_and_prioritizes_llm_formula(tmp_path):
    calls: list[str] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        return _result(formula, output_dir)

    result = run_campaign(
        _campaign(max_candidates=1),
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(formulas_per_iteration=2),
    )

    assert calls == ["NbO2"]
    assert result.stop_reason == "max_candidates budget reached"
    assert result.campaign.status == WorkflowStatus.PARTIAL
    assert result.campaign.formula_runs["NbO2"].status == WorkflowStatus.COMPLETE
    assert result.campaign.formula_runs["NbO2"].candidate_counts == {
        "generated": 0,
        "attempted": 0,
        "completed": 0,
        "converged": 0,
        "failed": 0,
        "backend_errors": 0,
        "nonconverged": 0,
    }
    assert result.campaign.formula_runs["NbO2"].outcome_class == "generation_failure"
    assert result.campaign.formula_runs["NbO2"].evidence["iteration_states"][0]["score_mean"] == 0.5
    assert CampaignState.load(result.state_path) == result.campaign


def test_campaign_resume_does_not_repeat_completed_formula(tmp_path):
    calls: list[str] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        return _result(formula, output_dir)

    first = run_campaign(
        _campaign(),
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(max_iterations=1),
    )
    assert first.formulas_completed == ["NbO2"]

    second = run_campaign(
        _campaign(),
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(max_iterations=1),
    )
    assert calls == ["NbO2", "NbO"]
    assert second.formulas_completed == ["NbO"]
    assert second.campaign.formula_runs["NbO2"].attempts == 1


def test_campaign_rejects_legacy_interrupted_attempt_before_touching_the_checkpoint(tmp_path):
    campaign = _campaign()
    campaign.formula_runs["NbO2"] = FormulaRunRecord(
        formula="NbO2",
        status=WorkflowStatus.RUNNING,
        attempts=1,
        output_dir=str(tmp_path / "formulas" / "NbO2"),
    )
    calls: list[str] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        return _result(formula, output_dir)

    with pytest.raises(ValueError, match="without attempt seeds"):
        run_campaign(
            campaign,
            output_dir=tmp_path,
            formula_runner=runner,
            policy=CampaignRunPolicy(max_iterations=1),
            resume=False,
        )

    assert calls == []
    assert not (tmp_path / "campaign_state.json").exists()
    record = campaign.formula_runs["NbO2"]
    assert record.attempts == 1 and record.output_dir == str(tmp_path / "formulas" / "NbO2")


def test_campaign_retries_draw_new_seeds_and_recovery_keeps_the_attempt_seed(tmp_path):
    campaign = _campaign()
    campaign.random_seed = 9
    campaign.formula_runs["NbO"] = FormulaRunRecord(
        formula="NbO", status=WorkflowStatus.RUNNING, attempts=1, random_seed=1234
    )
    calls: list[tuple[str, int]] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append((formula, random_seed))
        return _result(formula, output_dir)  # generation_failure: inconclusive

    result = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(
            formulas_per_iteration=3, max_iterations=2, retry_inconclusive=True, random_seed=9
        ),
        resume=False,
    )

    by_formula: dict[str, list[int]] = {}
    for formula, seed in calls:
        by_formula.setdefault(formula, []).append(seed)
    # The interrupted NbO attempt replays its seed without counting as a new attempt;
    # each later attempt draws a new seed and gets its own directory.
    assert by_formula["NbO"] == [1234, stream_seed(9, "formula", "NbO", 2)]
    assert by_formula["NbO2"] == [stream_seed(9, "formula", "NbO2", attempt) for attempt in (1, 2)]
    assert len({seed for _, seed in calls}) == len(calls)
    persisted = CampaignState.load(result.state_path)
    assert persisted.random_seed == 9
    for formula, seeds in by_formula.items():
        record = persisted.formula_runs[formula]
        assert record.random_seed == seeds[-1]
        assert record.attempts == len(seeds)
        assert Path(record.output_dir).name == f"attempt-{len(seeds):04d}"


def test_latest_promotion_uses_persisted_execution_order(tmp_path):
    campaign = _campaign()
    campaign.formula_runs = {
        "NbO": FormulaRunRecord(formula="NbO", status=WorkflowStatus.PLANNED),
        "NbO2": FormulaRunRecord(formula="NbO2", status=WorkflowStatus.PLANNED),
    }
    checkpoints = {"NbO2": "promoted-first.pt", "NbO": "promoted-last.pt"}

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        result = _result(formula, output_dir)
        result.model_promoted = True
        result.active_learning_result["iteration_states"] = [
            {"model_promoted": True, "new_logdir": checkpoints[formula]}
        ]
        return result

    result = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(formulas_per_iteration=2, max_iterations=1),
        resume=False,
    )

    assert result.campaign.formula_runs["NbO2"].promotion_sequence == 0
    assert result.campaign.formula_runs["NbO"].promotion_sequence == 1
    assert latest_promoted_model(result.campaign) == "promoted-last.pt"
    persisted = CampaignState.load(result.state_path)
    assert latest_promoted_model(persisted) == "promoted-last.pt"


def test_campaign_retry_inconclusive_skips_usable_completed_formula(tmp_path):
    campaign = _campaign()
    campaign.formula_runs["NbO2"] = FormulaRunRecord(
        formula="NbO2",
        status=WorkflowStatus.COMPLETE,
        outcome_class="generation_failure",
    )
    campaign.formula_runs["NbO"] = FormulaRunRecord(
        formula="NbO",
        status=WorkflowStatus.COMPLETE,
        outcome_class="usable_minimum",
    )
    calls: list[str] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        return _result(formula, output_dir)

    result = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(max_iterations=1, retry_inconclusive=True),
        resume=False,
    )

    assert calls == ["NbO2"]
    assert result.campaign.formula_runs["NbO2"].attempts == 1
    assert result.campaign.formula_runs["NbO"].attempts == 0


def test_campaign_persists_reference_registry_from_formula_evidence(tmp_path):
    references = ReferenceEnergySet(
        identifier="nb-o-pbe-v1",
        method_signature="pbe-v1",
        backend="qe",
        elemental_energies_eV_per_atom={"Nb": -10.0, "O": -5.0},
        phase_entries=[
            ReferencePhaseEntry(
                phase_id="NbO2-rutile",
                formula="NbO2",
                formation_energy_eV_per_atom=-2.0,
                method_signature="pbe-v1",
                backend="qe",
            )
        ],
    )

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        result = _result(formula, output_dir)
        result.active_learning_result["dft_refinement"] = {
            "reference_energy_set": references.model_dump(mode="json")
        }
        return result

    result = run_campaign(
        _campaign(max_candidates=1),
        output_dir=tmp_path,
        formula_runner=runner,
    )

    persisted = CampaignState.load(result.state_path)
    assert persisted.reference_energies is not None
    assert persisted.reference_energies.phase_entries[0].phase_id == "NbO2-rutile"


def test_campaign_applies_review_decision_before_next_iteration(tmp_path):
    calls: list[str] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        return _result(formula, output_dir)

    cited: list[str] = []

    def review(campaign, records):
        if records[0].formula == "NbO2":
            cited.extend(records[0].evidence["ledger_evidence_ids"])
            return CampaignReviewDecision(
                debate_run_id="review-001",
                deactivate_formulas=["NbO", "Nb2O3"],
                evidence_ids={"NbO": cited},
                hypothesis_revisions=_hypothesis_revisions(campaign),
            )
        return CampaignReviewDecision()

    result = run_campaign(
        _campaign(),
        output_dir=tmp_path,
        formula_runner=runner,
        review_runner=review,
    )

    # Nb2O3's deactivation cites no evidence, so it is recorded as not applied.
    assert calls == ["NbO2", "Nb2O3"]
    assert not result.campaign.formulas["NbO"].active
    assert result.campaign.formulas["Nb2O3"].active
    assert result.campaign.debate_run_ids == ["review-001"]
    assert result.campaign.status == WorkflowStatus.COMPLETE
    review_record = result.campaign.review_history[0]
    assert review_record.deactivate_formulas == ["NbO"]
    assert any("not applied: deactivate_formula Nb2O3" in n for n in review_record.notes)
    ledger = EvidenceLedger(tmp_path / "evidence-ledger.jsonl")
    [decision] = ledger.decisions()
    assert decision.subject == "NbO" and decision.evidence_ids == cited
    assert decision.decision_id == review_record.metadata["decision_ids"][0]


def test_a_review_that_changes_nothing_still_records_its_cost(tmp_path):
    cost = CostRecord(llm_prompt_tokens=100, llm_completion_tokens=20)

    def review(campaign, records):
        return CampaignReviewDecision(
            debate_run_id=f"review-{records[0].formula}",
            cost=cost,
            hypothesis_revisions=_hypothesis_revisions(campaign),
        )

    result = run_campaign(
        _campaign(max_candidates=1),
        output_dir=tmp_path,
        formula_runner=lambda formula, output_dir, *, random_seed: _result(formula, output_dir),
        review_runner=review,
    )

    [decision] = EvidenceLedger(tmp_path / "evidence-ledger.jsonl").decisions()
    assert decision.action == REVIEW_ACTION and decision.observed_cost == cost
    assert result.campaign.review_history[0].metadata["review_decision_id"] == (
        decision.decision_id
    )


def test_adaptive_acquisition_reserves_branches_updates_lambda_and_persists(tmp_path):
    campaign = _campaign()
    campaign.acquisition.formula_metrics = {
        "NbO": FormulaAcquisitionMetrics(
            predicted_hull_proximity=1.0,
            mlip_uncertainty=0.0,
        ),
        "NbO2": FormulaAcquisitionMetrics(
            mlip_uncertainty=1.0,
            structural_novelty=1.0,
            structural_diversity=1.0,
        ),
        "Nb2O3": FormulaAcquisitionMetrics(
            predicted_hull_proximity=0.5,
            mlip_uncertainty=0.5,
        ),
    }
    calls: list[str] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        result = _result(formula, output_dir)
        result.active_learning_result["useful_outcome"] = formula == "NbO2"
        return result

    result = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(
            formulas_per_iteration=2,
            max_iterations=1,
            acquisition=CampaignAcquisitionPolicy(
                enabled=True,
                lambda_initial=0.5,
                update_rate=0.2,
                minimum_exploitation_fraction=0.5,
                minimum_exploration_fraction=0.5,
            ),
        ),
    )

    assert calls == ["NbO", "NbO2"]
    assert result.campaign.formula_runs["NbO"].acquisition_branch == "exploitation"
    assert result.campaign.formula_runs["NbO2"].acquisition_branch == "exploration"
    assert result.campaign.acquisition.lambda_value == 0.3
    selection = result.campaign.acquisition.selection_history[0]
    assert selection.selected_formulas == calls
    assert selection.scores["NbO"].exploitation_score > 0
    assert selection.scores["NbO2"].exploration_score > 0
    assert CampaignState.load(result.state_path).acquisition == result.campaign.acquisition


def test_adaptive_single_item_batches_eventually_reserve_exploration():
    campaign = _campaign()
    policy = CampaignAcquisitionPolicy(
        enabled=True,
        minimum_exploitation_fraction=0.2,
        minimum_exploration_fraction=0.2,
    )

    for iteration in range(5):
        select_formula_batch(
            eligible=list(campaign.formulas),
            batch_size=1,
            iteration=iteration,
            policy=policy,
            state=campaign.acquisition,
            random_seed=0,
        )

    branches = [
        record.scores[record.selected_formulas[0]].assigned_branch
        for record in campaign.acquisition.selection_history
    ]
    assert "exploitation" in branches
    assert "exploration" in branches


def test_registry_ingestion_uses_mlip_provenance(tmp_path, monkeypatch):
    observed = {}

    def capture_ingestion(*args, **kwargs):
        observed.update(kwargs)
        return []

    monkeypatch.setattr(
        "matsim_agents.workflows.multi_formula.orchestrator.ingest_exploration_result",
        capture_ingestion,
    )

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        result = _result(formula, output_dir)
        assert result.active_learning_result is not None
        result.active_learning_result.update(
            {
                "mlip_backend": "mace",
                "model_identifier": "mace:checkpoint:/models/promoted.model",
                "dft_refinement": {"backend": "qe"},
            }
        )
        return result

    run_campaign(
        _campaign(max_candidates=1),
        output_dir=tmp_path,
        formula_runner=runner,
    )

    assert observed["backend"] == "mace"
    assert observed["model_identifier"] == "mace:checkpoint:/models/promoted.model"


def test_campaign_does_not_admit_formula_beyond_reserved_budget(tmp_path):
    campaign = _campaign()
    campaign.budget.max_dft_calculations = 3
    campaign.formula_runs["NbO2"] = FormulaRunRecord(
        formula="NbO2",
        status=WorkflowStatus.COMPLETE,
        n_dft_calculations=2,
    )
    calls: list[str] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        return _result(formula, output_dir)

    result = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(
            formulas_per_iteration=2,
            reserved_dft_calculations_per_formula=2,
        ),
    )

    assert calls == []
    assert result.stop_reason == "remaining budget is below per-formula reservation"
    assert result.campaign.status == WorkflowStatus.PARTIAL


def test_campaign_passes_remaining_dft_allowance_to_formula_runner(tmp_path):
    campaign = _campaign(max_candidates=1)
    campaign.budget.max_dft_calculations = 3
    allowances: list[int] = []

    def runner(
        formula: str, output_dir: str, dft_allowance: int, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        allowances.append(dft_allowance)
        result = _result(formula, output_dir)
        result.active_learning_result = {"n_dft_calculations": dft_allowance}
        return result

    result = run_campaign(campaign, output_dir=tmp_path, formula_runner=runner)

    assert allowances == [3]
    assert result.campaign.formula_runs["NbO2"].n_dft_calculations == 3


@pytest.mark.parametrize("crash", [False, True])
def test_campaign_mlip_attempt_budget_is_durable_and_shared(tmp_path, crash):
    campaign = _campaign()
    campaign.budget.max_mlip_relaxations = 1
    calls = []

    def runner(
        formula,
        output_dir,
        dft_allowance,
        *,
        random_seed,
        mlip_allowance,
        on_mlip_relaxation_attempt,
    ):
        calls.append(mlip_allowance)
        on_mlip_relaxation_attempt()
        persisted = CampaignState.load(tmp_path / "campaign_state.json")
        assert sum(item.n_mlip_relaxations for item in persisted.formula_runs.values()) == 1
        if crash:
            raise RuntimeError("failed after a launched attempt")
        result = _result(formula, output_dir)
        result.initial.failures = ["failed candidate"]
        result.initial.relaxation_budget_exhausted = True
        result.initial.unrelaxed_candidate_paths = ["seed-not-relaxed"]
        return result

    result = run_campaign(campaign, output_dir=tmp_path, formula_runner=runner)
    assert calls == [1]
    assert sum(item.n_mlip_relaxations for item in result.campaign.formula_runs.values()) == 1
    assert "max_mlip_relaxations" in result.stop_reason


def test_failed_formula_recovers_durable_resource_and_stage_evidence(tmp_path):
    campaign = _campaign()
    campaign.budget.max_dft_calculations = 3
    calls: list[str] = []
    iteration_state = {
        "iteration": 0,
        "status": "failed",
        "n_dft_converged": 1,
        "n_dft_failed": 1,
        "timings_sec": {"total": 1800.0},
    }

    def runner(
        formula: str, output_dir: str, dft_allowance: int, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        formula_dir = Path(output_dir)
        al_root = formula_dir / "active_learning"
        iteration_dir = al_root / "iteration_0000"
        iteration_dir.mkdir(parents=True)
        (iteration_dir / "state.json").write_text(json.dumps(iteration_state))
        (formula_dir / "campaign_stages.json").write_text(
            json.dumps(
                {
                    "formula": formula,
                    "stages": [
                        {
                            "name": "active_learning_labels_and_training",
                            "status": "failed",
                            "n_dft_calculations": 2,
                            "n_active_learning_iterations": 1,
                            "node_hours": 0.5,
                            "iteration_states": [iteration_state],
                        },
                        {
                            "name": "independent_dft_ranking",
                            "status": "in_progress",
                            "dft_attempts": 1,
                            "dft_node_hours": 0.25,
                        },
                    ],
                }
            )
        )
        raise RuntimeError("DFT refinement failed after completed labels")

    result = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(continue_on_failure=True),
    )

    record = result.campaign.formula_runs["NbO2"]
    assert calls == ["NbO2"]
    assert record.status == WorkflowStatus.FAILED
    assert record.n_dft_calculations == 3
    assert record.node_hours == 0.75
    assert record.n_active_learning_iterations == 1
    assert (
        record.evidence["partial_campaign_stages"]["independent_dft_ranking"]["dft_attempts"] == 1
    )
    assert record.evidence["iteration_states"] == [iteration_state]
    assert "DFT refinement failed" in record.failure_reason
    assert result.campaign.budget.max_dft_calculations == 3


def test_retry_attempt_is_charged_its_own_usage(tmp_path):
    campaign = _campaign()
    campaign.budget.max_dft_calculations = 5
    campaign.formulas["NbO"].active = False
    campaign.formulas["Nb2O3"].active = False
    calls = 0

    def runner(
        formula: str, output_dir: str, dft_allowance: int, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        nonlocal calls
        calls += 1
        formula_dir = Path(output_dir)
        al_root = formula_dir / "active_learning"
        iteration_dir = al_root / "iteration_0000"
        iteration_dir.mkdir(parents=True, exist_ok=True)
        iteration_state = {
            "iteration": 0,
            "status": "failed" if calls == 1 else "complete",
            "n_dft_converged": 2,
            "n_dft_failed": 0,
            "timings_sec": {"total": 1800.0},
        }
        (iteration_dir / "state.json").write_text(json.dumps(iteration_state))
        (formula_dir / "campaign_stages.json").write_text(
            json.dumps(
                {
                    "formula": formula,
                    "stages": [
                        {
                            "name": "active_learning_labels_and_training",
                            "status": "completed" if calls > 1 else "failed",
                            "n_dft_calculations": 2,
                            "n_active_learning_iterations": 1,
                            "node_hours": 0.5,
                        },
                        {
                            "name": "independent_dft_ranking",
                            "status": "skipped",
                            "dft_attempts": 0,
                            "dft_node_hours": 0.0,
                        },
                    ],
                }
            )
        )
        if calls == 1:
            raise RuntimeError("interrupted after DFT labels")
        result = _result(formula, output_dir)
        result.active_learning_result = {
            "n_dft_calculations": 2,
            "n_active_learning_iterations": 1,
            "node_hours": 0.5,
            "iteration_states": [iteration_state],
        }
        return result

    first = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(continue_on_failure=True),
        resume=False,
    )
    assert first.campaign.formula_runs["NbO2"].n_dft_calculations == 2

    second = run_campaign(
        first.campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(retry_failed=True, max_iterations=1),
        resume=False,
    )
    record = second.campaign.formula_runs["NbO2"]
    assert calls == 2
    assert record.status == WorkflowStatus.COMPLETE
    # The retry runs in a new attempt directory, so its two labels are new work.
    assert record.n_dft_calculations == 4
    assert record.n_active_learning_iterations == 2
    assert record.node_hours == pytest.approx(1.0)


def test_sequential_formula_refinements_preserve_campaign_hull_vertices(tmp_path):
    pytest.importorskip("pymatgen")
    campaign = _campaign()
    campaign.formulas["NbO2"].llm_contributors = []
    campaign.formulas["Nb2O3"].active = False
    references = ReferenceEnergySet(
        identifier="nb-o-shared-dft",
        method_signature="qe-pbe-test",
        backend="qe",
        elemental_energies_eV_per_atom={"Nb": -10.0, "O": -5.0},
    )
    phase_energies = {"NbO": -16.0, "NbO2": -20.3}

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        structure_path = Path(output_dir) / f"{formula}.extxyz"
        structure_path.parent.mkdir(parents=True, exist_ok=True)
        symbols = {"NbO": ["Nb", "O"], "NbO2": ["Nb", "O", "O"]}[formula]
        write(structure_path, Atoms(symbols, positions=[[i, 0, 0] for i in range(len(symbols))]))
        relaxation = RelaxationResult(
            structure_path=str(structure_path),
            optimized_structure_path=str(structure_path),
            trajectory_path="",
            log_csv_path="",
            final_energy_eV=phase_energies[formula],
            final_max_force_eV_per_A=0.0,
            num_steps=1,
            converged=True,
        )
        report = score_stability(
            formula,
            [relaxation],
            ranking_mode=RankingMode.CONVEX_HULL,
            reference_energies=references,
            method_signature=references.method_signature,
            evidence_level=EvidenceLevel.CONVERGED_DFT,  # stands in for DFT refinement
        )
        result = _result(formula, output_dir)
        result.initial.relaxations = [relaxation]
        result.initial.stability = report
        result.active_learning_result["dft_refinement"] = {
            "reference_energy_set": references.model_dump(mode="json")
        }
        return result

    result = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(formulas_per_iteration=2, max_iterations=1),
        resume=False,
    )

    assert result.formulas_completed == ["NbO", "NbO2"]
    assert result.campaign.reference_energies is not None
    assert any(
        entry.source == "campaign_ground_state" and entry.formula == "NbO"
        for entry in result.campaign.reference_energies.phase_entries
    )
    assert not any(
        entry.source == "campaign_ground_state" and entry.formula == "NbO2"
        for entry in result.campaign.reference_energies.phase_entries
    )
    nb_o2_report = result.campaign.stability_reports["NbO2"]
    assert nb_o2_report.ground_state.energy_above_hull_eV_per_atom == pytest.approx(0.7 / 3.0)


def test_pure_acquisition_mode_records_forced_branch():
    campaign = _campaign()
    campaign.acquisition.formula_metrics["NbO"] = FormulaAcquisitionMetrics(
        structural_novelty=1.0,
    )
    selection = select_formula_batch(
        eligible=["NbO"],
        batch_size=1,
        iteration=0,
        policy=CampaignAcquisitionPolicy(enabled=True, mode="exploitation"),
        state=campaign.acquisition,
        random_seed=0,
    )

    assert selection.scores["NbO"].exploration_score > 0
    assert selection.scores["NbO"].assigned_branch == "exploitation"


def test_campaign_stops_at_formula_coverage_threshold(tmp_path):
    calls: list[str] = []

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        calls.append(formula)
        return _result(formula, output_dir)

    result = run_campaign(
        _campaign(),
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(
            formulas_per_iteration=1,
            minimum_formula_coverage=2 / 3,
        ),
    )

    assert calls == ["NbO2", "NbO"]
    assert result.stop_reason == "minimum formula coverage reached"
    assert result.campaign.status == WorkflowStatus.PARTIAL


def test_campaign_runs_final_review_after_stopping(tmp_path):
    review_calls: list[list[str]] = []

    def final_review(campaign, records):
        review_calls.append([record.formula for record in records])
        return CampaignReviewDecision(
            debate_run_id="final-review",
            hypothesis_revisions=_hypothesis_revisions(campaign),
        )

    result = run_campaign(
        _campaign(max_candidates=1),
        output_dir=tmp_path,
        formula_runner=_result,
        final_review_runner=final_review,
    )

    assert review_calls == [["NbO2"]]
    assert result.campaign.review_history[-1].debate_run_id == "final-review"


def test_campaign_resume_rejects_a_different_root_seed(tmp_path):
    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        return _result(formula, output_dir)

    run_campaign(
        _campaign(),
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(max_iterations=1, random_seed=9),
    )
    with pytest.raises(ValueError, match="started with random_seed 9"):
        run_campaign(
            _campaign(),
            output_dir=tmp_path,
            formula_runner=runner,
            policy=CampaignRunPolicy(max_iterations=1, random_seed=10),
        )


def test_campaign_policies_reject_removed_seed_fields(tmp_path):
    from pydantic import ValidationError

    from matsim_agents.workflows.exploration.phase import PhaseExplorationPolicy
    from matsim_agents.workflows.multi_formula.formula_execution import (
        CampaignFormulaExecutionConfig,
    )

    with pytest.raises(ValidationError, match="random_seed"):
        CampaignAcquisitionPolicy(random_seed=3)
    with pytest.raises(ValidationError, match="perturbation_seed"):
        CampaignFormulaExecutionConfig(
            active_learning_config=tmp_path / "al.yaml",
            phase_policy=PhaseExplorationPolicy(),
            perturbation_seed=17,
        )


def _write_al_iteration(formula_dir: Path, *, promoted: str | None, status: str) -> dict:
    iteration_dir = formula_dir / "active_learning" / "iteration_0000"
    iteration_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "iteration": 0,
        "status": status,
        "n_dft_converged": 1,
        "n_dft_failed": 0,
        "timings_sec": {"total": 0.0},
        "model_promoted": promoted is not None,
        "new_logdir": promoted,
    }
    (iteration_dir / "state.json").write_text(json.dumps(state))
    return state


def test_retry_without_promotion_keeps_the_promoted_checkpoint(tmp_path):
    from matsim_agents.workflows.multi_formula.formula_execution import latest_promoted_model

    campaign = _campaign()
    campaign.formulas["NbO"].active = False
    campaign.formulas["Nb2O3"].active = False
    checkpoint = str(tmp_path / "promoted.ckpt")
    calls = 0

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        nonlocal calls
        calls += 1
        state = _write_al_iteration(
            Path(output_dir), promoted=checkpoint if calls == 1 else None, status="complete"
        )
        result = _result(formula, output_dir)  # inconclusive, so it is retried
        result.model_promoted = calls == 1
        result.active_learning_result = {"n_dft_calculations": 1, "iteration_states": [state]}
        return result

    first = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(max_iterations=1),
        resume=False,
    )
    assert latest_promoted_model(first.campaign) == checkpoint
    second = run_campaign(
        first.campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(retry_inconclusive=True, max_iterations=1),
        resume=False,
    )

    record = second.campaign.formula_runs["NbO2"]
    assert calls == 2 and record.attempts == 2
    assert record.model_promoted is False
    assert record.promoted_checkpoint == checkpoint
    assert latest_promoted_model(second.campaign) == checkpoint


def test_failed_retries_accumulate_active_learning_iterations(tmp_path):
    campaign = _campaign()
    campaign.formulas["NbO"].active = False
    campaign.formulas["Nb2O3"].active = False

    def runner(
        formula: str, output_dir: str, *, random_seed: int
    ) -> PhaseExplorationWorkflowResult:
        _write_al_iteration(Path(output_dir), promoted=None, status="complete")
        raise RuntimeError("failed after one AL iteration")

    first = run_campaign(
        campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(max_iterations=1),
        resume=False,
    )
    second = run_campaign(
        first.campaign,
        output_dir=tmp_path,
        formula_runner=runner,
        policy=CampaignRunPolicy(retry_failed=True, max_iterations=1),
        resume=False,
    )

    record = second.campaign.formula_runs["NbO2"]
    assert record.attempts == 2
    assert record.n_active_learning_iterations == 2
    assert record.n_dft_calculations == 2


def test_campaign_rejects_legacy_checkpoints_with_prior_attempts(tmp_path):
    campaign = _campaign()
    campaign.formula_runs["NbO2"] = FormulaRunRecord(
        formula="NbO2", status=WorkflowStatus.COMPLETE, attempts=1, model_promoted=True
    )

    def runner(formula: str, output_dir: str, *, random_seed: int):
        raise AssertionError("must not run")

    with pytest.raises(ValueError, match="no recorded random_seed"):
        run_campaign(
            campaign,
            output_dir=tmp_path,
            formula_runner=runner,
            policy=CampaignRunPolicy(max_iterations=1),
            resume=False,
        )
    assert campaign.random_seed is None
    assert not (tmp_path / "campaign_state.json").exists()
