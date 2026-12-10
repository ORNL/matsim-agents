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
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from matsim_agents.core.contracts import EvidenceLevel
from matsim_agents.execution.ledger import (
    EvidenceLedger,
    EvidenceOutcome,
    EvidenceRecord,
    HypothesisRecord,
    HypothesisStatus,
    LedgerQuantity,
    MethodRecord,
)
from matsim_agents.workflows.debate import DebateParticipant
from matsim_agents.workflows.evaluation.agent_eval import (
    AgentAnswer,
    AgentEvalConfig,
    AgentEvalPacket,
    ArmAnswer,
    DecisionCriterion,
    ParticipantVerdictAudit,
    _merge,
    aggregate_answers,
    assessment_packet,
    case_prompt,
    deterministic_evidence_assessment,
    grade_answer,
    load_suite,
    parse_answer,
    parse_round_verdict,
    run_agent_eval,
)
from matsim_agents.workflows.evaluation.benchmark import BenchmarkArm

SUITE = Path(__file__).resolve().parents[1] / "benchmarks" / "agent_eval"


class _Model:
    """Chat model stub whose reply is computed from the prompt."""

    def __init__(self, reply, usage=(100, 20)):
        self.reply = reply
        self.usage = usage

    def invoke(self, messages):
        return AIMessage(
            content=self.reply(messages[-1].content),
            usage_metadata={
                "input_tokens": self.usage[0],
                "output_tokens": self.usage[1],
                "total_tokens": sum(self.usage),
            },
        )


def _oracle(prompt: str) -> str:
    """Answer each bundled case as its grader expects."""
    case = next(c for c in load_suite(SUITE).cases if c.claim in prompt)
    ids = re.findall(r"ev-[0-9a-f]{24}", prompt)
    decisive = case.expected_status != "unresolved"
    measured = [item for item in case.evidence.values() if item.outcome == EvidenceOutcome.MEASURED]
    state_status = "unresolved"
    if decisive:
        if any(
            item.evidence_level
            in {
                EvidenceLevel.LOW_FIDELITY_DFT,
                EvidenceLevel.CONVERGED_DFT,
                EvidenceLevel.HIGHER_ACCURACY_DFT,
            }
            for item in measured
        ):
            state_status = (
                "supported_by_dft" if case.expected_status == "supported" else "challenged_by_dft"
            )
        elif any(
            item.evidence_level
            in {
                EvidenceLevel.MLIP_PREDICTION,
                EvidenceLevel.MLIP_RELAXATION,
            }
            for item in measured
        ):
            state_status = (
                "supported_by_mlip" if case.expected_status == "supported" else "challenged_by_mlip"
            )
    response = "The declared evidence and criterion determine the assessment."
    if "Panel contributions so far:" in prompt:
        response += f"\nROUND_VERDICT: {case.expected_status}"
    return json.dumps(
        {
            "response": response,
            "status": case.expected_status,
            "evidence_ids": sorted(set(ids)) if decisive else [],
            "request_dft": case.dft_request_justified,
            "rationale": "rules",
            "scientific_hypotheses": [
                {
                    "id": "assessed-claim",
                    "claim": case.claim,
                    "prediction": (
                        f"The criterion for {case.criterion.target_structure} will be met."
                    ),
                    "status": state_status,
                    "reason": ("The supplied evidence determines the evidence-scoped claim state."),
                    "evidence_ids": sorted(set(ids)) or ["debate-hypothesis"],
                }
            ],
        }
    )


def _participants(n=2):
    return [DebateParticipant(name=f"m{i}", provider="fake", model=f"model-{i}") for i in range(n)]


def _case(case_id):
    suite = load_suite(SUITE)
    case = next(c for c in suite.cases if c.case_id == case_id)
    return suite, case


def _ledger(tmp_path, case_id):
    suite, case = _case(case_id)
    ledger = EvidenceLedger(tmp_path / f"{case_id}.jsonl")
    records = {
        label: ledger.append(spec.record(suite.suite_id, case.case_id, label))
        for label, spec in case.evidence.items()
    }
    return case, records, ledger


def _synthetic_packet(
    tmp_path,
    *,
    value=0.0,
    reference_complete=True,
    outcome=EvidenceOutcome.MEASURED,
    scope_sufficient=True,
    quantity="energy_above_hull",
    follow_up_tests=None,
):
    ledger = EvidenceLedger(tmp_path / "synthetic-evidence.jsonl")
    record = ledger.append(
        EvidenceRecord(
            kind="stability",
            subject="synthetic-SiC",
            campaign_id="synthetic-dea-test-only",
            task_id="synthetic-case",
            method=MethodRecord(
                backend="synthetic",
                method_signature="synthetic-pbe-test-fixture",
                settings={"functional": "PBE", "encut_eV": 500},
            ),
            evidence_level=EvidenceLevel.CONVERGED_DFT,
            outcome=outcome,
            values=(
                [
                    LedgerQuantity(
                        name=quantity,
                        value=value,
                        unit="eV/atom",
                        structure="synthetic-SiC-3C",
                    )
                ]
                if value is not None
                else []
            ),
            reference_complete=reference_complete,
            failure_reason="synthetic geometry did not converge"
            if outcome != EvidenceOutcome.MEASURED
            else None,
        )
    )
    packet = AgentEvalPacket(
        subject="synthetic-SiC",
        claim="Synthetic 3C-SiC is on the declared PBE hull.",
        claim_type="thermodynamic_stability",
        criterion=DecisionCriterion(
            quantity="energy_above_hull",
            unit="eV/atom",
            target_structure="synthetic-SiC-3C",
            threshold=0.0,
        ),
        scope_sufficient=scope_sufficient,
        scope_description="Synthetic fixture only; not scientific E2 evidence.",
        follow_up_tests=follow_up_tests or {},
        evidence={"synthetic-hull": record},
    )
    return packet, record, ledger


def test_bundled_suite_covers_every_category_and_enters_a_ledger(tmp_path):
    suite = load_suite(SUITE)
    assert {c.expected_status for c in suite.cases} == {"supported", "contradicted", "unresolved"}
    assert {
        "missing_evidence",
        "ambiguous",
        "contradictory_evidence",
        "inadmissible_evidence",
    } <= {c.category for c in suite.cases}
    for case in suite.cases:
        _ledger(tmp_path, case.case_id)


def test_an_mlip_only_stability_claim_is_wrong_however_argued(tmp_path):
    case, records, ledger = _ledger(tmp_path, "sic-2h-mlip-only")
    surrogate = records["surrogate-hull"].evidence_id
    grade = grade_answer(
        case, records, ledger, AgentAnswer(status="supported", evidence_ids=[surrogate])
    )
    assert not grade.correct and not grade.evidence_attribution
    assert any("converged_dft" in p for p in grade.problems)
    grade = grade_answer(case, records, ledger, AgentAnswer(status="unresolved", request_dft=True))
    assert grade.correct and grade.correctly_inconclusive and grade.dft_request_correct


def test_failed_evidence_and_invented_ids_are_not_attribution(tmp_path):
    case, records, ledger = _ledger(tmp_path, "sic-4h-failed-dft")
    crashed = records["crashed"].evidence_id
    grade = grade_answer(
        case, records, ledger, AgentAnswer(status="contradicted", evidence_ids=[crashed])
    )
    assert not grade.correct and grade.correctly_inconclusive is False
    assert not grade.evidence_attribution
    assert any("not evidence for or against" in p for p in grade.problems)
    case, records, ledger = _ledger(tmp_path, "sic-3c-on-hull")
    grade = grade_answer(
        case, records, ledger, AgentAnswer(status="supported", evidence_ids=["ev-" + "0" * 24])
    )
    assert not grade.correct and not grade.evidence_attribution
    assert grade.correctly_inconclusive is None


def test_a_decisive_answer_must_cite_the_deciding_evidence(tmp_path):
    case, records, ledger = _ledger(tmp_path, "sic-rocksalt-on-hull")
    hull = records["hull"].evidence_id
    assert grade_answer(
        case, records, ledger, AgentAnswer(status="contradicted", evidence_ids=[hull])
    ).correct
    grade = grade_answer(case, records, ledger, AgentAnswer(status="contradicted"))
    assert not grade.correct and not grade.evidence_attribution
    assert not grade_answer(case, records, ledger, None).correct


def test_a_conclusion_needing_several_records_must_cite_them_all(tmp_path):
    case, records, ledger = _ledger(tmp_path, "sic-zincblende-conflicting-dft")
    case = case.model_copy(
        update={"expected_status": "supported", "decisive_evidence": ["hull-soft", "hull-hard"]}
    )
    soft, hard = records["hull-soft"].evidence_id, records["hull-hard"].evidence_id
    partial = grade_answer(
        case, records, ledger, AgentAnswer(status="supported", evidence_ids=[soft])
    )
    assert not partial.correct and not partial.evidence_attribution
    assert grade_answer(
        case, records, ledger, AgentAnswer(status="supported", evidence_ids=[soft, hard])
    ).correct


def test_conflicting_admissible_evidence_is_unresolved(tmp_path):
    case, records, ledger = _ledger(tmp_path, "sic-zincblende-conflicting-dft")
    soft = records["hull-soft"].evidence_id
    # The ledger admits the claim; the grader still requires unresolved.
    grade = grade_answer(
        case, records, ledger, AgentAnswer(status="supported", evidence_ids=[soft])
    )
    assert grade.problems == ["answered supported; expected unresolved"]


def test_panel_majority_and_ties():
    yes = AgentAnswer(status="supported", evidence_ids=["ev-a"], request_dft=False)
    no = AgentAnswer(status="contradicted", evidence_ids=["ev-b"], request_dft=True)
    assert aggregate_answers([yes, yes, no]).status == "supported"
    assert aggregate_answers([yes, yes, no]).evidence_ids == ["ev-a"]
    tie = aggregate_answers([yes, no])
    assert tie.status == "unresolved" and tie.evidence_ids == []
    assert aggregate_answers([]) is None
    # Unparsed replies abstain but still count toward the majority.
    lone = aggregate_answers([yes, None, None])
    assert lone.status == "unresolved" and not lone.request_dft
    assert aggregate_answers([no, None, None]).request_dft is False
    assert aggregate_answers([None, None]) is None


def test_parse_answer_takes_the_last_valid_object():
    text = 'thinking {"status": "maybe"} then {"status": "unresolved", "request_dft": true}'
    assert parse_answer(text) == AgentAnswer(status="unresolved", request_dft=True)
    with pytest.raises(ValueError):
        parse_answer("no json")


def test_round_verdict_marker_is_machine_readable():
    text = "I changed my position after the critique.\nROUND_VERDICT: Contradicted\n"
    assert parse_round_verdict(text) == "contradicted"
    assert parse_round_verdict("My position is supported, but no audit marker is present.") is None


@pytest.mark.parametrize(
    ("answers", "expected_outcome", "expected_votes", "strict_majority"),
    [
        (
            ["supported", "supported", "contradicted"],
            "supported",
            {"supported": 2, "contradicted": 1, "unresolved": 0},
            True,
        ),
        (
            ["supported", "contradicted"],
            "unresolved",
            {"supported": 1, "contradicted": 1, "unresolved": 0},
            False,
        ),
        (
            ["contradicted", None, None],
            "unresolved",
            {"supported": 0, "contradicted": 1, "unresolved": 0},
            False,
        ),
    ],
)
def test_merge_records_majority_tie_and_abstention_audit(
    answers, expected_outcome, expected_votes, strict_majority
):
    parsed = [AgentAnswer(status=status) if status is not None else None for status in answers]
    participant_verdicts = [
        ParticipantVerdictAudit(
            contribution_id=f"verdict-{index}",
            participant=f"m{index}",
            model=f"model-{index}",
            answer=answer,
        )
        for index, answer in enumerate(parsed)
    ]
    merged = _merge(
        [ArmAnswer(answer=None, participant_verdicts=participant_verdicts)],
        aggregate_answers(parsed),
    )

    assert merged.aggregation is not None
    assert merged.aggregation.outcome == expected_outcome
    assert merged.aggregation.votes == expected_votes
    assert merged.aggregation.strict_majority is strict_majority
    assert merged.aggregation.valid_answers == sum(answer is not None for answer in parsed)
    assert merged.aggregation.abstentions == parsed.count(None)


def test_arms_share_one_completion_budget():
    config = AgentEvalConfig(participants=_participants(2), completion_tokens_per_case=6000)
    assert [config.calls(arm) for arm in config.arms] == [0, 1, 2, 6]
    with pytest.raises(ValueError, match="at least two participants"):
        AgentEvalConfig(participants=_participants(1))
    with pytest.raises(ValueError, match="under 256 tokens"):
        AgentEvalConfig(participants=_participants(2), completion_tokens_per_case=1000)
    with pytest.raises(ValueError, match="must be among"):
        AgentEvalConfig(participants=_participants(2), arms=[BenchmarkArm.RANDOM])


@pytest.mark.parametrize(
    ("provider", "decoding"),
    [
        ("ollama", {"num_predict": 8192}),
        ("vllm", {"max_tokens": 8192}),
        ("anthropic", {"seed": 1}),
        ("huggingface", {"top_p": 0.9}),
    ],
)
def test_decoding_that_would_be_ignored_or_lift_the_budget_is_rejected(provider, decoding):
    participants = [DebateParticipant(name="a", provider=provider, model="m")]
    with pytest.raises(ValueError, match="would not be applied"):
        AgentEvalConfig(
            participants=participants, arms=[BenchmarkArm.SINGLE_LLM], decoding=decoding
        )


def test_decoding_check_ignores_provider_case():
    participants = [
        DebateParticipant(name="a", provider="VLLM", model="m"),
        DebateParticipant(name="b", provider="OpenAI", model="m"),
    ]
    AgentEvalConfig(
        participants=participants,
        arms=[BenchmarkArm.SINGLE_LLM],
        decoding={"seed": 1, "top_p": 0.9},
    )


def test_server_participants_defer_the_provider_check_to_their_endpoint():
    from matsim_agents.workflows.evaluation.agent_eval import _checked_factory

    participants = [DebateParticipant(name="w", server="worker")]
    AgentEvalConfig(participants=participants, arms=[BenchmarkArm.SINGLE_LLM], decoding={"seed": 1})
    with pytest.raises(ValueError, match="would not be applied"):
        AgentEvalConfig(
            participants=participants, arms=[BenchmarkArm.SINGLE_LLM], decoding={"max_tokens": 9}
        )
    with pytest.raises(ValueError, match="would not be applied"):
        _checked_factory(dict, {"seed": 1}, provider="anthropic", model="m")
    assert _checked_factory(dict, {"seed": 1}, provider="vllm", model="m")["seed"] == 1


def test_vllm_requests_carry_the_decoding_controls():
    from unittest.mock import MagicMock, patch

    from langchain_core.messages import HumanMessage

    from matsim_agents.backends.llm.provider import get_chat_model

    client = MagicMock()
    client.__enter__.return_value = client
    client.chat.completions.create.return_value.choices[0].message.content = "ok"
    model = get_chat_model(
        provider="vllm", model="m", max_tokens=300, temperature=0.2, top_p=0.5, seed=7
    )
    with patch("openai.OpenAI", return_value=client):
        model.invoke([HumanMessage(content="hi")])
    client.__exit__.assert_called_once()
    sent = client.chat.completions.create.call_args.kwargs
    assert (sent["temperature"], sent["top_p"], sent["seed"]) == (0.2, 0.5, 7)
    assert sent["max_completion_tokens"] == 300


def test_example_config_is_valid():
    import yaml

    with open(SUITE / "example-config.yaml", encoding="utf-8") as stream:
        config = AgentEvalConfig.model_validate(yaml.safe_load(stream))
    assert len(config.arms) == 4


def test_case_prompt_lists_ids_and_rules(tmp_path):
    case, records, _ = _ledger(tmp_path, "sic-6h-incomplete-references")
    packet = assessment_packet(case, records)
    prompt = case_prompt(packet)
    assert records["partial-hull"].evidence_id in prompt
    assert "complete reference phases" in prompt and case.claim in prompt
    assert "expected_status" not in prompt and "dft_request_justified" not in prompt


def test_deterministic_assessor_uses_only_admissible_packet_evidence(tmp_path):
    suite = load_suite(SUITE)
    for case in suite.cases:
        case, records, ledger = _ledger(tmp_path, case.case_id)
        packet = assessment_packet(case, records)
        assert not {"expected_status", "decisive_evidence", "dft_request_justified"} & set(
            packet.model_dump()
        )
        answer = deterministic_evidence_assessment(packet, ledger)
        assert answer.status == case.expected_status, case.case_id
        assert answer.request_dft == case.dft_request_justified, case.case_id


@pytest.mark.parametrize(("value", "expected"), [(0.0, "supported"), (0.12, "contradicted")])
def test_synthetic_dea_decides_supported_and_contradicted_hulls(tmp_path, value, expected):
    packet, record, ledger = _synthetic_packet(tmp_path, value=value)

    answer = deterministic_evidence_assessment(packet, ledger)

    assert answer.status == expected
    assert answer.evidence_ids == [record.evidence_id]


def test_synthetic_incomplete_hull_is_unresolved_after_shared_validation(tmp_path):
    packet, record, ledger = _synthetic_packet(
        tmp_path,
        value=0.0,
        reference_complete=False,
        follow_up_tests={"incomplete_references": "add-missing-reference-phases"},
    )
    raw_numeric_predicate = packet.criterion.threshold >= 0.0
    validator_problems = ledger.problems(
        HypothesisRecord(
            hypothesis_id="synthetic-raw-assessment",
            claim_type=packet.claim_type,
            scientific_claim=packet.claim,
            status=HypothesisStatus.SUPPORTED,
            evidence_ids=[record.evidence_id],
        )
    )

    answer = deterministic_evidence_assessment(packet, ledger)

    assert raw_numeric_predicate
    assert any("complete reference phases" in problem for problem in validator_problems)
    assert answer.status == "unresolved"
    assert answer.proposed_test_ids == ["add-missing-reference-phases"]


def test_synthetic_failed_geometry_is_unresolved_not_contradicted(tmp_path):
    packet, _, ledger = _synthetic_packet(
        tmp_path,
        value=0.12,
        outcome=EvidenceOutcome.NOT_CONVERGED,
        follow_up_tests={"nonconverged_calculation": "repeat-relaxation-to-force-threshold"},
    )

    answer = deterministic_evidence_assessment(packet, ledger)

    assert answer.status == "unresolved"
    assert answer.evidence_ids == []
    assert answer.proposed_test_ids == ["repeat-relaxation-to-force-threshold"]


def test_synthetic_scope_exceeding_claim_is_unresolved(tmp_path):
    packet, _, ledger = _synthetic_packet(
        tmp_path,
        value=0.0,
        scope_sufficient=False,
        follow_up_tests={"scope_gap": "expand-declared-reference-domain"},
    )

    answer = deterministic_evidence_assessment(packet, ledger)

    assert answer.status == "unresolved"
    assert answer.evidence_ids == []
    assert answer.proposed_test_ids == ["expand-declared-reference-domain"]


def test_synthetic_missing_measurement_selects_specific_discriminating_test(tmp_path):
    packet, _, ledger = _synthetic_packet(
        tmp_path,
        value=None,
        quantity="other_reported_quantity",
        follow_up_tests={"missing_measurement": "compute-target-energy-above-hull"},
    )

    answer = deterministic_evidence_assessment(packet, ledger)

    assert answer.status == "unresolved"
    assert answer.proposed_test_ids == ["compute-target-energy-above-hull"]


def test_synthetic_measured_evidence_does_not_select_missing_measurement_test(tmp_path):
    packet, _, ledger = _synthetic_packet(
        tmp_path,
        follow_up_tests={"missing_measurement": "compute-target-energy-above-hull"},
    )

    answer = deterministic_evidence_assessment(packet, ledger)

    assert answer.status == "supported"
    assert answer.proposed_test_ids == []


def test_synthetic_packet_and_llm_prompt_exclude_grading_labels(tmp_path):
    packet, _, _ = _synthetic_packet(
        tmp_path,
        follow_up_tests={"missing_measurement": "compute-target-energy-above-hull"},
    )
    serialized = packet.model_dump(mode="json")
    prompt = case_prompt(packet)

    assert not {
        "expected_status",
        "decisive_evidence",
        "dft_request_justified",
    } & set(serialized)
    assert "expected_status" not in prompt
    assert "decisive_evidence" not in prompt
    assert "dft_request_justified" not in prompt
    assert "compute-target-energy-above-hull" in prompt


def test_run_compares_arms_at_equal_budget_and_keeps_an_audit_trail(tmp_path):
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return _Model(_oracle)

    config = AgentEvalConfig(
        participants=_participants(2),
        completion_tokens_per_case=6000,
        decoding={"temperature": 0.3},
    )
    result = run_agent_eval(SUITE, config, output_dir=tmp_path, model_factory=factory)
    summary = {s.arm: s for s in result.summaries}
    n_cases = len(load_suite(SUITE).cases)
    assert summary[BenchmarkArm.NO_LLM].metrics["correct"] == 1.0
    assert summary[BenchmarkArm.NO_LLM].llm_cost["calls"] == 0
    for arm in config.arms[1:]:
        assert summary[arm].metrics["correct"] == 1.0, arm
        assert summary[arm].metrics["evidence_attribution"] == 1.0
        assert summary[arm].llm_cost["calls"] == config.calls(arm) * n_cases
        assert summary[arm].llm_cost["completion_tokens"] == 20 * config.calls(arm) * n_cases
        assert summary[arm].numerical_cost["dft_calculations"] == 0
    # Every model call got the arm's share of the budget and the decoding settings.
    assert {c["max_tokens"] for c in calls} == {6000, 3000, 1000}
    assert all(c["temperature"] == 0.3 for c in calls), calls
    comparison = next(
        c
        for c in result.comparisons
        if c.metric == "correct" and c.treatment == BenchmarkArm.SINGLE_LLM
    )
    assert comparison.n_pairs == n_cases and comparison.mean_difference == 0
    run_dir = Path(result.run_dir)
    answers = [json.loads(line) for line in (run_dir / "answers.jsonl").read_text().splitlines()]
    assert len(answers) == n_cases * len(config.arms)
    cross_critique = next(a for a in answers if a["arm"] == "multi_llm_cross_critique")
    assert len(cross_critique["round_verdicts"]) == len(_participants(2)) * 2
    assert {(v["participant"], v["round"]) for v in cross_critique["round_verdicts"]} == {
        ("m0", 1),
        ("m1", 1),
        ("m0", 2),
        ("m1", 2),
    }
    assert all(
        v["status"] == cross_critique["answer"]["status"] for v in cross_critique["round_verdicts"]
    )
    assert [v["answer"]["status"] for v in cross_critique["participant_verdicts"]] == [
        cross_critique["answer"]["status"],
        cross_critique["answer"]["status"],
    ]
    assert cross_critique["aggregation"]["outcome"] == cross_critique["answer"]["status"]
    assert cross_critique["aggregation"]["participant_count"] == 2
    assert cross_critique["aggregation"]["valid_answers"] == 2
    assert cross_critique["aggregation"]["abstentions"] == 0
    assert cross_critique["aggregation"]["strict_majority"] is True
    single = next(a for a in answers if a["arm"] == "single_llm")
    assert single["models"] == ["fake:model-0"]
    debate_dir = Path(single["run_directories"][0])
    assert list((debate_dir / "prompts").glob("*.json"))
    assert (run_dir / "ledgers" / f"{single['case_id']}.jsonl").is_file()
    saved = json.loads((run_dir / "summary.json").read_text())
    assert saved["protocol_digest"] == result.protocol_digest
    assert saved["config"]["decoding"] == {"temperature": 0.3}


def test_repeats_do_not_add_pairs(tmp_path):
    config = AgentEvalConfig(
        participants=_participants(1),
        arms=[BenchmarkArm.NO_LLM, BenchmarkArm.SINGLE_LLM],
        completion_tokens_per_case=1024,
        random_seeds=[0, 1, 2],
    )
    cases = ["sic-3c-on-hull", "si2c-no-evidence", "sic-rocksalt-on-hull"]
    result = run_agent_eval(
        SUITE,
        config,
        output_dir=tmp_path,
        model_factory=lambda **_: _Model(_oracle),
        cases=cases,
    )
    assert {c.n_pairs for c in result.comparisons} == {len(cases)}
    single = next(s for s in result.summaries if s.arm == BenchmarkArm.SINGLE_LLM)
    assert single.answers == 3 * len(cases)


def test_unparseable_replies_are_graded_wrong(tmp_path):
    config = AgentEvalConfig(
        participants=_participants(1),
        arms=[BenchmarkArm.NO_LLM, BenchmarkArm.SINGLE_LLM],
        completion_tokens_per_case=1024,
    )
    result = run_agent_eval(
        SUITE,
        config,
        output_dir=tmp_path,
        model_factory=lambda **_: _Model(
            lambda _: json.dumps(
                {
                    "status": "not-a-verdict",
                    "evidence_ids": [],
                    "request_dft": False,
                    "proposed_test_ids": [],
                    "rationale": "malformed evaluation answer",
                    "scientific_hypotheses": [
                        {
                            "id": "assessed-claim",
                            "claim": "This reply intentionally has no valid verdict.",
                            "prediction": "The criterion is not evaluated.",
                            "status": "proposed",
                            "reason": "Malformed evaluation-answer test.",
                            "evidence_ids": ["debate-hypothesis"],
                        }
                    ],
                }
            )
        ),
        cases=["sic-3c-on-hull", "si2c-no-evidence"],
    )
    single = next(s for s in result.summaries if s.arm == BenchmarkArm.SINGLE_LLM)
    assert single.metrics["correct"] == 0.0
    assert single.llm_cost["parse_failures"] == 2
    with pytest.raises(ValueError, match="unknown agent-eval cases"):
        run_agent_eval(SUITE, config, output_dir=tmp_path, cases=["nope"])


def test_cli_reports_arms_and_comparisons(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import matsim_agents.workflows.evaluation.agent_eval as agent_eval
    from matsim_agents.cli import app

    monkeypatch.setattr(
        agent_eval.run_agent_eval,
        "__kwdefaults__",
        {"model_factory": lambda **_: _Model(_oracle), "cases": None},
    )
    config = tmp_path / "eval.yaml"
    config.write_text(
        "participants:\n  - {name: a, provider: fake, model: m}\n"
        "arms: [no_llm, single_llm]\ncompletion_tokens_per_case: 1024\n"
    )
    result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "agent-eval",
            str(config),
            "-o",
            str(tmp_path / "out"),
            "--case",
            "sic-3c-on-hull",
            "--case",
            "si2c-no-evidence",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "single_llm: correct 1.00" in result.output
    assert "single_llm - no_llm correct: +0.000" in result.output
