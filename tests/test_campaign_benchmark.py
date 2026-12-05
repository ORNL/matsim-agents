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

import pytest

from matsim_agents.core.contracts import ComputeBudget
from matsim_agents.workflows.evaluation.benchmark import (
    BenchmarkArm,
    BenchmarkMetric,
    BenchmarkObservation,
    BenchmarkProtocol,
    compare_paired_metric,
    paired_metric_differences,
)


def _protocol() -> BenchmarkProtocol:
    return BenchmarkProtocol(
        protocol_id="nb-ta-o-v1",
        element_set=["Nb", "Ta", "O"],
        candidate_pool_regime="fixed",
        candidate_pool_manifest="sha256:candidates-v1",
        initial_model_identifier="uma-s-1p1",
        reference_set_identifier="nb-ta-o-pbe-v1",
        dft_method_signature="qe-pbe-v1",
        budget=ComputeBudget(max_dft_calculations=60, max_node_hours=120.0),
        random_seeds=[101, 202, 303],
        arms=[BenchmarkArm.RANDOM, BenchmarkArm.ADAPTIVE],
        metrics=[
            BenchmarkMetric(
                name="near_hull_per_dft",
                direction="maximize",
                success_threshold=0.1,
            )
        ],
        stopping_rule_identifier="budget-or-three-stale-iterations",
        decoding_parameters={"temperature": 0.2},
    )


def test_benchmark_protocol_builds_paired_frozen_run_matrix():
    protocol = _protocol()
    matrix = protocol.run_matrix()

    assert len(matrix) == 6
    assert {item.random_seed for item in matrix} == {101, 202, 303}
    assert all(item.protocol_digest == protocol.digest() for item in matrix)
    assert all(item.budget == protocol.budget for item in matrix)
    assert len({item.run_id for item in matrix}) == len(matrix)


def test_benchmark_requires_independent_replicates_and_hard_budget():
    values = _protocol().model_dump()
    values["random_seeds"] = [101]
    with pytest.raises(ValueError, match="at least 2 items"):
        BenchmarkProtocol.model_validate(values)

    values = _protocol().model_dump()
    values["budget"] = ComputeBudget()
    with pytest.raises(ValueError, match="hard DFT or node-hour budget"):
        BenchmarkProtocol.model_validate(values)

    values = _protocol().model_dump()
    values["arms"] = [BenchmarkArm.RANDOM]
    with pytest.raises(ValueError, match="at least two arms"):
        BenchmarkProtocol.model_validate(values)


def test_paired_metric_differences_match_seed_and_protocol():
    digest = _protocol().digest()
    observations = []
    for seed, random_value, adaptive_value in [(101, 0.1, 0.3), (202, 0.2, 0.25)]:
        observations.extend(
            [
                BenchmarkObservation(
                    protocol_digest=digest,
                    arm=BenchmarkArm.RANDOM,
                    random_seed=seed,
                    metrics={"near_hull_per_dft": random_value},
                    dft_calculations_attempted=60,
                    node_hours_consumed=100.0,
                    completed=True,
                ),
                BenchmarkObservation(
                    protocol_digest=digest,
                    arm=BenchmarkArm.ADAPTIVE,
                    random_seed=seed,
                    metrics={"near_hull_per_dft": adaptive_value},
                    dft_calculations_attempted=60,
                    node_hours_consumed=100.0,
                    completed=True,
                ),
            ]
        )

    assert paired_metric_differences(
        observations,
        treatment=BenchmarkArm.ADAPTIVE,
        control=BenchmarkArm.RANDOM,
        metric="near_hull_per_dft",
    ) == pytest.approx([0.2, 0.05])

    comparison = compare_paired_metric(
        observations,
        treatment=BenchmarkArm.ADAPTIVE,
        control=BenchmarkArm.RANDOM,
        metric=BenchmarkMetric(
            name="near_hull_per_dft",
            direction="maximize",
            success_threshold=0.1,
        ),
        bootstrap_samples=1000,
        random_seed=7,
    )
    assert comparison.n_pairs == 2
    assert comparison.mean_difference == pytest.approx(0.125)
    assert comparison.confidence_interval == pytest.approx((0.05, 0.2))
    assert comparison.favorable
    assert comparison.two_sided_p_value == pytest.approx(0.5)


def test_sampled_randomization_p_value_has_finite_sample_correction():
    observations = [
        BenchmarkObservation(
            protocol_digest="test-protocol",
            arm=arm,
            random_seed=seed,
            metrics={"score": value},
            dft_calculations_attempted=1,
            node_hours_consumed=1,
            completed=True,
        )
        for seed in range(17)
        for arm, value in ((BenchmarkArm.RANDOM, 0.0), (BenchmarkArm.ADAPTIVE, 1.0))
    ]
    result = compare_paired_metric(
        observations,
        treatment=BenchmarkArm.ADAPTIVE,
        control=BenchmarkArm.RANDOM,
        metric=BenchmarkMetric(name="score", direction="maximize"),
        bootstrap_samples=10,
        random_seed=7,
    )
    assert result.two_sided_p_value == pytest.approx(1 / 11)


def test_paired_metric_differences_reject_duplicate_observation_cells():
    digest = _protocol().digest()
    observation = BenchmarkObservation(
        protocol_digest=digest,
        arm=BenchmarkArm.RANDOM,
        random_seed=101,
        metrics={"near_hull_per_dft": 0.1},
        dft_calculations_attempted=60,
        node_hours_consumed=100.0,
        completed=True,
    )
    with pytest.raises(ValueError, match="duplicate benchmark observation"):
        paired_metric_differences(
            [observation, observation.model_copy(deep=True)],
            treatment=BenchmarkArm.ADAPTIVE,
            control=BenchmarkArm.RANDOM,
            metric="near_hull_per_dft",
        )


@pytest.mark.parametrize("second_completed", [True, False])
@pytest.mark.parametrize("second_has_metric", [True, False])
def test_paired_comparison_rejects_mixed_protocols(second_completed, second_has_metric):
    observations = [
        BenchmarkObservation(
            protocol_digest=digest,
            arm=arm,
            random_seed=seed,
            metrics={"near_hull_per_dft": value},
            dft_calculations_attempted=60,
            node_hours_consumed=100.0,
            completed=True,
        )
        for digest in ("protocol-one", "protocol-two")
        for seed in (101, 202)
        for arm, value in ((BenchmarkArm.RANDOM, 0.1), (BenchmarkArm.ADAPTIVE, 0.3))
    ]
    for observation in observations:
        if observation.protocol_digest == "protocol-two":
            observation.completed = second_completed
            if not second_has_metric:
                observation.metrics = {}
    with pytest.raises(ValueError, match="single protocol digest"):
        paired_metric_differences(
            observations,
            treatment=BenchmarkArm.ADAPTIVE,
            control=BenchmarkArm.RANDOM,
            metric="near_hull_per_dft",
        )
    with pytest.raises(ValueError, match="single protocol digest"):
        compare_paired_metric(
            observations,
            treatment=BenchmarkArm.ADAPTIVE,
            control=BenchmarkArm.RANDOM,
            metric=_protocol().metrics[0],
            random_seed=0,
        )
    assert paired_metric_differences(
        [item for item in observations if item.protocol_digest == "protocol-one"],
        treatment=BenchmarkArm.ADAPTIVE,
        control=BenchmarkArm.RANDOM,
        metric="near_hull_per_dft",
    ) == pytest.approx([0.2, 0.2])


@pytest.mark.parametrize(
    ("treatment_value", "control_value"),
    [
        (float("nan"), 0.1),
        (0.1, float("nan")),
        (float("inf"), 0.1),
        (0.1, float("-inf")),
        (1e308, -1e308),
    ],
)
def test_paired_comparison_rejects_nonfinite_metrics(treatment_value, control_value):
    observations = [
        BenchmarkObservation(
            protocol_digest="protocol",
            arm=arm,
            random_seed=seed,
            metrics={"near_hull_per_dft": value},
            dft_calculations_attempted=1,
            node_hours_consumed=1.0,
            completed=True,
        )
        for seed in (101, 202)
        for arm, value in (
            (BenchmarkArm.ADAPTIVE, treatment_value),
            (BenchmarkArm.RANDOM, control_value),
        )
    ]
    with pytest.raises(ValueError, match="requires finite values"):
        paired_metric_differences(
            observations,
            treatment=BenchmarkArm.ADAPTIVE,
            control=BenchmarkArm.RANDOM,
            metric="near_hull_per_dft",
        )
    with pytest.raises(ValueError, match="requires finite values"):
        compare_paired_metric(
            observations,
            treatment=BenchmarkArm.ADAPTIVE,
            control=BenchmarkArm.RANDOM,
            metric=_protocol().metrics[0],
            random_seed=0,
        )


def test_paired_comparison_rejects_identical_arms():
    with pytest.raises(ValueError, match="distinct treatment and control"):
        paired_metric_differences(
            [], treatment=BenchmarkArm.RANDOM, control=BenchmarkArm.RANDOM, metric="metric"
        )
    with pytest.raises(ValueError, match="distinct treatment and control"):
        compare_paired_metric(
            [],
            treatment=BenchmarkArm.RANDOM,
            control=BenchmarkArm.RANDOM,
            metric=_protocol().metrics[0],
            random_seed=0,
        )
