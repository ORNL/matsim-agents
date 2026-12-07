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

"""MATSIM_MAX_NODE_HOURS: an external hard cap on node-hours; the stricter cap wins."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from matsim_agents.backends.dft import qe_sidecars as sc
from matsim_agents.core.contracts import ComputeBudget
from matsim_agents.core.node_hour_cap import (
    MAX_NODE_HOURS_ENV,
    external_node_hour_cap,
    stricter_node_hour_cap,
)
from matsim_agents.execution.budget import BudgetExceeded, BudgetLedger
from matsim_agents.science.structures.formula import FormulaGenerationPolicy
from matsim_agents.workflows.multi_formula import orchestrator
from matsim_agents.workflows.multi_formula.state import CampaignState, FormulaRunRecord

FIXTURES = Path(__file__).parent / "data" / "dft_outputs" / "qe"


@pytest.fixture(autouse=True)
def _no_cap(monkeypatch):
    monkeypatch.delenv(MAX_NODE_HOURS_ENV, raising=False)


# --- parsing -----------------------------------------------------------------------------------


def test_unset_and_empty_mean_no_cap():
    assert external_node_hour_cap(environ={}) is None
    assert external_node_hour_cap(environ={MAX_NODE_HOURS_ENV: "  "}) is None
    assert stricter_node_hour_cap() is None
    assert stricter_node_hour_cap(None, None) is None


def test_the_stricter_of_env_and_option_wins():
    env = {MAX_NODE_HOURS_ENV: "10"}
    assert external_node_hour_cap(environ=env) == 10.0
    assert external_node_hour_cap(25, env) == 10.0
    assert external_node_hour_cap(4.5, env) == 4.5
    assert external_node_hour_cap(4.5, {}) == 4.5
    assert stricter_node_hour_cap(None, 7.0, 3.0) == 3.0


@pytest.mark.parametrize("bad", ["0", "-1", "abc", "nan", "inf"])
def test_an_unusable_value_names_the_variable(bad):
    with pytest.raises(ValueError, match="MATSIM_MAX_NODE_HOURS must be a positive number"):
        external_node_hour_cap(environ={MAX_NODE_HOURS_ENV: bad})


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_an_unusable_option_value_is_refused(bad):
    with pytest.raises(ValueError, match="max node-hours must be a positive number"):
        external_node_hour_cap(bad, {})


# --- ComputeBudget -----------------------------------------------------------------------------


def test_compute_budget_takes_the_stricter_limit(monkeypatch):
    assert ComputeBudget().effective_max_node_hours() is None
    assert ComputeBudget(max_node_hours=50).effective_max_node_hours() == 50
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "20")
    assert ComputeBudget().effective_max_node_hours() == 20
    assert ComputeBudget(max_node_hours=50).effective_max_node_hours() == 20
    assert ComputeBudget(max_node_hours=5).effective_max_node_hours() == 5


def test_compute_budget_fields_and_dump_do_not_change(monkeypatch):
    before = ComputeBudget(max_node_hours=50).model_dump_json()
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "20")
    budget = ComputeBudget(max_node_hours=50)
    assert budget.model_dump_json() == before and budget.max_node_hours == 50


def _campaign(**budget) -> CampaignState:
    return CampaignState(
        campaign_id="c",
        element_set=["W", "Ta"],
        formula_policy=FormulaGenerationPolicy(
            elements=["W", "Ta"],
            maximum_coefficient=2,
            maximum_atoms_in_reduced_formula=4,
            require_charge_balance=False,
        ),
        budget=ComputeBudget(**budget),
        formula_runs={
            "W": FormulaRunRecord(formula="W", node_hours=6.0),
            "Ta": FormulaRunRecord(formula="Ta", node_hours=6.0),
        },
    )


def test_campaign_stops_at_the_cap_and_unset_changes_nothing(monkeypatch):
    unlimited = _campaign()
    own_limit = _campaign(max_node_hours=100.0)
    assert orchestrator._budget_stop_reason(unlimited) is None
    assert orchestrator._budget_stop_reason(own_limit) is None
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "12")  # 12 node-hours already used
    assert orchestrator._budget_stop_reason(unlimited) == "max_node_hours budget reached"
    assert orchestrator._budget_stop_reason(own_limit) == "max_node_hours budget reached"
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "13")
    assert orchestrator._budget_stop_reason(unlimited) is None
    assert unlimited.budget.max_node_hours is None  # the saved state is untouched


def test_the_campaign_limit_still_wins_when_stricter(monkeypatch):
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "500")
    assert orchestrator._budget_stop_reason(_campaign(max_node_hours=12.0)) == (
        "max_node_hours budget reached"
    )
    assert orchestrator._budget_stop_reason(_campaign(max_node_hours=100.0)) is None


def test_batch_size_is_limited_by_the_remaining_cap(monkeypatch):
    policy = orchestrator.CampaignRunPolicy(reserved_node_hours_per_formula=2.0)
    campaign = _campaign()
    assert orchestrator._admissible_batch_size(campaign, policy, 10) == 10
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "18")  # 12 used, 6 left, 2 per formula
    assert orchestrator._admissible_batch_size(campaign, policy, 10) == 3


# --- BudgetLedger ------------------------------------------------------------------------------


def _ledger(total=100.0) -> BudgetLedger:
    return BudgetLedger(total_node_hours=total, allocation={"lower_foundations": 80.0})


def test_ledger_is_unchanged_when_no_cap_is_set():
    led = _ledger()
    assert led.external_cap() is None and led.effective_total() == 100.0
    led.reserve("a", "lower_foundations", 80.0)
    assert led.uncommitted() == 20.0 and led.summary().remaining == 20.0


def test_ledger_refuses_to_reserve_beyond_the_env_cap(monkeypatch):
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "30")
    led = _ledger()
    assert led.effective_total() == 30.0 and led.uncommitted() == 30.0
    assert led.can_dispatch("lower_foundations", 30.0)
    assert not led.can_dispatch("lower_foundations", 30.5)
    with pytest.raises(BudgetExceeded, match="external cap 30.0"):
        led.reserve("big", "lower_foundations", 31.0)
    led.reserve("a", "lower_foundations", 20.0)
    with pytest.raises(BudgetExceeded):
        led.reserve("b", "lower_foundations", 10.5)
    led.reserve("b", "lower_foundations", 10.0)
    assert led.uncommitted() == 0.0 and led.summary().remaining == 0.0


def test_consumed_node_hours_count_against_the_cap(monkeypatch):
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "30")
    led = _ledger()
    led.reserve("a", "lower_foundations", 10.0)
    led.commit("a", "job1")
    led.record_result("a", 25.0, "unconverged")  # ran over its prediction
    assert led.uncommitted() == 5.0
    with pytest.raises(BudgetExceeded):
        led.reserve("b", "lower_foundations", 6.0)


def test_retries_are_bound_by_the_cap(monkeypatch):
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "30")
    led = _ledger()
    led.reserve("a", "lower_foundations", 10.0)
    led.commit("a")
    led.record_result("a", 25.0, "failed")
    with pytest.raises(BudgetExceeded):
        led.retry("a", 10.0, reason="again", authorized_by="reviewer")


def test_a_cap_above_the_total_changes_nothing_and_the_stricter_cap_wins(monkeypatch):
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "500")
    led = _ledger()
    assert led.effective_total() == 100.0
    led.apply_external_cap(40.0)
    assert led.effective_total() == 40.0
    led.apply_external_cap(60.0)  # a looser cap never relaxes a stricter one
    assert led.effective_total() == 40.0
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "25")
    assert led.effective_total() == 25.0


def test_the_cap_is_never_saved_with_the_ledger(tmp_path, monkeypatch):
    plain = _ledger()
    plain.reserve("a", "lower_foundations", 10.0)
    plain.save(tmp_path / "plain.json")
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "30")
    capped = _ledger()
    capped.apply_external_cap(20.0)
    capped.reserve("a", "lower_foundations", 10.0)
    capped.save(tmp_path / "capped.json")
    assert (tmp_path / "plain.json").read_bytes() == (tmp_path / "capped.json").read_bytes()
    assert "cap" not in json.loads((tmp_path / "capped.json").read_text())
    assert BudgetLedger.load(tmp_path / "capped.json").total_node_hours == 100.0


# --- outcome.json ------------------------------------------------------------------------------


def _calc(tmp_path: Path) -> Path:
    d = tmp_path / "pristine"
    d.mkdir(exist_ok=True)
    shutil.copy(FIXTURES / "relax_converged" / "pw.out", d / "pw.out")
    return d


def test_outcome_reports_ledger_consumption_and_the_cap(tmp_path, monkeypatch):
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "30")
    led = _ledger()
    led.reserve("pristine", "lower_foundations", 10.0)
    led.commit("pristine", "job1")
    out = sc.build_outcome(_calc(tmp_path), ledger=led)
    assert out.node_hours_consumed is None and out.node_hour_cap == 30.0  # not finished yet
    led.record_result("pristine", 7.25)
    out = sc.build_outcome(_calc(tmp_path), ledger=led)
    assert (out.node_hours_consumed, out.node_hours_source) == (7.25, "ledger")
    assert out.node_hour_cap == 30.0


def test_outcome_uses_the_latest_attempt_and_explicit_hours_win(tmp_path):
    led = _ledger()
    led.reserve("pristine", "lower_foundations", 10.0)
    led.commit("pristine")
    led.record_result("pristine", 9.0, "failed")
    led.retry("pristine", 10.0, reason="rerun", authorized_by="reviewer")
    led.commit("pristine")
    led.record_result("pristine", 3.0)
    d = _calc(tmp_path)
    assert sc.build_outcome(d, ledger=led).node_hours_consumed == 3.0
    explicit = sc.build_outcome(d, node_hours=1.0, node_hours_source="caller", ledger=led)
    assert (explicit.node_hours_consumed, explicit.node_hours_source) == (1.0, "caller")
    assert sc.build_outcome(d, calc_id="unknown", ledger=led).node_hours_consumed is None


def test_outcome_without_a_cap_or_ledger_reports_none(tmp_path):
    out = sc.build_outcome(_calc(tmp_path))
    assert (out.node_hours_consumed, out.node_hours_source, out.node_hour_cap) == (None,) * 3


def test_cli_write_outcome_reads_the_ledger(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from matsim_agents.cli import app

    led = _ledger()
    led.reserve("pristine", "lower_foundations", 10.0)
    led.commit("pristine")
    led.record_result("pristine", 4.0)
    led.save(tmp_path / "ledger.json")
    d = _calc(tmp_path)
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "12")
    res = CliRunner().invoke(
        app, ["dft", "write-outcome", str(d), "--ledger", str(tmp_path / "ledger.json")]
    )
    assert res.exit_code == 0, res.output
    record = json.loads((d / "outcome.json").read_text())
    assert record["node_hours_consumed"] == 4.0 and record["node_hours_source"] == "ledger"
    assert record["node_hour_cap"] == 12.0
    monkeypatch.setenv(MAX_NODE_HOURS_ENV, "zero")
    res = CliRunner().invoke(app, ["dft", "write-outcome", str(d)])
    assert res.exit_code != 0 and not isinstance(res.exception, ValueError)
