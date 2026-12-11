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

"""MATSIM_MONITOR_URL: optional event reporting to an external campaign monitor."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TypedDict

import pytest
from langgraph.graph import END, StateGraph

from matsim_agents.agents.monitor_callback import monitor_callbacks
from matsim_agents.core import monitor
from matsim_agents.workflows import run_records


class _Received:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.tokens: list[str | None] = []


@pytest.fixture
def received(monkeypatch):
    """A local monitor: yields what it was sent, with ``MATSIM_MONITOR_URL`` pointing at it."""
    got = _Received()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/api/events"
            body = self.rfile.read(int(self.headers["Content-Length"]))
            got.events.extend(json.loads(body))
            got.tokens.append(self.headers.get(monitor.TOKEN_HEADER))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(monitor.MONITOR_URL_ENV, f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setenv(monitor.MONITOR_CAMPAIGN_ENV, "unit")
    yield got
    server.shutdown()
    server.server_close()


@pytest.fixture
def unset(monkeypatch):
    monkeypatch.delenv(monitor.MONITOR_URL_ENV, raising=False)


def _kinds(got: _Received) -> list[tuple[str, str | None]]:
    assert monitor.flush()
    return [(event["kind"], event["data"].get("phase")) for event in got.events]


def test_unset_reports_nothing_and_starts_no_thread(unset):
    before = threading.active_count()
    assert not monitor.enabled()
    monitor.emit("run.state", state="running")
    with monitor.phase("sampling"):
        pass
    assert monitor.flush()
    assert monitor_callbacks() == []
    assert threading.active_count() == before


def test_events_carry_campaign_stage_and_token(received, monkeypatch):
    monkeypatch.setenv(monitor.MONITOR_TOKEN_ENV, "secret")
    monkeypatch.setenv(monitor.MONITOR_STAGE_ENV, "label")
    monitor.emit("run.state", state="running")
    assert monitor.flush()
    (event,) = received.events
    assert event["campaign"] == "unit"
    assert event["stage"] == "label"
    assert event["source"] == "workflow"
    assert event["data"] == {"state": "running"}
    assert received.tokens == ["secret"]


def test_phase_reports_error_and_reraises(received):
    with monitor.phase("dft", iteration=2):
        pass
    with pytest.raises(RuntimeError), monitor.phase("retrain"):
        raise RuntimeError("boom")
    assert monitor.flush()
    start, end, _, failed = received.events
    assert start["data"] == {"phase": "dft", "iteration": 2}
    assert end["data"] == {"phase": "dft", "status": "ok"}
    assert failed["data"]["status"] == "error"
    assert "boom" in failed["data"]["error"]


def test_phase_sequence_ends_the_previous_phase(received):
    phases = monitor.PhaseSequence(iteration=0)
    phases.enter("sampling")
    phases.enter("dft")
    phases.close("error")
    phases.close()
    assert _kinds(received) == [
        ("workflow.phase.start", "sampling"),
        ("workflow.phase.end", "sampling"),
        ("workflow.phase.start", "dft"),
        ("workflow.phase.end", "dft"),
    ]
    assert received.events[-1]["data"]["status"] == "error"


def test_unreachable_monitor_never_raises(monkeypatch):
    monkeypatch.setenv(monitor.MONITOR_URL_ENV, "http://127.0.0.1:9")
    monitor.emit("run.state", state="running")
    assert monitor.flush() is False


def test_run_record_reports_state(received, tmp_path):
    run, record = run_records.start_run(tmp_path, kind="objective", objective="relax a cell")
    record.state = "failed"
    record.failure_reason = "ValueError: bad input"
    run_records.write_record(run, record)
    assert monitor.flush()
    states = [event["data"] for event in received.events if event["kind"] == "run.state"]
    assert [item["state"] for item in states] == ["running", "failed"]
    assert states[1] == {
        "run_id": record.run_id,
        "run_kind": "objective",
        "state": "failed",
        "blockers": 0,
        "failed": True,
    }
    assert "relax a cell" not in json.dumps(received.events)


def test_graph_nodes_are_reported_as_agent_steps(received):
    class State(TypedDict, total=False):
        done: bool

    def planner(state: State) -> State:
        return {"done": False}

    def executor(state: State) -> State:
        raise ValueError("no backend")

    graph = StateGraph(State)
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", END)
    with pytest.raises(ValueError, match="no backend"):
        graph.compile().invoke({}, config={"callbacks": monitor_callbacks()})
    assert monitor.flush()
    steps = [
        (event["kind"], event["data"]["agent"], event["data"].get("status"))
        for event in received.events
    ]
    assert steps == [
        ("agent.step.start", "planner", None),
        ("agent.step.end", "planner", "ok"),
        ("agent.step.start", "executor", None),
        ("agent.step.end", "executor", "error"),
    ]
