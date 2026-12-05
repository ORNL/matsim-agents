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

"""Harmonic-TST prefactors in build-network and the cluster-dynamics CLI (CPU, stand-in MLIP)."""

import json
import math

import yaml
from typer.testing import CliRunner

from matsim_agents.cli import app
from tests.test_kinetics_cli import _records

runner = CliRunner()


def _build(tmp_path, extra):
    cfg = {"network_id": "t", "records": ["neb"], **extra}
    path = tmp_path / "build.yaml"
    path.write_text(yaml.safe_dump(cfg))
    net = tmp_path / "network.json"
    r = runner.invoke(app, ["kinetics", "build-network", str(path), "--out", str(net)])
    return r, net


def _tid(tmp_path):
    rec = json.loads(next((tmp_path / "neb").glob("*/neb-mlip-record.json")).read_text())
    return rec["transition"]["transition_id"]


def test_vineyard_prefactor_with_provenance(tmp_path, monkeypatch):
    _records(tmp_path, monkeypatch)
    tid = _tid(tmp_path)
    vib = {
        "transition_id": tid,
        "frequencies_min_THz": [8.0, 6.0, 4.0],
        "frequencies_saddle_THz": [5.0, 3.0],
        "source": "unit-test",
    }
    r, net = _build(tmp_path, {"attempt_frequency_hz": 1e13, "vibrations": [vib]})
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["prefactor_sources"]["harmonic_vineyard"] == 1
    events = {e["provenance"]["neb_transition_id"] + e["provenance"]["direction"]: e
              for e in json.loads(net.read_text())["events"]}  # fmt: skip
    fwd = events[tid + "forward"]
    assert math.isclose(fwd["attempt_frequency_hz"], 8e12 * 6e12 * 4e12 / (5e12 * 3e12))
    assert fwd["provenance"]["prefactor_source"] == "harmonic_vineyard"
    assert "Vineyard" in fwd["prefactor_note"]
    rev = events[tid + "reverse"]  # no final-minimum modes: falls back, and says so
    assert rev["attempt_frequency_hz"] == 1e13
    assert rev["provenance"]["prefactor_source"] == "fixed_attempt_frequency"
    assert fwd["qualification"] == "unqualified"


def test_vibrations_file_and_reverse(tmp_path, monkeypatch):
    _records(tmp_path, monkeypatch)
    tid = _tid(tmp_path)
    (tmp_path / "ph.yaml").write_text(
        yaml.safe_dump(
            {
                "transitions": [
                    {
                        "transition_id": tid,
                        "frequencies_min_THz": [4.0, 2.0],
                        "frequencies_saddle_THz": [3.0],
                        "frequencies_final_THz": [5.0, 2.0],
                    }
                ]
            }
        )  # fmt: skip
    )
    r, net = _build(tmp_path, {"vibrations_file": "ph.yaml"})
    assert r.exit_code == 0, r.output
    rates = sorted(e["attempt_frequency_hz"] for e in json.loads(net.read_text())["events"]
                   if e["provenance"]["neb_transition_id"] == tid)  # fmt: skip
    assert math.isclose(rates[0], 4e12 * 2e12 / 3e12) and math.isclose(rates[1], 5e12 * 2e12 / 3e12)


def test_no_prefactor_is_recorded_as_none(tmp_path, monkeypatch):
    _records(tmp_path, monkeypatch)
    r, net = _build(tmp_path, {})
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["prefactor_sources"]["none"] > 0
    for e in json.loads(net.read_text())["events"]:
        assert e["provenance"]["prefactor_source"] == "none"
        assert e["attempt_frequency_hz"] is None


def test_bad_vibrations_rejected(tmp_path, monkeypatch):
    _records(tmp_path, monkeypatch)
    tid = _tid(tmp_path)
    bad = {"transition_id": tid, "frequencies_min_THz": [4.0, 2.0],
           "frequencies_saddle_THz": [3.0, 1.0]}  # fmt: skip
    r, _ = _build(tmp_path, {"vibrations": [bad]})
    assert r.exit_code != 0 and "saddle needs exactly one mode" in r.output
    r, _ = _build(tmp_path, {"vibrations": [{**bad, "transition_id": "nope",
                                             "frequencies_saddle_THz": [3.0]}]})  # fmt: skip
    assert r.exit_code != 0 and "unknown NEB transitions" in r.output


CLUSTER = {
    "temperature_K": 700,
    "states": {
        "a": {"n_vacancies": 1, "n_helium": 1, "n_hydrogen": 0, "environment": "bulk"},
        "b": {"n_vacancies": 1, "n_helium": 1, "n_hydrogen": 0, "environment": "gb"},
    },
    "reactions": [
        {"mechanism": "trap_mutation", "source": "a", "target": "b", "evidence_ref": "syn",
         "qualification": "synthetic", "barrier_eV": 0.1, "attempt_frequency_hz": 1e13},
    ],
    "sinks": [{"state": "b", "rate_per_s": 1.0, "sink": "wall", "basis": "test"}],
    "initial_populations": {"a": 1.0},
    "times_s": [1e-6, 1e-3],
    "steady_state": True,
    "uncertainty": {"observable_state": "b", "barrier_sigma_eV": 0.05, "n_samples": 20,
                    "time_s": 1e-3},
}  # fmt: skip


def test_cluster_dynamics_validate_and_solve(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(CLUSTER))
    r = runner.invoke(app, ["kinetics", "cluster-dynamics", str(cfg), "--validate"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    assert info["validated_only"] and info["status"] == "exploratory"
    assert info["n_reactions"] == 1 and "trajectory" not in info
    out = tmp_path / "o"
    r = runner.invoke(app, ["kinetics", "cluster-dynamics", str(cfg), "--out", str(out)])
    assert r.exit_code == 0, r.output
    data = json.loads((out / "cluster-dynamics.json").read_text())
    assert data["status"] == "exploratory" and len(data["trajectory"]) == 2
    assert data["uncertainty"]["n_samples"] == 20
    assert "qualified" not in data["label"].replace("not qualified", "")
    assert runner.invoke(app, ["kinetics", "cluster-dynamics", str(cfg)]).exit_code != 0


def test_cluster_dynamics_rejects_missing_prefactor_and_unknown_state(tmp_path):
    bad = json.loads(json.dumps(CLUSTER))
    del bad["reactions"][0]["attempt_frequency_hz"]
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(bad))
    r = runner.invoke(app, ["kinetics", "cluster-dynamics", str(cfg), "--validate"])
    assert r.exit_code != 0
    bad = json.loads(json.dumps(CLUSTER))
    bad["reactions"][0]["target"] = "ghost"
    cfg.write_text(yaml.safe_dump(bad))
    r = runner.invoke(app, ["kinetics", "cluster-dynamics", str(cfg), "--validate"])
    assert r.exit_code != 0 and "ghost" in r.output
