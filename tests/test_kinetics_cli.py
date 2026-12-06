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

"""NEB records -> network -> KMC through the CLI (stand-in MLIP, no GPU)."""

import json

import pytest
import yaml
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.science.defects.catalog import CatalogSpec
from matsim_agents.workflows.defect_catalog import CatalogConfig, generate_catalog
from matsim_agents.workflows.neb_mlip import NebMlipConfig, run_neb_mlip
from tests.test_neb_mlip import stand_in_mlip


def _records(tmp_path, monkeypatch):
    stand_in_mlip(monkeypatch)
    cat = tmp_path / "cat"
    spec = CatalogSpec(host="Cu", lattice_parameter_A=2.9, supercell=3, vacancy_clusters={})
    generate_catalog(CatalogConfig(catalog=spec), cat)
    cfg = NebMlipConfig.model_validate(
        {
            "mlip": {"backend": "stand-in"},
            "catalog": str(cat),
            "transitions": [{"label": "v", "hops": {"entry": "V1", "max_hops": 2}}],
            "neb": {"n_images": 5, "max_steps": 30, "interpolation": "linear",
                    "fmax_eV_per_A": 0.3},
        }
    )  # fmt: skip
    run_neb_mlip(cfg, tmp_path / "neb")


def test_build_validate_kmc(tmp_path, monkeypatch):
    _records(tmp_path, monkeypatch)
    runner = CliRunner()
    build = tmp_path / "build.yaml"
    build.write_text(
        yaml.safe_dump(
            {
                "network_id": "t",
                "records": ["neb"],
                "attempt_frequency_hz": 1e13,
                "prefactor_note": "assumed",
            }
        )  # fmt: skip
    )
    net = tmp_path / "network.json"
    r = runner.invoke(app, ["kinetics", "build-network", str(build), "--out", str(net)])
    assert r.exit_code == 0, r.output
    network = json.loads(net.read_text())
    assert network["events"]
    # qualification is a top-level field on events, not inside evidence
    assert all(e.get("qualification") != "qualified"
               for e in network["events"])  # fmt: skip
    initial = json.loads(next((tmp_path / "neb").glob("*/neb-mlip-record.json")).read_text())
    start = initial["transition"]["initial"]["defect_config_id"]
    r = runner.invoke(app, ["kinetics", "validate", str(net), "--initial-state", start])
    assert r.exit_code == 0, r.output
    kmc = tmp_path / "kmc.yaml"
    kmc.write_text(
        yaml.safe_dump(
            {
                "network": "network.json",
                "initial_state": start,
                "temperatures_K": [600, 900],
                "n_trajectories": 5,
                "seeds": [1],
                "max_events": 50,
                "horizon_s": 1e-3,
            }
        )  # fmt: skip
    )
    r = runner.invoke(app, ["kinetics", "kmc", str(kmc), "--out", str(tmp_path / "kmc")])
    assert r.exit_code == 0, r.output
    summary = json.loads((tmp_path / "kmc" / "summary.json").read_text())
    assert summary["status"] == "exploratory"
    assert [t["temperature_K"] for t in summary["temperatures"]] == [600, 900]
    assert (tmp_path / "kmc" / "ensemble-T600-seed1.json").exists()
    # qualified KMC must be refused on exploratory evidence
    kmc.write_text(kmc.read_text() + "require: qualified\n")
    r = runner.invoke(app, ["kinetics", "kmc", str(kmc), "--out", str(tmp_path / "q")])
    assert r.exit_code != 0 and "qualified" in r.output


def _build(tmp_path, **extra):
    from matsim_agents.workflows.kinetics_run import BuildConfig, build_network

    cfg = BuildConfig.model_validate(
        {"network_id": "t", "records": [str(tmp_path / "neb")]} | extra
    )
    path, info = build_network(cfg, tmp_path / "network.json")
    return json.loads(path.read_text()), info


def _record_files(tmp_path):
    return sorted((tmp_path / "neb").glob("*/neb-mlip-record.json"))


def test_shared_state_with_other_geometry_reuses_the_canonical_state(tmp_path, monkeypatch):
    """Two hops from V1 whose relaxed V1 fingerprints differ still meet in one state."""
    _records(tmp_path, monkeypatch)
    first, second = _record_files(tmp_path)
    data = json.loads(second.read_text())
    data["transition"]["initial"]["geometry_fingerprint"] = "f" * 64
    second.write_text(json.dumps(data))
    network, info = _build(tmp_path, attempt_frequency_hz=1e13)
    assert info["n_used"] == 2, info["skipped"]
    start = data["transition"]["initial"]["defect_config_id"]
    assert [s["config_id"] for s in network["states"]].count(start) == 1
    fingerprints = {e["provenance"]["initial_geometry_fingerprint"] for e in network["events"]
                    if e["provenance"]["direction"] == "forward"}  # fmt: skip
    assert "f" * 64 in fingerprints and len(fingerprints) == 2


def test_rejected_record_leaves_no_states_or_events(tmp_path, monkeypatch):
    _records(tmp_path, monkeypatch)
    first, second = _record_files(tmp_path)
    data = json.loads(second.read_text())
    data["result"]["method_id"] = "another-method"  # attach_neb_result rejects it
    second.write_text(json.dumps(data))
    network, info = _build(tmp_path, attempt_frequency_hz=1e13)
    assert info["n_used"] == 1 and len(info["skipped"]) == 1
    assert "method" in info["skipped"][0]["reason"]
    assert len(network["states"]) == 2 and len(network["events"]) == 2
    assert all(e["evidence"] is not None for e in network["events"])


def test_fallback_attempt_frequency_allows_exploratory_kmc_only(tmp_path, monkeypatch):
    from matsim_agents.workflows.kinetics_run import KineticsError, KmcConfig, run_kmc

    _records(tmp_path, monkeypatch)
    network, _ = _build(tmp_path)  # no attempt frequency stored
    assert all(e["attempt_frequency_hz"] is None for e in network["events"])
    start = json.loads(_record_files(tmp_path)[0].read_text())["transition"]["initial"]
    base = {
        "network": str(tmp_path / "network.json"),
        "initial_state": start["defect_config_id"],
        "temperatures_K": [800],
        "n_trajectories": 2,
        "max_events": 5,
        "horizon_s": 1e-3,
    }
    with pytest.raises(KineticsError, match="not ready"):
        run_kmc(KmcConfig.model_validate(base), tmp_path / "k0")
    summary = run_kmc(
        KmcConfig.model_validate(base | {"fallback_attempt_frequency_hz": 1e13}), tmp_path / "k1"
    )
    assert json.loads(summary.read_text())["status"] == "exploratory"
    with pytest.raises(KineticsError, match="qualified"):
        run_kmc(
            KmcConfig.model_validate(
                base | {"fallback_attempt_frequency_hz": 1e13, "require": "qualified"}
            ),
            tmp_path / "k2",
        )


@pytest.mark.parametrize("bad", [0.0, -1e13, float("nan"), float("inf")])
def test_unusable_fallback_attempt_frequency_does_not_mark_the_network_ready(
    tmp_path, monkeypatch, bad
):
    from matsim_agents.science.kinetics.serialization import read_network
    from matsim_agents.science.kinetics.validation import validate_network
    from matsim_agents.workflows.kinetics_run import _resolve_initial

    _records(tmp_path, monkeypatch)
    _build(tmp_path)  # no attempt frequency stored
    network = read_network(tmp_path / "network.json")
    start = json.loads(_record_files(tmp_path)[0].read_text())["transition"]["initial"]
    state = _resolve_initial(network, start["defect_config_id"])
    ready = validate_network(network, state, fallback_attempt_frequency_hz=1e13)
    assert ready.ready_for_exploratory_kmc
    report = validate_network(network, state, fallback_attempt_frequency_hz=bad)
    assert not report.ready_for_exploratory_kmc
