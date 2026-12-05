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

"""Finite-temperature evidence bundle workflow and CLI integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.science.thermodynamics.finite_temperature import FiniteTemperatureEntry
from matsim_agents.workflows.finite_temperature import SCHEMA, evaluate_finite_temperature_bundle

METHOD = "pair-model:workflow-test"


def _entry(phase_id: str, formula: str, energy: float) -> dict:
    return FiniteTemperatureEntry(
        phase_id=phase_id,
        formula=formula,
        method_signature=METHOD,
        temperature_K=0.0,
        static_energy_eV_per_atom=energy,
    ).model_dump(mode="json")


def _bundle(path: Path) -> Path:
    entries = [
        {
            **_entry("FeCr", "Fe0.5Cr0.5", -2.0),
            "temperature_K": 300.0,
            "temperature_sampled": True,
        },
        {
            **_entry("FeCr", "Fe0.5Cr0.5", -1.5),
            "temperature_K": 600.0,
            "temperature_sampled": True,
        },
        _entry("Fe", "Fe", -1.0),
        _entry("Cr", "Cr", -1.0),
    ]
    path.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "temperatures_K": [300.0, 600.0],
                "target_formula": "FeCr",
                "entries": entries,
            }
        )
    )
    return path


def test_finite_temperature_bundle_writes_ranking_and_hull(tmp_path):
    bundle = _bundle(tmp_path / "entries.json")
    result = evaluate_finite_temperature_bundle(bundle)

    report_path = tmp_path / "entries.finite-temperature-report.json"
    report = json.loads(report_path.read_text())
    assert result["output_path"] == str(report_path)
    assert report["schema"] == "matsim_agents.finite_temperature_report.v1"
    assert len(report["ranking"]["ground_state_by_temperature"]) == 2
    assert len(report["hull"]["points"]) == 2
    assert report["hull"]["target_formula"] == "CrFe"


def test_finite_temperature_cli_evaluates_bundle(tmp_path):
    bundle = _bundle(tmp_path / "entries.json")

    result = CliRunner().invoke(app, ["thermodynamics", "finite-temperature", str(bundle)])

    assert result.exit_code == 0, result.output
    assert "Hull target: CrFe" in result.output


def test_finite_temperature_bundle_rejects_overwrite_and_unmatched_mc_sample(tmp_path):
    bundle = _bundle(tmp_path / "entries.json")
    with pytest.raises(ValueError, match="must not overwrite"):
        evaluate_finite_temperature_bundle(bundle, bundle)

    data = json.loads(bundle.read_text())
    data["temperatures_K"] = [450.0]
    bundle.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="expected one Monte Carlo sample"):
        evaluate_finite_temperature_bundle(bundle)
