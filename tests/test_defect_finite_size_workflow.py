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

"""Finite-size evidence ingestion from converged DFT sample bundles."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.workflows.defect_finite_size import INPUT_SCHEMA, produce_finite_size_evidence


def _bundle(path, **updates):
    payload = {
        "schema": INPUT_SCHEMA,
        "charge": 0,
        "samples": [
            {
                "supercell_length_A": length,
                "formation_energy_eV": energy,
                "method_signature": "dft:test",
                "series_id": "vacancy-v1",
                "reference_id": "host-hull-v1",
                "structure_sha256": digest,
                "converged": True,
            }
            for length, energy, digest in (
                (10.0, 1.3, "a" * 64),
                (20.0, 1.15, "b" * 64),
                (30.0, 1.1, "c" * 64),
            )
        ],
        **updates,
    }
    path.write_text(json.dumps(payload))
    return path


def test_finite_size_workflow_fits_and_persists_evidence(tmp_path):
    bundle = _bundle(tmp_path / "samples.json")
    result = produce_finite_size_evidence(bundle)
    assert result["finite_size_extrapolation"]["corrected_formation_energy_eV"] == pytest.approx(
        1.0
    )
    assert result["method_signature"] == "dft:test"
    saved = json.loads((tmp_path / "samples.finite-size-evidence.json").read_text())
    assert saved["finite_size_extrapolation"]["slope_eV_A"] == pytest.approx(3.0)


def test_finite_size_workflow_includes_explicit_anisotropic_correction(tmp_path):
    bundle = _bundle(tmp_path / "samples.json")
    data = json.loads(bundle.read_text())
    data["samples"][0]["anisotropic_correction_eV"] = 0.1
    data["samples"][1]["anisotropic_correction_eV"] = 0.1
    data["samples"][2]["anisotropic_correction_eV"] = 0.1
    bundle.write_text(json.dumps(data))

    result = produce_finite_size_evidence(bundle)

    assert result["anisotropic_corrections_eV"] == [0.1, 0.1, 0.1]
    assert result["corrected_samples_eV"] == pytest.approx([1.4, 1.25, 1.2])
    extrapolation = result["finite_size_extrapolation"]
    assert extrapolation["corrected_formation_energy_eV"] == pytest.approx(1.1)


def test_finite_size_workflow_rejects_mixed_methods_and_charged_samples(tmp_path):
    bundle = _bundle(tmp_path / "samples.json")
    data = json.loads(bundle.read_text())
    data["samples"][1]["method_signature"] = "dft:other"
    bundle.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="same nonempty method_signature"):
        produce_finite_size_evidence(bundle)

    _bundle(bundle, charge=1)
    with pytest.raises(ValueError, match="does not accept charged"):
        produce_finite_size_evidence(bundle)


def test_finite_size_evidence_cli(tmp_path):
    bundle = _bundle(tmp_path / "samples.json")
    result = CliRunner().invoke(app, ["defects", "finite-size-evidence", str(bundle)])
    assert result.exit_code == 0, result.output
    assert "E_inf=1" in result.output
