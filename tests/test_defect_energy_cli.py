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
import math

import pytest
from ase.io import write
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.science.defects.charged import ChargedDefectEvidence
from matsim_agents.science.defects.classification import classify_defect_outcome
from matsim_agents.science.defects.finite_size import FiniteSizeExtrapolation
from matsim_agents.science.defects.point_defects import generate_vacancy
from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy
from matsim_agents.workflows.defect_thermal import (
    DefectThermalEvidence,
    ThermalStructureEvidence,
    thermal_structure_sha256,
    write_defect_thermal_evidence,
)


def test_formation_energy_cli_persists_classified_evidence(tmp_path):
    parent = generate_alloy(AlloySpec(counts={"Mo": 8, "W": 8}, repeats=(2, 2, 2), seed=7))
    relaxed, config = generate_vacancy(parent, "parent", 0)
    reservoir_mu = {"Mo": -6.0, "W": -6.5}
    base_energy = 10.0 + reservoir_mu[parent.symbols[0]]
    supercell_length = parent.get_volume() ** (1.0 / 3.0)
    finite_size = FiniteSizeExtrapolation.fit(
        (supercell_length, 2.0 * supercell_length, 3.0 * supercell_length),
        (base_energy, base_energy - 0.15, base_energy - 0.2),
    )
    outcome = classify_defect_outcome(parent, relaxed, config, 3.16, relaxation_converged=True)
    write(tmp_path / "host.extxyz", parent)
    write(tmp_path / "defect.extxyz", relaxed)
    reservoir_species = parent.symbols[0]
    thermal_evidence = DefectThermalEvidence(
        method_signature="synthetic",
        temperature_K=300.0,
        host=ThermalStructureEvidence(
            structure_sha256=thermal_structure_sha256(parent),
            composition={"Mo": 8, "W": 8},
            n_atoms=16,
            real_mode_count=45,
            frequencies_hz=(1e12,) * 45,
            free_energy_eV=-10.0,
            entropy_eV_K=0.01,
            force_calculations=1,
            force_constant_converged=True,
            dynamically_stable=True,
        ),
        defect=ThermalStructureEvidence(
            structure_sha256=thermal_structure_sha256(relaxed),
            composition={"Mo": 7, "W": 8},
            n_atoms=15,
            real_mode_count=42,
            frequencies_hz=(1e12,) * 42,
            free_energy_eV=-9.5,
            entropy_eV_K=0.02,
            force_calculations=1,
            force_constant_converged=True,
            dynamically_stable=True,
        ),
        reservoirs={
            reservoir_species: ThermalStructureEvidence(
                structure_sha256="a" * 64,
                composition={reservoir_species: 2},
                n_atoms=2,
                real_mode_count=3,
                frequencies_hz=(1e12,) * 3,
                free_energy_eV=-0.2,
                entropy_eV_K=0.004,
                force_calculations=1,
                force_constant_converged=True,
                dynamically_stable=True,
            )
        },
    )
    thermal_path = write_defect_thermal_evidence(thermal_evidence, tmp_path / "thermal.json")
    finite_size_path = tmp_path / "finite-size.json"
    finite_size_path.write_text(
        json.dumps(
            {
                "schema": "matsim_agents.defect_finite_size_evidence.v1",
                "method_signature": "synthetic",
                "charge": 0,
                "finite_size_extrapolation": finite_size.model_dump(mode="json"),
            }
        )
    )
    bundle = tmp_path / "evidence.json"
    contents = json.dumps(
        {
            "parent_structure": "host.extxyz",
            "relaxed_structure": "defect.extxyz",
            "defect_configuration": config.model_dump(mode="json"),
            "defect_outcome": outcome.model_dump(mode="json"),
            "host_energy_eV": -100.0,
            "defect_energy_eV": -90.0,
            "host_method": "synthetic",
            "defect_method": "synthetic",
            "chemical_potentials": {"vertex": reservoir_mu},
            "finite_size_evidence": finite_size_path.name,
            "electronic_smearing_correction_eV": -0.02,
            "thermal_evidence": thermal_path.name,
            "chemical_potential_references": [
                {
                    "phase_id": "Mo",
                    "method_id": "synthetic",
                    "composition": {"Mo": 1},
                    "energy_eV": -5.5,
                },
                {
                    "phase_id": "W",
                    "method_id": "synthetic",
                    "composition": {"W": 1},
                    "energy_eV": -6.0,
                },
            ],
        }
    )
    bundle.write_text(contents)

    result = CliRunner().invoke(app, ["defects", "formation-energy", str(bundle)])

    assert result.exit_code == 0, result.output
    report_path = tmp_path / "evidence.formation-energy.json"
    report = json.loads(report_path.read_text())
    assert report["result"]["config_id"] == config.config_id
    assert report["result"]["magnetic_verdict"] == "not_assessed"
    assert report["result"]["finite_size_correction_eV"] == pytest.approx(-0.3)
    assert report["result"]["electronic_smearing_correction_eV"] == pytest.approx(-0.02)
    vibrational = report["result"]["vibrational_free_energy_correction_eV"]
    assert report["result"]["formation_free_energy_min_eV"] == pytest.approx(
        report["result"]["formation_energy_min_eV"] - 0.32 + vibrational
    )
    assert report["result"]["temperature_K"] == 300.0
    assert math.isfinite(vibrational) and vibrational != 0.0
    assert report["result"]["finite_size_extrapolation"][
        "corrected_formation_energy_eV"
    ] == pytest.approx(base_energy - 0.3)
    assert len(report["parent_structure_sha256"]) == 64
    assert "no DFT or relaxation was run" in result.output

    overwrite = CliRunner().invoke(
        app,
        ["defects", "formation-energy", str(bundle), "--output", str(bundle)],
    )
    assert overwrite.exit_code == 2
    assert "must not overwrite" in overwrite.output
    assert bundle.read_text() == contents


def test_formation_energy_bundle_consumes_charged_evidence_report(tmp_path):
    parent = generate_alloy(AlloySpec(counts={"Mo": 8, "W": 8}, repeats=(2, 2, 2), seed=7))
    relaxed, config = generate_vacancy(parent, "parent", 0)
    outcome = classify_defect_outcome(parent, relaxed, config, 3.16, relaxation_converged=True)
    write(tmp_path / "host.extxyz", parent)
    write(tmp_path / "defect.extxyz", relaxed)
    charged = ChargedDefectEvidence(
        charge=1,
        method_id="synthetic",
        valence_band_max_eV=-5.0,
        conduction_band_min_eV=-4.0,
        fermi_level_from_vbm_eV=0.5,
        dielectric_constant=10.0,
        supercell_volume_A3=float(parent.get_volume()),
    )
    (tmp_path / "charged.json").write_text(
        json.dumps(
            {
                "schema": "matsim_agents.charged_defect_evidence.v1",
                "evidence": charged.model_dump(mode="json"),
            }
        )
    )
    bundle = tmp_path / "charged-bundle.json"
    bundle.write_text(
        json.dumps(
            {
                "parent_structure": "host.extxyz",
                "relaxed_structure": "defect.extxyz",
                "defect_configuration": config.model_dump(mode="json"),
                "defect_outcome": outcome.model_dump(mode="json"),
                "host_energy_eV": -100.0,
                "defect_energy_eV": -90.0,
                "host_method": "synthetic",
                "defect_method": "synthetic",
                "chemical_potentials": {"vertex": {"Mo": -6.0, "W": -6.5}},
                "chemical_potential_references": [
                    {
                        "phase_id": "Mo",
                        "method_id": "synthetic",
                        "composition": {"Mo": 1},
                        "energy_eV": -5.5,
                    },
                    {
                        "phase_id": "W",
                        "method_id": "synthetic",
                        "composition": {"W": 1},
                        "energy_eV": -6.0,
                    },
                ],
                "charge": 1,
                "charged_defect": "charged.json",
            }
        )
    )

    result = CliRunner().invoke(app, ["defects", "formation-energy", str(bundle)])

    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "charged-bundle.formation-energy.json").read_text())
    assert report["result"]["charge"] == 1
    assert report["result"]["charged_formation_correction_eV"] != 0.0
