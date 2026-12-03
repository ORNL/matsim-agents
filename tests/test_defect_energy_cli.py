import json

import pytest
from ase.io import write
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.science.defects.classification import classify_defect_outcome
from matsim_agents.science.defects.finite_size import FiniteSizeExtrapolation
from matsim_agents.science.defects.point_defects import generate_vacancy
from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy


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
            "finite_size_extrapolation": finite_size.model_dump(mode="json"),
            "finite_size_correction_eV": -0.3,
            "electronic_smearing_correction_eV": -0.02,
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
    assert report["result"]["formation_free_energy_min_eV"] == pytest.approx(
        report["result"]["formation_energy_min_eV"] - 0.32
    )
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
