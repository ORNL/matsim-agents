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

"""Synthetic integration checks, not nuclear-physics validation."""

import json

import pytest
import yaml

from matsim_agents.backends.mlip.config import MACEConfig
from matsim_agents.core.hashing import sha256_file
from matsim_agents.workflows import runner
from matsim_agents.workflows.radiation import integrated, nuclear
from tests.spectra_pka_fixtures import (
    SYNTHETIC_OUT,
    make_campaign,
    make_config,
    write_mock_executable,
)


@pytest.fixture
def nuclear_inputs(tmp_path):
    campaign = make_campaign(tmp_path)
    campaign.channels[0].pka_file.write_text(
        " (n,p) recoil matrix 103 rest\n (n,np) proton matrix 28 rest\n"
    )
    campaign.channels[1].pka_file.write_text(" (n,3n) recoil matrix 17 rest\n")
    text = SYNTHETIC_OUT.replace(
        "#  W [ W183 ] from [ W182 ]", "# (n,p) recoil matrix [ Ta182 ] from [ W182 ]"
    ).replace(
        "#  Ta [ unknown ] from [ Ta181 ]", "# (n,3n) recoil matrix [ unknown ] from [ Ta181 ]"
    )
    block = text[text.index("### index 1") : text.index("### index 2")]
    ion = block.replace("index 1", "index 6").replace(
        "(n,p) recoil matrix [ Ta182 ]", "(n,np) proton matrix [ H1 ]"
    )
    text = text.replace("### index 2", ion + "### index 2")
    exe = write_mock_executable(tmp_path / "spectra-pka", out=text)
    path = tmp_path / "spectra.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "external_tools": {
                    "spectra_pka": make_config(tmp_path, exe).model_dump(mode="json")
                },
                "campaign": campaign.model_dump(mode="json"),
            }
        )
    )
    checkpoint = tmp_path / "synthetic.model"
    checkpoint.write_text("synthetic")
    mlip = MACEConfig(family="checkpoint", model=str(checkpoint), device="cpu")
    potential = integrated.PotentialSpec(
        backend="mlip", checkpoint=mlip.model_identifier(), mlip=mlip, native_short_range=False
    )
    spec = integrated.NuclearSourceSpec(
        spectra_pka_config=path,
        emission_offset_A=0.5,
        emission_justification="synthetic test placement",
    )
    return campaign, spec, potential


def test_supplied_flux_handoff_restart_and_changed_inputs(nuclear_inputs, tmp_path):
    campaign, spec, potential = nuclear_inputs
    root = tmp_path / "nuclear"
    path, report = nuclear.prepare_nuclear_source(spec, root, potential)
    assert report["state"] == "partial"
    assert report["selected_product_blocks"] == 2
    assert report["excluded_product_blocks"][0]["reason"] == "unidentified product"
    source = integrated.DisplacementSpectrum.model_validate_json(path.read_text())
    assert {item.product_kind for item in source.spectrum.spectra} == {
        "transmutation_daughter",
        "emitted_light_ion",
    }
    assert source.spectrum.spectra[0].rates == pytest.approx((0.0018, 0.0018))
    digest = sha256_file(path)
    again, second = nuclear.prepare_nuclear_source(spec, root, potential)
    assert sha256_file(again) == digest
    assert second == report
    campaign.channels[0].pka_file.write_text("changed")
    with pytest.raises(ValueError, match="inputs changed"):
        nuclear.prepare_nuclear_source(spec, root, potential)


def test_openmc_handoff_without_placeholder_flux(nuclear_inputs, tmp_path, monkeypatch):
    campaign, spec, potential = nuclear_inputs
    data = yaml.safe_load(spec.spectra_pka_config.read_text())
    del data["campaign"]["flux"]
    spec.spectra_pka_config.write_text(yaml.safe_dump(data))
    cross = tmp_path / "cross.xml"
    executable = tmp_path / "openmc"
    cross.write_text("cross sections")
    executable.write_text("executable")
    transport = tmp_path / "transport.yaml"
    transport.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "kind": "slab",
                    "composition": campaign.composition,
                    "density_g_cm3": 10,
                    "dimensions_cm": [4, 4, 4],
                    "domain_dimensions_cm": [10, 10, 10],
                    "source_position_cm": [0, 0, -3],
                    "source_direction": [0, 0, 1],
                    "source_energy_eV": 14.1e6,
                },
                "cross_sections": str(cross),
                "executable": str(executable),
                "energy_boundaries_eV": [1e5, 1e6, 1e7],
                "source_rate_per_s": 1e10,
                "particles": 100,
                "batches": 4,
                "seed": 123,
                "identity": "synthetic-openmc",
            }
        )
    )
    calls = []

    def fake_transport(config, output):
        calls.append(True)
        output.mkdir()
        statepoint = output / "statepoint.4.h5"
        statepoint.write_text("synthetic statepoint")
        result = output / "neutron-spectrum.json"
        result.write_text(
            json.dumps(
                {
                    "energy_boundaries": [1e5, 1e6, 1e7],
                    "flux": [4e9, 6e9],
                    "provenance": {
                        "source": "matsim-openmc-transport",
                        "model": {"composition": campaign.composition},
                        "isotopic_composition": {"W": {"182": 1.0}, "Ta": {"181": 1.0}},
                        "input_sha256": {
                            "cross_sections.xml": sha256_file(cross),
                            "openmc_executable": sha256_file(executable),
                        },
                        "statepoint_sha256": sha256_file(statepoint),
                    },
                }
            )
        )
        return result

    monkeypatch.setattr(nuclear, "run_transport", fake_transport)
    spec = spec.model_copy(update={"openmc_config": transport})
    root = tmp_path / "nuclear"
    path, report = nuclear.prepare_nuclear_source(spec, root, potential)
    assert path.is_file()
    assert report["neutron_source"] == "openmc"
    nuclear.prepare_nuclear_source(spec, root, potential)
    assert len(calls) == 1
    cross.write_text("changed")
    with pytest.raises(ValueError, match="OpenMC input is missing or changed"):
        nuclear.prepare_nuclear_source(spec, root, potential)


def test_unsupported_products_are_excluded_and_reported(nuclear_inputs, tmp_path):
    _, spec, _ = nuclear_inputs
    potential = integrated.PotentialSpec(backend="emt", checkpoint="synthetic")
    path, report = nuclear.prepare_nuclear_source(spec, tmp_path / "nuclear", potential)
    assert path.is_file()
    assert report["state"] == "partial"
    assert report["selected_product_blocks"] == 1
    assert {entry["reason"] for entry in report["excluded_product_blocks"]} == {
        "unidentified product",
        "potential does not cover product",
    }


def test_no_supported_products_produces_partial_report(nuclear_inputs, tmp_path, monkeypatch):
    _, spec, potential = nuclear_inputs
    monkeypatch.setattr(MACEConfig, "unsupported_elements", lambda self, elements: list(elements))
    path, report = nuclear.prepare_nuclear_source(spec, tmp_path / "nuclear", potential)
    assert path is None
    assert report["state"] == "partial"
    assert report["selected_product_blocks"] == 0


def test_changed_nuclear_artifact_is_not_silently_recomputed(nuclear_inputs, tmp_path):
    _, spec, potential = nuclear_inputs
    root = tmp_path / "nuclear"
    nuclear.prepare_nuclear_source(spec, root, potential)
    output = root / "spectra-pka" / "synthetic-w-ta" / "spka.out"
    output.write_text(output.read_text() + "\n")
    with pytest.raises(ValueError, match="nuclear artifact is missing or changed"):
        nuclear.prepare_nuclear_source(spec, root, potential)


def test_preview_does_not_dispatch_nuclear(nuclear_inputs, tmp_path, monkeypatch):
    _, spec, potential = nuclear_inputs
    cfg = integrated.IntegratedCascadeConfig.from_yaml(
        "examples/radiation_damage/integrated_cascade_demo.yaml"
    )
    cfg = cfg.model_copy(
        update={
            "pka": integrated.PKASpec(nuclear=spec, temperature_K=100),
            "potential": potential,
        }
    )
    config = tmp_path / "campaign.json"
    config.write_text(cfg.model_dump_json())
    monkeypatch.setattr(
        nuclear,
        "prepare_nuclear_source",
        lambda *args: pytest.fail("preview must not run nuclear software"),
    )
    run_dir, record = runner.run(config, runs_dir=tmp_path / "runs")
    assert record.state == "partial"
    assert record.summary["nuclear"]["state"] == "awaiting_dispatch"
    assert not (run_dir / "cascade" / "nuclear").exists()


def test_dispatch_runs_reaction_cascades_and_resumes(nuclear_inputs, tmp_path, monkeypatch):
    from ase.calculators.lj import LennardJones

    _, spec, potential = nuclear_inputs
    cfg = integrated.IntegratedCascadeConfig.from_yaml(
        "examples/radiation_damage/integrated_cascade_demo.yaml"
    )
    cfg = cfg.model_copy(
        update={
            "material": integrated.MaterialSpec(
                element="W", lattice_parameter_A=3.14, n_cells=5, counts={"W": 225, "Ta": 25}
            ),
            "pka": integrated.PKASpec(nuclear=spec, temperature_K=100),
            "potential": potential,
            "ensemble": integrated.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.5
            ),
            "phases": integrated.PhaseDurations(
                ballistic_fs=0.1, thermal_spike_fs=0.1, cooling_fs=0.1
            ),
            "spectrum_coverage": integrated.SpectrumCoverageSpec(coverage_cascades=6),
        }
    )
    config = tmp_path / "campaign.json"
    config.write_text(cfg.model_dump_json())
    monkeypatch.setattr(MACEConfig, "build_calculator", lambda self: LennardJones())
    monkeypatch.setattr(integrated.cascade_study, "relax_positions", lambda atoms: 0.0)
    run_dir, preview = runner.run(config, runs_dir=tmp_path / "runs")
    assert preview.state == "partial"
    _, record = runner.resume(run_dir, options=runner.RunOptions(dispatch=True))
    assert record.state == "partial", record.failure_reason
    report = json.loads((run_dir / "cascade" / "report.json").read_text())
    assert report["nuclear"]["state"] == "partial"
    tasks = [
        json.loads(path.read_text()) for path in (run_dir / "cascade" / "tasks").glob("task-*.json")
    ]
    assert {task["product_kind"] for task in tasks} == {
        "transmutation_daughter",
        "emitted_light_ion",
    }
    assert all(task["reaction"] for task in tasks)
    _, resumed = runner.resume(run_dir, options=runner.RunOptions(dispatch=True))
    assert resumed.state == "partial", resumed.failure_reason
