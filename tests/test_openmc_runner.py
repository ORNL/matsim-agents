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

"""Input checks of the OpenMC runner; they fail before OpenMC is imported."""

from __future__ import annotations

import json

import pytest

from matsim_agents.backends.external.openmc_activation.runner import run_activation
from matsim_agents.science.irradiation.nuclear_evidence import NuclearEvidenceError

GOOD = {
    "material_name": "Fe",
    "composition": {"Fe": 1.0},
    "density_g_cm3": 7.874,
    "energies_eV": [1e-5, 1e5, 2e7],
    "group_flux_cm2_s": [5e13, 5e13],
    "irradiation_s": 86400.0,
    "cooling_times_s": [3600.0],
}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"composition": {}}, "positive atom fractions"),
        ({"composition": {"Fe": -1.0}}, "positive atom fractions"),
        ({"density_g_cm3": 0.0}, "density_g_cm3"),
        ({"irradiation_s": float("nan")}, "irradiation_s"),
        ({"energies_eV": [1e-5, 2e7]}, "one more entry"),
        ({"energies_eV": [1e5, 1e-5, 2e7]}, "must increase"),
        ({"group_flux_cm2_s": [5e13, -1.0]}, "non-negative"),
        ({"group_flux_cm2_s": [0.0, 0.0]}, "total flux"),
        ({"cooling_times_s": [-5.0]}, "cooling times"),
    ],
)
def test_bad_inputs_are_rejected(tmp_path, change, message):
    with pytest.raises(NuclearEvidenceError, match=message):
        run_activation(**{**GOOD, **change}, output_dir=tmp_path)


def test_missing_data_files_are_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENMC_CHAIN_FILE", raising=False)
    monkeypatch.delenv("OPENMC_CROSS_SECTIONS", raising=False)
    with pytest.raises(NuclearEvidenceError, match="OPENMC_CHAIN_FILE"):
        run_activation(**GOOD, output_dir=tmp_path)


def _transport_config(tmp_path):
    from matsim_agents.backends.external.openmc_activation.transport import TransportSpec

    cross = tmp_path / "cross_sections.xml"
    executable = tmp_path / "openmc"
    cross.write_text("test data index")
    executable.write_text("test binary")
    return TransportSpec.model_validate(
        {
            "model": {
                "kind": "slab",
                "composition": {"Fe": 1.0},
                "density_g_cm3": 7.8,
                "dimensions_cm": [4, 4, 4],
                "domain_dimensions_cm": [10, 10, 10],
                "source_position_cm": [0, 0, -3],
                "source_direction": [0, 0, 1],
                "source_energy_eV": 14.1e6,
            },
            "cross_sections": cross,
            "executable": executable,
            "energy_boundaries_eV": [1.0, 1e6, 2e7],
            "source_rate_per_s": 128,
            "particles": 100,
            "batches": 4,
            "seed": 123,
            "identity": "synthetic",
        }
    )


def test_transport_config_rejects_source_inside_sample_and_invalid_energy_grid(tmp_path):
    from matsim_agents.backends.external.openmc_activation.transport import TransportSpec

    data = _transport_config(tmp_path).model_dump(mode="json")
    data["model"]["source_position_cm"] = [0, 0, 0]
    with pytest.raises(ValueError, match="outside the slab"):
        TransportSpec.model_validate(data)
    data["model"]["source_position_cm"] = [0, 0, -3]
    data["energy_boundaries_eV"] = [1, 10, 5]
    with pytest.raises(ValueError, match="strictly increase"):
        TransportSpec.model_validate(data)


def test_transport_isotope_overrides_are_validated(tmp_path):
    from matsim_agents.backends.external.openmc_activation.transport import TransportSpec

    data = _transport_config(tmp_path).model_dump(mode="json")
    data["model"]["isotope_overrides"] = {"Fe": {"56": 0.9, "54": 0.1}}
    assert TransportSpec.model_validate(data).model.isotope_overrides == {"Fe": {56: 0.9, 54: 0.1}}
    for bad, message in (
        ({"Ta": {"181": 1.0}}, "not in the composition"),
        ({"Fe": {"56": 0.9}}, "must sum to 1"),
        ({"Fe": {}}, "positive mass numbers"),
        ({"Fe": {"56": -0.1, "54": 1.1}}, "positive mass numbers"),
    ):
        data["model"]["isotope_overrides"] = bad
        with pytest.raises(ValueError, match=message):
            TransportSpec.model_validate(data)


def test_slab_material_uses_the_declared_isotopes(tmp_path):
    openmc = pytest.importorskip("openmc")
    from matsim_agents.backends.external.openmc_activation import transport

    data = _transport_config(tmp_path).model_dump(mode="json")
    data["model"]["composition"] = {"Ta": 0.5, "W": 0.5}
    data["model"]["isotope_overrides"] = {"Ta": {"181": 1.0}}
    config = transport.TransportSpec.model_validate(data)
    _, cell = transport._slab_model(openmc, config.model)
    isotopics = transport._isotopic_composition(openmc, cell.fill)
    assert isotopics["Ta"] == {"181": pytest.approx(1.0)}  # natural Ta would add Ta180
    assert set(isotopics["W"]) == {
        "180",
        "182",
        "183",
        "184",
        "186",
    }  # untouched element stays natural


def _layered(tmp_path):
    from matsim_agents.backends.external.openmc_activation.transport import TransportSpec

    data = _transport_config(tmp_path).model_dump(mode="json")
    data["model"] = {
        "kind": "layered_slab",
        "lateral_dimensions_cm": [10, 10],
        "source_energy_eV": 14.1e6,
        "tally_layer": "armor",
        "layers": [
            {
                "name": "armor",
                "thickness_cm": 0.5,
                "components": [
                    {
                        "composition": {"Ta": 0.5, "W": 0.5},
                        "isotope_overrides": {"Ta": {"181": 1.0}},
                        "density_g_cm3": 17.0,
                    }
                ],
            },
            {
                "name": "blanket",
                "thickness_cm": 5,
                "components": [
                    {
                        "composition": {"Fe": 0.9, "Cr": 0.1},
                        "fraction_type": "wo",
                        "density_g_cm3": 7.8,
                        "volume_fraction": 0.7,
                    },
                    {"composition": {"He": 1.0}, "density_g_cm3": 0.005, "volume_fraction": 0.3},
                ],
            },
        ],
    }
    return data, TransportSpec


def test_layered_slab_is_validated(tmp_path):
    data, spec_cls = _layered(tmp_path)
    assert spec_cls.model_validate(data).model.tally_volume_cm3 == pytest.approx(50.0)
    for mutate, message in (
        (lambda m: m.update(tally_layer="nope"), "not one of the layers"),
        (lambda m: m["layers"][1].update(name="armor"), "unique"),
        (lambda m: m.update(tally_layer="blanket"), "single homogeneous"),
        (lambda m: m["layers"][1]["components"][0].update(volume_fraction=0.5), "sum to 1"),
        (lambda m: m["layers"][0]["components"][0].update(fraction_type="wo"), "require"),
        (lambda m: m.update(lateral_dimensions_cm=[10, 0]), "positive"),
    ):
        bad, _ = _layered(tmp_path)
        mutate(bad["model"])
        with pytest.raises(ValueError, match=message):
            spec_cls.model_validate(bad)


def test_layered_slab_builds_stacked_geometry_and_mixed_materials(tmp_path):
    openmc = pytest.importorskip("openmc")
    from matsim_agents.backends.external.openmc_activation import transport

    data, spec_cls = _layered(tmp_path)
    config = spec_cls.model_validate(data)
    model, cell = transport._layered_slab_model(openmc, config.model)
    assert cell.name == "armor"
    assert [c.name for c in model.geometry.get_all_cells().values()] == [
        "vacuum-gap",
        "armor",
        "blanket",
    ]
    assert transport._isotopic_composition(openmc, cell.fill)["Ta"] == {"181": pytest.approx(1.0)}
    composition = transport._elemental_composition(openmc, cell.fill)
    assert composition == {"Ta": pytest.approx(0.5), "W": pytest.approx(0.5)}
    names = {n for m in model.materials for n in m.get_nuclides()}
    assert {"He4", "Fe56", "Cr52"} <= names


def test_transport_cli_dry_run_does_not_execute(tmp_path):
    import yaml
    from typer.testing import CliRunner

    from matsim_agents.cli import app

    config = _transport_config(tmp_path)
    path = tmp_path / "transport.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    output = tmp_path / "run"
    result = CliRunner().invoke(
        app, ["external", "openmc", "spectrum", "-c", str(path), "--output-dir", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "OpenMC was not run" in result.output
    assert not output.exists()


def test_slab_spectrum_preserves_normalization_and_spectra_pka_format(tmp_path, monkeypatch):
    openmc = pytest.importorskip("openmc")
    import numpy as np

    from matsim_agents.backends.external.openmc_activation import transport
    from matsim_agents.backends.external.spectra_pka.spectrum import load_spectrum_file

    config = _transport_config(tmp_path)
    monkeypatch.setattr(transport, "_nuclear_data_hashes", lambda *args: {})
    captured = []

    def run(model, *, cwd, openmc_exec):
        captured.append(model)
        path = cwd / "statepoint.h5"
        path.write_text("synthetic statepoint")
        return path

    class Statepoint:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get_tally(self, *, name):
            assert name == "matsim_neutron_flux"
            return type(
                "Tally", (), {"mean": np.array([3.0, 4.0]), "std_dev": np.array([0.3, 0.4])}
            )()

    monkeypatch.setattr(openmc.Model, "run", run)
    monkeypatch.setattr(openmc, "StatePoint", Statepoint)
    output = transport.run_transport(config, tmp_path / "output")
    spectrum = load_spectrum_file(output)
    assert spectrum.group_flux == pytest.approx((6, 8))
    assert spectrum.boundaries_eV == (1, 1e6, 2e7)
    record = json.loads(output.read_text())
    assert record["provenance"]["flux_standard_deviation"] == pytest.approx([0.6, 0.8])
    assert record["provenance"]["tally_volume_cm3"] == 64
    assert any(isinstance(item, openmc.ParticleFilter) for item in captured[0].tallies[0].filters)
    with pytest.raises(ValueError, match="not empty"):
        transport.run_transport(config, tmp_path / "output")


def test_model_composition_must_match_declared_material(tmp_path):
    openmc = pytest.importorskip("openmc")
    from matsim_agents.backends.external.openmc_activation.transport import _validate_model_material

    material = openmc.Material()
    material.add_element("Fe", 0.9)
    material.add_element("Cr", 0.1)
    material.set_density("g/cm3", 7.8)
    cell = openmc.Cell(fill=material)
    _validate_model_material(openmc, cell, {"Fe": 0.9, "Cr": 0.1})
    with pytest.raises(ValueError, match="does not match"):
        _validate_model_material(openmc, cell, {"Fe": 1.0})


def test_imported_model_is_fixed_source_and_matches_cell_material(tmp_path, monkeypatch):
    openmc = pytest.importorskip("openmc")
    import numpy as np

    from matsim_agents.backends.external.openmc_activation import transport
    from matsim_agents.backends.external.spectra_pka.spectrum import load_spectrum_file

    config = _transport_config(tmp_path)
    original_model, cell = transport._slab_model(openmc, config.model)
    original_model.settings.particles = 100
    original_model.settings.batches = 4
    model_dir = tmp_path / "model"
    original_model.export_to_xml(directory=model_dir)
    data = config.model_dump(mode="json")
    data["model"] = {
        "kind": "model",
        "geometry": str(model_dir / "geometry.xml"),
        "materials": str(model_dir / "materials.xml"),
        "settings": str(model_dir / "settings.xml"),
        "tally_cell_id": cell.id,
        "volume_cm3": 64,
        "composition": {"Cr": 1.0},
    }
    spec = transport.TransportSpec.model_validate(data)
    with pytest.raises(ValueError, match="does not match"):
        transport.run_transport(spec, tmp_path / "output")
    data["model"]["composition"] = {"Fe": 1.0}
    spec = transport.TransportSpec.model_validate(data)
    monkeypatch.setattr(transport, "_nuclear_data_hashes", lambda *args: {})
    captured = []

    def run(model, *, cwd, openmc_exec):
        captured.append(model)
        path = cwd / "statepoint.h5"
        path.write_text("synthetic")
        return path

    class Statepoint:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get_tally(self, *, name):
            return type(
                "Tally", (), {"mean": np.array([3.0, 4.0]), "std_dev": np.array([0.3, 0.4])}
            )()

    monkeypatch.setattr(openmc.Model, "run", run)
    monkeypatch.setattr(openmc, "StatePoint", Statepoint)
    output = transport.run_transport(spec, tmp_path / "output")
    assert load_spectrum_file(output).group_flux == pytest.approx((6, 8))
    assert captured[0].geometry.get_all_cells()[cell.id].fill.id == cell.fill.id
