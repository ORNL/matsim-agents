"""NEB records -> network -> KMC through the CLI (stand-in MLIP, no GPU)."""

import json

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
