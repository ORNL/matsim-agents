"""Qualification reports must come from the model and settings being qualified."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from ase.calculators.emt import EMT

from matsim_agents.backends.mlip.config import load_mlip_config
from matsim_agents.backends.mlip.gate import report_model_sha256

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/diagnostics"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def config(tmp_path):
    logdir = tmp_path / "model"
    logdir.mkdir()
    (logdir / "config.json").write_text("{}")
    (logdir / "m.pk").write_text("weights")

    def write(name="mlip.yaml", **settings):
        lines = {"backend": "hydragnn", "logdir": logdir, "checkpoint": "m.pk", **settings}
        path = tmp_path / name
        path.write_text("mlip:\n" + "".join(f"  {k}: {v}\n" for k, v in lines.items()))
        return path

    return write


def _reports(tmp_path, physics_sha, ext_sha):
    physics, ext = tmp_path / "physics.json", tmp_path / "ext.json"
    physics.write_text(json.dumps({**physics_sha, "crystals": {"W": {}}}))
    ext.write_text(json.dumps({**ext_sha, "gate": {"passed": True}, "model": {}}))
    return physics, ext


def _qualify(tmp_path, cfg, physics_sha, ext_sha):
    physics, ext = _reports(tmp_path, physics_sha, ext_sha)
    out = tmp_path / "record.json"
    argv = ["run", "--mlip-config", str(cfg), "--physics", str(physics), "--out", str(out)]
    return _load("mlip_qualify").main([*argv, "--extensivity", f"{ext}:W"]), out


def test_reports_of_the_pinned_model_are_recorded(tmp_path, config):
    cfg = config()
    sha = {"model_sha256": report_model_sha256(load_mlip_config(cfg))}
    code, out = _qualify(tmp_path, cfg, sha, sha)
    assert code == 1  # the empty physics evaluation fails its checks
    assert json.loads(out.read_text())["model_sha256"] == sha["model_sha256"]


@pytest.mark.parametrize("bad", [{}, {"model_sha256": None}, {"model_sha256": "a" * 64}])
@pytest.mark.parametrize("which", ["physics", "extensivity"])
def test_a_report_of_another_model_is_refused(tmp_path, config, capsys, bad, which):
    cfg = config()
    good = {"model_sha256": report_model_sha256(load_mlip_config(cfg))}
    code, out = _qualify(tmp_path, cfg, *((bad, good) if which == "physics" else (good, bad)))
    assert code == 2 and not out.exists()
    assert ("physics.json" if which == "physics" else "ext.json") in capsys.readouterr().err


def test_a_retrained_model_or_other_settings_do_not_match(tmp_path, config):
    cfg = config()
    sha = {"model_sha256": report_model_sha256(load_mlip_config(cfg))}
    assert _qualify(tmp_path, config("other.yaml", max_neighbours=20), sha, sha)[0] == 2
    (tmp_path / "model/m.pk").write_text("retrained")
    assert _qualify(tmp_path, cfg, sha, sha)[0] == 2


@pytest.mark.parametrize(
    ("physics_sha", "ext_sha", "code"),
    [("a", "a", 1), ("a", "b", 2), ("a", None, 2), (None, "a", 2), (None, None, 1)],
)
def test_the_standalone_gate_refuses_mixed_models(tmp_path, physics_sha, ext_sha, code):
    physics, ext = _reports(tmp_path, {"model_sha256": physics_sha}, {"model_sha256": ext_sha})
    out = tmp_path / "verdict.json"
    argv = ["--physics-eval", str(physics), "--extensivity", str(ext), "--out", str(out)]
    assert _load("mlip_qualification_gate").main(argv) == code
    assert out.exists() is (code == 1)


def test_the_extensivity_report_names_the_config_it_measured(tmp_path, config, monkeypatch):
    script = _load("hydragnn_extensivity_gate")
    cfg = config(max_neighbours=80)
    monkeypatch.setattr(type(load_mlip_config(cfg)), "build_calculator", lambda self: EMT())
    out = tmp_path / "ext.json"
    crystal = ["--element", "Cu", "--lattice", "fcc", "--a", "3.6", "--out", str(out)]
    assert script.main(["--mlip-config", str(cfg), *crystal]) == 0
    expected = report_model_sha256(load_mlip_config(cfg))
    assert expected and json.loads(out.read_text())["model_sha256"] == expected
    script.main(["--logdir", str(tmp_path / "model"), *crystal])
    assert json.loads(out.read_text())["model_sha256"] != expected


def test_the_extensivity_gate_takes_one_hydragnn_model(tmp_path, config):
    script = _load("hydragnn_extensivity_gate")
    crystal = [
        "--element",
        "Cu",
        "--lattice",
        "fcc",
        "--a",
        "3.6",
        "--out",
        str(tmp_path / "o.json"),
    ]
    for argv in ([], ["--logdir", "x", "--mlip-config", str(config())]):
        with pytest.raises(SystemExit):
            script.main([*argv, *crystal])
    uma = tmp_path / "uma.yaml"
    uma.write_text("mlip:\n  backend: uma\n  model_name: uma-s-1p1\n  task_name: omat\n")
    with pytest.raises(SystemExit):
        script.main(["--mlip-config", str(uma), *crystal])
