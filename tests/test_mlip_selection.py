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

"""One MLIP selection format, interchangeable across every backend."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError
from typer.testing import CliRunner

from matsim_agents.backends.mlip.config import (
    MLIP_BACKENDS,
    HydraGNNConfig,
    MACEConfig,
    MLIPBackendConfig,
    MLIPConfig,
    UMAConfig,
    load_mlip_config,
    parse_mlip_config,
)
from matsim_agents.cli import app
from matsim_agents.workflows.active_learning import ALConfig

ROOT = Path(__file__).resolve().parents[1]
SELECTIONS = sorted((ROOT / "examples/mlip").glob("*.yaml"))


def _al_yaml(tmp_path: Path) -> Path:
    seed = tmp_path / "seed.extxyz"
    seed.write_text("1\n\nCu 0 0 0\n")
    for name in ("vasp", "wrapper", "INCAR"):
        (tmp_path / name).touch()
    (tmp_path / "potcars").mkdir()
    path = tmp_path / "al.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "random_seed": 0,
                "mlip": {"backend": "hydragnn", "logdir": "${UNSET_HYDRAGNN_LOGDIR}"},
                "md": {"seed_source": {"kind": "paths", "paths": [str(seed)]}, "n_steps": 5},
                "acquisition": {"strategy": "random", "n_select": 1},
                "dft": {
                    "backend": "vasp",
                    "vasp": {
                        "vasp_bin": str(tmp_path / "vasp"),
                        "vasp_wrapper": str(tmp_path / "wrapper"),
                        "incar_template": str(tmp_path / "INCAR"),
                        "potcar_dir": str(tmp_path / "potcars"),
                    },
                },
                "trainer": {"enabled": False},
                "loop": {"n_iterations": 1, "out_dir": str(tmp_path / "out")},
                "resources": {
                    "preset": "perlmutter-gpu",
                    "pools": {
                        "dft": {"nodes": "all", "share_with": ["training"]},
                        "training": {"share_with": ["dft"]},
                    },
                },
            }
        )
    )
    return path


@pytest.fixture
def hydragnn_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HYDRAGNN_DIR", str(tmp_path / "HydraGNN"))
    monkeypatch.setenv("HYDRAGNN_BEST6_LOGDIR", str(tmp_path / "BEST6"))


@pytest.mark.parametrize("path", SELECTIONS, ids=lambda path: path.stem)
def test_reusable_selections_load_as_their_backend_config(path, hydragnn_env):
    cfg = load_mlip_config(path)
    assert isinstance(cfg, MLIPBackendConfig)
    assert cfg.backend in MLIP_BACKENDS
    assert cfg.model_identifier().startswith(f"{cfg.backend}:")


def test_every_backend_has_a_reusable_selection(hydragnn_env):
    assert {load_mlip_config(path).backend for path in SELECTIONS} == set(MLIP_BACKENDS)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"backend": "hydragnn", "logdir": "/tmp/logdir"}, HydraGNNConfig),
        ({"backend": "uma", "model_name": "uma-s-1p1"}, UMAConfig),
        ({"backend": "mace", "model": "medium"}, MACEConfig),
    ],
)
def test_backend_discriminates_the_flat_selection(raw, expected):
    assert type(parse_mlip_config(raw)) is expected
    assert type(TypeAdapter(MLIPConfig).validate_python(raw)) is expected


def test_magnetic_input_detection_refuses_invalid_head_metadata(tmp_path):
    cfg = HydraGNNConfig(logdir=tmp_path)
    assert not cfg.takes_magnetic_inputs()
    metadata = tmp_path / "newhead.json"
    metadata.write_text('{"magnetic_features": null}')
    assert not cfg.takes_magnetic_inputs()
    metadata.write_text("{}")
    with pytest.raises(ValueError, match="magnetic_features"):
        cfg.takes_magnetic_inputs()
    metadata.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        cfg.takes_magnetic_inputs()


def test_missing_explicit_head_metadata_is_not_spin_blind(tmp_path):
    cfg = HydraGNNConfig(logdir=tmp_path, newhead_ft_config=tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        cfg.takes_magnetic_inputs()


@pytest.mark.parametrize(
    "raw",
    [
        {"backend": "mace", "mace": {"model": "medium"}},
        {"backend": "uma", "model_name": "uma-s-1p1", "family": "mace_mp"},
        {"backend": "hydragnn", "logdir": "/tmp/logdir", "mlp_device": "cpu"},
        {"backend": "hydragnn", "logdir": "/tmp/logdir", "inference_head": "MPTrj"},
        {"backend": "mace", "model": "medium", "ensemble_paths": []},
        {"backend": "orb"},
    ],
    ids=[
        "nested",
        "foreign-field",
        "mlp_device",
        "non-branch-7-head",
        "ensemble_paths",
        "unknown",
    ],
)
def test_only_the_current_flat_fields_are_accepted(raw):
    with pytest.raises(ValidationError):
        parse_mlip_config(raw)


def test_selection_file_requires_an_mlip_block(tmp_path):
    path = tmp_path / "bare.yaml"
    path.write_text(yaml.safe_dump({"backend": "uma", "model_name": "uma-s-1p1"}))
    with pytest.raises(ValueError, match="mlip block"):
        load_mlip_config(path)


@pytest.mark.parametrize("path", SELECTIONS, ids=lambda path: path.stem)
def test_al_config_runs_with_any_selected_model(path, tmp_path, hydragnn_env):
    selected = load_mlip_config(path)
    cfg = ALConfig.from_yaml(_al_yaml(tmp_path), mlip=selected)
    assert cfg.mlip == selected


def test_al_cli_replaces_the_mlip_block(tmp_path):
    selection = ROOT / "examples/mlip/mace-omat-0-medium.yaml"
    result = CliRunner().invoke(
        app,
        ["al", "validate-config", str(_al_yaml(tmp_path)), "--mlip-config", str(selection)],
    )
    assert result.exit_code == 0, result.output
    assert '"backend": "mace"' in result.output
    assert '"model": "medium-omat-0"' in result.output


def test_fine_tuning_recipe_belongs_to_the_mlip_block(tmp_path):
    path = _al_yaml(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["trainer"]["train_script"] = "finetune_hydragnn.py"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="train_script"):
        ALConfig.from_yaml(path, mlip=UMAConfig(device="cpu"))


@pytest.mark.parametrize("path", SELECTIONS, ids=lambda path: path.stem)
def test_selected_model_brings_its_own_fine_tuner(path, tmp_path, hydragnn_env):
    cfg = ALConfig.from_yaml(_al_yaml(tmp_path), mlip=load_mlip_config(path))
    assert (
        cfg.mlip.fine_tuner_module == f"matsim_agents.backends.mlip.training.{cfg.mlip.fine_tuner}"
    )
    assert cfg.mlip.fine_tuner.startswith(f"finetune_{cfg.mlip.backend}")


@pytest.mark.parametrize(
    ("mlip", "supported"),
    [
        (HydraGNNConfig(logdir="/l", device="xpu", fine_tuner="finetune_hydragnn_newhead"), True),
        (UMAConfig(device="xpu"), False),
        (MACEConfig(device="xpu"), False),
    ],
    ids=["hydragnn", "uma", "mace"],
)
def test_training_config_rejects_an_unsupported_device_at_load(tmp_path, mlip, supported):
    references = tmp_path / "references.json"
    references.write_text("{}")
    path = _al_yaml(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["trainer"] = {"enabled": True, "validation_reference_set": str(references)}
    path.write_text(yaml.safe_dump(raw))
    if supported:
        assert ALConfig.from_yaml(path, mlip=mlip).mlip.device == "xpu"
    else:
        with pytest.raises(ValidationError, match="does not support device='xpu'"):
            ALConfig.from_yaml(path, mlip=mlip)


def test_uma_fine_tune_directory_resolves_to_its_inference_checkpoint(tmp_path):
    run = tmp_path / "finetune" / "run-1" / "checkpoints" / "final"
    run.mkdir(parents=True)
    (run / "inference_ckpt.pt").write_bytes(b"weights")
    cfg = UMAConfig(model_name=str(tmp_path / "finetune"))
    assert cfg.local_checkpoint() == run / "inference_ckpt.pt"
    assert cfg.model_files() == [run / "inference_ckpt.pt"]
    assert UMAConfig(model_name="uma-s-1p1").model_files() == []
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no inference_ckpt.pt"):
        UMAConfig(model_name=str(empty)).model_files()


def test_hydragnn_model_files_follow_the_declared_energy_convention(tmp_path):
    logdir = tmp_path / "logdir"
    logdir.mkdir()
    for name in ("config.json", "epoch_7.pk"):
        (logdir / name).write_text(name)
    (logdir / "newhead.json").write_text(json.dumps({"head_index": 7, "charge": 0.0, "spin": 0.0}))
    (logdir / "energy-convention.json").write_text(json.dumps({"checkpoint": "epoch_7.pk"}))
    snapshot = logdir / "training-reference"
    # No snapshot: listed as a path that is not a file, so callers refuse to pin the model.
    assert snapshot in HydraGNNConfig(logdir=logdir).model_files()
    snapshot.mkdir()
    for name in ("energy-convention.json", "elemental-references.json", "formation.extxyz"):
        (snapshot / name).write_text(name)
    files = HydraGNNConfig(logdir=logdir).model_files()
    assert files == sorted(
        [
            *(
                logdir / name
                for name in ("config.json", "energy-convention.json", "epoch_7.pk", "newhead.json")
            ),
            *(snapshot / name for name in ("energy-convention.json", "elemental-references.json")),
            snapshot / "formation.extxyz",
        ]
    )


@pytest.mark.parametrize("path", SELECTIONS, ids=lambda path: path.stem)
def test_reusable_selections_are_complete_for_inference(path, hydragnn_env):
    from matsim_agents.backends.mlip.relaxation import RelaxStructureInput

    request = RelaxStructureInput(structure_path="structure.vasp", mlip=load_mlip_config(path))
    assert request.conditioned_mlip() == request.mlip


def _conditioned_hydragnn(tmp_path):
    return HydraGNNConfig(
        logdir=tmp_path, checkpoint="c.pk", inference_head="OMat24", charge=2.0, spin=1.0
    )


def test_relaxation_uses_the_configured_charge_and_spin(tmp_path, monkeypatch):
    from matsim_agents.backends.mlip import relaxation

    built = []
    monkeypatch.setattr(
        HydraGNNConfig, "build_calculator", lambda self: built.append(self.conditioning())
    )
    request = relaxation.RelaxStructureInput(
        structure_path="s.vasp", mlip=_conditioned_hydragnn(tmp_path)
    )
    relaxation._relaxation_calculator(request)
    override = request.model_copy(update={"charge": -1.0})
    relaxation._relaxation_calculator(override)
    assert built == [(2.0, 1.0), (-1.0, 1.0)]
    assert relaxation.CalculatorCache.key(request) != relaxation.CalculatorCache.key(override)


def test_discovery_relaxations_keep_the_configured_conditioning(tmp_path, monkeypatch):
    import matsim_agents.workflows.exploration.composition as wrapper
    from matsim_agents.science.structures.seed_structures import PhaseCandidate

    candidate = PhaseCandidate(
        formula="Cu", source="random", structure_path=str(tmp_path / "c.vasp")
    )
    monkeypatch.setattr(wrapper, "generate_seed_action", lambda *args, **kwargs: [candidate])
    requests = []

    def relax(args, **kwargs):
        requests.append(args.conditioned_mlip().conditioning())
        raise RuntimeError("stop after the request is built")

    monkeypatch.setattr(wrapper, "relax_with_mlip", relax)
    wrapper.explore_composition(
        "Cu", mlip=_conditioned_hydragnn(tmp_path), output_dir=tmp_path / "out", random_seed=0
    )
    assert requests and set(requests) == {(2.0, 1.0)}


def test_charge_for_a_backend_without_conditioning_is_rejected():
    from matsim_agents.backends.mlip.relaxation import RelaxStructureInput

    assert RelaxStructureInput(structure_path="s", mlip=MACEConfig(), charge=0.0)
    with pytest.raises(ValidationError, match="not conditioned on charge or spin"):
        RelaxStructureInput(structure_path="s", mlip=MACEConfig(), spin=1.0)


def test_malformed_selection_yaml_is_a_usage_error(tmp_path, capsys):
    import argparse

    from matsim_agents.backends.mlip.arguments import add_mlip_arguments, mlip_config_from_args

    path = tmp_path / "broken.yaml"
    path.write_text("mlip: [\n")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_mlip_config(path)

    parser = argparse.ArgumentParser()
    add_mlip_arguments(parser)
    with pytest.raises(SystemExit) as exit_info:
        mlip_config_from_args(parser, parser.parse_args(["--mlip-config", str(path)]))
    assert exit_info.value.code == 2
    assert "--mlip-config" in capsys.readouterr().err

    result = CliRunner().invoke(
        app, ["al", "validate-config", str(_al_yaml(tmp_path)), "--mlip-config", str(path)]
    )
    assert result.exit_code == 2
    assert "invalid YAML" in result.output
