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

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
from typer.main import get_command

from matsim_agents.agents.interactive_chat import DiscoveryChatConfig
from matsim_agents.backends.mlip import hydragnn_checkpoint, hydragnn_newhead
from matsim_agents.backends.mlip.calculator import build_hydragnn_calculator
from matsim_agents.backends.mlip.config import (
    HYDRAGNN_DATASET_HEADS,
    HydraGNNConfig,
    resolve_hydragnn_inference_head,
)
from matsim_agents.backends.mlip.relaxation import RelaxStructureInput
from matsim_agents.cli import app
from matsim_agents.cli.options import load_mlip_option

EXPECTED_HEADS = (
    "Alexandria",
    "ANI1x",
    "MPTrj",
    "OC2020",
    "OC2022",
    "OC25",
    "ODAC23",
    "OMat24",
    "OMol25",
    "OMol25-neutral",
    "OMol25-non-neutral",
    "OPoly2026",
    "Nabla2DFT",
    "QCML",
    "QM7X",
    "transition1x",
)


def test_hydragnn_dataset_head_mapping_matches_training_order():
    assert HYDRAGNN_DATASET_HEADS == EXPECTED_HEADS
    assert EXPECTED_HEADS[7] == "OMat24"
    assert resolve_hydragnn_inference_head("omat24") == 7
    assert resolve_hydragnn_inference_head("branch-7") == 7
    for name in EXPECTED_HEADS:
        if name != "OMat24":
            with pytest.raises(ValueError, match="only branch-7"):
                resolve_hydragnn_inference_head(name)


@pytest.mark.parametrize("value", [-1, 16, "branch-16", "unknown-dataset"])
def test_hydragnn_dataset_head_rejects_invalid_selection(value):
    with pytest.raises(ValueError):
        resolve_hydragnn_inference_head(value)


def test_branch_7_does_not_use_a_branch_weight_mlp(tmp_path):
    logdir = tmp_path / "model"
    logdir.mkdir()
    (logdir / "config.json").write_text("{}", encoding="utf-8")

    config = HydraGNNConfig(logdir=logdir, inference_head="OMat24")
    request = RelaxStructureInput(
        structure_path="structure.extxyz",
        mlip={"backend": "hydragnn", "logdir": str(logdir), "inference_head": "OMat24"},
    )
    chat = DiscoveryChatConfig(mlip=config)

    assert resolve_hydragnn_inference_head(config.inference_head) == 7
    assert request.mlip.inference_head == "OMat24"
    assert chat.mlip.inference_head == "OMat24"


@pytest.mark.parametrize("declared", [False, True])
def test_public_relaxation_inputs_accept_bundled_declared_checkpoint(
    tmp_path, monkeypatch, declared
):
    from matsim_agents.agents.roles import executor
    from matsim_agents.agents.state import MatSimState, TaskSpec

    logdir = tmp_path / "model"
    logdir.mkdir()
    if declared:
        (logdir / "energy-convention.json").write_text("{}")
    monkeypatch.delenv("MATSIM_MLIP_CONFIG", raising=False)
    mlip = {"backend": "hydragnn", "logdir": str(logdir)}
    captured = []

    def run(args):
        captured.append(args)
        return SimpleNamespace(
            structure_path=args.structure_path,
            final_energy_eV=-1,
            final_max_force_eV_per_A=0,
            num_steps=1,
        )

    monkeypatch.setattr(executor, "relax_with_mlip", run)
    state = MatSimState(pending_tasks=[TaskSpec(structure_path="structure.extxyz")])
    chat = DiscoveryChatConfig(mlip=mlip)
    request = RelaxStructureInput(structure_path="structure.extxyz", mlip=mlip)
    result = executor.executor_node(state, {"configurable": {"mlip": mlip}})
    assert chat.mlip.inference_head == "OMat24"
    assert request.mlip.inference_head == "OMat24"
    assert captured[0].mlip.inference_head == "OMat24"
    assert len(result["results"]) == 1


@pytest.mark.parametrize("metadata_name", ["routing.json", "newhead.json", None])
def test_unmarked_relaxation_rejects_fitted_offsets_before_loading(
    tmp_path, monkeypatch, metadata_name, unverified_hydragnn_source
):
    import matsim_agents.backends.mlip.relaxation as relaxation

    logdir = tmp_path / "model"
    logdir.mkdir()
    (logdir / "config.json").write_text("{}")
    if metadata_name is not None:
        metadata = {"reference_energies": {"Si": -1}}
        if metadata_name == "newhead.json":  # a newhead.json always records the conditioning
            metadata.update({"head_index": 7, "charge": 0.0, "spin": 0.0})
        (logdir / metadata_name).write_text(json.dumps(metadata))
    inference = ModuleType("inference_random_structures")
    loaded = []

    def load(*args):
        loaded.append(args)
        raise RuntimeError("foundation loader reached")

    inference.load_config_and_model = load
    inference.find_checkpoint = lambda logdir, checkpoint: checkpoint
    monkeypatch.setitem(sys.modules, "inference_random_structures", inference)
    request = RelaxStructureInput(
        structure_path=str(tmp_path / "structure.extxyz"),
        output_dir=str(tmp_path / "output"),
        mlip={"backend": "hydragnn", "logdir": str(logdir)},
    )

    if metadata_name is None:
        with pytest.raises(RuntimeError, match="foundation loader reached"):
            relaxation.relax_with_mlip(request)
        assert len(loaded) == 1
    elif metadata_name == "routing.json":
        with pytest.raises(ValueError, match="BranchWeightMLP HydraGNN checkpoints are forbidden"):
            relaxation.relax_with_mlip(request)
        assert not loaded
    else:
        with pytest.raises(ValueError, match="lacks verified energy convention"):
            relaxation.relax_with_mlip(request)
        assert not loaded


@pytest.mark.parametrize("inference_head", ["OMat24", "branch-7"])
def test_builder_loads_branch_7(tmp_path, monkeypatch, inference_head, unverified_hydragnn_source):
    import matsim_agents.backends.mlip.calculator as calculator

    logdir = tmp_path / "model"
    logdir.mkdir()
    (logdir / "config.json").write_text("{}", encoding="utf-8")
    inference = ModuleType("inference_random_structures")
    autocast_ctx = nullcontext()
    inference.load_config_and_model = lambda *args: (
        SimpleNamespace(num_branches=16),
        {"NeuralNetwork": {"Architecture": {"radius": 6.0, "max_neighbours": 24}}},
        "cuda",
        autocast_ctx,
        "float64",
    )
    inference.find_checkpoint = lambda logdir, checkpoint: f"{logdir}/{checkpoint}"
    monkeypatch.setitem(sys.modules, "inference_random_structures", inference)
    monkeypatch.setitem(sys.modules, "torch", None)
    restored = []

    def restore(model, path, *, device):
        restored.append((path, device))
        model._hydragnn_checkpoint_load_report = {"missing_tensor_count": 0}

    monkeypatch.setattr(hydragnn_checkpoint, "restore_hydragnn_checkpoint", restore)
    pruned = []

    def prune(model):
        pruned.append(model.num_branches)
        model.num_branches = 1
        return model

    monkeypatch.setattr(hydragnn_newhead, "keep_only_branch_7", prune)
    captured = {}

    def single_builder(model, **kwargs):
        assert model.num_branches == 1
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(calculator, "_build_single_head_calculator", single_builder)
    monkeypatch.setattr(
        "matsim_agents.backends.mlip.hydragnn_energy.restore_hydragnn_total_energy",
        lambda c, *a: c,
    )

    result = build_hydragnn_calculator(HydraGNNConfig(logdir=logdir, inference_head=inference_head))

    assert result.inference_head_index == 7
    assert pruned == [16]
    assert restored and restored[0][1] == "cuda"
    assert captured["radius"] == 6.0
    assert captured["max_neighbours"] == 24
    assert captured["autocast_ctx"] is autocast_ctx


def test_single_head_calculator_exposes_model_for_mc_dropout():
    import matsim_agents.backends.mlip.calculator as calculator

    model = SimpleNamespace(num_branches=1)

    result = calculator._build_single_head_calculator(
        model,
        autocast_ctx=nullcontext(),
        radius=6.0,
        max_neighbours=24,
        param_dtype="float64",
        device="cuda",
        charge=0,
        spin=0,
    )

    assert result.model is model


def test_single_head_calculator_rejects_unpruned_model():
    import matsim_agents.backends.mlip.calculator as calculator

    with pytest.raises(ValueError, match="prune it to branch-7"):
        calculator._build_single_head_calculator(
            SimpleNamespace(num_branches=16),
            radius=6.0,
            max_neighbours=24,
            param_dtype="float64",
            device="cpu",
            charge=0,
            spin=0,
        )


@pytest.mark.parametrize("precision", ["fp32", "fp64", "bf16"])
def test_single_head_calculator_preserves_precision_context(monkeypatch, precision):
    import torch
    from ase import Atoms

    import matsim_agents.backends.mlip.calculator as calculator
    import matsim_agents.backends.mlip.relaxation as relaxation

    dtype = torch.float64 if precision == "fp64" else torch.float32
    autocast_ctx = (
        torch.autocast("cpu", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    )
    calls = []

    class Graph(SimpleNamespace):
        def to(self, _device):
            return self

    def graph(atoms, *_args, magmom):
        assert magmom is None  # a non-magnetic model gets no moments
        return Graph(
            pos=torch.tensor(atoms.positions, dtype=dtype),
            cell=None,
            x=torch.ones((len(atoms), 1), dtype=dtype),
        )

    def model(data):
        assert torch.is_autocast_enabled("cpu") == (precision == "bf16")
        assert not hasattr(data, "dataset_name")
        output = data.pos @ torch.eye(3, dtype=dtype)
        calls.append(output.dtype)
        return [output.sum().reshape(1, 1)]

    original_grad = torch.autograd.grad

    def grad(*args, **kwargs):
        assert torch.is_autocast_enabled("cpu") == (precision == "bf16")
        return original_grad(*args, **kwargs)

    monkeypatch.setattr(relaxation, "atoms_to_graph", graph)
    monkeypatch.setattr(torch.autograd, "grad", grad)
    calc = calculator._build_single_head_calculator(
        model,
        autocast_ctx=autocast_ctx,
        radius=6.0,
        max_neighbours=24,
        param_dtype=dtype,
        device="cpu",
        charge=0,
        spin=0,
    )
    atoms = Atoms("H", positions=[[1, 2, 3]], calculator=calc)
    for expected_energy in (6.0, 9.0):
        assert atoms.get_potential_energy() == pytest.approx(expected_energy)
        assert atoms.get_forces().tolist() == [[-1.0, -1.0, -1.0]]
        atoms.translate([1, 1, 1])
    assert calls == [torch.bfloat16 if precision == "bf16" else dtype] * 2


def test_hydragnn_head_selector_is_exposed_by_public_commands(tmp_path):
    root_command = get_command(app)

    for command_name in ("run", "chat"):
        command = root_command.commands[command_name]
        option_names = {
            option for parameter in command.params for option in getattr(parameter, "opts", ())
        }
        assert "--mlip-config" in option_names

    logdir = tmp_path / "model"
    logdir.mkdir()
    config_file = tmp_path / "mlip.yaml"
    config_file.write_text(
        "mlip:\n  backend: hydragnn\n  logdir: model\n  inference_head: OMat24\n",
        encoding="utf-8",
    )
    selected = load_mlip_option(config_file)
    assert isinstance(selected, HydraGNNConfig)
    assert selected.logdir == logdir.resolve()
    assert resolve_hydragnn_inference_head(selected.inference_head) == 7
