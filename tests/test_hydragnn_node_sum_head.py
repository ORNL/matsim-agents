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

"""Node-sum readout, OMat24 subset extraction and the pretraining-label energy convention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from matsim_agents.backends.mlip.config import HydraGNNConfig
from matsim_agents.backends.mlip.hydragnn_energy import (
    restore_hydragnn_total_energy,
    save_pretraining_label_convention,
)
from matsim_agents.backends.mlip.hydragnn_newhead import (
    newhead_readout,
    rebuild_single_head,
    structure_energies,
)
from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import _frame_conditioning
from matsim_agents.core.energy_conventions import HYDRAGNN_PRETRAINING_LABEL
from matsim_agents.core.hashing import sha256_file

torch = pytest.importorskip("torch")


def test_node_sum_readout_is_extensive_and_graph_readout_is_per_graph():
    batch = torch.tensor([0, 0, 1, 1, 1, 1])
    per_atom = torch.full((6, 1), -2.5)
    energies = structure_energies([per_atom], batch, 2, "node_sum")
    assert energies.tolist() == [-5.0, -10.0]
    per_graph = torch.tensor([[1.0], [4.0]])
    assert structure_energies([per_graph], batch, 2, "graph").tolist() == [1.0, 4.0]


def test_readouts_reject_mismatched_shapes_and_unknown_names():
    batch = torch.tensor([0, 0, 1])
    with pytest.raises(ValueError, match="node readout"):
        structure_energies([torch.zeros(2, 1)], batch, 2, "node_sum")
    with pytest.raises(ValueError, match="graph readout"):
        structure_energies([torch.zeros(3, 1)], batch, 2, "graph")
    with pytest.raises(ValueError, match="energy readout"):
        structure_energies([torch.zeros(2, 1)], batch, 2, "mean")
    with pytest.raises(ValueError, match="does not record 'energy_readout'"):
        newhead_readout({})  # an earlier fine-tuner's file is refused, not read as graph
    assert newhead_readout({"energy_readout": "node_sum"}) == "node_sum"
    with pytest.raises(ValueError):
        newhead_readout({"energy_readout": "mixture"})


@pytest.mark.parametrize("head_index", [0, 6, None])
def test_rebuild_refuses_heads_other_than_branch_7(head_index):
    with pytest.raises(ValueError, match="branch-7"):
        rebuild_single_head(object(), {"head_index": head_index, "energy_readout": "node_sum"})


def test_pretraining_frames_need_one_recorded_conditioning():
    a = Atoms("W2", positions=np.zeros((2, 3)))
    a.info.update(charge=0.0, spin=1.0)
    b = a.copy()
    assert _frame_conditioning([a, b], 0.0, 0.0, per_frame=True) == (0.0, 1.0)
    assert _frame_conditioning([a], 0.0, 0.0, per_frame=False) == (0.0, 0.0)
    b.info["spin"] = 0.0
    with pytest.raises(ValueError, match="one charge/spin"):
        _frame_conditioning([a, b], 0.0, 0.0, per_frame=True)
    c = Atoms("W", positions=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="one charge/spin"):
        _frame_conditioning([a, c], 0.0, 0.0, per_frame=True)


# --------------------------------------------------------------------------- #
# ADIOS subset extraction                                                     #
# --------------------------------------------------------------------------- #

COEFFS = np.zeros(118)
COEFFS[74 - 1] = -10.0  # W
COEFFS[73 - 1] = -9.0  # Ta
COEFFS[8 - 1] = -4.0  # O


def _write_dataset(path, frames):
    adios2 = pytest.importorskip("adios2")

    def ragged(rows):
        counts = np.array([len(r) for r in rows], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        return np.concatenate(rows), counts, offsets

    with adios2.Stream(str(path), "w") as writer:
        writer.begin_step()
        writer.write_attribute("energy_linear_regression_coeff", COEFFS)
        writer.write_attribute("dataset_name", "synthetic")
        per_var = {
            "atomic_numbers": [np.asarray(f["z"], float).reshape(-1, 1) for f in frames],
            "pos": [np.asarray(f["pos"], float) for f in frames],
            "forces": [np.asarray(f["forces"], float) for f in frames],
            "cell": [np.eye(3) * 4.0 for _ in frames],
            "pbc": [np.ones(3) for _ in frames],
            "energy": [np.array([f["label"]]) for f in frames],
            "energy_per_atom": [np.array([f["total"] / len(f["z"])]) for f in frames],
            "graph_attr": [np.array([0.0, 1.0]) for _ in frames],
        }
        for name, rows in per_var.items():
            data, counts, offsets = ragged(rows)
            shape = list(data.shape)
            writer.write(f"trainset/{name}", data, shape, [0] * len(shape), shape)
            for suffix, values in (("variable_count", counts), ("variable_offset", offsets)):
                n = [len(values)]
                writer.write(f"trainset/{name}/{suffix}", values, n, [0], n)
        writer.end_step()


def _frame(symbols, total):
    atoms = Atoms(symbols)
    z = atoms.numbers
    rng = np.random.default_rng(len(z))
    return {
        "z": z,
        "pos": rng.random((len(z), 3)),
        "forces": rng.normal(size=(len(z), 3)),
        "total": total,
        "label": total - COEFFS[z - 1].sum(),
    }


@pytest.fixture
def subset(tmp_path):
    from matsim_agents.backends.mlip.training.hydragnn_adios_subset import extract_subset

    frames = [_frame("W2", -25.0), _frame("WO", -15.0), _frame("TaW3", -44.0), _frame("Ta", -11.5)]
    bp = tmp_path / "synthetic.bp"
    _write_dataset(bp, frames)
    manifest = extract_subset(bp, tmp_path / "subset", elements=["W", "Ta"], splits=["trainset"])
    return frames, manifest


def test_extracts_only_frames_made_of_the_requested_elements(subset):
    from matsim_agents.backends.mlip.training.hydragnn_adios_subset import load_subset_split

    frames, manifest_path = subset
    manifest = json.loads(manifest_path.read_text())
    assert manifest["energy_label"] == HYDRAGNN_PRETRAINING_LABEL
    assert manifest["elements"] == ["Ta", "W"]
    assert manifest["linear_fit_eV_per_atom"] == {"Ta": -9.0, "W": -10.0}
    assert manifest["splits"]["trainset"]["n_frames"] == 3
    atoms, loaded_manifest = load_subset_split(manifest_path.parent / "trainset.extxyz")
    assert loaded_manifest == manifest
    assert [a.get_chemical_formula() for a in atoms] == ["W2", "TaW3", "Ta"]
    assert [a.info["source_index"] for a in atoms] == [0, 2, 3]
    for got, want in zip(atoms, [frames[0], frames[2], frames[3]], strict=True):
        assert got.get_potential_energy() == pytest.approx(want["label"])
        assert got.info["dft_total_energy"] == pytest.approx(want["total"])
        np.testing.assert_allclose(got.get_forces(), want["forces"])
        assert (got.info["charge"], got.info["spin"]) == (0.0, 1.0)


def test_concurrent_jobs_extract_a_shared_subset_once(tmp_path, monkeypatch):
    import threading
    import time

    from matsim_agents.backends.mlip.training import hydragnn_adios_subset as mod

    frames = [_frame("W2", -25.0), _frame("TaW3", -44.0)]
    bp = tmp_path / "synthetic.bp"
    _write_dataset(bp, frames)
    real, calls = mod.extract_subset, []

    def slow_extract(*args, **kwargs):
        calls.append(1)
        time.sleep(0.5)  # the second job arrives while the first is still writing
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "extract_subset", slow_extract)
    out, results, errors = tmp_path / "subset", [], []

    def job():
        try:
            results.append(mod.ensure_subset(bp, out, elements=["W", "Ta"], splits=["trainset"]))
        except Exception as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=job) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len(calls) == 1
    assert results == [out.resolve() / mod.SUBSET_MANIFEST] * 2
    assert not list(out.glob("*.tmp")) and not (out / ".extract.lock").exists()
    mod.load_subset_split(out / "trainset.extxyz")
    with pytest.raises(ValueError, match="different subset"):
        mod.ensure_subset(bp, out, elements=["W"], splits=["trainset"])


def test_label_inconsistent_with_the_linear_fit_is_refused(tmp_path):
    from matsim_agents.backends.mlip.training.hydragnn_adios_subset import extract_subset

    bad = _frame("W2", -25.0)
    bad["label"] += 1.0
    bp = tmp_path / "bad.bp"
    _write_dataset(bp, [bad])
    with pytest.raises(ValueError, match="sum c_Z"):
        extract_subset(bp, tmp_path / "subset", elements=["W"], splits=["trainset"])


@pytest.mark.parametrize("field", ["label", "total", "forces"])
def test_non_finite_source_values_are_refused(tmp_path, field):
    from matsim_agents.backends.mlip.training.hydragnn_adios_subset import extract_subset

    bad = _frame("W2", -25.0)
    if field == "forces":
        bad["forces"] = np.array(bad["forces"], dtype=float)
        bad["forces"][0, 0] = np.nan
    else:
        bad[field] = float("nan")
    bp = tmp_path / "bad.bp"
    _write_dataset(bp, [bad])
    with pytest.raises(ValueError, match="non-finite"):
        extract_subset(bp, tmp_path / "subset", elements=["W"], splits=["trainset"])


def test_tampered_subset_split_is_refused(subset):
    from matsim_agents.backends.mlip.training.hydragnn_adios_subset import load_subset_split

    _, manifest_path = subset
    split = manifest_path.parent / "trainset.extxyz"
    split.write_text(split.read_text() + "\n")
    with pytest.raises(ValueError, match="hash"):
        load_subset_split(split)


# --------------------------------------------------------------------------- #
# Pretraining-label convention                                                #
# --------------------------------------------------------------------------- #


class LabelCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 1.5, "forces": np.zeros((len(atoms), 3))}


def _pretraining_logdir(tmp_path, subset_manifest):
    logdir = tmp_path / "model"
    logdir.mkdir()
    (logdir / "ft_model.pk").write_bytes(b"weights")
    (logdir / "config.json").write_text("{}")
    (logdir / "newhead.json").write_text(
        json.dumps(
            {
                "head_index": 7,
                "energy_readout": "node_sum",
                "energy_convention": HYDRAGNN_PRETRAINING_LABEL,
            }
        )
    )
    save_pretraining_label_convention(logdir, logdir / "ft_model.pk", subset_manifest)
    return logdir


def test_pretraining_label_model_returns_dataset_totals(tmp_path, subset):
    _, manifest_path = subset
    logdir = _pretraining_logdir(tmp_path, manifest_path)
    convention = json.loads((logdir / "energy-convention.json").read_text())
    assert convention["energy_convention"] == HYDRAGNN_PRETRAINING_LABEL
    assert convention["checkpoint_sha256"] == sha256_file(logdir / "ft_model.pk")
    calculator = restore_hydragnn_total_energy(LabelCalculator(), logdir)
    atoms = Atoms("TaW3", positions=np.zeros((4, 3)))
    atoms.calc = calculator
    assert atoms.get_potential_energy() == pytest.approx(1.5 - 9.0 - 3 * 10.0)
    oxide = Atoms("WO", positions=np.zeros((2, 3)))
    oxide.calc = calculator
    with pytest.raises(ValueError, match="coverage"):
        oxide.get_potential_energy()


@pytest.mark.parametrize("target", ["ft_model.pk", "newhead.json", "subset"])
def test_pretraining_label_model_detects_tampering(tmp_path, subset, target):
    _, manifest_path = subset
    logdir = _pretraining_logdir(tmp_path, manifest_path)
    if target == "subset":
        snapshot = logdir / "training-reference" / "subset-manifest.json"
        manifest = json.loads(snapshot.read_text())
        manifest["linear_fit_eV_per_atom"]["W"] = -11.0
        snapshot.write_text(json.dumps(manifest))
    else:
        (logdir / target).write_bytes((logdir / target).read_bytes() + b" ")
    with pytest.raises(ValueError):
        restore_hydragnn_total_energy(LabelCalculator(), logdir)


# --------------------------------------------------------------------------- #
# Activations of a node-sum model                                             #
# --------------------------------------------------------------------------- #


@pytest.fixture
def fake_mlpnode(monkeypatch):
    import sys
    from types import ModuleType

    nn = torch.nn

    class MLPNode(nn.Module):
        def __init__(self, input_dim, output_dim, num_mlp, layers, node_type, activation):
            super().__init__()
            self.activation_function = activation
            self.linear = nn.Linear(input_dim, output_dim)

    base = ModuleType("hydragnn.models.Base")
    base.MLPNode = MLPNode
    monkeypatch.setitem(sys.modules, "hydragnn.models.Base", base)


def _fake_gfm():
    nn = torch.nn
    model = nn.Module()
    model.graph_shared = nn.ModuleDict({"branch-0": nn.Linear(4, 4), "branch-7": nn.Linear(4, 4)})
    model.heads_NN = nn.ModuleList(
        [nn.ModuleDict({"branch-0": nn.Linear(4, 1), "branch-7": nn.Linear(4, 1)})]
    )
    model.num_branches = 2
    model.hidden_dim = 4
    model.var_output = False
    model.activation_function = nn.ReLU()
    model.config_heads = {"graph": [{"type": "branch-0"}, {"type": "branch-7"}]}
    return model


def _node_sum_newhead(head="pretrained", backbone="pretrained"):
    return {
        "head_index": 7,
        "energy_readout": "node_sum",
        "node_head": {"dim_headlayers": [8], "activation": head},
        "backbone_activation": backbone,
        "magnetic_features": None,
    }


@pytest.mark.parametrize(
    ("activations", "head_silu", "backbone_silu"),
    [
        ({"head": "pretrained", "backbone": "pretrained"}, False, False),
        ({"head": "silu", "backbone": "pretrained"}, True, False),
        ({"head": "pretrained", "backbone": "silu"}, False, True),
        ({"head": "silu", "backbone": "silu"}, True, True),
    ],
)
def test_rebuild_applies_the_recorded_activations(
    fake_mlpnode, activations, head_silu, backbone_silu
):
    model = _fake_gfm()
    relu = model.activation_function
    model = rebuild_single_head(model, _node_sum_newhead(**activations))
    head = model.heads_NN[0]["branch-0"]
    assert isinstance(head.activation_function, torch.nn.SiLU) is head_silu
    assert isinstance(model.activation_function, torch.nn.SiLU) is backbone_silu
    if not head_silu:
        # A pretrained head keeps the GFM's own activation even when the backbone changes.
        assert head.activation_function is relu


def test_activation_records_are_validated():
    from matsim_agents.backends.mlip.hydragnn_newhead import newhead_activations

    assert newhead_activations({"energy_readout": "graph"}) == ("pretrained", "pretrained")
    # A node-sum record without its activations predates them and is refused.
    with pytest.raises(ValueError, match="does not record 'node_head'"):
        newhead_activations({"energy_readout": "node_sum"})
    no_head_act = _node_sum_newhead()
    del no_head_act["node_head"]["activation"]
    with pytest.raises(ValueError, match="node_head.activation"):
        newhead_activations(no_head_act)
    no_backbone_act = _node_sum_newhead()
    del no_backbone_act["backbone_activation"]
    with pytest.raises(ValueError, match="does not record 'backbone_activation'"):
        newhead_activations(no_backbone_act)
    with pytest.raises(ValueError, match="node_head.activation"):
        newhead_activations(_node_sum_newhead(head="gelu"))
    with pytest.raises(ValueError, match="backbone_activation"):
        newhead_activations(_node_sum_newhead(backbone="tanh"))
    with pytest.raises(ValueError, match="only to node_sum"):
        newhead_activations({"energy_readout": "graph", "backbone_activation": "silu"})


def test_finetune_refuses_unknown_activation_before_any_work(tmp_path):
    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        finetune_hydragnn_newhead,
    )

    with pytest.raises(ValueError, match="head_activation"):
        finetune_hydragnn_newhead(
            tmp_path / "missing.extxyz",
            tmp_path / "out",
            gfm_logdir=tmp_path,
            seed=0,
            head_activation="gelu",
        )
    assert not (tmp_path / "out").exists()


def _newhead_logdir(tmp_path, **recorded):
    (tmp_path / "newhead.json").write_text(json.dumps({"head_index": 7, **recorded}))
    return tmp_path


def test_unset_conditioning_survives_copies_and_dump_round_trips(tmp_path):
    from matsim_agents.backends.mlip.calculator import _newhead_conditioning
    from matsim_agents.backends.mlip.config import parse_mlip_config

    logdir = _newhead_logdir(tmp_path, charge=0.0, spin=1.0)
    newhead = json.loads((logdir / "newhead.json").read_text())
    cfg = parse_mlip_config({"backend": "hydragnn", "logdir": str(logdir)})
    assert cfg.conditioning() == (0.0, 1.0)
    assert "spin" not in cfg.model_fields_set
    # What a relaxation request, a path resolution and a worker pool do to the config.
    adapted = [
        cfg.with_conditioning(*cfg.conditioning()),
        cfg.with_resolved_paths(tmp_path),
        parse_mlip_config(json.loads(cfg.model_dump_json())),
    ]
    for each in adapted:
        assert _newhead_conditioning(each, newhead) == (0.0, 1.0)


def test_recorded_conditioning_is_adopted_once_a_relative_logdir_resolves(tmp_path, monkeypatch):
    # A YAML file outside the working directory names its logdir relative to itself: the
    # first parse cannot see newhead.json, and path resolution must not freeze the default.
    from matsim_agents.backends.mlip.calculator import _newhead_conditioning
    from matsim_agents.backends.mlip.config import parse_mlip_config

    config_dir = tmp_path / "configs"
    (config_dir / "model").mkdir(parents=True)
    logdir = _newhead_logdir(config_dir / "model", charge=0.0, spin=1.0)
    newhead = json.loads((logdir / "newhead.json").read_text())
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path / "run")
    cfg = parse_mlip_config({"backend": "hydragnn", "logdir": "model"})
    assert cfg.conditioning() == (0.0, 0.0)
    resolved = cfg.with_resolved_paths(config_dir)
    assert resolved.logdir == logdir.resolve()
    assert resolved.conditioning() == (0.0, 1.0)
    assert "spin" not in resolved.model_fields_set
    assert _newhead_conditioning(resolved, newhead) == (0.0, 1.0)
    explicit = parse_mlip_config({"backend": "hydragnn", "logdir": "model", "spin": 0.0})
    with pytest.raises(ValueError, match="trained with spin=1.0"):
        _newhead_conditioning(explicit.with_resolved_paths(config_dir), newhead)


@pytest.mark.parametrize("dropped", ["charge", "spin"])
def test_newhead_without_recorded_conditioning_is_refused(tmp_path, dropped):
    from matsim_agents.backends.mlip.calculator import _newhead_conditioning
    from matsim_agents.backends.mlip.config import parse_mlip_config

    recorded = {"charge": 0.0, "spin": 1.0}
    del recorded[dropped]
    logdir = _newhead_logdir(tmp_path, **recorded)
    with pytest.raises(ValueError, match=f"does not record '{dropped}'"):
        parse_mlip_config({"backend": "hydragnn", "logdir": str(logdir)})
    explicit = parse_mlip_config(
        {"backend": "hydragnn", "logdir": str(logdir), "charge": 0.0, "spin": 1.0}
    )
    with pytest.raises(ValueError, match=f"does not record '{dropped}'"):
        _newhead_conditioning(explicit, json.loads((logdir / "newhead.json").read_text()))


def test_newhead_field_refuses_an_unrecorded_neighbour_cap():
    from matsim_agents.backends.mlip.hydragnn_newhead import newhead_field

    assert newhead_field({"max_neighbours": 20}, "max_neighbours") == 20
    with pytest.raises(ValueError, match="does not record 'max_neighbours'"):
        newhead_field({"head_index": 7}, "max_neighbours")


def test_explicit_conflicting_conditioning_is_still_refused(tmp_path):
    from matsim_agents.backends.mlip.calculator import _newhead_conditioning
    from matsim_agents.backends.mlip.config import parse_mlip_config

    logdir = _newhead_logdir(tmp_path, charge=0.0, spin=1.0)
    newhead = json.loads((logdir / "newhead.json").read_text())
    cfg = parse_mlip_config({"backend": "hydragnn", "logdir": str(logdir), "spin": 0.0})
    with pytest.raises(ValueError, match="trained with spin=1.0"):
        _newhead_conditioning(cfg, newhead)
    with pytest.raises(ValueError, match="trained with spin=1.0"):
        _newhead_conditioning(parse_mlip_config(json.loads(cfg.model_dump_json())), newhead)


def test_pretrained_logdir_keeps_the_default_conditioning(tmp_path):
    from matsim_agents.backends.mlip.config import parse_mlip_config

    cfg = parse_mlip_config({"backend": "hydragnn", "logdir": str(tmp_path)})
    assert cfg.conditioning() == (0.0, 0.0)


def test_extensivity_gate_refuses_non_finite_forces():
    import importlib.util

    path = Path(__file__).parents[1] / "scripts/diagnostics/hydragnn_extensivity_gate.py"
    spec = importlib.util.spec_from_file_location("hydragnn_extensivity_gate", path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)

    class NaNAfterFirst(Calculator):
        implemented_properties = ["energy", "forces"]
        calls = 0

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            NaNAfterFirst.calls += 1
            forces = np.zeros((len(atoms), 3))
            if NaNAfterFirst.calls > 1:
                forces[0, 0] = np.nan
            self.results = {"energy": -len(atoms), "forces": forces}

    with pytest.raises(ValueError, match="non-finite"):
        gate._lattice_series(NaNAfterFirst(), "W", "bcc", 3.165)


@pytest.mark.parametrize("content", ["not json", "[7]"])
def test_unreadable_newhead_is_refused_naming_the_file(tmp_path, content):
    (tmp_path / "newhead.json").write_text(content)
    with pytest.raises(ValueError, match="newhead.json"):
        HydraGNNConfig(logdir=tmp_path)


def test_unreadable_logdir_does_not_fail_config_parsing(tmp_path, monkeypatch):
    def denied(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "is_file", denied)
    cfg = HydraGNNConfig(logdir=tmp_path)
    assert (cfg.charge, cfg.spin) == (0.0, 0.0)


class _ConditionedGFM(torch.nn.Module):
    """The lazy FiLM conditioner exactly as HydraGNN's ``Base`` builds it."""

    def __init__(self):
        super().__init__()
        self.hidden_dim = 4
        self.activation_function = torch.nn.ReLU()
        self.graph_conditioner = None
        self.conv = torch.nn.Linear(4, 4)

    def _ensure_graph_conditioner(self, graph_attr_dim, device):
        if self.graph_conditioner is None:
            hidden = max(self.hidden_dim, graph_attr_dim)
            self.graph_conditioner = torch.nn.Sequential(
                torch.nn.Linear(graph_attr_dim, hidden),
                self.activation_function,
                torch.nn.Linear(hidden, 2 * self.hidden_dim),
            )

    def forward(self, x, graph_attr):
        self._ensure_graph_conditioner(graph_attr.shape[-1], x.device)
        scale, shift = self.graph_conditioner(graph_attr).split(self.hidden_dim, dim=-1)
        return self.activation_function((1 + torch.tanh(scale)) * self.conv(x) + shift)


def test_silu_backbone_round_trip_keeps_the_pretrained_conditioner_activation():
    from matsim_agents.backends.mlip.hydragnn_checkpoint import load_hydragnn_state_dict
    from matsim_agents.backends.mlip.hydragnn_newhead import set_backbone_activation

    torch.manual_seed(0)
    x, graph_attr = torch.randn(3, 4), torch.tensor([[-1.0, 0.5], [0.3, -2.0], [1.0, 1.0]])
    gfm = _ConditionedGFM()
    gfm(x, graph_attr)  # the GFM checkpoint carries a conditioner
    gfm_state = gfm.state_dict()

    # Fresh fine-tune: load the GFM (conditioner built now), then swap the backbone.
    trained = _ConditionedGFM()
    load_hydragnn_state_dict(trained, gfm_state)
    trained = set_backbone_activation(trained, "silu")
    expected = trained(x, graph_attr)

    # Inference / resume: swap first, then load the fine-tuned checkpoint.
    for state in (trained.state_dict(), gfm_state):
        rebuilt = set_backbone_activation(_ConditionedGFM(), "silu")
        load_hydragnn_state_dict(rebuilt, state)
        assert isinstance(rebuilt.graph_conditioner[1], torch.nn.ReLU)
        assert isinstance(rebuilt.activation_function, torch.nn.SiLU)
    torch.testing.assert_close(rebuilt(x, graph_attr), expected)

    # A conditioner first built in a forward pass after the swap also keeps ReLU.
    lazy = set_backbone_activation(_ConditionedGFM(), "silu")
    lazy(x, graph_attr)
    assert isinstance(lazy.graph_conditioner[1], torch.nn.ReLU)
    # Swapping twice does not stack the wrapper.
    assert set_backbone_activation(lazy, "silu")._ensure_graph_conditioner.builder.__self__ is lazy
