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

"""Magnetic-moment node inputs: symmetry, identity at installation, and records."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from matsim_agents.backends.mlip.hydragnn_magnetic import (
    check_element_moments,
    check_magnetic_spec,
    check_training_moments,
    install_magnetic_conditioning,
    invariant_features,
    labelled_moments,
    magnetic_spec,
    moment_vectors,
    requested_moments,
)
from tests.helpers_graph import fake_graph_builder

torch = pytest.importorskip("torch")
neighborlist = pytest.importorskip("ase.neighborlist")

SPEC = magnetic_spec(
    num_radial=4, cutoff=4.0, hidden_dim=16, moment_scale=2.0, magnetizable_elements=["Fe"]
)
RADIUS = 5.0


def _crystal(seed=0):
    rng = np.random.default_rng(seed)
    a = 2.9
    base = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0]]) * a
    atoms = Atoms("Fe4", positions=base + rng.normal(scale=0.05, size=base.shape), cell=[a] * 3)
    atoms.pbc = True
    return atoms, rng.normal(size=(4, 3)) * 2.0


def _graph(atoms, moments, cutoff=RADIUS):
    i, j, shift = neighborlist.neighbor_list("ijS", atoms, cutoff)
    shifts = shift @ atoms.cell.array
    return {
        "magmom": torch.tensor(moment_vectors(moments), dtype=torch.float64),
        "pos": torch.tensor(atoms.positions, dtype=torch.float64),
        "edge_index": torch.tensor(np.stack([i, j]), dtype=torch.long),
        "edge_shifts": torch.tensor(shifts, dtype=torch.float64),
    }


def _features(atoms, moments, spec=SPEC):
    g = _graph(atoms, moments)
    return invariant_features(g["magmom"], g["pos"], g["edge_index"], g["edge_shifts"], spec)


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def test_features_are_invariant_to_joint_and_spin_only_rotations_and_time_reversal():
    atoms, m = _crystal()
    ref = _features(atoms, m)
    rot = _rotation(1)
    turned = atoms.copy()
    turned.set_cell(atoms.cell.array @ rot.T, scale_atoms=False)
    turned.positions = atoms.positions @ rot.T
    torch.testing.assert_close(_features(turned, m @ rot.T), ref)  # lattice + spins
    torch.testing.assert_close(_features(atoms, m @ _rotation(2).T), ref)  # spins only
    torch.testing.assert_close(_features(atoms, -m), ref)  # time reversal


def test_features_follow_permutation_and_ignore_periodic_translation():
    atoms, m = _crystal()
    ref = _features(atoms, m)
    order = [2, 0, 3, 1]
    torch.testing.assert_close(_features(atoms[order], m[order]), ref[order])
    moved = atoms.copy()
    moved.positions[1] += atoms.cell.array[0] - atoms.cell.array[2]
    moved.positions += np.array([0.3, -1.1, 0.7])
    torch.testing.assert_close(_features(moved, m), ref)


def test_ferromagnetic_and_antiferromagnetic_orders_differ():
    atoms, _ = _crystal()
    up = np.array([2.0, 2.0, 2.0, 2.0])
    afm = np.array([2.0, -2.0, 2.0, -2.0])
    fm_f, afm_f = _features(atoms, up), _features(atoms, afm)
    torch.testing.assert_close(fm_f[:, 0], afm_f[:, 0])  # same |m|
    assert not torch.allclose(fm_f[:, 1:], afm_f[:, 1:])
    # Collinear moments are vectors on z.
    torch.testing.assert_close(_features(atoms, up), _features(atoms, np.c_[0 * up, 0 * up, up]))


def test_features_vanish_smoothly_at_the_cutoff():
    def pair(r):
        atoms = Atoms("Fe2", positions=[[0, 0, 0], [r, 0, 0]], cell=[30.0] * 3, pbc=True)
        pos = torch.tensor(atoms.positions, dtype=torch.float64, requires_grad=True)
        g = _graph(atoms, [[0, 0, 2.0], [0, 0, 2.0]])
        f = invariant_features(g["magmom"], pos, g["edge_index"], g["edge_shifts"], SPEC)
        (grad,) = torch.autograd.grad(f[:, 1:].sum(), pos)
        return f[:, 1:].detach(), grad

    inside, g_in = pair(SPEC["cutoff"] - 1e-4)
    outside, g_out = pair(SPEC["cutoff"] + 1e-4)
    assert inside.abs().max() < 1e-6 and outside.abs().max() == 0
    assert g_in.abs().max() < 1e-3 and g_out.abs().max() == 0
    near, _ = pair(SPEC["cutoff"] - 1.0)
    assert near.abs().max() > 1e-3


# --------------------------------------------------------------------------- #
# Installation on a model with the pinned Base.forward loop                   #
# --------------------------------------------------------------------------- #


class _FakeBackbone(torch.nn.Module):
    """``_embedding`` -> per layer: conv, ``_apply_graph_conditioning``, activation."""

    def __init__(self, hidden=8, layers=2):
        super().__init__()
        self.hidden_dim = hidden
        self.embed = torch.nn.Linear(1, hidden)
        self.graph_convs = torch.nn.ModuleList(
            torch.nn.Linear(hidden, hidden) for _ in range(layers)
        )
        self.feature_layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(layers))
        self.out = torch.nn.Linear(hidden, 1)

    def _embedding(self, data):
        r = torch.linalg.norm(
            data.pos[data.edge_index[1]] - data.pos[data.edge_index[0]] + data.edge_shifts, dim=-1
        )
        rho = torch.zeros(data.pos.shape[0], dtype=r.dtype).index_add(0, data.edge_index[1], 1 / r)
        return self.embed(rho.unsqueeze(-1)), None, {}

    def _apply_graph_conditioning(self, inv_node_feat, batch, data):
        return inv_node_feat

    def forward(self, data):
        h, _, _ = self._embedding(data)
        for conv, feat_layer in zip(self.graph_convs, self.feature_layers, strict=True):
            h = conv(h)
            h = self._apply_graph_conditioning(h, None, data)
            h = torch.nn.functional.silu(feat_layer(h))
        return self.out(h).sum()


class _Data:
    def __init__(self, atoms, moments):
        for key, value in _graph(atoms, moments).items():
            setattr(self, key, value)
        self.pos.requires_grad_(True)


def _model(seed=0):
    torch.manual_seed(seed)
    return _FakeBackbone().double()


def _perturb(module):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(torch.randn_like(p) * 0.5)


def test_installed_model_starts_as_the_pretrained_model():
    atoms, m = _crystal()
    plain, magnetic = _model(), install_magnetic_conditioning(_model(), SPEC, radius=RADIUS)
    torch.testing.assert_close(magnetic(_Data(atoms, m)), plain(_Data(atoms, m)))


def test_zero_moments_keep_the_pretrained_output_after_training():
    atoms, m = _crystal()
    plain, magnetic = _model(), install_magnetic_conditioning(_model(), SPEC, radius=RADIUS)
    _perturb(magnetic.magnetic_conditioning)
    torch.testing.assert_close(magnetic(_Data(atoms, 0 * m)), plain(_Data(atoms, 0 * m)))
    assert not torch.allclose(magnetic(_Data(atoms, m)), plain(_Data(atoms, m)))


def test_trained_energy_and_forces_respect_the_spin_symmetries():
    atoms, m = _crystal()
    model = install_magnetic_conditioning(_model(), SPEC, radius=RADIUS)
    _perturb(model.magnetic_conditioning)

    def energy_forces(a, moments):
        data = _Data(a, moments)
        e = model(data)
        return e.detach(), -torch.autograd.grad(e, data.pos)[0]

    e0, f0 = energy_forces(atoms, m)
    for moments in (-m, m @ _rotation(3).T):
        e, f = energy_forces(atoms, moments)
        torch.testing.assert_close(e, e0)
        torch.testing.assert_close(f, f0)
    rot = _rotation(4)
    turned = atoms.copy()
    turned.set_cell(atoms.cell.array @ rot.T, scale_atoms=False)
    turned.positions = atoms.positions @ rot.T
    e, f = energy_forces(turned, m @ rot.T)
    torch.testing.assert_close(e, e0)
    torch.testing.assert_close(f, f0 @ torch.tensor(rot.T))
    # The moment term reaches the forces.
    plain = _model()
    data = _Data(atoms, m)
    plain_f = -torch.autograd.grad(plain(data), data.pos)[0]
    assert not torch.allclose(f0, plain_f)


def test_magnetic_parameters_train_with_a_frozen_backbone_and_round_trip():
    atoms, m = _crystal()
    model = _model()
    for p in model.parameters():
        p.requires_grad_(False)
    model = install_magnetic_conditioning(model, SPEC, radius=RADIUS)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("magnetic_conditioning.") for n in trainable)
    _perturb(model.magnetic_conditioning)
    rebuilt = install_magnetic_conditioning(_model(seed=1), SPEC, radius=RADIUS)
    rebuilt.load_state_dict(model.state_dict())
    torch.testing.assert_close(rebuilt(_Data(atoms, m)), model(_Data(atoms, m)))


def test_installation_is_checked():
    assert (
        install_magnetic_conditioning(_model(), None, radius=RADIUS).__dict__.get("_embedding")
        is None
    )
    with pytest.raises(ValueError, match="exceeds the graph radius"):
        install_magnetic_conditioning(_model(), SPEC, radius=3.0)
    model = install_magnetic_conditioning(_model(), SPEC, radius=RADIUS)
    with pytest.raises(ValueError, match="already installed"):
        install_magnetic_conditioning(model, SPEC, radius=RADIUS)
    atoms, m = _crystal()
    data = _Data(atoms, m)
    del data.magmom
    with pytest.raises(ValueError, match="needs data.magmom"):
        model(data)


def test_spec_records_are_validated():
    assert check_magnetic_spec(None) is None
    assert check_magnetic_spec(dict(SPEC)) == SPEC
    with pytest.raises(ValueError, match="exactly"):
        check_magnetic_spec({k: v for k, v in SPEC.items() if k != "moment_scale"})
    base = {"cutoff": 4.0, "hidden_dim": 8, "magnetizable_elements": ["Fe"]}
    with pytest.raises(ValueError, match="positive"):
        magnetic_spec(num_radial=0, moment_scale=1.0, **base)
    with pytest.raises(ValueError, match="positive"):
        magnetic_spec(num_radial=2, moment_scale=0.0, **base)
    with pytest.raises(ValueError, match="unknown element"):
        magnetic_spec(2, 4.0, 8, 1.0, ["Xx"])
    with pytest.raises(ValueError, match="list of element symbols"):
        magnetic_spec(2, 4.0, 8, 1.0, "Fe")
    assert magnetic_spec(2, 4.0, 8, 1.0, ["Fe", "Cr", "Fe"])["magnetizable_elements"] == [
        "Cr",
        "Fe",
    ]


def test_moments_follow_site_then_element_map_then_zero_or_refusal():
    spec = magnetic_spec(2, 4.0, 8, 1.0, ["Cr"])
    cr_w = Atoms("CrW", positions=[[0, 0, 0], [2, 0, 0]])
    only_w = Atoms("W2", positions=[[0, 0, 0], [2, 0, 0]])
    # No magnetizable element: zeros, with no moments requested.
    np.testing.assert_array_equal(requested_moments(only_w, spec), np.zeros((2, 3)))
    # A magnetizable element with neither source is refused.
    with pytest.raises(ValueError, match="mlip.magnetic_moments"):
        requested_moments(cr_w, spec)
    # The per-element map fills every site; others get 0.
    got = requested_moments(cr_w, spec, {"Cr": 2.5})
    np.testing.assert_allclose(got[:, 2], [2.5, 0.0])
    with pytest.raises(ValueError, match="no moment for magnetizable"):
        requested_moments(cr_w, spec, {})
    # Per-site moments win over the map.
    cr_w.set_initial_magnetic_moments([-1.0, 0.0])
    np.testing.assert_allclose(requested_moments(cr_w, spec, {"Cr": 2.5})[:, 2], [-1.0, 0.0])


def test_element_moment_map_is_checked_against_the_model():
    spec = magnetic_spec(2, 4.0, 8, 1.0, ["Cr", "Fe"])
    assert check_element_moments(None, spec) is None
    assert check_element_moments(None, None) is None
    assert check_element_moments({"Fe": 2}, spec) == {"Fe": 2.0}
    with pytest.raises(ValueError, match="no magnetic inputs"):
        check_element_moments({"Fe": 2.0}, None)
    with pytest.raises(ValueError, match="not treat as magnetizable"):
        check_element_moments({"W": 1.0}, spec)
    with pytest.raises(ValueError, match="finite"):
        check_element_moments({"Fe": float("nan")}, spec)
    with pytest.raises(ValueError, match="unknown element"):
        check_element_moments({"Zz": 1.0}, spec)


def test_training_frames_refuse_large_moments_on_undeclared_elements():
    spec = magnetic_spec(2, 4.0, 8, 1.0, ["Cr"])

    def frame(moments):
        atoms = Atoms("CrW", positions=[[0, 0, 0], [2, 0, 0]])
        atoms.calc = SinglePointCalculator(atoms, energy=0.0, magmoms=moments)
        return atoms

    check_training_moments([frame([2.0, 0.1]), frame([0.0, 0.0])], spec, 0.5)
    with pytest.raises(ValueError, match=r"outside magnetizable_elements=\['Cr'\]"):
        check_training_moments([frame([2.0, 0.9])], spec, 0.5)
    check_training_moments([frame([2.0, 0.9])], spec, 1.0)
    with pytest.raises(ValueError, match="induced moment tolerance"):
        check_training_moments([frame([2.0, 0.1])], spec, -1.0)


def test_moments_must_be_given_explicitly():
    atoms, m = _crystal()
    with pytest.raises(ValueError, match="set_initial_magnetic_moments"):
        requested_moments(atoms, SPEC)
    atoms.set_initial_magnetic_moments(m[:, 2])
    np.testing.assert_allclose(requested_moments(atoms, SPEC)[:, 2], m[:, 2])
    with pytest.raises(ValueError, match="DFT moments"):
        labelled_moments(atoms)  # initial moments are not labels
    atoms.calc = SinglePointCalculator(atoms, energy=0.0, magmoms=m[:, 2])
    np.testing.assert_allclose(labelled_moments(atoms)[:, 2], m[:, 2])
    with pytest.raises(ValueError, match="shape"):
        moment_vectors(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="finite"):
        moment_vectors([np.nan])


def test_bad_site_moments_raise_the_task_stopping_error():
    from matsim_agents.core.site_moments import MagneticMomentsError

    atoms, m = _crystal()
    atoms.set_initial_magnetic_moments(np.full(len(atoms), np.nan))
    with pytest.raises(MagneticMomentsError, match="finite"):
        requested_moments(atoms, SPEC)


def test_model_identifier_separates_magnetic_states():
    from matsim_agents.backends.mlip.config import HydraGNNConfig

    plain = HydraGNNConfig(logdir="/l")
    up = HydraGNNConfig(logdir="/l", magnetic_moments={"Fe": 2.2})
    down = HydraGNNConfig(logdir="/l", magnetic_moments={"Fe": -2.2})
    assert len({plain.model_identifier(), up.model_identifier(), down.model_identifier()}) == 3
    assert "magnetic_moments" not in plain.model_identifier()


# --------------------------------------------------------------------------- #
# newhead.json record, rebuild, training graphs                               #
# --------------------------------------------------------------------------- #


def test_newhead_must_record_magnetic_features():
    from matsim_agents.backends.mlip.hydragnn_newhead import newhead_magnetic

    with pytest.raises(ValueError, match="does not record 'magnetic_features'"):
        newhead_magnetic({"energy_readout": "graph"})
    assert newhead_magnetic({"magnetic_features": None}) is None
    assert newhead_magnetic({"magnetic_features": dict(SPEC)}) == SPEC


def test_rebuild_installs_the_recorded_magnetic_inputs(monkeypatch):
    import matsim_agents.backends.mlip.hydragnn_newhead as surgery

    trained = install_magnetic_conditioning(_model(), SPEC, radius=RADIUS)
    _perturb(trained.magnetic_conditioning)
    monkeypatch.setattr(surgery, "apply_newhead_surgery", lambda m, *a, **kw: m)
    newhead = {
        "head_index": 7,
        "energy_readout": "graph",
        "ft_config": {},
        "radius": RADIUS,
        "magnetic_features": dict(SPEC),
    }
    rebuilt = surgery.rebuild_single_head(_model(seed=1), newhead)
    rebuilt.load_state_dict(trained.state_dict())
    atoms, m = _crystal()
    torch.testing.assert_close(rebuilt(_Data(atoms, m)), trained(_Data(atoms, m)))
    plain = surgery.rebuild_single_head(_model(), {**newhead, "magnetic_features": None})
    assert not hasattr(plain, "magnetic_conditioning")
    with pytest.raises(ValueError, match="exceeds the graph radius"):
        surgery.rebuild_single_head(_model(), {**newhead, "radius": 3.0})


def test_training_graphs_carry_the_dft_moments():
    pytest.importorskip("torch_geometric")
    from matsim_agents.backends.mlip.training.hydragnn_data import _atoms_to_data

    atoms, m = _crystal()
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((4, 3)), magmoms=m)
    data = _atoms_to_data(atoms, lambda d: d, torch.float64, 0.0, 0.0, magnetic=True)
    np.testing.assert_allclose(data.magmom.numpy(), m)
    assert not hasattr(_atoms_to_data(atoms, lambda d: d, torch.float64, 0.0, 0.0), "magmom")
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((4, 3)))
    with pytest.raises(ValueError, match="DFT moments"):
        _atoms_to_data(atoms, lambda d: d, torch.float64, 0.0, 0.0, magnetic=True)


def test_finetune_refuses_magnetic_features_on_pretraining_labels_before_any_work(tmp_path):
    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        finetune_hydragnn_newhead,
    )

    with pytest.raises(ValueError, match="no per-atom moments"):
        finetune_hydragnn_newhead(
            tmp_path / "missing",
            tmp_path / "out",
            gfm_logdir=tmp_path,
            seed=0,
            energy_labels="pretraining",
            magnetic_features=dict(SPEC),
        )
    with pytest.raises(ValueError, match="exactly"):
        finetune_hydragnn_newhead(
            tmp_path / "missing",
            tmp_path / "out",
            gfm_logdir=tmp_path,
            seed=0,
            magnetic_features={"cutoff": 4.0},
        )
    assert not (tmp_path / "out").exists()


def test_magnetic_calculator_evaluates_the_requested_moments(monkeypatch):
    from types import SimpleNamespace

    import matsim_agents.backends.mlip.calculator as calculator

    class Graph(SimpleNamespace):
        def to(self, _device):
            return self

    def graph(atoms, *_args, magmom):
        return Graph(
            pos=torch.tensor(atoms.positions, dtype=torch.float32),
            cell=None,
            x=torch.ones((len(atoms), 1)),
            magmom=torch.tensor(magmom, dtype=torch.float32),
        )

    def model(data):
        assert data.magmom.dtype == torch.float64
        return [(data.pos.sum() + (data.magmom**2).sum()).reshape(1, 1)]

    calc = calculator._build_single_head_calculator(
        model,
        graph_builder_cls=fake_graph_builder(graph),
        radius=5.0,
        max_neighbours=20,
        param_dtype=torch.float64,
        device="cpu",
        charge=0,
        spin=0,
        magnetic=SPEC,
        element_moments={"Fe": 1.0},
    )
    atoms = Atoms("Fe2", positions=np.zeros((2, 3)), calculator=calc)
    assert atoms.get_potential_energy() == pytest.approx(2.0)  # the task's map supplies 1, 1
    atoms = Atoms("Fe2", positions=np.zeros((2, 3)), calculator=calc)
    atoms.set_initial_magnetic_moments([0.0, 0.0])  # site moments win over the map
    assert atoms.get_potential_energy() == pytest.approx(0.0)
    calc = calculator._build_single_head_calculator(
        model,
        graph_builder_cls=fake_graph_builder(graph),
        radius=5.0,
        max_neighbours=20,
        param_dtype=torch.float64,
        device="cpu",
        charge=0,
        spin=0,
        magnetic=SPEC,
    )
    atoms = Atoms("Fe2", positions=np.zeros((2, 3)), calculator=calc)
    with pytest.raises(ValueError, match="set_initial_magnetic_moments"):
        atoms.get_potential_energy()
    atoms.set_initial_magnetic_moments([2.0, -1.0])
    assert atoms.get_potential_energy() == pytest.approx(5.0)
    atoms.set_initial_magnetic_moments([1.0, 1.0])
    assert atoms.get_potential_energy() == pytest.approx(2.0)  # a moment change recomputes
    noncollinear = Atoms("Fe2", positions=np.zeros((2, 3)), calculator=calc)
    noncollinear.set_initial_magnetic_moments([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]])
    assert noncollinear.get_potential_energy() == pytest.approx(9.0)


def test_branch7_calculator_refuses_a_moment_map_before_loading(tmp_path, monkeypatch):
    import matsim_agents.backends.mlip.calculator as calculator
    from matsim_agents.backends.mlip.config import HydraGNNConfig

    (tmp_path / "config.json").write_text("{}")
    cfg = HydraGNNConfig(logdir=tmp_path, magnetic_moments={"Fe": 2.0})
    monkeypatch.setattr(calculator, "_apply_energy_convention", lambda c, d: (c, None))
    monkeypatch.setattr(calculator, "_add_hydragnn_example_dirs", lambda d: None)
    import matsim_agents.backends.mlip.hydragnn_source as source

    monkeypatch.setattr(source, "verify_hydragnn_source", lambda d: None)
    with pytest.raises(ValueError, match="no magnetic inputs"):
        calculator.build_hydragnn_calculator(cfg)


def test_finetune_cli_needs_magnetic_cutoff_and_elements_together(tmp_path, capsys):
    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import main

    base = [
        "--dataset", str(tmp_path / "d"),
        "--output-dir", str(tmp_path / "o"),
        "--gfm-logdir", str(tmp_path),
        "--seed", "0",
    ]  # fmt: skip
    for extra in (["--magnetic-cutoff", "4.0"], ["--magnetic-elements", "Fe"]):
        with pytest.raises(SystemExit):
            main([*base, *extra])
        assert "go together" in capsys.readouterr().err
