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

"""Moment-size head: magnitudes predicted from the sign pattern and the environment."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from matsim_agents.backends.mlip.hydragnn_magnetic import (
    check_magnetic_spec,
    evaluate_with_predicted_moments,
    install_magnetic_conditioning,
    magnetic_spec,
    moment_directions,
    moment_head,
    moment_pattern,
    predict_moment_sizes,
)
from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY

torch = pytest.importorskip("torch")
neighborlist = pytest.importorskip("ase.neighborlist")

RADIUS = 5.0
HEAD = {"hidden_dim": 8, "sign_threshold": 0.1}
SPEC = magnetic_spec(
    num_radial=4,
    cutoff=4.0,
    hidden_dim=16,
    moment_scale=1.0,
    magnetizable_elements=["Cr"],
    moment_head=HEAD,
)


def _crystal(seed=0):
    rng = np.random.default_rng(seed)
    a = 2.9
    base = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0]]) * a
    atoms = Atoms("Cr3W", positions=base + rng.normal(scale=0.05, size=base.shape), cell=[a] * 3)
    atoms.pbc = True
    return atoms


def _edges(atoms):
    i, j, shift = neighborlist.neighbor_list("ijS", atoms, RADIUS)
    return (
        torch.tensor(np.stack([i, j]), dtype=torch.long),
        torch.tensor(shift @ atoms.cell.array, dtype=torch.float64),
    )


class _FakeBackbone(torch.nn.Module):
    """``_embedding`` -> per layer: conv, ``_apply_graph_conditioning``, activation."""

    def __init__(self, hidden=8, layers=2):
        super().__init__()
        self.hidden_dim = hidden
        self.embed = torch.nn.Linear(1, hidden)
        self.graph_convs = torch.nn.ModuleList(
            torch.nn.Linear(hidden, hidden) for _ in range(layers)
        )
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
        for conv in self.graph_convs:
            h = torch.nn.functional.silu(self._apply_graph_conditioning(conv(h), None, data))
        return [self.out(h).sum().reshape(1, 1)]


def _model(seed=0, perturb=True):
    torch.manual_seed(seed)
    model = install_magnetic_conditioning(_FakeBackbone().double(), SPEC, radius=RADIUS)
    if perturb:  # a trained model: the zero-initialised spin layers no longer vanish
        with torch.no_grad():
            for p in model.magnetic_conditioning.parameters():
                p.add_(torch.randn_like(p) * 0.5)
    return model


def _data(atoms, directions):
    edge_index, edge_shifts = _edges(atoms)
    pos = torch.tensor(atoms.positions, dtype=torch.float64, requires_grad=True)
    magmom = torch.tensor(moment_directions(directions), dtype=torch.float64)
    return SimpleNamespace(pos=pos, edge_index=edge_index, edge_shifts=edge_shifts, magmom=magmom)


def _energy_forces(model, atoms, directions):
    data = _data(atoms, directions)
    pred, moments = evaluate_with_predicted_moments(model, data)
    energy = pred[0].sum()
    (grad,) = torch.autograd.grad(energy, data.pos)
    return float(energy.detach()), -grad.numpy(), moments.detach().numpy()


AFM = [1.0, -1.0, 1.0, 0.0]
FM = [1.0, 1.0, 1.0, 0.0]


# --------------------------------------------------------------------------- #
# Record                                                                      #
# --------------------------------------------------------------------------- #


def test_head_is_optional_in_the_record_and_validated():
    plain = {k: v for k, v in SPEC.items() if k != "moment_head"}
    assert check_magnetic_spec(plain) == plain and moment_head(plain) is None
    assert check_magnetic_spec(dict(SPEC)) == SPEC and moment_head(SPEC) == HEAD
    for bad in ({"hidden_dim": 8}, {"hidden_dim": 0, "sign_threshold": 0.1},
                {"hidden_dim": 8, "sign_threshold": -1.0}):  # fmt: skip
        with pytest.raises(ValueError, match="moment_head"):
            check_magnetic_spec({**plain, "moment_head": bad})


# --------------------------------------------------------------------------- #
# Training pattern                                                            #
# --------------------------------------------------------------------------- #


def _frame(dft, start=None):
    atoms = _crystal()
    atoms.calc = SinglePointCalculator(
        atoms, energy=-1.0, forces=np.zeros((4, 3)), magmoms=np.asarray(dft, dtype=float)
    )
    if start is not None:
        atoms.set_array(STARTING_MOMENTS_ARRAY, np.asarray(start, dtype=float))
    return atoms


def test_pattern_follows_the_start_corrected_where_the_scf_reversed_a_moment():
    # Site 0 kept its sign; site 1 converged reversed; site 2 collapsed (below the sign
    # threshold, so it keeps its start); W was started at 0 and stays 0 despite 0.2 muB.
    frame = _frame([0.9, 0.8, -0.05, 0.2], start=[0.1, -0.1, 0.1, 0.0])
    directions, sizes = moment_pattern(frame, SPEC)
    np.testing.assert_allclose(directions[:, 2], [1.0, 1.0, 1.0, 0.0])
    np.testing.assert_allclose(directions[:, :2], 0.0)
    np.testing.assert_allclose(sizes, [0.9, 0.8, 0.05, 0.2])


def test_pattern_without_a_start_takes_strong_moments_on_magnetizable_sites():
    directions, _ = moment_pattern(_frame([0.9, -0.8, 0.05, 0.3]), SPEC)
    np.testing.assert_allclose(directions[:, 2], [1.0, -1.0, 0.0, 0.0])  # W is not magnetizable
    nm, sizes = moment_pattern(_frame(np.zeros(4)), SPEC)
    assert not nm.any() and not sizes.any()


def test_pattern_needs_a_head_and_a_matching_start():
    plain = {k: v for k, v in SPEC.items() if k != "moment_head"}
    with pytest.raises(ValueError, match="no moment_head"):
        moment_pattern(_frame(np.zeros(4)), plain)
    with pytest.raises(ValueError, match="shape"):
        moment_pattern(_frame(np.zeros(4), start=np.zeros((4, 2))), SPEC)


def test_directions_are_unit_and_zero_stays_zero():
    d = moment_directions([[0, 0, 2.0], [0, 3.0, 0], [0, 0, 0]])
    np.testing.assert_allclose(d, [[0, 0, 1], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_allclose(moment_directions([-0.4, 0.0]), [[0, 0, -1], [0, 0, 0]])


# --------------------------------------------------------------------------- #
# Model                                                                       #
# --------------------------------------------------------------------------- #


def test_sizes_are_positive_and_depend_on_the_order():
    model = _model()
    _, _, afm = _energy_forces(model, _crystal(), AFM)
    _, _, fm = _energy_forces(model, _crystal(), FM)
    assert (np.linalg.norm(afm[:3], axis=1) > 0).all()
    np.testing.assert_allclose(afm[3], 0.0)  # a site without a direction carries no moment
    np.testing.assert_allclose(np.sign(afm[:3, 2]), [1, -1, 1])
    assert not np.allclose(np.abs(afm[:3, 2]), np.abs(fm[:3, 2]))


def test_requested_sizes_are_ignored_only_directions_matter():
    model = _model()
    e1, f1, m1 = _energy_forces(model, _crystal(), [2.0, -2.0, 2.0, 0.0])
    e2, f2, m2 = _energy_forces(model, _crystal(), [0.3, -0.7, 0.1, 0.0])
    assert e1 == pytest.approx(e2)
    np.testing.assert_allclose(f1, f2)
    np.testing.assert_allclose(m1, m2)


def test_energy_respects_time_reversal_and_spin_rotation():
    model = _model()
    e0, f0, _ = _energy_forces(model, _crystal(), AFM)
    flipped = [-v for v in AFM]
    e1, f1, _ = _energy_forces(model, _crystal(), flipped)
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    rotated = moment_directions(AFM) @ q.T
    e2, f2, _ = _energy_forces(model, _crystal(), rotated)
    assert e1 == pytest.approx(e0) and e2 == pytest.approx(e0)
    np.testing.assert_allclose(f1, f0, atol=1e-10)
    np.testing.assert_allclose(f2, f0, atol=1e-10)


def test_forces_are_the_derivative_of_the_energy_through_the_predicted_sizes():
    model = _model()
    atoms = _crystal()
    _, forces, _ = _energy_forces(model, atoms, AFM)
    h = 1e-5
    for i, k in ((0, 0), (1, 2), (3, 1)):
        plus, minus = atoms.copy(), atoms.copy()
        plus.positions[i, k] += h
        minus.positions[i, k] -= h
        numeric = -(_energy_forces(model, plus, AFM)[0] - _energy_forces(model, minus, AFM)[0])
        assert forces[i, k] == pytest.approx(numeric / (2 * h), rel=1e-5, abs=1e-8)


def test_sizes_reach_the_forces():
    """Holding the sizes fixed gives different forces: the chain term is not dropped."""
    model = _model()
    atoms = _crystal()
    _, forces, _ = _energy_forces(model, atoms, AFM)
    data = _data(atoms, AFM)
    sizes = predict_moment_sizes(model, data).detach()
    data.magmom = sizes.unsqueeze(-1) * data.magmom
    (grad,) = torch.autograd.grad(model(data)[0].sum(), data.pos)
    assert not np.allclose(forces, -grad.numpy())


def test_a_non_magnetic_request_keeps_the_pretrained_energy():
    torch.manual_seed(0)
    plain = _FakeBackbone().double()
    model = _model(seed=0)
    data = _data(_crystal(), np.zeros(4))
    pred, moments = evaluate_with_predicted_moments(model, data)
    assert not moments.any()
    torch.testing.assert_close(pred[0], plain(_data(_crystal(), np.zeros(4)))[0])


class _BatchFillingBackbone(_FakeBackbone):
    """Like HydraGNN's Base.forward: a missing ``data.batch`` becomes the float ``data.x * 0``."""

    def forward(self, data):
        assert data.batch is None or not data.batch.is_floating_point(), "float batch index"
        out = super().forward(data)
        if data.batch is None:
            data.batch = torch.zeros(data.pos.shape[0], dtype=torch.float64)
        return out


def test_both_passes_see_the_callers_batch_index():
    torch.manual_seed(0)
    model = install_magnetic_conditioning(_BatchFillingBackbone().double(), SPEC, radius=RADIUS)
    data = _data(_crystal(), AFM)
    data.batch = None
    evaluate_with_predicted_moments(model, data)  # the backbone asserts on a float index


def test_head_parameters_round_trip_and_train_with_a_frozen_backbone():
    torch.manual_seed(0)
    frozen = _FakeBackbone().double()
    for p in frozen.parameters():
        p.requires_grad_(False)
    frozen = install_magnetic_conditioning(frozen, SPEC, radius=RADIUS)
    names = {n for n, p in frozen.named_parameters() if p.requires_grad}
    assert any(n.startswith("magnetic_conditioning.size_head.") for n in names)
    model = _model()
    rebuilt = install_magnetic_conditioning(_FakeBackbone().double(), SPEC, radius=RADIUS)
    rebuilt.load_state_dict(model.state_dict())
    assert _energy_forces(rebuilt, _crystal(), AFM)[0] == pytest.approx(
        _energy_forces(model, _crystal(), AFM)[0]
    )


def test_a_model_without_a_head_refuses_size_prediction():
    plain = {k: v for k, v in SPEC.items() if k != "moment_head"}
    model = install_magnetic_conditioning(_FakeBackbone().double(), plain, radius=RADIUS)
    with pytest.raises(ValueError, match="no moment-size head"):
        predict_moment_sizes(model, _data(_crystal(), AFM))


# --------------------------------------------------------------------------- #
# Training data and loss                                                      #
# --------------------------------------------------------------------------- #


def _add_edges(data):
    atoms = Atoms(numbers=[24, 24, 24, 74], positions=data.pos.numpy(), cell=data.cell.numpy())
    atoms.pbc = True
    data.edge_index, data.edge_shifts = _edges(atoms)
    return data


def _training_graph(dft, start):
    pytest.importorskip("torch_geometric")
    from matsim_agents.backends.mlip.training.hydragnn_data import _atoms_to_data

    return _atoms_to_data(
        _frame(dft, start), _add_edges, torch.float64, 0.0, 0.0, magnetic=True, moment_spec=SPEC
    )


def test_training_graphs_carry_directions_sizes_and_projected_moments():
    data = _training_graph([0.9, 0.8, -0.05, 0.2], [0.1, -0.1, 0.1, 0.0])
    np.testing.assert_allclose(data.moment_direction.numpy()[:, 2], [1, 1, 1, 0])
    np.testing.assert_allclose(data.moment_size.numpy(), [0.9, 0.8, 0.05, 0.2])
    # The energy pass trains at the DFT sizes along the pattern: W's induced moment drops,
    # as it is absent at inference.
    np.testing.assert_allclose(data.magmom.numpy()[:, 2], [0.9, 0.8, 0.05, 0.0])


def test_loss_adds_the_size_error_and_trains_the_head():
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _batch_loss_single_head_impl,
    )

    model = _model()
    batch = Batch.from_data_list([_training_graph([0.9, -0.8, 0.6, 0.0], [0.1, -0.1, 0.1, 0.0])])
    without = _batch_loss_single_head_impl(model, batch.clone(), 1.0, 1.0, m_w=0.0)
    probe = batch.clone()
    probe.magmom = probe.moment_direction
    sizes = predict_moment_sizes(model, probe).detach()
    expected = float(((sizes[:3] - probe.moment_size[:3]) ** 2).mean())
    with_head = _batch_loss_single_head_impl(model, batch.clone(), 1.0, 1.0, m_w=2.0)
    assert float((with_head - without).detach()) == pytest.approx(2.0 * expected, rel=1e-6)
    with_head.backward()
    head = model.magnetic_conditioning.size_head
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_loss_reports_each_term_and_they_sum_to_the_loss():
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import _LossSpec

    batch = Batch.from_data_list([_training_graph([0.9, -0.8, 0.6, 0.0], [0.1, -0.1, 0.1, 0.0])])
    spec = _LossSpec(2.0, 3.0, 1.0, 1.0, None, m_w=0.5)
    loss = float(spec(_model(), batch).detach())
    terms = dict(spec.last_terms)
    assert set(terms) == {"energy", "forces", "moments"}
    # Each term counts what it averages: graphs, force components, the 3 Cr sites with a direction.
    assert terms["energy"][1] == 1 and terms["forces"][1] == 12 and terms["moments"][1] == 3
    mean = {k: total / count for k, (total, count) in terms.items()}
    weighted = 2.0 * mean["energy"] + 3.0 * mean["forces"] + 0.5 * mean["moments"]
    assert loss == pytest.approx(weighted, rel=1e-9)
    text = spec.describe_terms(terms)
    assert "meV/atom" in text and "eV/A" in text and "muB" in text


def test_epoch_terms_do_not_depend_on_the_batching(caplog):
    pytest.importorskip("torch_geometric")
    from torch_geometric.loader import DataLoader

    from matsim_agents.backends.mlip.hydragnn_newhead import NODE_SUM_READOUT
    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import _LossSpec
    from matsim_agents.backends.mlip.training.train_loop import train_keep_best

    class PerAtom(_FakeBackbone):
        def forward(self, data):
            h, _, _ = self._embedding(data)
            for conv in self.graph_convs:
                h = torch.nn.functional.silu(self._apply_graph_conditioning(conv(h), None, data))
            return [self.out(h)]

    # Sites with a direction differ per frame (3, 1, 2), so batch means weight them unevenly.
    graphs = [
        _training_graph([0.9, -0.8, 0.6, 0.0], [0.1, -0.1, 0.1, 0.0]),
        _training_graph([0.9, 0.0, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0]),
        _training_graph([0.7, -0.5, 0.0, 0.0], [0.1, -0.1, 0.0, 0.0]),
    ]
    spec = _LossSpec(1.0, 1.0, 1.0, 1.0, None, readout=NODE_SUM_READOUT, m_w=1.0)

    def logged(batch_size):
        torch.manual_seed(0)
        model = install_magnetic_conditioning(PerAtom().double(), SPEC, radius=RADIUS)
        caplog.clear()
        with caplog.at_level("INFO"):
            train_keep_best(
                model,
                DataLoader(graphs, batch_size=batch_size),
                None,
                torch.optim.SGD(model.parameters(), lr=0.0),
                spec,
                dev="cpu",
                epochs=1,
                n_train=len(graphs),
                n_val=0,
                train_mode=True,
            )
        return [r.getMessage() for r in caplog.records if "terms: train" in r.getMessage()]

    assert logged(1) == logged(3)


# --------------------------------------------------------------------------- #
# Calculator, trainer entry point, CLI and config                             #
# --------------------------------------------------------------------------- #


def test_calculator_returns_the_predicted_moments(monkeypatch):
    import matsim_agents.backends.mlip.calculator as calculator
    import matsim_agents.backends.mlip.relaxation as relaxation

    class Graph(SimpleNamespace):
        def to(self, _device):
            return self

    def graph(atoms, *_args, magmom):
        edge_index, edge_shifts = _edges(atoms)
        return Graph(
            pos=torch.tensor(atoms.positions, dtype=torch.float64),
            cell=None,
            x=torch.ones((len(atoms), 1), dtype=torch.float64),
            edge_index=edge_index,
            edge_shifts=edge_shifts,
            magmom=torch.tensor(magmom, dtype=torch.float64),
        )

    monkeypatch.setattr(relaxation, "atoms_to_graph", graph)
    model = _model()
    calc = calculator._build_single_head_calculator(
        model,
        radius=RADIUS,
        max_neighbours=20,
        param_dtype=torch.float64,
        device="cpu",
        charge=0,
        spin=0,
        magnetic=SPEC,
    )
    assert "magmoms" in calc.implemented_properties
    atoms = _crystal()
    atoms.calc = calc
    atoms.set_initial_magnetic_moments([2.0, -2.0, 2.0, 0.0])
    energy = atoms.get_potential_energy()
    moments = atoms.get_magnetic_moments()
    expected_e, expected_f, expected_m = _energy_forces(model, _crystal(), AFM)
    assert energy == pytest.approx(expected_e)
    np.testing.assert_allclose(atoms.get_forces(), expected_f, atol=1e-10)
    assert moments.shape == (4,)
    np.testing.assert_allclose(moments, expected_m[:, 2])


def test_finetune_refuses_a_head_without_a_positive_size_weight(tmp_path):
    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        finetune_hydragnn_newhead,
    )

    with pytest.raises(ValueError, match="moment_size_weight"):
        finetune_hydragnn_newhead(
            tmp_path / "missing",
            tmp_path / "out",
            gfm_logdir=tmp_path,
            seed=0,
            magnetic_features=dict(SPEC),
            moment_size_weight=0.0,
        )
    assert not (tmp_path / "out").exists()


def test_resuming_a_head_without_magnetic_flags_still_needs_a_positive_size_weight(
    tmp_path, monkeypatch
):
    """The head inherited from a resumed logdir is checked like an explicit one."""
    import matsim_agents.data.formation_training as formation_training
    from matsim_agents.backends.mlip.training import finetune_hydragnn_newhead as ft

    (tmp_path / "newhead.json").write_text("{}")
    monkeypatch.setattr(formation_training, "prepare_hydragnn_training_frames", lambda *a: [])
    monkeypatch.setattr(ft, "_frame_conditioning", lambda *a, **k: (0.0, 0.0))
    monkeypatch.setattr(ft, "_resolve_hydragnn_paths", lambda root: (tmp_path, tmp_path))
    monkeypatch.setattr(ft, "verify_ft_repo", lambda repo: {})
    monkeypatch.setattr(ft, "check_recorded_ft_repo", lambda *a: None)
    monkeypatch.setattr(ft, "verify_hydragnn_source", lambda logdir: {})
    monkeypatch.setattr(
        ft, "_load_resume_metadata", lambda logdir, ckpt, **k: ({}, None, k["head_index"])
    )
    monkeypatch.setattr(ft, "newhead_readout", lambda meta: ft.GRAPH_READOUT)
    monkeypatch.setattr(ft, "newhead_field", lambda meta, name: 20)
    monkeypatch.setattr(ft, "newhead_activations", lambda meta: ("relu", "relu"))
    monkeypatch.setattr(ft, "newhead_magnetic", lambda meta: dict(SPEC))

    with pytest.raises(ValueError, match="moment_size_weight > 0"):
        ft.finetune_hydragnn_newhead(
            tmp_path / "train.extxyz",
            tmp_path / "out",
            gfm_logdir=tmp_path,
            seed=0,
            moment_size_weight=0.0,
        )


def test_cli_head_needs_the_magnetic_inputs(tmp_path, capsys):
    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import main

    base = [
        "--dataset", str(tmp_path / "d"),
        "--output-dir", str(tmp_path / "o"),
        "--gfm-logdir", str(tmp_path),
        "--seed", "0",
    ]  # fmt: skip
    with pytest.raises(SystemExit):
        main([*base, "--magnetic-moment-head"])
    assert "--magnetic-moment-head needs" in capsys.readouterr().err


def test_cli_builds_the_head_record(tmp_path, monkeypatch):
    import matsim_agents.backends.mlip.training.finetune_hydragnn_newhead as ft

    seen = {}
    monkeypatch.setattr(ft, "finetune_hydragnn_newhead", lambda *a, **k: seen.update(k))
    ft.main([
        "--dataset", str(tmp_path / "d"), "--output-dir", str(tmp_path / "o"),
        "--gfm-logdir", str(tmp_path), "--seed", "0",
        "--magnetic-cutoff", "4.0", "--magnetic-elements", "Cr",
        "--magnetic-moment-head", "--magnetic-sign-threshold", "0.2",
        "--moment-size-weight", "0.5",
    ])  # fmt: skip
    assert seen["magnetic_features"]["moment_head"] == {"hidden_dim": 64, "sign_threshold": 0.2}
    assert seen["moment_size_weight"] == 0.5


def test_config_passes_the_head_options():
    from matsim_agents.backends.mlip.config import HydraGNNMagneticFineTune

    args = HydraGNNMagneticFineTune(
        cutoff=4.5, magnetizable_elements=["Cr"], moment_head=True, sign_threshold=0.2
    ).fine_tune_args()
    assert "--magnetic-moment-head" in args
    assert args[args.index("--magnetic-sign-threshold") + 1] == "0.2"
    plain = HydraGNNMagneticFineTune(cutoff=4.5, magnetizable_elements=["Cr"]).fine_tune_args()
    assert "--magnetic-moment-head" not in plain


def test_loss_can_train_the_energy_at_the_predicted_moments():
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _batch_loss_single_head_impl,
    )

    model = _model()
    batch = Batch.from_data_list([_training_graph([0.9, -0.8, 0.6, 0.0], [0.1, -0.1, 0.1, 0.0])])
    probe = batch.clone()
    probe.magmom = probe.moment_direction
    sizes = predict_moment_sizes(model, probe).detach()
    at_dft = float(_batch_loss_single_head_impl(model, batch.clone(), 1.0, 0.0, m_w=1.0).detach())
    at_predicted = float(
        _batch_loss_single_head_impl(
            model, batch.clone(), 1.0, 0.0, m_w=1.0, predicted_moments=True
        ).detach()
    )
    # Same size loss in both; only the energy pass moves, so the losses differ unless the
    # predicted sizes already equal the DFT ones.
    assert not torch.allclose(sizes[:3], batch.moment_size[:3])
    assert at_predicted != pytest.approx(at_dft)
    inferred = batch.clone()
    inferred.magmom = sizes.unsqueeze(-1) * batch.moment_direction
    energy_pred = float(model(inferred)[0].sum())
    energy_dft = float(model(batch.clone())[0].sum())
    assert energy_pred != pytest.approx(energy_dft)


def test_moment_features_have_finite_gradients_at_zero_moment():
    from matsim_agents.backends.mlip.hydragnn_magnetic import invariant_features

    atoms = _crystal()
    edge_index, edge_shifts = _edges(atoms)
    pos = torch.tensor(atoms.positions, dtype=torch.float64)
    magmom = torch.zeros(len(atoms), 3, dtype=torch.float64)
    magmom[0, 2] = 0.7
    magmom.requires_grad_(True)
    features = invariant_features(magmom, pos, edge_index, edge_shifts, SPEC)
    (grad,) = torch.autograd.grad(features[:, 0].sum(), magmom, create_graph=True)
    # Training differentiates the forces again (double backward); |m| at m = 0 must stay finite.
    (second,) = torch.autograd.grad(grad.sum(), magmom)
    assert torch.isfinite(grad).all() and torch.isfinite(second).all()
    assert float(features[0, 0]) == pytest.approx(0.7 / SPEC["moment_scale"])
    assert float(features[1, 0]) == 0.0


def test_predicted_moment_training_backpropagates_finite_gradients_through_zero_moments():
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _batch_loss_single_head_impl,
    )

    model = _model()
    # W (site 3) has no direction: its moment is exactly zero in the energy pass.
    graph = _training_graph([0.9, -0.8, 0.6, 0.0], [0.1, -0.1, 0.1, 0.0])
    graph.stress = torch.zeros(1, 3, 3, dtype=torch.float64)
    graph.stress_mask = torch.tensor([True])
    batch = Batch.from_data_list([graph])
    loss = _batch_loss_single_head_impl(
        model, batch, 1.0, 1.0, s_w=1.0, sd_w=1.0, m_w=1.0, predicted_moments=True
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_checkpoint_record_changes_with_every_objective_setting():
    from dataclasses import replace

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import _LossSpec

    base = _LossSpec(1.0, 1.0, 0.7, 0.1, None, s_w=1.0, s_scale=0.03, m_w=1.0)
    record = base.checkpoint_record()
    assert "last_terms" not in record
    for change in ({"sd_w": 3.0}, {"sd_scale": 0.004}, {"predicted_moments": True}, {"s_w": 0.0}):
        assert replace(base, **change).checkpoint_record() != record
