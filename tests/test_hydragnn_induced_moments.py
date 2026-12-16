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

"""Induced moments: every site without an imposed direction, any element, from its neighbours."""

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
    predict_moment_parts,
    predicts_induced,
)
from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY

torch = pytest.importorskip("torch")
neighborlist = pytest.importorskip("ase.neighborlist")

RADIUS = 5.0
HEAD = {"hidden_dim": 8, "sign_threshold": 0.1, "induced": True}
SPEC = magnetic_spec(
    num_radial=4,
    cutoff=4.0,
    hidden_dim=16,
    moment_scale=1.0,
    magnetizable_elements=["Cr"],
    moment_head=HEAD,
)
AFM = [1.0, -1.0, 1.0, 0.0]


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


def _model(spec=SPEC, seed=0, perturb=True):
    torch.manual_seed(seed)
    model = install_magnetic_conditioning(_FakeBackbone().double(), spec, radius=RADIUS)
    if perturb:  # a trained model: the zero-initialised layers no longer vanish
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


def test_induced_is_an_optional_boolean_of_the_head_record():
    assert predicts_induced(SPEC) and check_magnetic_spec(dict(SPEC)) == SPEC
    plain_head = {k: v for k, v in HEAD.items() if k != "induced"}
    assert not predicts_induced({**SPEC, "moment_head": plain_head})
    assert not predicts_induced({k: v for k, v in SPEC.items() if k != "moment_head"})
    with pytest.raises(ValueError, match="true or false"):
        check_magnetic_spec({**SPEC, "moment_head": {**HEAD, "induced": 1}})


def test_an_untrained_induced_head_leaves_undirected_sites_at_zero():
    _, _, moments = _energy_forces(_model(perturb=False), _crystal(), AFM)
    np.testing.assert_allclose(moments[3], 0.0)


def test_undirected_sites_of_any_element_get_a_moment_from_their_neighbours():
    model = _model()
    _, _, moments = _energy_forces(model, _crystal(), AFM)
    assert abs(moments[3, 2]) > 0  # W: no direction imposed, moment induced
    np.testing.assert_allclose(moments[:, :2], 0.0, atol=1e-12)  # collinear stays collinear
    # A Cr site started at zero is undirected too: it gets an induced moment, not a size.
    _, _, partly = _energy_forces(model, _crystal(), [1.0, 0.0, 1.0, 0.0])
    assert abs(partly[1, 2]) > 0


def test_induced_moments_reverse_and_rotate_with_the_spins():
    model = _model()
    e0, f0, m0 = _energy_forces(model, _crystal(), AFM)
    e1, f1, m1 = _energy_forces(model, _crystal(), [-v for v in AFM])
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    e2, f2, m2 = _energy_forces(model, _crystal(), moment_directions(AFM) @ q.T)
    np.testing.assert_allclose(m1, -m0, atol=1e-12)
    np.testing.assert_allclose(m2, m0 @ q.T, atol=1e-10)
    assert e1 == pytest.approx(e0) and e2 == pytest.approx(e0)
    np.testing.assert_allclose(f1, f0, atol=1e-10)
    np.testing.assert_allclose(f2, f0, atol=1e-10)


def test_a_non_magnetic_request_induces_nothing():
    _, _, moments = _energy_forces(_model(), _crystal(), np.zeros(4))
    assert not moments.any()


def test_forces_include_the_induced_moments():
    model = _model()
    atoms = _crystal()
    _, forces, _ = _energy_forces(model, atoms, AFM)
    h = 1e-5
    for i, k in ((3, 0), (0, 2)):
        plus, minus = atoms.copy(), atoms.copy()
        plus.positions[i, k] += h
        minus.positions[i, k] -= h
        numeric = -(_energy_forces(model, plus, AFM)[0] - _energy_forces(model, minus, AFM)[0])
        assert forces[i, k] == pytest.approx(numeric / (2 * h), rel=1e-5, abs=1e-8)


def _add_edges(data):
    atoms = Atoms(numbers=[24, 24, 24, 74], positions=data.pos.numpy(), cell=data.cell.numpy())
    atoms.pbc = True
    data.edge_index, data.edge_shifts = _edges(atoms)
    return data


def _training_graph(dft, start, spec=SPEC):
    pytest.importorskip("torch_geometric")
    from matsim_agents.backends.mlip.training.hydragnn_data import _atoms_to_data

    atoms = _crystal()
    atoms.calc = SinglePointCalculator(
        atoms, energy=-1.0, forces=np.zeros((4, 3)), magmoms=np.asarray(dft, dtype=float)
    )
    atoms.set_array(STARTING_MOMENTS_ARRAY, np.asarray(start, dtype=float))
    return _atoms_to_data(
        atoms, _add_edges, torch.float64, 0.0, 0.0, magnetic=True, moment_spec=spec
    )


def test_training_graphs_keep_every_sites_dft_moment():
    data = _training_graph([0.9, -0.8, 0.6, -0.3], [0.1, -0.1, 0.1, 0.0])
    np.testing.assert_allclose(data.moment_induced.numpy()[:, 2], [0, 0, 0, -0.3])
    # Unlike a size-only head, W's induced moment stays in the energy pass.
    np.testing.assert_allclose(data.magmom.numpy()[:, 2], [0.9, -0.8, 0.6, -0.3])


def test_loss_adds_the_induced_vector_error_and_trains_the_induced_head():
    Batch = pytest.importorskip("torch_geometric.data").Batch

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _batch_loss_single_head_impl,
    )

    model = _model()
    batch = Batch.from_data_list([_training_graph([0.9, -0.8, 0.6, -0.3], [0.1, -0.1, 0.1, 0])])
    without = _batch_loss_single_head_impl(model, batch.clone(), 1.0, 1.0, m_w=0.0)
    probe = batch.clone()
    probe.magmom = probe.moment_direction
    sizes, induced = predict_moment_parts(model, probe)
    errors = torch.cat([
        (sizes[:3] - probe.moment_size[:3]) ** 2,
        ((induced[3:] - probe.moment_induced[3:]) ** 2).sum(-1),
    ]).detach()  # fmt: skip
    with_head = _batch_loss_single_head_impl(model, batch.clone(), 1.0, 1.0, m_w=2.0)
    assert float((with_head - without).detach()) == pytest.approx(
        2.0 * float(errors.mean()), rel=1e-6
    )
    with_head.backward()
    head = model.magnetic_conditioning.induced_head
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_cli_and_config_record_induced_moments(tmp_path, monkeypatch, capsys):
    import matsim_agents.backends.mlip.training.finetune_hydragnn_newhead as ft
    from matsim_agents.backends.mlip.config import HydraGNNMagneticFineTune

    base = [
        "--dataset", str(tmp_path / "d"), "--output-dir", str(tmp_path / "o"),
        "--gfm-logdir", str(tmp_path), "--seed", "0",
        "--magnetic-cutoff", "4.0", "--magnetic-elements", "Cr",
    ]  # fmt: skip
    with pytest.raises(SystemExit):
        ft.main([*base, "--magnetic-induced-moments"])
    assert "--magnetic-induced-moments needs --magnetic-moment-head" in capsys.readouterr().err
    seen = {}
    monkeypatch.setattr(ft, "finetune_hydragnn_newhead", lambda *a, **k: seen.update(k))
    ft.main([*base, "--magnetic-moment-head", "--magnetic-induced-moments"])
    assert seen["magnetic_features"]["moment_head"]["induced"] is True

    args = HydraGNNMagneticFineTune(
        cutoff=4.5, magnetizable_elements=["Cr"], moment_head=True, induced_moments=True
    ).fine_tune_args()
    assert "--magnetic-induced-moments" in args
    with pytest.raises(ValueError, match="induced_moments needs moment_head"):
        HydraGNNMagneticFineTune(cutoff=4.5, magnetizable_elements=["Cr"], induced_moments=True)


def test_a_collapsed_neighbour_moment_induces_nothing():
    """Sources are the predicted moments |m_j| s_j: zero sizes on the directed sites (e.g.
    Cr losing its moment in FM) leave the undirected sites at zero too."""
    model = _model()
    _, induced = predict_moment_parts(model, _data(_crystal(), AFM))
    assert float(induced.detach().abs().max()) > 0
    with torch.no_grad():
        model.magnetic_conditioning.size_head[-1].weight.zero_()
        model.magnetic_conditioning.size_head[-1].bias.fill_(-60.0)  # softplus(-60) ~ 1e-26
    _, induced = predict_moment_parts(model, _data(_crystal(), AFM))
    assert float(induced.detach().abs().max()) < 1e-20


def test_frames_with_moments_but_no_directed_site_are_refused():
    from matsim_agents.backends.mlip.hydragnn_magnetic import check_induced_sources

    def frame(dft, start):
        atoms = _crystal()
        atoms.calc = SinglePointCalculator(
            atoms, energy=-1.0, forces=np.zeros((4, 3)), magmoms=np.asarray(dft, dtype=float)
        )
        atoms.set_array(STARTING_MOMENTS_ARRAY, np.asarray(start, dtype=float))
        atoms.info["config_id"] = "source-free"
        return atoms

    # Every site started at 0: the induced head can only predict zero, so 0.4 muB is refused.
    with pytest.raises(ValueError, match="no directed site.*source-free"):
        check_induced_sources([frame([0, 0, 0, 0.4], [0, 0, 0, 0])], SPEC, 0.1)
    # Below the tolerance, or with a directed Cr site, the frame is accepted.
    check_induced_sources([frame([0, 0, 0, 0.05], [0, 0, 0, 0])], SPEC, 0.1)
    check_induced_sources([frame([0.9, 0, 0, 0.4], [1, 0, 0, 0])], SPEC, 0.1)


def test_predicted_moment_training_with_induced_moments_has_finite_gradients():
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _batch_loss_single_head_impl,
    )

    model = _model()
    # Sites 2 and 3 have no direction: their energy-pass moments are the predicted induced ones.
    graph = _training_graph([0.9, -0.8, 0.0, 0.0], [0.1, -0.1, 0.0, 0.0])
    graph.stress = torch.zeros(1, 3, 3, dtype=torch.float64)
    graph.stress_mask = torch.tensor([True])
    batch = Batch.from_data_list([graph])
    loss = _batch_loss_single_head_impl(
        model, batch, 1.0, 1.0, s_w=1.0, sd_w=1.0, m_w=1.0, predicted_moments=True
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in model.magnetic_conditioning.parameters() if g is not None)
