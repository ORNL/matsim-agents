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

"""HydraGNN calculator stress: the virtual-strain virial equals finite differences of the energy.

A torch pair potential that, like HydraGNN, sees geometry only through ``pos`` and the
Cartesian ``edge_shifts`` stands in for the network, so the test needs no weights.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

torch = pytest.importorskip("torch")
pyg_data = pytest.importorskip("torch_geometric.data")

CUTOFF = 4.5


class _PairModel(torch.nn.Module):
    num_branches = 1

    def forward(self, data):
        src, dst = data.edge_index
        vec = data.pos[dst] - data.pos[src] + data.edge_shifts
        r = torch.linalg.norm(vec, dim=1)
        fc = 0.5 * (torch.cos(torch.pi * r / CUTOFF) + 1.0)
        pair = fc * (torch.exp(-2.0 * (r - 2.7)) - 2.0 * torch.exp(-(r - 2.7)))
        return [0.5 * pair.sum().reshape(1, 1)]


def _graph(atoms, graph_attr, radius, max_neighbours, *, magmom=None):
    from ase.neighborlist import neighbor_list

    i, j, shifts = neighbor_list("ijS", atoms, radius)
    dtype = torch.float64  # float32 positions would swamp the finite differences
    return pyg_data.Data(
        x=torch.tensor(atoms.numbers, dtype=dtype).unsqueeze(1),
        pos=torch.tensor(atoms.positions, dtype=dtype),
        cell=torch.tensor(atoms.cell.array, dtype=dtype),
        edge_index=torch.tensor(np.stack([i, j]), dtype=torch.long),
        edge_shifts=torch.tensor(shifts @ atoms.cell.array, dtype=dtype),
    )


@pytest.fixture
def calc(monkeypatch):
    import matsim_agents.backends.mlip.relaxation as relaxation
    from matsim_agents.backends.mlip.calculator import _build_single_head_calculator

    monkeypatch.setattr(relaxation, "atoms_to_graph", _graph)
    return _build_single_head_calculator(
        _PairModel(),
        radius=CUTOFF,
        max_neighbours=100,
        param_dtype=torch.float64,
        device="cpu",
        charge=0.0,
        spin=1.0,
        autocast_ctx=torch.autocast("cpu", enabled=False),
    )


def _sheared_crystal():
    atoms = bulk("W", "bcc", a=3.2, cubic=True).repeat(2)
    rng = np.random.default_rng(3)
    atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
    eps = np.array([[0.01, 0.004, -0.003], [0.004, -0.006, 0.002], [-0.003, 0.002, 0.008]])
    atoms.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
    return atoms


def _energy(calc, atoms):
    atoms = atoms.copy()
    atoms.calc = calc
    return atoms.get_potential_energy()


def test_stress_matches_finite_difference_of_energy(calc):
    atoms = _sheared_crystal()
    atoms.calc = calc
    stress = atoms.get_stress(voigt=False)
    h = 1e-5
    for i in range(3):
        for j in range(i, 3):
            e = np.zeros((3, 3))
            # A shear eps_ij = eps_ji = h/2 changes E by V * sigma_ij * h, like a normal strain h.
            e[i, j] = e[j, i] = h / 2 if i != j else h
            ep = _energy(calc, _strain(atoms, e))
            em = _energy(calc, _strain(atoms, -e))
            fd = (ep - em) / (2 * h * atoms.get_volume())
            assert stress[i, j] == pytest.approx(fd, rel=1e-6, abs=1e-9)


def test_forces_unchanged_by_the_stress_path(calc):
    atoms = _sheared_crystal()
    atoms.calc = calc
    f_energy_only = atoms.get_forces().copy()
    calc.reset()
    atoms.get_stress()
    np.testing.assert_allclose(atoms.get_forces(), f_energy_only, atol=1e-12)


def test_stress_of_a_cubic_crystal_is_hydrostatic(calc):
    atoms = bulk("W", "bcc", a=3.1, cubic=True)
    atoms.calc = calc
    s = atoms.get_stress()
    assert s[0] == pytest.approx(s[1]) == pytest.approx(s[2])
    np.testing.assert_allclose(s[3:], 0.0, atol=1e-12)


def test_stress_needs_a_periodic_cell(calc):
    from ase import Atoms
    from ase.calculators.calculator import PropertyNotImplementedError

    atoms = Atoms("W2", positions=[[0, 0, 0], [0, 0, 2.7]])
    atoms.calc = calc
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_stress()


def _strain(atoms, eps):
    out = atoms.copy()
    out.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
    return out


# --------------------------------------------------------------------------- #
# Training: batched virtual strain and the stress loss                         #
# --------------------------------------------------------------------------- #


class _NodePairModel(torch.nn.Module):
    """Per-atom pair energies (a node readout), geometry only via pos + edge_shifts."""

    def forward(self, data):
        src, dst = data.edge_index
        vec = data.pos[dst] - data.pos[src] + data.edge_shifts
        r = torch.linalg.norm(vec, dim=1)
        fc = 0.5 * (torch.cos(torch.pi * r / CUTOFF) + 1.0)
        pair = fc * (torch.exp(-2.0 * (r - 2.7)) - 2.0 * torch.exp(-(r - 2.7)))
        node = torch.zeros(data.pos.shape[0], dtype=pair.dtype).index_add(0, dst, 0.5 * pair)
        return [node.unsqueeze(1)]


def _labelled(atoms, stress):
    from ase.neighborlist import neighbor_list

    from matsim_agents.backends.mlip.training.hydragnn_data import _atoms_to_data

    atoms = atoms.copy()
    atoms.info["energy"] = 0.0
    atoms.arrays["forces"] = np.zeros((len(atoms), 3))
    if stress is not None:
        atoms.info["stress"] = stress

    def add_edges(data):
        i, j, shifts = neighbor_list("ijS", atoms, CUTOFF)
        data.edge_index = torch.tensor(np.stack([i, j]), dtype=torch.long)
        data.edge_shifts = torch.tensor(shifts @ atoms.cell.array, dtype=torch.float64)
        return data

    return _atoms_to_data(atoms, add_edges, torch.float64, 0.0, 1.0)


def _two_crystals():
    a = _sheared_crystal()
    b = bulk("Mo", "bcc", a=3.05, cubic=True).repeat((2, 1, 1))
    b.positions += np.random.default_rng(5).normal(scale=0.04, size=b.positions.shape)
    return a, b


def _fd_stress(atoms, energy_fn, h=1e-5):
    s = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            e = np.zeros((3, 3))
            e[i, j] = e[j, i] = h / 2 if i != j else h
            s[i, j] = (energy_fn(_strain(atoms, e)) - energy_fn(_strain(atoms, -e))) / (
                2 * h * atoms.get_volume()
            )
    return s


def test_batched_virial_matches_each_graph_finite_difference():
    from torch_geometric.loader import DataLoader

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _apply_batched_virtual_strain,
    )

    model = _NodePairModel()
    crystals = _two_crystals()
    batch = next(iter(DataLoader([_labelled(c, None) for c in crystals], batch_size=2)))
    pos, strain = _apply_batched_virtual_strain(batch)
    energy = torch.zeros(2, dtype=torch.float64).index_add(0, batch.batch, model(batch)[0][:, 0])
    virial = torch.autograd.grad(energy.sum(), strain)[0]

    def single_energy(atoms):
        g = _labelled(atoms, None)
        return float(model(g)[0].sum())

    for k, atoms in enumerate(crystals):
        fd = _fd_stress(atoms, single_energy)
        np.testing.assert_allclose(virial[k].numpy() / atoms.get_volume(), fd, atol=1e-8)


def test_stress_loss_is_zero_at_the_true_stress_and_masks_unlabelled_frames():
    from torch_geometric.loader import DataLoader

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _batch_loss_single_head_impl,
    )

    model = _NodePairModel()
    a, b = _two_crystals()

    def single_energy(atoms):
        return float(model(_labelled(atoms, None))[0].sum())

    true_a = _fd_stress(a, single_energy)
    loss = lambda graphs: float(  # noqa: E731
        _batch_loss_single_head_impl(
            model,
            next(iter(DataLoader(graphs, batch_size=2))),
            0.0,
            0.0,
            s_w=1.0,
            readout="node_sum",
        ).detach()
    )
    # Graph b carries no stress label, so an absurd value on it cannot enter the loss.
    assert loss([_labelled(a, true_a), _labelled(b, None)]) == pytest.approx(0.0, abs=1e-12)
    off = true_a + np.eye(3) * 0.01
    assert loss([_labelled(a, off), _labelled(b, None)]) == pytest.approx(3 * 0.01**2 / 9, rel=1e-6)


def test_shear_stress_loss_ignores_pressure_and_sees_deviatoric_errors():
    from torch_geometric.loader import DataLoader

    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _batch_loss_single_head_impl,
        _deviatoric,
        _shear_stress_scale,
    )

    model = _NodePairModel()
    a, _ = _two_crystals()

    def single_energy(atoms):
        return float(model(_labelled(atoms, None))[0].sum())

    true_a = _fd_stress(a, single_energy)

    def loss(target):
        return float(
            _batch_loss_single_head_impl(
                model,
                next(iter(DataLoader([_labelled(a, target)], batch_size=1))),
                0.0,
                0.0,
                sd_w=1.0,
                readout="node_sum",
            ).detach()
        )

    # A pressure-only offset leaves the shear term at zero.
    assert loss(true_a + np.eye(3) * 0.05) == pytest.approx(0.0, abs=1e-12)
    shear = np.zeros((3, 3))
    shear[0, 1] = shear[1, 0] = 0.01
    assert loss(true_a + shear) == pytest.approx(2 * 0.01**2 / 9, rel=1e-6)
    stress = torch.tensor(np.diag([3.0, 1.0, 2.0]))
    assert torch.allclose(_deviatoric(stress), torch.tensor(np.diag([1.0, -1.0, 0.0])))
    graphs = [_labelled(a, np.diag([0.004, 0.002, 0.003]))]
    assert _shear_stress_scale(graphs) == pytest.approx(1e-3)


def test_an_energy_only_call_does_not_keep_the_stress_of_another_cell(calc):
    from ase.calculators.calculator import all_changes

    a = _sheared_crystal()
    calc.calculate(a, properties=["energy", "forces", "stress"], system_changes=all_changes)
    b = _strain(a, np.eye(3) * 0.01)
    calc.calculate(b, properties=["energy", "forces"], system_changes=all_changes)
    assert "stress" not in calc.results
    b.calc = calc
    fresh = b.get_stress()
    e = np.zeros((3, 3))
    e[0, 0] = 1e-5
    fd = (_energy(calc, _strain(b, e)) - _energy(calc, _strain(b, -e))) / (2e-5 * b.get_volume())
    assert fresh[0] == pytest.approx(fd, rel=1e-6, abs=1e-9)
