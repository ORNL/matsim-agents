import numpy as np
import pytest
from ase.build import bulk
from ase.neighborlist import neighbor_list

from matsim_agents.core.neighbours import SkinNeighbourList
from matsim_agents.science.cascade.zbl import ZBLCalculator


def _pairs(i, j, d):
    return sorted(zip(i.tolist(), j.tolist(), np.round(d, 9).tolist(), strict=True))


def _crystal():
    atoms = bulk("W", "bcc", a=3.17, cubic=True).repeat(4)
    atoms.rattle(0.05, seed=1)
    return atoms


def test_skin_list_matches_a_fresh_search_and_rebuilds_only_when_needed():
    atoms = _crystal()
    nl = SkinNeighbourList(3.5, skin=1.0)
    rng = np.random.default_rng(0)
    for _step in range(12):
        atoms.positions += rng.normal(scale=0.04, size=atoms.positions.shape)
        i, j, d, vec = nl.pairs(atoms)
        ri, rj, rd, rD = neighbor_list("ijdD", atoms, 3.5)
        assert _pairs(i, j, d) == _pairs(ri, rj, rd)
    assert 1 <= nl.rebuilds < nl.calls == 12


def test_skin_list_rebuilds_on_cell_or_species_change():
    atoms = _crystal()
    nl = SkinNeighbourList(3.0, skin=0.5)
    nl.pairs(atoms)
    atoms.set_cell(atoms.cell * 1.01, scale_atoms=False)
    nl.pairs(atoms)
    atoms.numbers[0] = 73
    nl.pairs(atoms)
    assert nl.rebuilds == 3


def test_zero_skin_rebuilds_every_call():
    atoms = _crystal()
    nl = SkinNeighbourList(3.0, skin=0.0)
    for _ in range(3):
        atoms.positions[0] += 1e-4
        nl.pairs(atoms)
    assert nl.rebuilds == 3


@pytest.mark.parametrize("pbc", [True, False])
def test_zbl_with_skin_list_matches_a_fresh_search(pbc):
    atoms = _crystal()
    atoms.pbc = pbc
    atoms.positions[1] = atoms.positions[0] + [0.9, 0.3, 0.2]  # a close pair inside r_out
    ref = ZBLCalculator(r_in=0.8, r_out=1.6, skin=0.0)
    calc = ZBLCalculator(r_in=0.8, r_out=1.6, skin=1.0)
    rng = np.random.default_rng(2)
    for _ in range(6):
        atoms.positions += rng.normal(scale=0.03, size=atoms.positions.shape)
        ref.calculate(atoms, ("energy", "forces"))
        calc.calculate(atoms, ("energy", "forces"))
        assert calc.results["energy"] == pytest.approx(ref.results["energy"], rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(
            calc.results["forces"], ref.results["forces"], rtol=1e-10, atol=1e-12
        )
    assert calc.neighbours.rebuilds < ref.neighbours.rebuilds


def test_cached_graph_matches_hydragnn_graph():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    try:
        pytest.importorskip("hydragnn")
    except OSError:
        pytest.skip("HydraGNN torch extensions are unavailable on this node")
    from matsim_agents.backends.mlip.relaxation import CachedGraphBuilder, atoms_to_graph

    atoms = _crystal()
    attr = torch.tensor([0.0, 0.0])
    builder = CachedGraphBuilder(5.0, 200, "cpu", skin=1.0)
    rng = np.random.default_rng(3)
    for _ in range(8):
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        got = builder(atoms, attr)
        ref = atoms_to_graph(atoms, attr, 5.0, 200)
        assert torch.equal(got.edge_index[1], ref.edge_index[1])  # receivers in the same order
        key = lambda g: sorted(  # noqa: E731
            zip(
                g.edge_index[0].tolist(),
                g.edge_index[1].tolist(),
                np.round(g.edge_shifts.numpy(), 9).tolist(),
                strict=True,
            )
        )
        assert key(got) == key(ref)
        for name in ("x", "atomic_numbers", "chemical_composition", "natoms", "cell", "pbc", "pos"):
            assert torch.equal(getattr(got, name), getattr(ref, name)), name
    assert builder.neighbours.rebuilds < 8 and builder.fallbacks == 0


def test_cached_graph_falls_back_when_neighbours_are_capped():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    try:
        pytest.importorskip("hydragnn")
    except OSError:
        pytest.skip("HydraGNN torch extensions are unavailable on this node")
    from matsim_agents.backends.mlip.relaxation import CachedGraphBuilder, atoms_to_graph

    atoms = _crystal()
    attr = torch.tensor([0.0, 0.0])
    builder = CachedGraphBuilder(5.0, 10, "cpu", skin=1.0)
    got = builder(atoms, attr)
    ref = atoms_to_graph(atoms, attr, 5.0, 10)
    assert builder.fallbacks == 1
    assert torch.equal(got.edge_index, ref.edge_index)
