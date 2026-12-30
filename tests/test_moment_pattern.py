"""Per-site sign patterns on the per-element moment map (HydraGNNConfig.moment_pattern)."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list

from matsim_agents.backends.mlip.config import HydraGNNConfig
from matsim_agents.backends.mlip.hydragnn_magnetic import pattern_signs, requested_moments
from matsim_agents.core.site_moments import MagneticMomentsError

SPEC = {"magnetizable_elements": ["Cr"]}


def _cr(repeat=3):
    return bulk("Cr", "bcc", a=2.88, cubic=True).repeat(repeat)


def test_config_validates_pattern():
    HydraGNNConfig(logdir="/l", magnetic_moments={"Cr": 1.0}, moment_pattern="afm_sublattice")
    with pytest.raises(ValueError, match="seed is required"):
        HydraGNNConfig(logdir="/l", magnetic_moments={"Cr": 1.0}, moment_pattern="random_signs")
    with pytest.raises(ValueError, match="seed is required"):
        HydraGNNConfig(logdir="/l", magnetic_moments={"Cr": 1.0}, moment_pattern_seed=3)
    with pytest.raises(ValueError, match="give one"):
        HydraGNNConfig(logdir="/l", moment_pattern="afm_sublattice")


def test_pattern_changes_model_identity():
    base = {"logdir": "/l", "magnetic_moments": {"Cr": 1.0}}
    ids = {
        HydraGNNConfig(**base).model_identifier,
        HydraGNNConfig(**base, moment_pattern="afm_sublattice").model_identifier,
        HydraGNNConfig(
            **base, moment_pattern="random_signs", moment_pattern_seed=1
        ).model_identifier,
        HydraGNNConfig(
            **base, moment_pattern="random_signs", moment_pattern_seed=2
        ).model_identifier,
    }
    assert len(ids) == 4


def test_element_pattern_is_unchanged():
    m = requested_moments(_cr(2), SPEC, {"Cr": 0.9})
    assert np.allclose(m[:, 2], 0.9)


@pytest.mark.parametrize("strain", [1.0, 0.97])
def test_afm_sublattice_alternates_nearest_neighbours(strain):
    atoms = _cr(3)
    atoms.set_cell(atoms.cell * strain, scale_atoms=True)
    atoms.rattle(0.02, seed=1)
    m = requested_moments(atoms, SPEC, {"Cr": 0.9}, "afm_sublattice")[:, 2]
    assert np.allclose(np.abs(m), 0.9) and m.sum() == pytest.approx(0.0) and m[0] > 0
    i, j = neighbor_list("ij", atoms, 2.6 * strain)
    assert np.all(m[i] == -m[j])


def test_afm_sublattice_refuses_structures_without_two_sublattices():
    with pytest.raises(MagneticMomentsError, match="one-site cell"):
        pattern_signs(bulk("Cr", "bcc", a=2.88), "afm_sublattice")
    with pytest.raises(MagneticMomentsError, match="join like signs"):
        pattern_signs(bulk("Cu", "fcc", a=3.6, cubic=True).repeat(3), "afm_sublattice")


def test_afm_sublattice_signs_an_isolated_pair():
    pair = Atoms("Cr2", positions=[[0, 0, 0], [2.49, 0, 0]])
    assert pattern_signs(pair, "afm_sublattice").tolist() == [1.0, -1.0]
    with pytest.raises(MagneticMomentsError, match="no neighbour"):
        pattern_signs(Atoms("Cr2", positions=[[0, 0, 0], [7.0, 0, 0]]), "afm_sublattice")


@pytest.mark.parametrize("n", [3, 6])
def test_afm_sublattice_alternates_along_a_chain(n):
    chain = Atoms(f"Cr{n}", positions=[[2.49 * k, 0, 0] for k in range(n)])
    assert pattern_signs(chain, "afm_sublattice").tolist() == [(-1.0) ** k for k in range(n)]


def test_afm_sublattice_keeps_a_long_chain_around_a_localizing_dumbbell():
    positions = [[2.49 * k, 0, 0] for k in range(201)]
    positions[100] = [249.0, 0.864, 0]
    chain = Atoms("Cr202", positions=positions + [[249.0, -0.864, 0]])
    signs = pattern_signs(chain, "afm_sublattice")
    far = [k for k in range(201) if abs(k - 100) > 2]
    assert signs[0] == 1.0
    assert signs[far].tolist() == [(-1.0) ** k for k in far]


@pytest.mark.parametrize("axis", [(1, 1, 1), (1, 1, 0), (1, 0, 0)])
def test_afm_sublattice_keeps_the_host_order_around_a_dumbbell(axis):
    host = _cr(4)
    reference = pattern_signs(host, "afm_sublattice")
    site = 42
    offset = 0.3 * 2.88 * np.asarray(axis, float) / np.linalg.norm(axis)
    atoms = host.copy()
    atoms.positions[site] -= offset
    atoms += Atoms("Cr", positions=[host.positions[site] + offset])
    atoms.wrap()
    signs = pattern_signs(atoms, "afm_sublattice")
    far = atoms.get_distances(site, range(len(host)), mic=True) > 3.0
    flip = signs[0] * reference[0]
    assert np.array_equal(signs[: len(host)][far], flip * reference[far])
    for seed in range(3):
        hot = atoms.copy()
        hot.rattle(0.1, seed=seed)
        assert np.array_equal(pattern_signs(hot, "afm_sublattice"), signs)


def test_random_signs_are_fixed_per_index():
    atoms = bulk("W", "bcc", a=3.16, cubic=True).repeat(4)
    symbols = atoms.get_chemical_symbols()
    for k in range(0, len(atoms), 3):
        symbols[k] = "Cr"
    atoms.set_chemical_symbols(symbols)
    m = requested_moments(atoms, SPEC, {"Cr": 1.1}, "random_signs", 7)[:, 2]
    cr = np.array(symbols) == "Cr"
    assert np.all(m[~cr] == 0) and np.allclose(np.abs(m[cr]), 1.1)
    assert (m[cr] > 0).any() and (m[cr] < 0).any()
    moved = atoms.copy()
    moved.rattle(0.3, seed=2)
    assert np.array_equal(requested_moments(moved, SPEC, {"Cr": 1.1}, "random_signs", 7)[:, 2], m)
    assert np.array_equal(
        pattern_signs(atoms[:10], "random_signs", 7), pattern_signs(atoms, "random_signs", 7)[:10]
    )
    assert not np.array_equal(
        pattern_signs(atoms, "random_signs", 8), pattern_signs(atoms, "random_signs", 7)
    )


def test_pattern_skipped_without_moments():
    hf = bulk("Hf", "hcp", a=3.2, c=5.06)  # no two-sublattice order, and no moment to sign
    assert not requested_moments(hf, SPEC, {"Cr": 0.9}, "afm_sublattice").any()


def test_site_moments_take_precedence():
    atoms = _cr(2)
    atoms.set_initial_magnetic_moments([0.5] * len(atoms))
    m = requested_moments(atoms, SPEC, {"Cr": 0.9}, "afm_sublattice")
    assert np.allclose(m[:, 2], 0.5)
