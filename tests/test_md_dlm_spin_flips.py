"""Disordered-local-moment sign re-draws in the HydraGNN MD sampler."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write

from matsim_agents.workflows.active_learning.config import MDConfig, SeedSourceConfig
from matsim_agents.workflows.active_learning.md_sampler import _sample_seed


class _MomentRecorder(Calculator):
    """Zero energy and forces; records the initial moments of every evaluation."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, sizes):
        super().__init__()
        self.sizes = {k: float(v) for k, v in sizes.items()}
        self.seen: list[np.ndarray] = []

    def starting_moments(self, atoms):
        if "initial_magmoms" in atoms.arrays:
            m = atoms.get_initial_magnetic_moments()
            if m.ndim == 2:
                return m
        else:
            m = np.array([self.sizes.get(s, 0.0) for s in atoms.get_chemical_symbols()])
        return np.stack([np.zeros_like(m), np.zeros_like(m), m], axis=1)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.seen.append(atoms.get_initial_magnetic_moments().copy())
        self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}


def _seed(tmp_path):
    atoms = bulk("Cr", "bcc", a=2.88, cubic=True).repeat((2, 2, 2))
    symbols = atoms.get_chemical_symbols()
    symbols[0] = symbols[1] = "W"
    atoms.set_chemical_symbols(symbols)
    path = tmp_path / "seed.extxyz"
    write(path, atoms)
    return str(path)


def _cfg(tmp_path, **kw):
    return MDConfig(
        seed_source=SeedSourceConfig(kind="paths", paths=[tmp_path / "seed.extxyz"]),
        n_steps=12,
        sample_every=4,
        temperature_K=1500.0,
        **kw,
    )


def _run(tmp_path, calc, **kw):
    seed = _seed(tmp_path)
    return _sample_seed(_cfg(tmp_path, **kw), calc, seed, tmp_path, np.random.default_rng(7))


def test_signs_redrawn_every_spin_flip_time_half_up(tmp_path):
    calc = _MomentRecorder({"Cr": 0.5, "W": 0.0})
    cands = _run(tmp_path, calc, timestep_fs=1.0, dlm_spin_flip_fs=5.0)
    states = {tuple(m) for m in calc.seen}
    assert len(states) == 3  # drawn at steps 0, 5 and 10
    for m in calc.seen:
        assert np.all(m[:2] == 0.0)  # W carries no moment
        assert sorted(np.abs(m[2:])) == [0.5] * 14
        assert np.sum(m > 0) == 7 and np.sum(m < 0) == 7
    # Sampled frames carry the pattern they were evaluated at, for the QE labels.
    for c in cands:
        assert c.metadata["dlm_spin_flip_fs"] == 5.0
        assert np.abs(c.atoms.get_initial_magnetic_moments()[2:]).tolist() == [0.5] * 14


def test_thermostat_noise_unchanged_by_spin_flips(tmp_path):
    a = _run(tmp_path, _MomentRecorder({"Cr": 0.5}), dlm_spin_flip_fs=2.0)
    b = _run(tmp_path, _MomentRecorder({"Cr": 0.5}))
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.atoms.positions, y.atoms.positions)
    assert "dlm_spin_flip_fs" not in b[0].metadata


def test_spin_flips_refused_without_magnetic_calculator(tmp_path):
    from ase.calculators.emt import EMT

    with pytest.raises(ValueError, match="magnetic HydraGNN"):
        _run(tmp_path, EMT(), dlm_spin_flip_fs=5.0)


def test_spin_flip_time_must_be_a_multiple_of_the_timestep(tmp_path):
    with pytest.raises(ValueError, match="multiple of timestep_fs"):
        _cfg(tmp_path, timestep_fs=2.0, dlm_spin_flip_fs=5.0)
    assert _cfg(tmp_path, timestep_fs=0.5, dlm_spin_flip_fs=5.0).spin_flip_steps == 10


def test_zero_timestep_is_a_validation_error(tmp_path):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="timestep_fs"):
        _cfg(tmp_path, timestep_fs=0.0, dlm_spin_flip_fs=5.0)


def test_collinear_vector_seed_moments_are_replaced(tmp_path):
    atoms = bulk("Cr", "bcc", a=2.88, cubic=True).repeat((2, 2, 2))
    m = np.zeros((len(atoms), 3))
    m[:, 2] = 0.5
    atoms.set_initial_magnetic_moments(m)  # (N, 3) collinear seed
    write(tmp_path / "seed.extxyz", atoms)
    calc = _MomentRecorder({"Cr": 0.5})
    _sample_seed(
        _cfg(tmp_path, dlm_spin_flip_fs=5.0),
        calc,
        str(tmp_path / "seed.extxyz"),
        tmp_path,
        np.random.default_rng(7),
    )
    assert all(s.shape == (16,) and np.sum(s > 0) == 8 for s in calc.seen)
