"""Constant-pressure option of the AL MD sampler."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read, write
from pydantic import ValidationError

from matsim_agents.workflows.active_learning.config import MDConfig, SeedSourceConfig
from matsim_agents.workflows.active_learning.md_sampler import _sample_seed


class _NoStress(EMT):
    implemented_properties = ["energy", "forces"]


def _run(tmp_path, *, a=3.61, calc=None, **kw):
    path = tmp_path / "seed.extxyz"
    write(path, bulk("Cu", "fcc", a=a, cubic=True).repeat((3, 3, 3)))
    cfg = {"n_steps": 600, "sample_every": 50, "temperature_K": 300.0, "timestep_fs": 2.0, **kw}
    cfg = MDConfig(seed_source=SeedSourceConfig(kind="paths", paths=[path]), **cfg)
    return _sample_seed(cfg, calc or EMT(), str(path), tmp_path, np.random.default_rng(3))


NPT = {"thermostat": "npt-berendsen", "pressure_coupling_fs": 200.0, "bulk_modulus_GPa": 140.0}


def _mean_volume(cands):
    return float(np.mean([c.atoms.get_volume() for c in cands[len(cands) // 2 :]]))


def test_npt_expands_with_temperature_and_nvt_keeps_the_cell(tmp_path):
    cold, hot = (_mean_volume(_run(tmp_path, temperature_K=t, **NPT)) for t in (100.0, 900.0))
    assert 1.01 < hot / cold < 1.10
    nvt = _run(tmp_path, temperature_K=900.0)
    assert np.ptp([c.atoms.get_volume() for c in nvt]) == 0.0
    assert "volume_change" not in nvt[0].metadata


def test_npt_pressure_compresses_and_is_recorded(tmp_path):
    free, pressed = _run(tmp_path, **NPT), _run(tmp_path, pressure_GPa=10.0, **NPT)
    assert _mean_volume(pressed) < 0.97 * _mean_volume(free)
    assert pressed[0].metadata["pressure_GPa"] == 10.0
    last = pressed[-1]
    seed_volume = 27 * 3.61**3
    assert last.metadata["volume_change"] == pytest.approx(
        last.atoms.get_volume() / seed_volume - 1
    )

    saved = read(tmp_path / "traj_seed.extxyz", index=-1)
    for info in (last.atoms.info, saved.info):
        assert info["pressure_GPa"] == 10.0
        assert info["volume_change"] == pytest.approx(last.metadata["volume_change"])


def test_npt_stops_at_the_volume_limit(tmp_path):
    full = _run(tmp_path, a=3.9, **{**NPT, "max_volume_change": 0.9})
    stopped = _run(tmp_path, a=3.9, **{**NPT, "max_volume_change": 0.05})
    assert len(full) == 12 and len(stopped) < 12
    assert all(abs(c.metadata["volume_change"]) <= 0.05 for c in stopped)


def test_npt_expansion_is_not_counted_as_drift(tmp_path):
    cands = _run(
        tmp_path,
        a=3.9,
        temperature_K=50.0,
        max_displacement_A=0.5,
        **{**NPT, "max_volume_change": 0.9},
    )
    assert len(cands) == 12


def test_npt_needs_stress(tmp_path):
    with pytest.raises(ValueError, match="stress"):
        _run(tmp_path, calc=_NoStress(), **NPT)


@pytest.mark.parametrize(
    "kw", [{"pressure_GPa": 1.0}, {"thermostat": "npt-berendsen", "pressure_coupling_fs": 5.0}]
)
def test_inconsistent_npt_settings_are_refused(tmp_path, kw):
    with pytest.raises(ValidationError):
        _run(tmp_path, **kw)
