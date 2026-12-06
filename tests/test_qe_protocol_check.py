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

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "qe_protocol_check", ROOT / "scripts/datasets/qe_protocol_check.py"
)
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

C11, C12, C44 = 520.0, 200.0, 150.0  # GPa


def _label(frames, scale=1.0, pressure_offset=0.0):
    out = []
    for f in frames:
        f = f.copy()
        s = np.zeros(6)
        if f.info["family"] == "cutoff-elastic":
            amp = f.info["amp"]
            if f.info["voigt"] == 0:
                s[:3] = [C11 * amp, C12 * amp, C12 * amp]
            else:
                s[3] = C44 * amp
        s = (s * scale + pressure_offset) / pc.GPA
        f.calc = SinglePointCalculator(f, energy=0.0, forces=np.zeros((len(f), 3)), stress=s)
        out.append(f)
    return out


@pytest.fixture
def built(tmp_path):
    assert pc.main(["cutoff-build", "--element", "W", "--a", "3.184", "--out", str(tmp_path)]) == 0
    return read(tmp_path / "structures.extxyz", index=":", format="extxyz")


def test_cij_recovered_from_stress(built):
    r = pc.cij_from_frames(_label(built))
    assert (
        r["C11_GPa"] == pytest.approx(C11)
        and r["C12_GPa"] == pytest.approx(C12)
        and r["C44_GPa"] == pytest.approx(C44)
    )


def test_compare_passes_when_equal_and_fails_when_shifted(built, tmp_path):
    write(tmp_path / "a.extxyz", _label(built))
    write(tmp_path / "b.extxyz", _label(built))
    write(tmp_path / "c.extxyz", _label(built, scale=1.10))
    common = ["--out", str(tmp_path / "r.json")]
    assert (
        pc.main(
            [
                "cutoff-compare",
                "--a",
                str(tmp_path / "a.extxyz"),
                "--b",
                str(tmp_path / "b.extxyz"),
                *common,
            ]
        )
        == 0
    )
    assert (
        pc.main(
            [
                "cutoff-compare",
                "--a",
                str(tmp_path / "c.extxyz"),
                "--b",
                str(tmp_path / "b.extxyz"),
                *common,
            ]
        )
        == 1
    )
    # a rigid pressure offset (Pulay-like) is caught by the stress check, not by C_ij
    write(tmp_path / "d.extxyz", _label(built, pressure_offset=1.0))
    assert (
        pc.main(
            [
                "cutoff-compare",
                "--a",
                str(tmp_path / "d.extxyz"),
                "--b",
                str(tmp_path / "b.extxyz"),
                *common,
            ]
        )
        == 1
    )


def test_magnetism_summary():
    def recs(gain_per_atom):
        out = []
        for a, e in ((2.7, -1.0), (2.85, -1.2), (3.0, -1.1)):
            out += [
                {"a": a, "state": "nm", "converged": True, "energy_eV": 2 * e, "natoms": 2},
                {
                    "a": a,
                    "state": "afm",
                    "converged": True,
                    "energy_eV": 2 * (e + gain_per_atom),
                    "natoms": 2,
                },
            ]
        return out

    assert pc.magnetism_summary(recs(-0.05), 5.0)["verdict"] == "AFM_MATTERS"
    assert pc.magnetism_summary(recs(-0.001), 5.0)["verdict"] == "NM_ACCEPTABLE"
    assert pc.magnetism_summary(recs(0.0)[:2], 5.0)["verdict"] == "INCOMPLETE"
    bad = recs(-0.05)
    bad[1]["converged"] = False  # an unconverged state is never used
    assert (
        pc.magnetism_summary(bad, 5.0)["verdict"] == "INCOMPLETE"
    )  # 2 complete lattice constants left


def test_afm_configuration_builds():
    from matsim_agents.science.magnetism.generators import bcc_afm

    (a, atoms), *_ = list(pc._mag_cells("Cr", 2.846))
    cfg = bcc_afm(atoms, "t", a, {"Cr": 1.0})
    assert sorted(cfg.initial_moments_muB) == [-1.0, 1.0]


def test_afm_configuration_writes_qe_starting_magnetization():
    from matsim_agents.backends.dft.qe_magnetic import build_magnetic_types

    (a, atoms), *_ = list(pc._mag_cells("Cr", 2.846))
    cfg = pc.afm_config(atoms, "Cr", a, 0.1)
    types = build_magnetic_types(atoms, cfg, {"Cr": "Cr.upf"})
    assert sorted(round(float(t.starting_magnetization), 3) for t in types.types) == [-0.1, 0.1]


def _alloy_cell():
    from ase.build import bulk

    atoms = bulk("W", "bcc", a=3.16, cubic=True).repeat((3, 3, 3))
    atoms.symbols[[0, 7, 20]] = "Cr"
    atoms.symbols[[3]] = "V"
    atoms.new_array("atom_id", np.arange(len(atoms)))
    return atoms


def test_alloy_magnetic_configs_put_moments_on_the_element_only():
    from matsim_agents.backends.dft.qe_magnetic import build_magnetic_types

    atoms = _alloy_cell()
    assert pc.alloy_magnetic_config(atoms, "f", "nm", "Cr", 0.1) is None
    pp = {"W": "W.upf", "Cr": "Cr.upf", "V": "V.upf"}
    for state, signs in (("fm", [1, 1, 1]), ("alt", [1, -1, 1])):
        cfg = pc.alloy_magnetic_config(atoms, "f", state, "Cr", 0.1)
        m = np.asarray(cfg.initial_moments_muB)
        cr = np.array(atoms.get_chemical_symbols()) == "Cr"
        assert np.allclose(m[cr], 0.1 * np.array(signs))
        assert np.all(m[~cr] == 0)
        types = build_magnetic_types(atoms, cfg, pp)
        got = sorted(round(float(t.starting_magnetization), 3) for t in types.types)
        assert min(got) == (-0.1 if state == "alt" else 0.0) and max(got) == 0.1


def test_alloy_magnetic_config_refuses_a_frame_without_the_element():
    atoms = _alloy_cell()
    with pytest.raises(SystemExit):
        pc.alloy_magnetic_config(atoms, "f", "fm", "Fe", 0.1)


def test_alloy_magnetism_summary():
    def rec(state, e, ok=True):
        return {"frame_id": "f", "formula": "x", "state": state, "converged": ok,
                "energy_eV": 54 * e, "natoms": 54}  # fmt: skip

    rep = pc.alloy_magnetism_summary([rec("nm", -10.0), rec("fm", -10.0005),
                                      rec("alt", -10.002)], 1.0)  # fmt: skip
    assert rep["verdict"] == "MAGNETISM_MATTERS"
    assert rep["minimum_dE_meV_per_atom"] == pytest.approx(-2.0)
    rep = pc.alloy_magnetism_summary([rec("nm", -10.0), rec("fm", -10.0002)], 1.0)
    assert rep["verdict"] == "NM_ACCEPTABLE"
    rep = pc.alloy_magnetism_summary([rec("nm", -10.0), rec("fm", -11.0, ok=False)], 1.0)
    assert rep["verdict"] == "INCOMPLETE"  # an unconverged state is never used
