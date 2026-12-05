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

import pytest
import yaml
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones

from matsim_agents.backends.mlip import gate
from matsim_agents.backends.mlip.committee import disagreement, scan

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = yaml.safe_load(
    (ROOT / "benchmarks/refractory_physics/gate_thresholds.yaml").read_text()
)
PHYS = yaml.safe_load((ROOT / "benchmarks/refractory_physics/gate.yaml").read_text())
REF = yaml.safe_load((ROOT / "benchmarks/refractory_physics/pbe.yaml").read_text())
ELEMENTS = ["W", "Ta", "Cr"]


def _qualify():
    spec = importlib.util.spec_from_file_location(
        "qgate", ROOT / "scripts/diagnostics/mlip_qualification_gate.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.qualify


class FakeCfg:
    def __init__(self, files, ident="fake:v1"):
        self._files, self._ident = files, ident

    def model_files(self):
        return list(self._files)

    def model_identifier(self):
        return self._ident


def _good_physics(scale=1.0):
    crystals = {}
    for el in ELEMENTS:
        vs = {
            p: {"model": REF[el][p] * scale, "reference": REF[el][p], "rel_err": scale - 1.0}
            for p in PHYS["tolerances"]
            if p in REF[el]
        }
        crystals[el] = {
            "vs_reference": vs,
            "equilibrium": {"relax_converged": True, "residual_stress_GPa": [0.0, 0.0, 0.0]},
            "eos": {"B_EOS_GPa": 100.0, "fit_rms_meV_per_atom": 0.1},
            "elastic": {"B_Voigt_GPa": 100.0, "mechanically_stable": True, "converged": True},
            "phonons": {"min_mesh_THz": 0.0, "dynamically_stable": True, "linearity_max_dTHz": 0.0},
            "qha": {"points": [{"T_K": 300, "alpha_L_1e-6_per_K": 5.0}]},
        }
    return {"crystals": crystals}


def _ext(ok=True):
    return {
        "gate": {"extensive": ok, "zero_forces": True},
        "model": {"test": {"energy_per_atom_mae_after_mean_shift": 0.01, "force_mae": 0.05}},
    }


def _checks(physics, ext_ok=True):
    checks = gate.from_verdict(_qualify()(physics, PHYS, None, ELEMENTS))
    for el in ELEMENTS:
        checks += gate.evaluate_extensivity(_ext(ext_ok), THRESHOLDS, el)
    return checks


def test_accurate_model_passes():
    assert gate.decide(_checks(_good_physics(1.0)))["passed"]


def test_bulk_modulus_off_by_factor_fails():
    v = gate.decide(_checks(_good_physics(0.4)))
    assert not v["passed"]
    assert any("B_EOS_GPa [W]" in f for f in v["failed"])


def test_imaginary_phonons_fail():
    p = _good_physics()
    p["crystals"]["W"]["phonons"]["dynamically_stable"] = False
    assert "dynamically_stable [W]" in gate.decide(_checks(p))["failed"]


def test_missing_element_is_a_failure():
    p = _good_physics()
    del p["crystals"]["Ta"]
    assert "present [Ta]" in gate.decide(_checks(p))["failed"]


def test_not_extensive_fails():
    assert not gate.decide(_checks(_good_physics(), ext_ok=False))["passed"]


def test_record_is_tied_to_the_model(tmp_path):
    ckpt = tmp_path / "model.pk"
    ckpt.write_bytes(b"weights-1")
    cfg = FakeCfg([ckpt])
    rec = gate.build_record(_checks(_good_physics()), gate.model_hash(cfg), THRESHOLDS, {})
    path = tmp_path / "q.json"
    gate.write_record(rec, path)
    assert gate.verify_record(path, cfg)["verdict"]["passed"]
    ckpt.write_bytes(b"weights-2")  # retrained or edited
    with pytest.raises(gate.GateError, match="requalify"):
        gate.verify_record(path, cfg)
    with pytest.raises(gate.GateError, match="no qualification record"):
        gate.verify_record(tmp_path / "absent.json", cfg)


def test_failed_record_never_verifies(tmp_path):
    ckpt = tmp_path / "model.pk"
    ckpt.write_bytes(b"w")
    cfg = FakeCfg([ckpt])
    rec = gate.build_record(_checks(_good_physics(0.4)), gate.model_hash(cfg), THRESHOLDS, {})
    gate.write_record(rec, tmp_path / "q.json")
    with pytest.raises(gate.GateError, match="FAILED"):
        gate.verify_record(tmp_path / "q.json", cfg)


def test_unpinnable_model_is_refused(tmp_path):
    with pytest.raises(gate.GateError):
        gate.model_hash(FakeCfg([]))
    with pytest.raises(gate.GateError, match="missing"):
        gate.model_hash(FakeCfg([tmp_path / "nope"]))


def test_committee_flags_disagreement_only():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.05, seed=1)
    same = disagreement([EMT(), EMT()], atoms, energy_tol_eV_per_atom=1e-6, force_tol_eV_per_A=1e-6)
    assert not same.flagged and same.energy_std_per_atom == pytest.approx(0, abs=1e-12)
    far = disagreement(
        [EMT(), LennardJones(sigma=2.3, epsilon=0.3)],
        atoms,
        energy_tol_eV_per_atom=0.01,
        force_tol_eV_per_A=0.1,
    )
    assert far.flagged and len(far.reasons) == 2
    assert [
        r.flagged
        for r in scan(
            [EMT(), EMT()], [atoms, atoms], energy_tol_eV_per_atom=1, force_tol_eV_per_A=1
        )
    ] == [False, False]
    with pytest.raises(ValueError):
        disagreement([EMT()], atoms, energy_tol_eV_per_atom=1, force_tol_eV_per_A=1)
