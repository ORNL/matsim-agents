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

"""Physics eval in a magnetic state: every evaluated structure carries the requested moments."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ase.calculators.emt import EMT

ROOT = Path(__file__).resolve().parents[1]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load("scripts/diagnostics/mlip_physics_eval.py", "mlip_physics_eval_magnetic")


def test_evaluation_evidence_survives_failure_and_versions_retries(tmp_path):
    import json
    from types import SimpleNamespace

    from matsim_agents.core.hashing import sha256_file

    config = tmp_path / "model.yaml"
    config.write_text("mlip: {}\n")
    args = SimpleNamespace(out=tmp_path / "physics.json", mlip_config=config, reference=[])
    report = {"crystals": {}}
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        ev._evaluation_evidence(args, report) as directory,
    ):
        (directory / "forces.json").write_text("[1, 2, 3]")
        raise RuntimeError("interrupted")
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["files"]["forces.json"] == sha256_file(directory / "forces.json")
    with ev._evaluation_evidence(args, {}) as retry:
        assert retry != directory
    assert (directory / "forces.json").exists()


class RecordingEMT(EMT):
    """EMT that records the moment pattern of every structure it is asked about."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def calculate(self, atoms=None, properties=("energy",), system_changes=None):
        m = atoms.get_initial_magnetic_moments()
        self.seen.append((len(atoms), tuple(np.round(m, 6))))
        super().calculate(atoms, properties, system_changes or ["positions", "numbers", "cell"])


@pytest.mark.parametrize(
    ("spec", "n", "moments"),
    [
        ("Cu:bcc:2.88", 1, [0.0]),
        ("Cu:bcc:2.88:nm", 1, [0.0]),
        ("Cu:bcc:2.88:fm=2.0", 1, [2.0]),
        ("Cu:bcc:2.88:afm=1.1", 2, [1.1, -1.1]),
        ("Cu:hcp:2.55:1.62", 2, [0.0, 0.0]),
        ("Cu:hcp:2.55:1.62:fm=0.5", 2, [0.5, 0.5]),
    ],
)
def test_crystal_spec_sets_cell_and_moments(spec, n, moments):
    atoms = ev._crystal(spec)
    assert len(atoms) == n
    assert np.allclose(atoms.get_initial_magnetic_moments(), moments)


@pytest.mark.parametrize("spec", ["Cr:bcc:2.88", "Cr:bcc:2.88:nm", "Hf:hcp:3.2:1.58"])
def test_nm_specs_carry_explicit_zero_moments(spec):
    """A magnetic model reads per-site moments; nm (and the default) must not need a map."""
    from matsim_agents.backends.mlip.hydragnn_magnetic import magnetic_spec, requested_moments

    atoms = ev._crystal(spec)
    assert "initial_magmoms" in atoms.arrays
    mspec = magnetic_spec(
        num_radial=4,
        cutoff=4.0,
        hidden_dim=8,
        moment_scale=1.0,
        magnetizable_elements=["Cr", "Hf"],
    )
    assert not requested_moments(atoms, mspec).any()


@pytest.mark.parametrize(
    "spec",
    [
        "Cu:fcc:3.6:afm=1.0",
        "Hf:hcp:3.2:1.58:afm=1.0",
        "Hf:hcp:3.2:afm=1.0",
        "Cu:bcc:2.88:afm=-1",
        "Cu:bcc:2.88:xm=1",
        "Cu:bcc:2.88:1.6",
    ],
)
def test_bad_magnetic_specs_are_refused(spec):
    with pytest.raises(ValueError):
        ev._crystal(spec)


def test_afm_state_reaches_relax_eos_elastic_and_phonon_supercells(tmp_path):
    calc = RecordingEMT()
    args = argparse.Namespace(
        fmax=1e-3,
        relax_steps=50,
        eos_strains=[-0.01, 0.0, 0.01, 0.02, -0.02],
        supercell=[2, 2, 2],
        hcp_supercell=[2, 2, 2],
        deltas=[0.01],
        mesh=2,
        qha=False,
    )
    res = ev.evaluate(calc, "Cu:bcc:2.88:afm=1.1", args, tmp_path)
    assert res["magnetic"] == {"state": "afm", "moment_muB": 1.1}
    assert res["cell_sites"] == 2
    sizes = {n for n, _ in calc.seen}
    assert sizes == {2, 16}  # the two-site cell and its 2x2x2 phonon supercell
    for n, m in calc.seen:
        assert m == (1.1, -1.1) * (n // 2)
