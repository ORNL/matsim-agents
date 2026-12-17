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
    cfg = SimpleNamespace(model_files=lambda: [])
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        ev._evaluation_evidence(args, report, cfg) as directory,
    ):
        (directory / "forces.json").write_text("[1, 2, 3]")
        raise RuntimeError("interrupted")
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["files"]["forces.json"] == sha256_file(directory / "forces.json")
    with ev._evaluation_evidence(args, {}, cfg) as retry:
        assert retry != directory
    assert (directory / "forces.json").exists()


@pytest.mark.parametrize("backend", ["hydragnn", "hydragnn-auto", "mace", "uma"])
def test_evidence_hashes_resolved_backend_artifacts(tmp_path, monkeypatch, backend):
    import json
    import sys
    from types import SimpleNamespace

    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.core.hashing import sha256_file

    model = tmp_path / "weights.pt"
    model.write_bytes(b"selected weights")
    logdir = tmp_path / "logdir"
    logdir.mkdir()
    (logdir / "config.json").write_text("{}")
    monkeypatch.setenv("EVAL_MODEL_DIR", str(logdir))
    blocks = {
        "hydragnn": {
            "backend": "hydragnn",
            "logdir": "${EVAL_MODEL_DIR}",
            "checkpoint": str(model),
        },
        "hydragnn-auto": {"backend": "hydragnn", "logdir": "${EVAL_MODEL_DIR}"},
        "mace": {"backend": "mace", "family": "checkpoint", "model": str(model)},
        "uma": {"backend": "uma", "model_name": str(model)},
    }
    if backend == "hydragnn-auto":

        def find_checkpoint(directory, checkpoint):
            assert directory == str(logdir)
            assert checkpoint is None
            return str(model)

        monkeypatch.setitem(
            sys.modules,
            "inference_random_structures",
            SimpleNamespace(find_checkpoint=find_checkpoint),
        )
    config = tmp_path / "model.yaml"
    config.write_text(json.dumps({"mlip": blocks[backend]}))
    cfg = load_mlip_config(config)
    args = SimpleNamespace(out=tmp_path / "physics.json", mlip_config=config, reference=[])
    with ev._evaluation_evidence(args, {}, cfg) as directory:
        pass
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["model_artifact_sha256"][str(model)] == sha256_file(model)
    if backend.startswith("hydragnn"):
        assert str(logdir / "config.json") in manifest["model_artifact_sha256"]


@pytest.mark.parametrize("stage", ["_eos", "_elastic"])
def test_completed_diagnostics_survive_later_failure(tmp_path, monkeypatch, stage):
    import json

    atoms = ev._crystal("Cu:bcc:2.88")
    atoms.calc = EMT()
    monkeypatch.setattr(ev, "_relax_cell", lambda *args: (atoms, True))
    monkeypatch.setattr(ev, "_eos", lambda *args: {"B_EOS_GPa": 123.0})

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("interrupted")

    monkeypatch.setattr(ev, stage, interrupt)
    args = argparse.Namespace(fmax=1e-3, relax_steps=1, eos_strains=[0.0])
    with pytest.raises(KeyboardInterrupt):
        ev.evaluate(atoms.calc, "Cu:bcc:2.88", args, tmp_path)
    assert (tmp_path / "relaxed.extxyz").is_file()
    properties = json.loads((tmp_path / "properties.json").read_text())
    assert properties["equilibrium"]["relax_converged"]
    if stage == "_elastic":
        assert properties["eos"]["B_EOS_GPa"] == 123.0


@pytest.mark.parametrize("kind", ["scalar", "vector", "missing", "invalid"])
def test_per_atom_prediction_records_are_explicit(tmp_path, kind):
    import json

    from ase.calculators.calculator import Calculator, all_changes

    class MomentCalculator(Calculator):
        implemented_properties = ["energy"] + ([] if kind == "missing" else ["magmoms"])

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": 0.0}
            if kind != "missing":
                self.results["magmoms"] = {
                    "scalar": np.array([1.2, -1.1]),
                    "vector": np.array([[0.1, 0.2, 1.2], [0.0, 0.0, -1.1]]),
                    "invalid": np.array([np.nan, 0.0]),
                }[kind]

    atoms = ev._crystal("Cu:bcc:2.88:afm=2.0")
    atoms.calc = ev._recording_calculator(MomentCalculator(), tmp_path, "test-model")
    atoms.get_potential_energy()
    atoms.positions[0, 0] += 0.01
    atoms.get_potential_energy()
    rows = [
        json.loads(line)
        for line in (tmp_path / "magnetic-predictions.jsonl").read_text().splitlines()
    ]
    assert [row["evaluation_index"] for row in rows] == [0, 1]
    assert rows[0]["positions_A"] != rows[1]["positions_A"]
    prediction = rows[0]["predicted_magnetic_moments"]
    assert prediction["atom_indices"] == [0, 1]
    assert prediction["symbols"] == ["Cu", "Cu"]
    assert prediction["units"] == "muB"
    assert prediction["model_identifier"] == "test-model"
    if kind in {"scalar", "vector"}:
        assert prediction["status"] == "available"
        assert prediction["values"] != rows[0]["initial_magmoms_muB"]
        assert prediction["convention"] == (
            "signed_collinear" if kind == "scalar" else "cartesian_vector"
        )
    else:
        assert prediction["status"] == ("unavailable" if kind == "missing" else "invalid")
        assert prediction["values"] is None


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
    import json

    rows = [
        json.loads(line)
        for line in (tmp_path / "magnetic-predictions.jsonl").read_text().splitlines()
    ]
    assert {len(row["positions_A"]) for row in rows} == {2, 16}
    assert res["equilibrium"]["predicted_magnetic_moments"]["status"] == "unavailable"
    assert res["magnetic_prediction_evidence"]["units"] == "muB"
