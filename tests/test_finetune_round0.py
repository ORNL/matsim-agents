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

"""Round-0 generator of the HydraGNN fine-tuning dataset and magnetic labelling of its frames."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r0 = _load("scripts/datasets/finetune_round0.py", "finetune_round0")
nq = r0.nq


def test_signed_numbers_and_formula_order():
    assert r0.signed(1) == "p010"
    assert r0.signed(-2) == "m020"
    assert r0.signed(0) == "p000"
    assert r0.formula(["Mo", "W", "Cr", "W"]) == "W2Cr1Mo1"


def test_names_are_checked_against_the_atoms():
    sym = ["W"] * 27 + ["Cr"] * 27
    assert (
        r0.frame_name("bin", sym, "sqs01", "eos-m020", "afm") == "r0-bin-W27Cr27-sqs01-eos-m020-afm"
    )
    with pytest.raises(ValueError, match="formula"):
        r0.check_name("r0-bin-W28Cr26-sqs01-eq-nm", sym)
    with pytest.raises(ValueError, match="order"):
        r0.check_name("r0-bin-Cr27W27-sqs01-eq-nm", sym)
    with pytest.raises(ValueError):
        r0.check_name("r0-bin-W27Cr27-sqs01-eq+1-nm", sym)
    with pytest.raises(ValueError, match="unknown"):
        r0.check_name("r0-bin-W27Cr27-sqs01-eq-xm", sym)


def test_magnetic_states_follow_the_cr_content():
    r = r0.Round()
    assert r.states(r.element("W", "bcc")) == ("nm",)
    assert r.states(r.element("Cr", "bcc")) == ("nm", "fm", "afm")
    assert r.states(r.alloy({"W": 53, "Cr": 1}, "sub", 1)) == ("nm", "fm")
    assert r.states(r.alloy({"W": 27, "Cr": 27}, "rnd", 1)) == ("nm", "fm", "afm")


def test_afm_start_is_the_b2_pattern_of_the_ideal_cell_on_cr_only():
    r = r0.Round()
    key = r.alloy({"W": 27, "Cr": 27}, "rnd", 1)
    ideal, a, _ = r.structures[key]
    fid = r.add("0-D", "bin", key, "rat01", "afm", rattle=(0.05, 1))
    frame = r.frames[-1][1]
    start = frame.arrays[nq.START_MAG_ARRAY]
    cr = np.array(frame.get_chemical_symbols()) == "Cr"
    assert np.all(start[~cr] == 0)
    np.testing.assert_allclose(np.abs(start[cr]), r0.START_MAG)
    np.testing.assert_array_equal(np.sign(start[cr]), r0.sublattice_sign(ideal, a)[cr])
    assert r.meta[fid]["rattle_sigma_A"] == 0.05


def test_rebuilt_frames_are_identical_and_duplicates_are_refused():
    def one():
        r = r0.Round()
        key = r.alloy({"W": 27, "Mo": 27}, "sqs", 1)
        r.add("0-D", "bin", key, "eq", "nm")
        r.add("0-D", "bin", key, "rat01", "nm", rattle=(0.05, 1))
        return r

    a, b = one(), one()
    assert a.meta == b.meta
    assert a.meta["r0-bin-W27Mo27-sqs01-eq-nm"]["sqs"]["seed"] >= 0
    with pytest.raises(ValueError, match="duplicate"):
        a.add("0-D", "bin", "W27Mo27-sqs01", "eq", "nm")


def test_strains_are_symmetric_and_shear_is_engineering():
    eps = r0.voigt("yz", 0.01)
    assert eps[1, 2] == eps[2, 1] == 0.005
    r = r0.Round()
    key = r.element("W", "bcc")
    r.add("0-A", "el", key, "eos-p010", "nm", eps=r0.iso(0.01))
    vol = r.frames[-1][1].get_volume()
    np.testing.assert_allclose(vol, r.structures[key][0].get_volume() * 1.01**3)


def test_build_refuses_ids_of_another_round(tmp_path, monkeypatch):
    other = tmp_path / "round-1"
    other.mkdir()
    (other / "manifest.json").write_text(json.dumps({"frames": {"r0-el-W54-bcc-eq-nm": {}}}))
    assert r0.other_round_ids(tmp_path / "round-0") == {"r0-el-W54-bcc-eq-nm"}


def _qe_yaml(tmp_path):
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir(exist_ok=True)
    for el in ("W", "Cr"):
        (pseudo / f"{el}.pbe.UPF").write_text("<UPF version=1/>\n")
    path = tmp_path / "qe.yaml"
    path.write_text(
        f"pw_bin: /x/pw.x\npw_wrapper: /x/wrap.sh\npseudo_dir: {pseudo}\necutwfc_ry: 80.0\n"
    )
    return path


def _frames(tmp_path):
    from ase.io import read, write

    r = r0.Round()
    key = r.alloy({"W": 27, "Cr": 27}, "rnd", 1)
    for mag in ("nm", "afm"):
        r.add("0-E", "bin", key, "eq", mag)
    path = tmp_path / "structures.extxyz"
    write(path, [a for _, a in r.frames], format="extxyz")
    return path, read(path, index=":")


def _args(tmp_path, structures, **over):
    base = dict(
        qe_config=str(_qe_yaml(tmp_path)),
        structures=str(structures),
        workdir=str(tmp_path / "runs"),
        min_atoms=1,
        max_atoms=10**6,
        limit=None,
        slots=1,
        gpu=False,
        ranks=1,
        threads=1,
        node_devices=8,
        gpus_per_slot=1,
        device_offset=0,
        frames=None,
    )
    return argparse.Namespace(**{**base, **over})


@pytest.fixture
def fake_qe(monkeypatch):
    from matsim_agents.backends.dft import qe as qe_mod
    from matsim_agents.backends.dft.base import DFTResult

    specs = []

    class _FakeQE:
        def __init__(self, cfg):
            self.cfg = cfg

        def run_one(self, spec):
            specs.append(spec)
            n = len(spec.atoms)
            mag = None
            if spec.magnetic_config is not None:
                mag = 2.0 * np.asarray(spec.atoms.arrays[nq.START_MAG_ARRAY]) / r0.START_MAG
            return DFTResult(
                "qe", spec.work_dir, 0, True, -1.0, np.zeros((n, 3)), np.zeros(6), n, 1.0, None, mag
            )

    monkeypatch.setattr(qe_mod, "QEBackend", _FakeQE)
    return specs


def test_label_passes_the_magnetic_start_and_collect_keeps_the_moments(tmp_path, fake_qe, capsys):
    from ase.io import read

    structures, frames = _frames(tmp_path)
    assert nq.label(_args(tmp_path, structures)) == 0
    by_id = {s.job_id: s for s in fake_qe}
    nm, afm = (f.info["frame_id"] for f in frames)
    assert by_id[nm].magnetic_config is None
    cfg = by_id[afm].magnetic_config
    start = frames[1].arrays[nq.START_MAG_ARRAY]
    np.testing.assert_allclose(cfg.qe_starting_magnetization, start)
    assert nq.structure_fingerprint(frames[0]) != nq.structure_fingerprint(frames[1])
    rec = json.loads((tmp_path / "runs" / afm / "result.json").read_text())
    assert rec["magnetic_state"] == "afm"
    np.testing.assert_allclose(rec["magmoms_muB"], 2.0 * start / r0.START_MAG)
    out = tmp_path / "labelled.extxyz"
    assert (
        nq.main(
            [
                "collect",
                "--structures",
                str(structures),
                "--workdir",
                str(tmp_path / "runs"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    from matsim_agents.backends.mlip.hydragnn_magnetic import labelled_moments

    got = {a.info["frame_id"]: a for a in read(out, index=":")}
    np.testing.assert_allclose(labelled_moments(got[afm])[:, -1], rec["magmoms_muB"])
    np.testing.assert_allclose(labelled_moments(got[nm]), 0.0)


def test_collect_fails_spin_polarized_frames_without_moments(tmp_path, fake_qe, capsys):
    from ase.io import read

    structures, frames = _frames(tmp_path)
    assert nq.label(_args(tmp_path, structures)) == 0
    nm, afm = (f.info["frame_id"] for f in frames)
    path = tmp_path / "runs" / afm / "result.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "magmoms_muB": None}))
    out = tmp_path / "labelled.extxyz"
    argv = ["collect", "--structures", str(structures), "--workdir", str(tmp_path / "runs")]
    capsys.readouterr()
    assert nq.main([*argv, "--out", str(out)]) == 1
    assert json.loads(capsys.readouterr().out)["failed"] == [afm]
    assert [a.info["frame_id"] for a in read(out, index=":")] == [nm]


def test_frames_file_selects_and_rejects_unknown_ids(tmp_path, fake_qe):
    structures, frames = _frames(tmp_path)
    ids = tmp_path / "ids.txt"
    ids.write_text(frames[1].info["frame_id"] + "\n")
    assert nq.label(_args(tmp_path, structures, frames_file=str(ids))) == 0
    assert [s.job_id for s in fake_qe] == [frames[1].info["frame_id"]]
    ids.write_text("r0-bin-W27Cr27-rnd09-eq-nm\n")
    with pytest.raises(SystemExit, match="not in"):
        nq.label(_args(tmp_path, structures, frames_file=str(ids)))


def test_refuse_stale_keeps_results_of_another_structure(tmp_path, fake_qe):
    structures, frames = _frames(tmp_path)
    path = tmp_path / "runs" / frames[0].info["frame_id"] / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"structure_sha256": "other", "qe_settings_sha256": "x"}))
    assert nq.label(_args(tmp_path, structures, refuse_stale=True)) == 2
    assert fake_qe == []
    assert json.loads(path.read_text())["structure_sha256"] == "other"
    assert nq.label(_args(tmp_path, structures)) == 0  # default: rerun in place
    assert len(fake_qe) == 2


def test_relax_targets_cover_the_15_equiatomic_binaries():
    targets = r0.relax_targets()
    assert len(targets) == 15
    cr = dict(targets)["W27Cr27-sqs01"]
    assert cr == [f"r0-bin-W27Cr27-sqs01-eq-{m}" for m in ("nm", "fm", "afm")]
    assert dict(targets)["W27Mo27-sqs01"] == [
        "r0-bin-W27Mo27-sqs01-eq-nm",
        "r0-bin-W27Mo27-sqs01-eq-fm",
    ]


def test_relax_refuses_a_relaxation_of_another_start_frame_or_protocol(tmp_path, monkeypatch):
    from ase.build import bulk
    from ase.io import write

    from matsim_agents.backends.dft import qe_relax

    calls = []
    monkeypatch.setattr(qe_relax, "run_pw", lambda *a, **k: calls.append(a))
    round_dir = tmp_path / "round-0"
    cands = dict(r0.relax_targets())["W27Cr27-sqs01"]
    frames = []
    for i, fid in enumerate(cands):
        a = bulk("W", "bcc", a=3.2 + 0.01 * i, cubic=True)
        a.info.update(frame_id=fid, mag=fid.rsplit("-", 1)[1], kpts=" ".join(map(str, r0.KPTS)))
        frames.append(a)
    round_dir.mkdir()
    write(round_dir / "structures.extxyz", frames, format="extxyz")
    qe_yaml = _qe_yaml(tmp_path)
    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.core.yamlio import load_yaml_mapping

    cfg = QEBackendConfig(**load_yaml_mapping(qe_yaml)).model_copy(update={"kpts": r0.KPTS})
    sha = nq.qe_settings_fingerprint(cfg)
    for i, a in enumerate(frames):
        d = round_dir / "runs" / a.info["frame_id"]
        d.mkdir(parents=True)
        rec = {
            "converged": True,
            "energy_eV": -1.0 - i,
            "forces_eV_per_A": [[0.0] * 3] * len(a),
            "stress_eV_per_A3": [0.0] * 6,
            "structure_sha256": nq.structure_fingerprint(a),
            "qe_settings_sha256": sha,
        }
        (d / "result.json").write_text(json.dumps(rec))
    ground = cands[-1]
    good = {
        "converged": True,
        "from_frame": ground,
        "start_structure_sha256": nq.structure_fingerprint(frames[-1]),
        "qe_settings_sha256": sha,
    }
    assert r0.relax_record_matches(good, ground, frames[-1], sha)
    relax_dir = round_dir / "runs" / ground.replace("-eq-", "-relax-")
    relax_dir.mkdir()
    stale = {**good, "qe_settings_sha256": "old protocol"}
    (relax_dir / "result.json").write_text(json.dumps(stale))
    args = argparse.Namespace(round_dir=str(round_dir), qe_config=str(qe_yaml), shard=None)
    assert r0.relax(args) == 2
    assert calls == []
    assert json.loads((relax_dir / "result.json").read_text()) == stale
    for key in ("from_frame", "start_structure_sha256"):
        assert not r0.relax_record_matches({**good, key: "other"}, ground, frames[-1], sha)


def test_relax_does_not_wait_for_a_collapsed_fm_start(tmp_path, monkeypatch, capsys):
    from ase.build import bulk
    from ase.io import write

    from matsim_agents.backends.dft import qe_relax
    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.backends.dft.qe_fm_collapse import STOP_REASON
    from matsim_agents.core.yamlio import load_yaml_mapping

    monkeypatch.setattr(qe_relax, "run_pw", lambda *a, **k: None)
    round_dir = tmp_path / "round-0"
    cands = dict(r0.relax_targets())["W27Cr27-sqs01"]
    frames = []
    for i, fid in enumerate(cands):
        a = bulk("W", "bcc", a=3.2 + 0.01 * i, cubic=True)
        a.info.update(frame_id=fid, mag=fid.rsplit("-", 1)[1], kpts=" ".join(map(str, r0.KPTS)))
        frames.append(a)
    round_dir.mkdir()
    write(round_dir / "structures.extxyz", frames, format="extxyz")
    qe_yaml = _qe_yaml(tmp_path)
    cfg = QEBackendConfig(**load_yaml_mapping(qe_yaml)).model_copy(update={"kpts": r0.KPTS})
    sha = nq.qe_settings_fingerprint(cfg)
    for i, a in enumerate(frames):
        d = round_dir / "runs" / a.info["frame_id"]
        d.mkdir(parents=True)
        rec = {
            "converged": True,
            "energy_eV": -1.0 - i,
            "forces_eV_per_A": [[0.0] * 3] * len(a),
            "stress_eV_per_A3": [0.0] * 6,
            "structure_sha256": nq.structure_fingerprint(a),
            "qe_settings_sha256": sha,
        }
        if a.info["mag"] == "fm":
            rec = {**rec, "converged": False, "energy_eV": None, "stop_reason": STOP_REASON}
        (d / "result.json").write_text(json.dumps(rec))
    # a stale relaxation of the ground (afm) makes relax stop after selecting the targets
    relax_dir = round_dir / "runs" / cands[-1].replace("-eq-", "-relax-")
    relax_dir.mkdir()
    (relax_dir / "result.json").write_text(json.dumps({"from_frame": "other"}))
    args = argparse.Namespace(round_dir=str(round_dir), qe_config=str(qe_yaml), shard=None)
    assert r0.relax(args) == 2
    out = capsys.readouterr().out
    assert "[relax] 1 ready," in out and "W27Cr27-sqs01'" not in out.split("refusing")[0]


def test_smoke_frames_label_and_collect(tmp_path, fake_qe):
    from ase.io import read

    assert r0.smoke(argparse.Namespace(out=str(tmp_path / "smoke"))) == 0
    structures = tmp_path / "smoke" / "structures.extxyz"
    frames = read(structures, index=":")
    assert all({"frame_id", "family", "mag"} <= set(f.info) for f in frames)
    small = tmp_path / "small.extxyz"
    from ase.io import write

    write(small, frames[:3], format="extxyz")
    assert nq.label(_args(tmp_path, small)) == 0
    out = tmp_path / "labelled.extxyz"
    argv = ["collect", "--structures", str(small), "--workdir", str(tmp_path / "runs")]
    assert nq.main([*argv, "--out", str(out)]) == 0
    assert len(read(out, index=":")) == 3


def test_moment_error_accepts_zero_nm_moments_and_needs_one_per_atom_otherwise():
    assert r0.moment_error("nm", None, 2) is None
    assert r0.moment_error("nm", [0.0, 0.0], 2) is None
    assert "NM run" in r0.moment_error("nm", [0.1, 0.0], 2)
    assert r0.moment_error("afm", [0.5, -0.5], 2) is None
    assert r0.moment_error("afm", [0.0, -0.0], 2) is None
    assert r0.moment_error("fm", None, 2)
    assert r0.moment_error("fm", [0.5], 2)
