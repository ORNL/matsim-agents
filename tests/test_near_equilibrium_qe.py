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

"""Near-equilibrium QE labelling: resume and collect only reuse results of the same frame."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nq = _load("scripts/datasets/near_equilibrium_qe.py", "near_equilibrium_qe")


def _build(tmp_path, a=3.18, seed=0, extra=()):
    out = tmp_path / f"build-{a}-{seed}-{len(extra)}"
    assert (
        nq.main(
            [
                "build",
                "--element",
                "W",
                "--lattice",
                "bcc",
                "--a",
                str(a),
                "--seed",
                str(seed),
                "--supercell",
                "2",
                "2",
                "2",
                "--n-sheared-rattles",
                "1",
                "--out",
                str(out),
                *extra,
            ]
        )
        == 0
    )
    return out / "structures.extxyz"


def _qe_yaml(tmp_path, name="qe.yaml", **over):
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir(exist_ok=True)
    if not (pseudo / "W.pbe.UPF").exists():
        (pseudo / "W.pbe.UPF").write_text("<UPF version=1/>\n")
    cfg = {
        "pw_bin": "/x/pw.x",
        "pw_wrapper": "/x/wrap.sh",
        "pseudo_dir": str(pseudo),
        "ecutwfc_ry": 80.0,
        **over,
    }
    path = tmp_path / name
    path.write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()))
    return path


def _settings(path):
    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.core.yamlio import load_yaml_mapping

    return nq.qe_settings_fingerprint(QEBackendConfig(**load_yaml_mapping(path)))


def _write_result(workdir, f, settings_sha, *, converged=True, stress=True, structure=None):
    rec = {
        "frame_id": f.info["frame_id"],
        "structure_sha256": structure or nq.structure_fingerprint(f),
        "qe_settings_sha256": settings_sha,
        "converged": converged,
        "energy_eV": -10.0,
        "forces_eV_per_A": np.zeros((len(f), 3)).tolist(),
        "stress_eV_per_A3": np.zeros(6).tolist() if stress else None,
    }
    path = Path(workdir) / f.info["frame_id"] / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return path


def test_settings_fingerprint_ignores_the_binary_but_not_the_physics(tmp_path):
    base = _settings(_qe_yaml(tmp_path))
    assert _settings(_qe_yaml(tmp_path, "gpu.yaml", pw_bin="/y/pw.x", pw_wrapper="/y/w.sh")) == base
    assert _settings(_qe_yaml(tmp_path, "cut.yaml", ecutwfc_ry=90.0)) != base


def test_settings_fingerprint_ignores_the_checkpoint_policy(tmp_path):
    # Turning checkpoint/restart on must not make earlier labels look stale.
    base = _settings(_qe_yaml(tmp_path))
    on = "{enabled: true, margin_sec: 900}"
    assert _settings(_qe_yaml(tmp_path, "ck.yaml", checkpoint=on)) == base


def test_lux_job_enables_qe_checkpoints_with_a_job_end():
    text = (ROOT / "deployments/lux/jobs/job-near-eq-qe-lux.sh").read_text()
    assert "checkpoint: {enabled: ${QE_CHECKPOINT:-true}" in text
    assert "export SLURM_JOB_END_TIME" in text


def test_settings_fingerprint_follows_template_and_pseudopotential_contents(tmp_path):
    template = tmp_path / "pw.tmpl"
    template.write_text("ecutwfc = 80\n")
    qe_yaml = _qe_yaml(tmp_path, pw_template=str(template))
    base = _settings(qe_yaml)
    template.write_text("ecutwfc = 90\n")  # same path, other cutoff
    edited = _settings(qe_yaml)
    assert edited != base
    (tmp_path / "pseudo" / "W.pbe.UPF").write_text("<UPF version=2/>\n")  # replaced in place
    assert _settings(qe_yaml) != edited
    # With an explicit mapping only the mapped UPFs count; without one, any UPF in pseudo_dir
    # may be picked, so a new file changes the fingerprint.
    explicit = _qe_yaml(tmp_path, "explicit.yaml", pseudopotentials="{W: W.pbe.UPF}")
    mapped, auto = _settings(explicit), _settings(qe_yaml)
    (tmp_path / "pseudo" / "Mo.pbe.UPF").write_text("<UPF/>\n")
    assert _settings(explicit) == mapped
    assert _settings(qe_yaml) != auto


def test_collect_treats_results_without_a_settings_fingerprint_as_stale(tmp_path, capsys):
    from ase.io import read

    new_path = _build(tmp_path)
    frames = read(new_path, index=":")
    work = tmp_path / "runs"
    for f in frames[1:]:
        _write_result(work, f, "q")
    _write_result(work, frames[0], None)  # labelled before fingerprints were recorded
    out = tmp_path / "labelled.extxyz"
    capsys.readouterr()
    args = ["collect", "--structures", str(new_path), "--workdir", str(work), "--out", str(out)]
    assert nq.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["stale"] == [frames[0].info["frame_id"]]
    assert len(read(out, index=":")) == len(frames) - 1


def test_rattle_kspacing_changes_only_the_rattled_supercells(tmp_path):
    from ase.io import read

    default = read(_build(tmp_path), index=":")
    coarse = read(_build(tmp_path, extra=("--rattle-kspacing", "0.3")), index=":")
    # The k-point reference cells come last (see the next test); the frames before are unchanged.
    coarse = coarse[: len(default)]
    assert [f.info["frame_id"] for f in default] == [f.info["frame_id"] for f in coarse]
    for d, c in zip(default, coarse, strict=True):
        assert np.array_equal(d.positions, c.positions)
        if d.info["family"] == "rattle":
            # 2x2x2 supercell of a = 3.18 A: |b| = 2 pi / 6.36 = 0.988/A -> ceil(0.988 / 0.3) = 4
            assert list(nq._frame_kpts(c)) == [4, 4, 4]
            assert list(nq._frame_kpts(d)) == [9, 9, 9]
            assert nq.structure_fingerprint(d) != nq.structure_fingerprint(c)
        else:
            assert nq.structure_fingerprint(d) == nq.structure_fingerprint(c)


def test_rattle_kspacing_appends_kpoint_references_after_the_other_frames(tmp_path):
    from ase.io import read

    default = read(_build(tmp_path), index=":")
    coarse = read(_build(tmp_path, extra=("--rattle-kspacing", "0.3")), index=":")
    refs = coarse[len(default) :]
    assert refs and all(f.info["family"] == nq.KREF_FAMILY for f in refs)
    # One coarse/dense pair per distinct rattle strain: 3 volume strains + 1 sheared cell.
    assert len(refs) == 2 * (len(nq.RATTLE_VOLUME_STRAINS) + 1)
    by_id = {f.info["frame_id"]: f for f in refs}
    for r in (f for f in coarse if f.info["family"] == "rattle"):
        c, d = by_id[r.info["kref_coarse"]], by_id[r.info["kref_dense"]]
        assert list(nq._frame_kpts(c)) == [8, 8, 8]  # 4x4x4 on the 2x2x2 supercell
        assert list(nq._frame_kpts(d)) == list(nq._frame_kpts(default[0]))
        assert len(c) == len(d) == 2  # the conventional bcc cell
        # The reference is the strained unit cell of the rattled supercell.
        assert np.allclose(c.cell.array * 2, r.cell.array)
    # Without a coarser rattle mesh there is nothing to correct.
    assert all(f.info["family"] != nq.KREF_FAMILY for f in default)


def test_collect_puts_rattled_frames_on_the_dense_mesh(tmp_path, capsys):
    from ase.io import read

    path = _build(tmp_path, extra=("--rattle-kspacing", "0.3"))
    frames = read(path, index=":")
    work = tmp_path / "runs"
    for f in frames:
        _write_result(work, f, "q")
    rattle = next(f for f in frames if f.info["family"] == "rattle")
    for role, e, s in (("kref_coarse", -10.0, 0.0), ("kref_dense", -10.2, 0.01)):
        p = work / rattle.info[role] / "result.json"
        rec = json.loads(p.read_text())
        rec["energy_eV"], rec["stress_eV_per_A3"] = e, [s] * 3 + [0.0] * 3
        p.write_text(json.dumps(rec))
    out = tmp_path / "labelled.extxyz"
    args = ["collect", "--structures", str(path), "--workdir", str(work), "--out", str(out)]
    assert nq.main(args) == 0
    got = {f.info["frame_id"]: f for f in read(out, index=":")}
    assert all(f.info["family"] != nq.KREF_FAMILY for f in got.values())
    a = got[rattle.info["frame_id"]]
    de = len(rattle) * (-10.2 - -10.0) / 2  # per-atom difference of the 2-atom reference cells
    assert a.get_potential_energy() == pytest.approx(-10.0 + de)
    assert a.get_stress()[:3] == pytest.approx([0.01] * 3)
    assert a.info["kpoint_correction_eV"] == pytest.approx(de)
    # A rattle frame whose references are not labelled yet is held back.
    (work / rattle.info["kref_dense"] / "result.json").unlink()
    capsys.readouterr()
    assert nq.main(args) == 1
    assert rattle.info["frame_id"] in json.loads(capsys.readouterr().out)["failed"]


def test_structure_fingerprint_changes_with_the_lattice_constant(tmp_path):
    from ase.io import read

    a = read(_build(tmp_path, a=3.18), index=":")
    b = read(_build(tmp_path, a=3.20), index=":")
    assert a[0].info["frame_id"] == b[0].info["frame_id"]
    assert nq.structure_fingerprint(a[0]) != nq.structure_fingerprint(b[0])


def test_only_complete_matching_results_are_reused(tmp_path):
    from ase.io import read

    f = read(_build(tmp_path), index="0")
    s_fp, q_fp = nq.structure_fingerprint(f), "q"
    path = _write_result(tmp_path, f, q_fp)
    assert nq.reusable_result(path, s_fp, q_fp)
    assert not nq.reusable_result(path, s_fp, "other-settings")
    assert not nq.reusable_result(path, "other-structure", q_fp)
    assert not nq.reusable_result(_write_result(tmp_path, f, q_fp, converged=False), s_fp, q_fp)
    assert not nq.reusable_result(_write_result(tmp_path, f, q_fp, stress=False), s_fp, q_fp)
    rec = json.loads(path.read_text())
    rec.pop("structure_sha256")
    path.write_text(json.dumps(rec))  # a result without fingerprints is recomputed
    assert not nq.reusable_result(path, s_fp, q_fp)


def test_label_reruns_failed_and_stale_frames(tmp_path, monkeypatch):
    from ase.io import read

    from matsim_agents.backends.dft import qe as qe_mod
    from matsim_agents.backends.dft.base import DFTResult

    structures = _build(tmp_path)
    frames = read(structures, index=":")[:4]
    structures = tmp_path / "four.extxyz"
    from ase.io import write

    write(structures, frames, format="extxyz")
    frames = read(structures, index=":")
    qe_yaml = _qe_yaml(tmp_path)
    q_fp = _settings(qe_yaml)
    work = tmp_path / "runs"
    _write_result(work, frames[0], q_fp)  # done: skipped
    _write_result(work, frames[1], q_fp, converged=False)  # timed out: retried
    _write_result(work, frames[2], "old-settings")  # other QE settings: retried
    ran = []

    class _FakeQE:
        def __init__(self, cfg):
            pass

        def run_one(self, spec):
            ran.append(spec.job_id)
            n = len(spec.atoms)
            return DFTResult(
                "qe",
                spec.work_dir,
                0,
                True,
                -1.0,
                np.zeros((n, 3)),
                np.zeros(6),
                n,
                1.0,
                None,
                None,
            )

    monkeypatch.setattr(qe_mod, "QEBackend", _FakeQE)
    args = argparse.Namespace(
        qe_config=str(qe_yaml),
        structures=str(structures),
        workdir=str(work),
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
    assert nq.label(args) == 0
    assert sorted(ran) == sorted(f.info["frame_id"] for f in frames[1:])
    rec = json.loads((work / frames[1].info["frame_id"] / "result.json").read_text())
    assert rec["structure_sha256"] == nq.structure_fingerprint(frames[1])
    assert rec["qe_settings_sha256"] == q_fp


def test_collect_refuses_results_of_another_structure(tmp_path, capsys):
    from ase.io import read

    old = read(_build(tmp_path, a=3.18), index=":")
    new_path = _build(tmp_path, a=3.20)
    new = read(new_path, index=":")
    work = tmp_path / "runs"
    for f in new[1:]:
        _write_result(work, f, "q")
    _write_result(work, old[0], "q")  # same frame_id, labels of the a=3.18 cell
    out = tmp_path / "labelled.extxyz"
    capsys.readouterr()  # drop the build summaries
    assert (
        nq.main(
            ["collect", "--structures", str(new_path), "--workdir", str(work), "--out", str(out)]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert report["stale"] == [new[0].info["frame_id"]]
    assert len(read(out, index=":")) == len(new) - 1


def test_collect_refuses_mixed_qe_settings(tmp_path):
    new_path = _build(tmp_path)
    from ase.io import read

    frames = read(new_path, index=":")
    work = tmp_path / "runs"
    for i, f in enumerate(frames):
        _write_result(work, f, "a" if i else "b")
    assert (
        nq.main(
            [
                "collect",
                "--structures",
                str(new_path),
                "--workdir",
                str(work),
                "--out",
                str(tmp_path / "o.extxyz"),
            ]
        )
        == 1
    )


def test_lux_job_reports_cpu_labelling_failures():
    text = (ROOT / "deployments/lux/jobs/job-near-eq-qe-lux.sh").read_text()
    cpu = re.search(r"\nrun_cpu\(\) \{.*?\n(.*?)\n\}\n", text, re.S).group(1)
    assert "|| true" not in cpu
    assert "|| st=1" in cpu and 'return "${st}"' in cpu
    assert 'wait "${cpu_pid}" || rc=1' in text


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_qha_mesh_is_gamma_free_for_every_size(n):
    ev = _load("scripts/diagnostics/mlip_physics_eval.py", "mlip_physics_eval")
    k = ev._mp_mesh(n)
    assert k.shape == (n**3, 3)
    assert np.all(np.abs(k) <= 0.5)
    assert not np.any(np.all(np.isclose(k, 0.0), axis=1))
    assert len({tuple(np.round(np.mod(x, 1.0), 9)) for x in k}) == n**3
