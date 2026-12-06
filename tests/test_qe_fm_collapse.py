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

"""A ferromagnetic pw.x start whose total moment collapsed is stopped and gives no label."""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from matsim_agents.backends.dft import qe as qe_module
from matsim_agents.backends.dft import qe_fm_collapse as fmc
from matsim_agents.backends.dft.base import DFTJobSpec, DFTResult
from matsim_agents.backends.dft.config import QEBackendConfig
from matsim_agents.execution.placement import ProcessLaunch

ROOT = Path(__file__).resolve().parents[1]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nq = _load("scripts/datasets/near_equilibrium_qe.py", "near_equilibrium_qe_fm")

CFG = fmc.FMCollapseConfig(min_iterations=4, window=3, poll_sec=0.1)


def _scf(totals):
    return "".join(
        f"     iteration # {i + 1}\n     total magnetization       =    {m:.2f} Bohr mag/cell\n"
        for i, m in enumerate(totals)
    )


def _mag(start, mode="custom_collinear"):
    return SimpleNamespace(
        spin_polarized=True, mode=mode, qe_starting_magnetization=start, initial_moments_muB=None
    )


def test_ferromagnetic_start_is_one_sign_of_nonzero_starts():
    assert fmc.is_ferromagnetic_start(_mag((0.1, 0.1, 0.0)))
    assert fmc.is_ferromagnetic_start(_mag((-0.1, -0.1)))
    assert not fmc.is_ferromagnetic_start(_mag((0.1, -0.1)))  # AFM / DLM: zero total expected
    assert not fmc.is_ferromagnetic_start(_mag((0.1, 0.1), mode="ferrimagnetic"))
    assert not fmc.is_ferromagnetic_start(None)
    assert not fmc.is_ferromagnetic_start(SimpleNamespace(spin_polarized=False))


def test_collapse_needs_the_whole_window_after_min_iterations():
    collapsed = [13.5, 6.0, 0.05, 0.02, 0.01, 0.0]
    found = fmc.find_collapse(_scf(collapsed), CFG)
    assert found is not None and found.iteration == 5 and found.window_max_muB == 0.05
    # too early: the window holds from iteration 3, but min_iterations is 4
    assert fmc.find_collapse(_scf([0.0, 0.0, 0.0]), CFG) is None
    # one iteration above the threshold restarts the window
    assert fmc.find_collapse(_scf([5.0, 0.0, 0.0, 0.5, 0.0, 0.0]), CFG) is None


def test_a_dilute_moment_is_not_a_collapse():
    # one Cr moment in a W or Ta cell: about 1 muB per cell whatever the cell size
    assert fmc.find_collapse(_scf([3.0] + [0.8] * 50), CFG) is None
    assert fmc.find_collapse(_scf([3.0] + [0.8] * 50), fmc.FMCollapseConfig()) is None


def test_scientific_notation_totals_are_read():
    text = "total magnetization       =   -1.2E-03 Bohr mag/cell\n"
    assert fmc.total_magnetizations(text) == [-1.2e-3]


def _script(tmp_path, body):
    path = tmp_path / "launcher.sh"
    path.write_text("#!/bin/bash\n" + body)
    return ["bash", str(path)]


def test_run_watched_stops_a_collapsed_run(tmp_path):
    argv = _script(
        tmp_path,
        "i=0; while true; do i=$((i+1)); "
        'echo "     total magnetization       =     0.00 Bohr mag/cell"; sleep 0.02; done\n',
    )
    t0 = time.monotonic()
    rc, timed_out, found = fmc.run_watched(
        argv,
        cwd=str(tmp_path),
        stdout_path=str(tmp_path / "pw.out"),
        timeout_sec=60,
        env=None,
        cfg=CFG,
    )
    assert found is not None and not timed_out
    assert time.monotonic() - t0 < 30
    assert rc is not None


def test_run_watched_leaves_a_finished_run_alone(tmp_path):
    argv = _script(tmp_path, 'echo "     total magnetization = 8.00 Bohr mag/cell"; exit 3\n')
    rc, timed_out, found = fmc.run_watched(
        argv,
        cwd=str(tmp_path),
        stdout_path=str(tmp_path / "pw.out"),
        timeout_sec=60,
        env=None,
        cfg=CFG,
    )
    assert (rc, timed_out, found) == (3, False, None)
    assert "8.00" in (tmp_path / "pw.out").read_text()


def test_run_watched_times_out(tmp_path):
    argv = _script(tmp_path, "sleep 30\n")
    rc, timed_out, found = fmc.run_watched(
        argv,
        cwd=str(tmp_path),
        stdout_path=str(tmp_path / "pw.out"),
        timeout_sec=0.3,
        env=None,
        cfg=CFG,
    )
    assert (rc, timed_out, found) == (qe_module.TIMEOUT_RETURN_CODE, True, None)


# ----- QEBackend.run_one ---------------------------------------------------------------------


def _backend(tmp_path, monkeypatch, watched):
    atoms = Atoms("Cr2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((2, 3)))
    monkeypatch.setattr(qe_module, "ase_read", lambda *a, **k: atoms)

    def write_input(atoms, settings, path, **kwargs):
        Path(path).write_text("&CONTROL\n/\n")

    monkeypatch.setattr(qe_module, "write_pw_input", write_input)
    monkeypatch.setattr(qe_module, "_parse_site_moments", lambda *a: None)

    def run_watched(argv, *, cwd, stdout_path, timeout_sec, env, cfg):
        watched.append(cwd)
        Path(stdout_path).write_text(_scf([10.0] + [0.0] * 60))
        return -15, False, fmc.find_collapse(Path(stdout_path).read_text(), cfg)

    def run(argv, **kwargs):
        kwargs["stdout"].write("JOB DONE.\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(fmc, "run_watched", run_watched)
    monkeypatch.setattr(qe_module.subprocess, "run", run)
    cfg = QEBackendConfig(pw_bin="/x/pw.x", pw_wrapper="/x/w.sh", pseudo_dir="/x", kpts=(2, 2, 2))
    backend = qe_module.QEBackend(cfg)
    monkeypatch.setattr(backend, "_settings_for", lambda atoms: object())
    return backend, atoms


def _spec(tmp_path, atoms, mag):
    launch = ProcessLaunch(hosts=("h",), devices=(), ranks_per_node=1, threads_per_rank=1)
    return DFTJobSpec("j", atoms, str(tmp_path / "run"), launch=launch, magnetic_config=mag)


def test_run_one_stops_a_collapsed_ferromagnetic_start(tmp_path, monkeypatch):
    watched = []
    backend, atoms = _backend(tmp_path, monkeypatch, watched)
    res = backend.run_one(_spec(tmp_path, atoms, _mag((0.1, 0.1))))
    assert watched and res.stop_reason == fmc.STOP_REASON and not res.converged
    assert res.notes.startswith("fm_collapsed: ferromagnetic start")


def test_run_one_does_not_watch_other_starts(tmp_path, monkeypatch):
    watched = []
    backend, atoms = _backend(tmp_path, monkeypatch, watched)
    for mag in (None, _mag((0.1, -0.1))):
        res = backend.run_one(_spec(tmp_path, atoms, mag))
        assert res.stop_reason is None
    assert not watched
    backend.cfg = backend.cfg.model_copy(
        update={"fm_collapse": fmc.FMCollapseConfig(enabled=False)}
    )
    assert backend.run_one(_spec(tmp_path, atoms, _mag((0.1, 0.1)))).stop_reason is None
    assert not watched


# ----- near_equilibrium_qe.py label / collect ------------------------------------------------


def _fm_frames(tmp_path):
    from ase.build import bulk
    from ase.io import read, write

    frames = []
    for i, mag in enumerate(("nm", "fm")):
        a = bulk("W", "bcc", a=3.18, cubic=True)
        a.info.update(frame_id=f"W2-{mag}", family="eq", kpts="2 2 2", mag=mag)
        if mag == "fm":
            a.set_array(nq.START_MAG_ARRAY, np.full(len(a), 0.1))
        a.positions += 0.001 * i
        frames.append(a)
    path = tmp_path / "s.extxyz"
    write(path, frames, format="extxyz")
    return path, read(path, index=":")


def _qe_yaml(tmp_path):
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    (pseudo / "W.pbe.UPF").write_text("<UPF version=1/>\n")
    path = tmp_path / "qe.yaml"
    path.write_text(f"pw_bin: /x/pw.x\npw_wrapper: /x/w.sh\npseudo_dir: {pseudo}\necutwfc_ry: 80\n")
    return path


def _args(qe_yaml, structures, work):
    return argparse.Namespace(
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


def _settings(qe_yaml):
    from matsim_agents.core.yamlio import load_yaml_mapping

    return nq.qe_settings_fingerprint(QEBackendConfig(**load_yaml_mapping(qe_yaml)))


def test_fm_collapse_policy_is_not_part_of_the_settings_fingerprint(tmp_path):
    from matsim_agents.core.yamlio import load_yaml_mapping

    qe_yaml = _qe_yaml(tmp_path)
    cfg = QEBackendConfig(**load_yaml_mapping(qe_yaml))
    other = cfg.model_copy(update={"fm_collapse": fmc.FMCollapseConfig(window=5)})
    assert nq.qe_settings_fingerprint(cfg) == nq.qe_settings_fingerprint(other)


def test_label_records_a_collapse_and_never_reruns_it(tmp_path, monkeypatch, capsys):
    structures, frames = _fm_frames(tmp_path)
    qe_yaml = _qe_yaml(tmp_path)
    work = tmp_path / "runs"
    ran = []

    class _FakeQE:
        def __init__(self, cfg):
            pass

        def run_one(self, spec):
            ran.append(spec.job_id)
            n = len(spec.atoms)
            if spec.job_id.endswith("-fm"):
                return DFTResult(
                    "qe",
                    spec.work_dir,
                    -15,
                    False,
                    None,
                    None,
                    None,
                    n,
                    1.0,
                    None,
                    None,
                    notes="fm_collapsed: ...",
                    stop_reason=fmc.STOP_REASON,
                )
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

    monkeypatch.setattr(qe_module, "QEBackend", _FakeQE)
    assert nq.label(_args(qe_yaml, structures, work)) == 0  # a collapse is not a failure
    rec = json.loads((work / "W2-fm" / "result.json").read_text())
    assert rec["stop_reason"] == fmc.STOP_REASON
    ran.clear()
    assert nq.label(_args(qe_yaml, structures, work)) == 0
    assert ran == []
    out = tmp_path / "labelled.extxyz"
    collect_args = argparse.Namespace(structures=str(structures), workdir=str(work), out=str(out))
    assert nq.collect(collect_args) == 0
    text = capsys.readouterr().out
    report = json.loads(text[text.rindex("{\n") :])
    assert report["collapsed_fm_no_label"] == ["W2-fm"] and report["failed"] == []
    from ase.io import read

    assert [a.info["frame_id"] for a in read(out, index=":")] == ["W2-nm"]


def test_label_classifies_an_old_unconverged_fm_run_from_its_output(tmp_path, monkeypatch):
    structures, frames = _fm_frames(tmp_path)
    qe_yaml = _qe_yaml(tmp_path)
    sha = _settings(qe_yaml)
    work = tmp_path / "runs"
    for f, totals in ((frames[1], [12.0] + [0.03] * 299),):
        d = work / f.info["frame_id"]
        d.mkdir(parents=True)
        (d / "pw.out").write_text(_scf(totals) + "convergence NOT achieved after 300 iterations\n")
        (d / "result.json").write_text(
            json.dumps(
                {
                    "frame_id": f.info["frame_id"],
                    "structure_sha256": nq.structure_fingerprint(f),
                    "qe_settings_sha256": sha,
                    "converged": False,
                    "return_code": 0,
                    "notes": "SCF did not converge",
                }
            )
        )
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

    monkeypatch.setattr(qe_module, "QEBackend", _FakeQE)
    assert nq.label(_args(qe_yaml, structures, work)) == 0
    assert ran == ["W2-nm"]
    rec = json.loads((work / "W2-fm" / "result.json").read_text())
    assert rec["stop_reason"] == fmc.STOP_REASON
    assert "classified from the existing pw.out" in rec["notes"]


def test_an_unconverged_fm_run_that_kept_its_moment_is_rerun(tmp_path, monkeypatch):
    structures, frames = _fm_frames(tmp_path)
    qe_yaml = _qe_yaml(tmp_path)
    sha = _settings(qe_yaml)
    d = tmp_path / "runs" / "W2-fm"
    d.mkdir(parents=True)
    (d / "pw.out").write_text(_scf([12.0] * 300))
    (d / "result.json").write_text(
        json.dumps(
            {
                "frame_id": "W2-fm",
                "structure_sha256": nq.structure_fingerprint(frames[1]),
                "qe_settings_sha256": sha,
                "converged": False,
            }
        )
    )
    path = d / "result.json"
    assert not nq._classify_collapsed(
        path, frames[1], nq.structure_fingerprint(frames[1]), sha, fmc.FMCollapseConfig()
    )
    assert "stop_reason" not in json.loads(path.read_text())
