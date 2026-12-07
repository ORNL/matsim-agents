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

"""A collapsed FM start, or an unconverged spin-polarized SCF, is rerun with the fallback mixing."""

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
from matsim_agents.backends.dft import qe_checkpoint as qck
from matsim_agents.backends.dft import qe_fm_collapse as fmc
from matsim_agents.backends.dft import qe_scf_fallback as fb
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


def test_segments_accumulate_toward_a_collapse_only_with_a_work_dir(tmp_path):
    # two short segments: the window holds only across both, and only the stateful call joins them
    assert fmc.find_collapse(_scf([13.5, 6.0, 0.05]), CFG, str(tmp_path)) is None
    found = fmc.find_collapse(_scf([0.02, 0.01, 0.0]), CFG, str(tmp_path))
    assert found is not None and found.iteration == 5
    assert fmc.find_collapse(_scf([0.02, 0.01, 0.0]), CFG) is None
    assert (tmp_path / ".fm_collapse_state.json").exists()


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


def _watch(tmp_path, argv, cfg=CFG, timeout=60):
    exits = [str(tmp_path / "pwscf.EXIT"), str(tmp_path / "tmp" / "pwscf.EXIT")]
    out = fmc.run_watched(
        argv,
        cwd=str(tmp_path),
        stdout_path=str(tmp_path / "pw.out"),
        timeout_sec=timeout,
        env=None,
        cfg=cfg,
        exit_files=exits,
    )
    return out, exits


def test_run_watched_stops_a_collapsed_run_through_its_exit_file(tmp_path):
    # pw.x checks <prefix>.EXIT every iteration, writes its density and exits 255
    argv = _script(
        tmp_path,
        "while [ ! -e pwscf.EXIT ]; do "
        'echo "     total magnetization       =     0.00 Bohr mag/cell"; sleep 0.02; done\n'
        'echo "     Program stopped by user request"; exit 255\n',
    )
    (rc, timed_out, found), exits = _watch(tmp_path, argv)
    assert found is not None and not timed_out and rc == 255
    assert "Program stopped by user request" in (tmp_path / "pw.out").read_text()
    assert not any(Path(e).exists() for e in exits)  # removed: the fallback must not stop


def test_run_watched_kills_a_run_that_ignores_its_exit_file(tmp_path):
    argv = _script(
        tmp_path,
        'while true; do echo "     total magnetization       =     0.00 Bohr mag/cell"; '
        "sleep 0.02; done\n",
    )
    cfg = CFG.model_copy(update={"exit_wait_sec": 0.5})
    t0 = time.monotonic()
    (rc, timed_out, found), exits = _watch(tmp_path, argv, cfg)
    assert found is not None and not timed_out and rc is not None
    assert time.monotonic() - t0 < 30
    assert not any(Path(e).exists() for e in exits)


def test_run_watched_leaves_a_finished_run_alone(tmp_path):
    argv = _script(tmp_path, 'echo "     total magnetization = 8.00 Bohr mag/cell"; exit 3\n')
    (rc, timed_out, found), _ = _watch(tmp_path, argv)
    assert (rc, timed_out, found) == (3, False, None)
    assert "8.00" in (tmp_path / "pw.out").read_text()


def test_run_watched_times_out(tmp_path):
    argv = _script(tmp_path, "sleep 30\n")
    (rc, timed_out, found), _ = _watch(tmp_path, argv, timeout=0.3)
    assert (rc, timed_out, found) == (qe_module.TIMEOUT_RETURN_CODE, True, None)


# ----- the fallback mixing -------------------------------------------------------------------

PW_IN = (
    "&CONTROL\n  calculation = 'scf'\n  prefix = 'pwscf'\n  outdir = './tmp'\n/\n"
    "&SYSTEM\n  ibrav = 0\n/\n"
    "&ELECTRONS\n  conv_thr         = 1.00000000d-09\n  mixing_beta      = 3.00000000d-01\n"
    "  electron_maxstep = 300\n/\n"
)


def test_fallback_changes_only_the_mixing():
    cfg = fb.SCFFallbackConfig(electron_maxstep=500)
    out = qck._namelists(fb.apply(PW_IN, cfg))
    assert out["electrons"]["mixing_mode"] == "local-TF"
    assert out["electrons"]["mixing_beta"] == 0.1
    assert out["electrons"]["electron_maxstep"] == 500
    assert out["electrons"]["conv_thr"] == 1e-9  # the accuracy is untouched
    assert fb.apply(PW_IN, cfg).count("mixing_beta") == 1
    plain = qck._namelists(fb.apply(PW_IN, fb.SCFFallbackConfig()))["electrons"]
    assert plain["electron_maxstep"] == 300


def test_set_keys_replaces_an_inline_assignment():
    text = "&CONTROL\n/\n&ELECTRONS\n  mixing_beta=0.3, conv_thr=1d-9\n/\n"
    out = qck.set_keys(text, "electrons", {"mixing_beta": "0.1"})
    got = qck._namelists(out)["electrons"]
    assert got["mixing_beta"] == 0.1 and got["conv_thr"] == 1e-9


def test_fallback_trigger():
    fm, afm = _mag((0.1, 0.1)), _mag((0.1, -0.1))
    nm = SimpleNamespace(spin_polarized=False)
    collapsed = _scf([10.0] + [0.0] * 60)
    stalled = _scf([27.0] * 300) + "     convergence NOT achieved after 300 iterations: stopping\n"
    assert fb.trigger(collapsed, fm, CFG).startswith("fm_collapsed")
    assert fb.trigger(collapsed, afm, CFG) is None  # an AFM start has a zero total anyway
    assert fb.trigger(stalled, afm, CFG) == "SCF did not converge within electron_maxstep"
    assert fb.trigger(stalled, nm, CFG) is None  # spin-polarized runs only
    assert fb.trigger(stalled, None, CFG) is None
    assert fb.trigger(_scf([12.0] * 300) + "JOB DONE.\n", fm, CFG) is None


def _save(work):
    save = work / "tmp" / "pwscf.save"
    save.mkdir(parents=True, exist_ok=True)
    (save / "data-file-schema.xml").write_text("<qes/>\n")
    (save / "charge-density.dat").write_text("rho\n")


def test_a_new_phase_starts_from_the_saved_density_not_the_old_scf(tmp_path):
    ck = qck.QECheckpointConfig(enabled=True)
    inp = tmp_path / "pw.in"
    inp.write_text(PW_IN)
    plan = qck.prepare(tmp_path, inp, ck, 7200)
    (tmp_path / "pw.out").write_text("Maximum CPU time exceeded\n")
    _save(tmp_path)
    assert qck.finish(plan, 255) == "stopped"  # the primary SCF could be resumed ...
    inp.write_text(fb.apply(PW_IN, fb.SCFFallbackConfig()))
    qck.begin_phase(tmp_path, inp, fb.PHASE, reason="why", reuse_density=True)
    assert qck.current_phase(tmp_path)["name"] == fb.PHASE
    plan = qck.prepare(tmp_path, inp, ck, 7200)
    got = qck._namelists(inp.read_text())
    # ... but not by the fallback input: from scratch on the saved density
    assert "restart_mode" not in got["control"] and got["electrons"]["startingpot"] == "file"
    assert "startingwfc" not in got["electrons"]
    assert plan.reuse_density and not plan.restart
    assert "from the saved density" in qck.status_note(plan, "done")
    # a capped segment of the fallback itself is resumed as usual
    (tmp_path / "pw.out").write_text("Maximum CPU time exceeded\n")
    assert qck.finish(plan, 255) == "stopped"
    inp.write_text(fb.apply(PW_IN, fb.SCFFallbackConfig()))
    plan = qck.prepare(tmp_path, inp, ck, 7200)
    assert plan.restart and qck._namelists(inp.read_text())["control"]["restart_mode"] == "restart"
    state = qck.load_state(tmp_path)
    assert [p["name"] for p in state["phases"]] == ["primary", fb.PHASE]
    assert state["phases"][1]["first_segment"] == 2
    # the primary input is refused from now on
    inp.write_text(PW_IN)
    try:
        qck.prepare(tmp_path, inp, ck, 7200)
    except qck.CheckpointError:
        pass
    else:
        raise AssertionError("the primary input was accepted after the fallback began")


# ----- QEBackend.run_one ---------------------------------------------------------------------

DONE = (
    "!    total energy = -1.0 Ry\n     convergence has been achieved in 40 iterations\nJOB DONE.\n"
)
STALLED = _scf([27.0] * 300) + "     convergence NOT achieved after 300 iterations: stopping\n"


def _backend(tmp_path, monkeypatch, outputs, checkpoint=False):
    """A QEBackend whose launches print ``outputs`` in turn; returns (backend, atoms, log)."""
    atoms = Atoms("Cr2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((2, 3)))
    monkeypatch.setattr(qe_module, "ase_read", lambda *a, **k: atoms)

    def write_input(atoms, settings, path, **kwargs):
        Path(path).write_text(PW_IN)

    monkeypatch.setattr(qe_module, "write_pw_input", write_input)
    monkeypatch.setattr(qe_module, "_parse_site_moments", lambda *a: None)
    log = []
    outputs = list(outputs)

    def launch(cwd, watched):
        text = outputs.pop(0)
        log.append((watched, (Path(cwd) / "pw.in").read_text()))
        _save(Path(cwd))
        return text

    def run_watched(argv, *, cwd, stdout_path, timeout_sec, env, cfg, exit_files=()):
        text = launch(cwd, True)
        Path(stdout_path).write_text(text)
        found = fmc.find_collapse(text, cfg)
        if found is not None:
            Path(stdout_path).write_text(text + "     Program stopped by user request\n")
            return 255, False, found
        return (0 if "JOB DONE." in text else 1), False, None

    def run(argv, **kwargs):
        text = launch(kwargs["cwd"], False)
        kwargs["stdout"].write(text)
        return SimpleNamespace(returncode=0 if "JOB DONE." in text or "NOT" in text else 1)

    monkeypatch.setattr(fmc, "run_watched", run_watched)
    monkeypatch.setattr(qe_module.subprocess, "run", run)
    cfg = QEBackendConfig(
        pw_bin="/x/pw.x",
        pw_wrapper="/x/w.sh",
        pseudo_dir="/x",
        kpts=(2, 2, 2),
        checkpoint=qck.QECheckpointConfig(enabled=checkpoint),
    )
    backend = qe_module.QEBackend(cfg)
    monkeypatch.setattr(backend, "_settings_for", lambda atoms: object())
    return backend, atoms, log


def _spec(tmp_path, atoms, mag):
    launch = ProcessLaunch(hosts=("h",), devices=(), ranks_per_node=1, threads_per_rank=1)
    return DFTJobSpec("j", atoms, str(tmp_path / "run"), launch=launch, magnetic_config=mag)


def _electrons(pw_in):
    return qck._namelists(pw_in)["electrons"]


def test_a_collapsed_fm_start_continues_with_the_fallback_and_gives_a_label(tmp_path, monkeypatch):
    backend, atoms, log = _backend(tmp_path, monkeypatch, [_scf([10.0] + [0.0] * 60), DONE])
    res = backend.run_one(_spec(tmp_path, atoms, _mag((0.1, 0.1))))
    assert res.converged and res.energy_eV == -1.0
    assert res.scf_fallback.startswith("scf_fallback (mixing_mode='local-TF', mixing_beta=0.1")
    assert "fm_collapsed" in res.scf_fallback
    (w1, in1), (w2, in2) = log
    assert w1 and not w2  # the fallback is not watched: its collapsed state is the label
    assert _electrons(in1)["mixing_beta"] == 0.3 and "startingpot" not in _electrons(in1)
    assert _electrons(in2)["mixing_mode"] == "local-TF"
    assert _electrons(in2)["startingpot"] == "file"  # continues from the saved density
    assert _electrons(in2)["conv_thr"] == 1e-9
    assert (tmp_path / "run" / "pw.out.primary").is_file()


def test_an_unconverged_afm_start_is_rerun_with_the_fallback(tmp_path, monkeypatch):
    backend, atoms, log = _backend(tmp_path, monkeypatch, [STALLED, DONE])
    res = backend.run_one(_spec(tmp_path, atoms, _mag((0.1, -0.1))))
    assert res.converged and "SCF did not converge" in res.scf_fallback
    assert [w for w, _ in log] == [False, False]
    assert _electrons(log[1][1])["mixing_mode"] == "local-TF"


def test_the_fallback_runs_once(tmp_path, monkeypatch):
    backend, atoms, log = _backend(tmp_path, monkeypatch, [STALLED, STALLED])
    res = backend.run_one(_spec(tmp_path, atoms, _mag((0.1, -0.1))))
    assert not res.converged and res.scf_fallback and len(log) == 2


def test_nonmagnetic_and_converged_runs_keep_their_mixing(tmp_path, monkeypatch):
    backend, atoms, log = _backend(tmp_path, monkeypatch, [STALLED, DONE])
    res = backend.run_one(_spec(tmp_path, atoms, None))
    assert not res.converged and res.scf_fallback is None and len(log) == 1
    res = backend.run_one(_spec(tmp_path / "b", atoms, _mag((0.1, 0.1))))
    assert res.converged and res.scf_fallback is None and len(log) == 2
    backend, atoms, log = _backend(tmp_path / "c", monkeypatch, [STALLED])
    backend.cfg = backend.cfg.model_copy(
        update={"scf_fallback": fb.SCFFallbackConfig(enabled=False)}
    )
    res = backend.run_one(_spec(tmp_path / "c", atoms, _mag((0.1, -0.1))))
    assert not res.converged and res.scf_fallback is None and len(log) == 1


def test_a_run_left_unconverged_by_an_earlier_job_starts_with_the_fallback(tmp_path, monkeypatch):
    # round 0: links run with the stop-only rule (5e43e110) left such outputs behind
    backend, atoms, log = _backend(tmp_path, monkeypatch, [DONE])
    run = tmp_path / "run"
    run.mkdir()
    (run / "pw.out").write_text(_scf([10.0] + [0.0] * 60))  # killed at the collapse
    _save(run)
    res = backend.run_one(_spec(tmp_path, atoms, _mag((0.1, 0.1))))
    assert res.converged and "(previous run)" in res.scf_fallback
    assert len(log) == 1 and not log[0][0]
    assert _electrons(log[0][1])["mixing_mode"] == "local-TF"


def test_with_checkpointing_the_fallback_is_a_phase_a_later_job_resumes(tmp_path, monkeypatch):
    capped = _scf([10.0, 8.0]) + "     Maximum CPU time exceeded\n"
    backend, atoms, log = _backend(
        tmp_path, monkeypatch, [_scf([10.0] + [0.0] * 60), capped], checkpoint=True
    )
    # the job ends during the fallback: the capped segment is not relaunched (no segment_sec)
    res = backend.run_one(_spec(tmp_path, atoms, _mag((0.1, 0.1))))
    assert not res.converged and "fm_collapsed" in res.scf_fallback
    state = qck.load_state(tmp_path / "run")
    assert [p["name"] for p in state["phases"]] == ["primary", fb.PHASE]
    assert [s["status"] for s in state["segments"]] == ["stopped", "stopped"]
    assert state["segments"][1].get("reuse_density") is True
    in2 = qck._namelists(log[1][1])
    assert in2["electrons"]["startingpot"] == "file" and "restart_mode" not in in2["control"]
    # the next job resumes the fallback, not the primary input
    backend2, atoms, log2 = _backend(tmp_path, monkeypatch, [DONE], checkpoint=True)
    res = backend2.run_one(_spec(tmp_path, atoms, _mag((0.1, 0.1))))
    assert res.converged and res.scf_fallback == state["phases"][1]["reason"]
    in3 = qck._namelists(log2[0][1])
    assert in3["control"]["restart_mode"] == "restart"
    assert in3["electrons"]["mixing_mode"] == "local-TF"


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


def test_collapse_and_fallback_policies_are_not_part_of_the_settings_fingerprint(tmp_path):
    from matsim_agents.core.yamlio import load_yaml_mapping

    cfg = QEBackendConfig(**load_yaml_mapping(_qe_yaml(tmp_path)))
    other = cfg.model_copy(
        update={
            "fm_collapse": fmc.FMCollapseConfig(window=5),
            "scf_fallback": fb.SCFFallbackConfig(mixing_beta=0.2, electron_maxstep=500),
        }
    )
    assert nq.qe_settings_fingerprint(cfg) == nq.qe_settings_fingerprint(other)


def _done(spec, **kw):
    n = len(spec.atoms)
    return DFTResult(
        "qe", spec.work_dir, 0, True, -1.0, np.zeros((n, 3)), np.zeros(6), n, 1.0, None, None, **kw
    )


def test_label_reruns_a_result_the_stop_only_rule_wrote_and_records_the_fallback(
    tmp_path, monkeypatch
):
    structures, frames = _fm_frames(tmp_path)
    qe_yaml = _qe_yaml(tmp_path)
    work = tmp_path / "runs"
    d = work / "W2-fm"
    d.mkdir(parents=True)
    (d / "result.json").write_text(
        json.dumps(
            {
                "frame_id": "W2-fm",
                "structure_sha256": nq.structure_fingerprint(frames[1]),
                "qe_settings_sha256": _settings(qe_yaml),
                "converged": False,
                "stop_reason": "fm_collapsed",  # written by 5e43e110 in round-0 links 2-6
            }
        )
    )
    ran = []

    class _FakeQE:
        def __init__(self, cfg):
            pass

        def run_one(self, spec):
            ran.append(spec.job_id)
            why = "scf_fallback (...): fm_collapsed" if spec.job_id.endswith("-fm") else None
            return _done(spec, scf_fallback=why)

    monkeypatch.setattr(qe_module, "QEBackend", _FakeQE)
    assert nq.label(_args(qe_yaml, structures, work)) == 0
    assert sorted(ran) == ["W2-fm", "W2-nm"]
    rec = json.loads((d / "result.json").read_text())
    assert rec["converged"] and rec["scf_fallback"].endswith("fm_collapsed")
    assert "stop_reason" not in rec
    assert json.loads((work / "W2-nm" / "result.json").read_text())["scf_fallback"] is None
