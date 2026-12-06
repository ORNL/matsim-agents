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

"""Checkpoint/restart of pw.x: segment limits, restart keys, refusal of changed inputs.

pw.x is replaced by a stub that stops at max_seconds on a fresh start and finishes on a
restart; no Quantum ESPRESSO run takes place.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from matsim_agents.backends.dft import qe as qe_module
from matsim_agents.backends.dft import qe_checkpoint as ck
from matsim_agents.backends.dft import qe_relax
from matsim_agents.backends.dft.base import DFTJobSpec
from matsim_agents.backends.dft.config import QEBackendConfig
from matsim_agents.execution.placement import ProcessLaunch

PW_IN = """&CONTROL
  calculation = 'relax'
  prefix = 'pwscf'
  outdir = './tmp'
/
&SYSTEM
  ibrav = 0
/
&ELECTRONS
  conv_thr = 1e-09
/
&IONS
/
ATOMIC_SPECIES
Cr 51.996 Cr.pbe-spn-kjpaw_psl.1.0.0.UPF
K_POINTS automatic
4 4 4 0 0 0
"""
STOPPED = "     Maximum CPU time exceeded\n     JOB DONE.\n"
FINISHED = "     convergence has been achieved in  12 iterations\n     JOB DONE.\n"
CFG = ck.QECheckpointConfig(enabled=True, margin_sec=600)
LAUNCH = ProcessLaunch(hosts=("node0",), devices=(0,), ranks_per_node=1, threads_per_rank=4)


def _write_input(work: Path, text: str = PW_IN) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    path = work / "pw.in"
    path.write_text(text)
    return path


def _fake_pw(work: Path, input_path: Path) -> int:
    """Stop with saved state on a fresh start; finish when asked to restart."""
    lists = ck._namelists(input_path.read_text())
    if lists["control"].get("restart_mode") == "restart":
        (work / "pw.out").write_text(FINISHED)
        return 0
    save = work / "tmp" / "pwscf.save"
    save.mkdir(parents=True, exist_ok=True)
    (save / "data-file-schema.xml").write_text("<qes/>")
    (work / "pw.out").write_text(STOPPED)
    return 255


# ----- segment limit -----------------------------------------------------------------------


def test_segment_is_the_earlier_of_timeout_and_job_end_less_the_margin():
    env = {"SLURM_JOB_END_TIME": "10000"}
    assert ck.segment_seconds(CFG, 21600, now=4000.0, environ=env) == 6000 - 600
    assert ck.segment_seconds(CFG, 3600, now=4000.0, environ=env) == 3600 - 600
    assert ck.segment_seconds(CFG, None, now=0.0, environ={}) is None


def test_unparsable_job_end_is_an_error():
    with pytest.raises(ck.CheckpointError, match="Unix seconds"):
        ck.segment_seconds(CFG, 3600, environ={"SLURM_JOB_END_TIME": "tomorrow"})


def test_too_little_time_left_does_not_launch(tmp_path):
    inp = _write_input(tmp_path)
    with pytest.raises(ck.CheckpointError, match="min_seconds"):
        ck.prepare(tmp_path, inp, CFG, 21600, now=0.0, environ={"SLURM_JOB_END_TIME": "630"})


# ----- input editing -----------------------------------------------------------------------


def test_fresh_segment_sets_only_max_seconds(tmp_path):
    inp = _write_input(tmp_path)
    plan = ck.prepare(tmp_path, inp, CFG, 3600, environ={})
    lists = ck._namelists(inp.read_text())
    assert lists["control"]["max_seconds"] == 3000
    assert "restart_mode" not in lists["control"]
    assert "startingwfc" not in lists["electrons"]
    assert not plan.restart
    # The rest of the input, including the cards, is untouched.
    assert inp.read_text().endswith("K_POINTS automatic\n4 4 4 0 0 0\n")


def test_electrons_block_is_added_when_missing(tmp_path):
    text = PW_IN.replace("&ELECTRONS\n  conv_thr = 1e-09\n/\n", "")
    inp = _write_input(tmp_path, text)
    (tmp_path / "tmp" / "pwscf.save").mkdir(parents=True)
    (tmp_path / "tmp" / "pwscf.save" / "data-file-schema.xml").write_text("")
    ck.prepare(tmp_path, inp, CFG, 3600, environ={})
    plan = ck.prepare(tmp_path, _write_input(tmp_path, text), CFG, 3600, environ={})
    lists = ck._namelists(inp.read_text())
    assert plan.restart
    assert lists["electrons"] == {"startingwfc": "file", "startingpot": "file"}


@pytest.mark.parametrize(
    ("block", "line"),
    [("CONTROL", "  max_seconds = 100\n"), ("ELECTRONS", "  startingwfc = 'file'\n")],
)
def test_input_that_sets_a_managed_key_is_refused(tmp_path, block, line):
    text = PW_IN.replace(f"&{block}\n", f"&{block}\n{line}")
    with pytest.raises(ck.CheckpointError, match="managed"):
        ck.prepare(tmp_path, _write_input(tmp_path, text), CFG, 3600, environ={})


# ----- segment bookkeeping -----------------------------------------------------------------


def test_stopped_run_resumes_with_restart_keys_and_keeps_old_output(tmp_path):
    inp = _write_input(tmp_path)
    plan = ck.prepare(tmp_path, inp, CFG, 3600, environ={})
    rc = _fake_pw(tmp_path, inp)
    assert ck.finish(plan, rc) == "stopped"

    inp = _write_input(tmp_path)  # the caller rewrites the same fresh input
    plan = ck.prepare(tmp_path, inp, CFG, 3600, environ={})
    lists = ck._namelists(inp.read_text())
    assert plan.restart and plan.segment == 2
    assert lists["control"]["restart_mode"] == "restart"
    assert lists["electrons"]["startingwfc"] == "file"
    assert lists["electrons"]["startingpot"] == "file"
    assert (tmp_path / "pw.out.seg01").read_text() == STOPPED

    assert ck.finish(plan, _fake_pw(tmp_path, inp)) == "done"
    state = json.loads((tmp_path / ck.STATE_FILE).read_text())
    assert [s["status"] for s in state["segments"]] == ["stopped", "done"]
    assert [s["restart"] for s in state["segments"]] == [False, True]
    assert state["schema"] == ck.SCHEMA


def test_killed_run_without_saved_state_starts_again_from_scratch(tmp_path):
    ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={})
    # No finish(): the job was killed while pw.x ran and nothing was written.
    plan = ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={})
    assert not plan.restart and plan.segment == 2


def test_killed_run_with_saved_state_restarts(tmp_path):
    ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={})
    save = tmp_path / "tmp" / "pwscf.save"
    save.mkdir(parents=True)
    (save / "data-file-schema.xml").write_text("")
    assert ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={}).restart


def test_changed_input_is_refused(tmp_path):
    plan = ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={})
    ck.finish(plan, _fake_pw(tmp_path, tmp_path / "pw.in"))
    changed = _write_input(tmp_path, PW_IN.replace("1e-09", "1e-08"))
    with pytest.raises(ck.CheckpointError, match="input differs"):
        ck.prepare(tmp_path, changed, CFG, 3600, environ={})


def test_segments_are_capped(tmp_path):
    cfg = CFG.model_copy(update={"max_segments": 2})
    for _ in range(2):
        plan = ck.prepare(tmp_path, _write_input(tmp_path), cfg, 3600, environ={})
        ck.finish(plan, 255)
    with pytest.raises(ck.CheckpointError, match="max_segments"):
        ck.prepare(tmp_path, _write_input(tmp_path), cfg, 3600, environ={})


def test_exit_file_stop_is_resumable(tmp_path):
    plan = ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={})
    (tmp_path / "pw.out").write_text("     Program stopped by user request\n")
    assert ck.finish(plan, 255) == "stopped"


def test_disabled_by_default():
    assert not ck.QECheckpointConfig().enabled
    assert not QEBackendConfig(
        pw_bin="/x/pw.x", pw_wrapper="/x/w.sh", pseudo_dir="/x"
    ).checkpoint.enabled


# ----- QEBackend.run_one (single points) ---------------------------------------------------


def _backend(tmp_path, monkeypatch):
    def write_input(atoms, settings, input_path, **kwargs):
        Path(input_path).write_text(PW_IN.replace("'relax'", "'scf'"))

    def run(argv, **kwargs):
        # argv: bash <wrapper> <work_dir> <pw_bin> <input> ...; the stub writes pw.out itself.
        return SimpleNamespace(returncode=_fake_pw(Path(kwargs["cwd"]), Path(argv[4])))

    atoms = Atoms("Cr2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((2, 3)))
    monkeypatch.setattr(qe_module, "ase_read", lambda *a, **k: atoms)
    monkeypatch.setattr(qe_module, "write_pw_input", write_input)
    monkeypatch.setattr(qe_module.subprocess, "run", run)
    monkeypatch.setattr(qe_module, "_parse_site_moments", lambda *a: None)
    cfg = QEBackendConfig(
        pw_bin="/x/pw.x",
        pw_wrapper="/x/w.sh",
        pseudo_dir="/x",
        kpts=(4, 4, 4),
        timeout_sec=3600,
        checkpoint={"enabled": True, "margin_sec": 600},
    )
    backend = qe_module.QEBackend(cfg)
    monkeypatch.setattr(backend, "_settings_for", lambda atoms: object())
    return backend, atoms


def test_run_one_stops_then_resumes(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    backend, atoms = _backend(tmp_path, monkeypatch)
    spec = DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=LAUNCH)

    first = backend.run_one(spec)
    assert not first.converged
    assert "stopped; rerun the same input to resume" in first.notes

    second = backend.run_one(spec)
    assert second.converged
    assert "segment 2 (restart" in second.notes


def test_run_one_refuses_a_changed_input(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    backend, atoms = _backend(tmp_path, monkeypatch)
    spec = DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=LAUNCH)
    backend.run_one(spec)
    monkeypatch.setattr(
        qe_module,
        "write_pw_input",
        lambda a, s, p, **k: Path(p).write_text(PW_IN.replace("1e-09", "1e-08")),
    )
    result = backend.run_one(spec)
    assert not result.converged and result.return_code == -1
    assert result.notes.startswith("checkpoint refused")


# ----- run_pw (relax / vc-relax / any pw.x calculation) ------------------------------------


def test_run_pw_marks_a_stopped_relaxation_and_resumes_it(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)

    def launcher(argv, *, cwd, stdout, timeout_sec, env):
        return _fake_pw(Path(cwd), Path(argv[-1]))  # writes pw.out itself

    monkeypatch.setattr(qe_relax, "run_launcher", launcher)
    inp = _write_input(tmp_path)
    first = qe_relax.run_pw(str(inp), str(tmp_path), ["pw.x"], timeout_sec=3600, checkpoint=CFG)
    assert first.checkpoint_status == "stopped" and not first.converged

    inp = _write_input(tmp_path)
    second = qe_relax.run_pw(str(inp), str(tmp_path), ["pw.x"], timeout_sec=3600, checkpoint=CFG)
    assert second.checkpoint_status == "done"
    assert second.to_dict()["checkpoint_status"] == "done"


# ----- review fixes (PR 143) -----------------------------------------------------------------

INLINE_IN = """&CONTROL calculation='scf', outdir='./tmp/' /
&SYSTEM
  ibrav = 0
/ ! end of system
&ELECTRONS
  conv_thr = 1e-09
/   ! end of electrons
ATOMIC_SPECIES
Cr 51.996 Cr.pbe-spn-kjpaw_psl.1.0.0.UPF
"""


def test_keys_go_into_an_inline_namelist_not_the_next_one():
    out = ck._set_keys(INLINE_IN, "control", {"max_seconds": "3000"})
    lists = ck._namelists(out)
    assert lists["control"]["max_seconds"] == 3000
    assert lists["control"]["outdir"] == "./tmp/"
    assert "max_seconds" not in lists["system"]


def test_a_commented_terminator_closes_its_own_namelist():
    out = ck._set_keys(INLINE_IN, "electrons", {"startingpot": "'file'"})
    lists = ck._namelists(out)
    assert lists["electrons"]["startingpot"] == "file"
    assert lists["electrons"]["conv_thr"] == 1e-09
    added = ck._set_keys(INLINE_IN.replace("&ELECTRONS", "&IONS"), "electrons", {"a": "1"})
    assert ck._namelists(added)["electrons"] == {"a": 1}
    assert added.index("&ELECTRONS") < added.index("ATOMIC_SPECIES")


def test_timed_out_segment_restarts_from_saved_state(tmp_path):
    plan = ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={})
    save = tmp_path / "tmp" / "pwscf.save"
    save.mkdir(parents=True)
    (save / "data-file-schema.xml").write_text("")
    (tmp_path / "pw.out").write_text("     iteration #  7\n")
    assert ck.finish(plan, 124, timed_out=True) == "timeout"
    assert "rerun the same input to resume" in ck.status_note(plan, "timeout")
    nxt = ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={})
    assert nxt.restart
    # A failure that is not a timeout still starts from scratch.
    ck.finish(nxt, 1)
    assert not ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={}).restart


def test_timed_out_segment_without_saved_state_starts_from_scratch(tmp_path):
    plan = ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={})
    assert ck.finish(plan, 124, timed_out=True) == "timeout"
    assert not ck.prepare(tmp_path, _write_input(tmp_path), CFG, 3600, environ={}).restart


def test_run_pw_records_a_launcher_timeout_as_resumable(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)

    def launcher(argv, *, cwd, stdout, timeout_sec, env):
        save = Path(cwd) / "tmp" / "pwscf.save"
        save.mkdir(parents=True, exist_ok=True)
        (save / "data-file-schema.xml").write_text("")
        return qe_relax.TIMEOUT_RETURN_CODE

    monkeypatch.setattr(qe_relax, "run_launcher", launcher)
    res = qe_relax.run_pw(
        str(_write_input(tmp_path)), str(tmp_path), ["pw.x"], timeout_sec=3600, checkpoint=CFG
    )
    assert res.checkpoint_status == "timeout" and not res.converged


def test_run_pw_takes_the_deadline_from_the_launch_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    seen = {}

    def launcher(argv, *, cwd, stdout, timeout_sec, env):
        seen["env"] = env
        seen["control"] = ck._namelists(Path(argv[-1]).read_text())["control"]
        (Path(cwd) / "pw.out").write_text(FINISHED)
        return 0

    monkeypatch.setattr(qe_relax, "run_launcher", launcher)
    end = str(int(time.time()) + 4000)
    res = qe_relax.run_pw(
        str(_write_input(tmp_path)),
        str(tmp_path),
        ["pw.x"],
        env={"SLURM_JOB_END_TIME": end},
        checkpoint=CFG,
    )
    assert res.checkpoint_status == "done"
    assert seen["env"]["SLURM_JOB_END_TIME"] == end
    assert 3300 <= seen["control"]["max_seconds"] <= 3400


def test_run_one_takes_the_deadline_from_the_launch_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    backend, atoms = _backend(tmp_path, monkeypatch)
    end = str(int(time.time()) + 2000)
    launch = LAUNCH.model_copy(update={"env": {"SLURM_JOB_END_TIME": end}})
    backend.run_one(DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=launch))
    state = ck.load_state(tmp_path / "job")
    # The job end (2000 s) is earlier than timeout_sec (3600 s).
    assert 1300 <= state["segments"][0]["max_seconds"] <= 1400


def test_run_one_records_a_process_timeout_as_resumable(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    backend, atoms = _backend(tmp_path, monkeypatch)

    def run(argv, **kwargs):
        raise qe_module.subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(qe_module.subprocess, "run", run)
    result = backend.run_one(DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=LAUNCH))
    assert not result.converged
    assert "timeout; rerun the same input to resume" in result.notes


# ----- segment_sec: short segments relaunched in the same job --------------------------------
# pw.x writes no SCF restart data mid-SCF (QE 7.4 electrons_scf writes it once, after its loop),
# so a crash loses the whole segment. segment_sec bounds that loss.

CAPPED = CFG.model_copy(update={"segment_sec": 3600})


def _fake_pw_n(stops: int):
    """A pw.x stub that stops at max_seconds ``stops`` times, then finishes."""
    calls = {"n": 0}

    def fake(work: Path, input_path: Path) -> int:
        calls["n"] += 1
        calls.setdefault("max_seconds", []).append(
            ck._namelists(input_path.read_text())["control"]["max_seconds"]
        )
        calls.setdefault("restart", []).append(
            ck._namelists(input_path.read_text())["control"].get("restart_mode") == "restart"
        )
        if calls["n"] <= stops:
            save = work / "tmp" / "pwscf.save"
            save.mkdir(parents=True, exist_ok=True)
            (save / "data-file-schema.xml").write_text("<qes/>")
            (work / "pw.out").write_text(STOPPED)
            return 255
        (work / "pw.out").write_text(FINISHED)
        return 0

    return fake, calls


def test_segment_sec_caps_the_time_left():
    env = {"SLURM_JOB_END_TIME": "100000"}
    assert ck.segment_seconds(CAPPED, 86400, now=0.0, environ=env) == 3600
    assert ck.segment_seconds(CAPPED, None, now=0.0, environ={}) == 3600
    # Less time left than the cap: the time left wins.
    assert (
        ck.segment_seconds(CAPPED, 86400, now=0.0, environ={"SLURM_JOB_END_TIME": "2000"}) == 1400
    )
    assert ck.QECheckpointConfig().segment_sec is None


def test_capped_plan_is_recorded(tmp_path):
    plan = ck.prepare(tmp_path, _write_input(tmp_path), CAPPED, 86400, environ={})
    assert plan.capped and plan.max_seconds == 3600
    assert ck.load_state(tmp_path)["segments"][0]["capped"] is True
    plan = ck.prepare(tmp_path / "b", _write_input(tmp_path / "b"), CAPPED, 2000, environ={})
    assert not plan.capped and plan.max_seconds == 1400


def test_relaunch_in_place_restores_the_fresh_input(tmp_path):
    inp = _write_input(tmp_path)
    plan = ck.prepare(tmp_path, inp, CAPPED, 86400, environ={})
    assert ck.finish(plan, _fake_pw(tmp_path, inp)) == "stopped"
    assert ck.relaunch_in_place(plan, "stopped")
    assert inp.read_text() == PW_IN
    nxt = ck.prepare(tmp_path, inp, CAPPED, 86400, environ={})
    assert nxt.restart and nxt.segment == 2


def test_no_relaunch_after_an_exit_file_or_without_the_cap_or_saved_state(tmp_path):
    inp = _write_input(tmp_path)
    plan = ck.prepare(tmp_path, inp, CAPPED, 86400, environ={})
    (tmp_path / "pw.out").write_text("     Program stopped by user request\n")
    assert ck.finish(plan, 255) == "stopped"
    assert not ck.relaunch_in_place(plan, "stopped")  # the user asked pw.x to stop

    work = tmp_path / "uncapped"
    inp = _write_input(work)
    plan = ck.prepare(work, inp, CFG, 86400, environ={})
    assert ck.finish(plan, _fake_pw(work, inp)) == "stopped"
    assert not ck.relaunch_in_place(plan, "stopped")  # stopped at the job end

    work = tmp_path / "nosave"
    inp = _write_input(work)
    plan = ck.prepare(work, inp, CAPPED, 86400, environ={})
    (work / "pw.out").write_text(STOPPED)
    assert ck.finish(plan, 255) == "stopped"
    assert not ck.relaunch_in_place(plan, "stopped")


def test_run_one_relaunches_capped_segments_in_the_same_call(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    backend, atoms = _backend(tmp_path, monkeypatch)
    backend.cfg = backend.cfg.model_copy(update={"timeout_sec": 86400, "checkpoint": CAPPED})
    fake, calls = _fake_pw_n(stops=2)
    monkeypatch.setattr(
        qe_module.subprocess,
        "run",
        lambda argv, **kw: SimpleNamespace(returncode=fake(Path(kw["cwd"]), Path(argv[4]))),
    )
    res = backend.run_one(DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=LAUNCH))
    assert res.converged
    assert calls["n"] == 3 and calls["restart"] == [False, True, True]
    assert calls["max_seconds"] == [3600, 3600, 3600]
    state = ck.load_state(tmp_path / "job")
    assert [s["status"] for s in state["segments"]] == ["stopped", "stopped", "done"]
    assert (tmp_path / "job" / "pw.out.seg02").read_text() == STOPPED


def test_run_one_returns_the_stopped_result_when_no_segment_is_left(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    backend, atoms = _backend(tmp_path, monkeypatch)
    backend.cfg = backend.cfg.model_copy(
        update={"timeout_sec": 86400, "checkpoint": CAPPED.model_copy(update={"max_segments": 2})}
    )
    fake, calls = _fake_pw_n(stops=5)
    monkeypatch.setattr(
        qe_module.subprocess,
        "run",
        lambda argv, **kw: SimpleNamespace(returncode=fake(Path(kw["cwd"]), Path(argv[4]))),
    )
    res = backend.run_one(DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=LAUNCH))
    assert calls["n"] == 2 and not res.converged
    assert "stopped; rerun the same input to resume" in res.notes
    assert "not relaunched in this job" in res.notes and "max_segments" in res.notes


def test_run_pw_relaunches_capped_segments_in_the_same_call(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    fake, calls = _fake_pw_n(stops=1)

    def launcher(argv, *, cwd, stdout, timeout_sec, env):
        return fake(Path(cwd), Path(argv[-1]))

    monkeypatch.setattr(qe_relax, "run_launcher", launcher)
    res = qe_relax.run_pw(
        str(_write_input(tmp_path)), str(tmp_path), ["pw.x"], timeout_sec=86400, checkpoint=CAPPED
    )
    assert res.checkpoint_status == "done"
    assert calls["n"] == 2 and calls["restart"] == [False, True]
