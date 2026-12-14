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

"""Warm start of pw.x from a converged neighbour: donor choice, claim, cold fallback."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from matsim_agents.backends.dft import qe as qe_module
from matsim_agents.backends.dft import qe_checkpoint as ck
from matsim_agents.backends.dft import qe_warm_start as ws
from matsim_agents.backends.dft.base import DFTJobSpec
from matsim_agents.backends.dft.config import QEBackendConfig
from matsim_agents.execution.placement import ProcessLaunch

PW_IN = """&CONTROL
  calculation = 'scf'
  prefix = 'pwscf'
  outdir = './tmp'
  max_seconds = {max_seconds}
/
&SYSTEM
  ibrav = 0
  nat = 2
  ntyp = 2
  nspin = 2
  ecutwfc = 180
  starting_magnetization(1) = {mag}
  starting_magnetization(2) = -0.1
/
&ELECTRONS
  conv_thr = 1e-09
/
ATOMIC_SPECIES
Cr1 52.0 Cr.UPF
Cr2 52.0 Cr.UPF
CELL_PARAMETERS angstrom
{a} 0 0
0 2.88 0
0 0 2.88
ATOMIC_POSITIONS angstrom
Cr1 0.0 0.0 0.0
{label2} {x} 1.44 1.44
K_POINTS automatic
  6 6 6  0 0 0
"""
CONVERGED = (
    "     Number of MPI processes:                 8\n"
    "     K-points division:     npool     =       8\n"
    "     convergence has been achieved in  40 iterations\n     JOB DONE.\n"
)


def _pw_in(x=1.44, *, a=2.88, mag=0.1, label2="Cr2", max_seconds=3000):
    return PW_IN.format(x=x, a=a, mag=mag, label2=label2, max_seconds=max_seconds)


def _done_run(root: Path, name: str, text: str, out: str = CONVERGED) -> Path:
    run = root / name / "job"
    save = run / "tmp" / "pwscf.save"
    save.mkdir(parents=True)
    (save / "data-file-schema.xml").write_text("<qes/>")
    (save / "wfcup1.dat").write_text("wfc")
    (run / "pw.in").write_text(text)
    (run / "pw.out").write_text(out)
    return run


CFG = ws.QEWarmStartConfig(enabled=True)


# ----- which inputs may share state -------------------------------------------------------


def test_signature_ignores_positions_and_run_control_only():
    base = ws.signature(_pw_in())
    assert ws.signature(_pw_in(x=1.50, max_seconds=999)) == base
    assert ws.signature(_pw_in(a=2.90)) != base  # cell
    assert ws.signature(_pw_in(mag=0.2)) != base  # magnetization
    assert ws.signature(_pw_in(label2="Cr1")) != base  # species label on a site
    assert ws.signature(_pw_in().replace("6 6 6", "4 4 4")) != base  # k-points


# ----- donor choice and claim -------------------------------------------------------------


def test_claim_moves_the_nearest_converged_donor(tmp_path):
    archive = tmp_path / "dft_attempts"
    near = _done_run(archive, "a1", _pw_in(x=1.46))
    _done_run(archive, "a2", _pw_in(x=1.60))
    _done_run(archive, "a3", _pw_in(x=1.44), out="     JOB DONE.\n")  # not converged
    _done_run(archive, "a4", _pw_in(x=1.44), out=CONVERGED.replace("=       8", "=       4"))
    _done_run(archive, "a5", _pw_in(x=1.44, mag=0.3))  # different input
    work = archive / "new" / "job"
    work.mkdir(parents=True)

    donor = ws.claim(work, _pw_in(x=1.44), CFG, ranks=8, npool=8)

    assert donor is not None and donor.work_dir == near
    assert (work / "tmp" / "pwscf.save" / "wfcup1.dat").read_text() == "wfc"
    assert not (near / "tmp" / "pwscf.save").exists()  # moved, not copied
    assert json.loads((work / ws.RECEIVED).read_text())["donor"] == str(near)
    assert json.loads((near / ws.DONATED).read_text())["given_to"] == str(work)
    assert (near / "pw.out").is_file()  # the donor's label is kept


def test_a_claimed_donor_is_not_given_twice(tmp_path):
    archive = tmp_path / "dft_attempts"
    _done_run(archive, "a1", _pw_in(x=1.46))
    first, second = archive / "n1" / "job", archive / "n2" / "job"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    assert ws.claim(first, _pw_in(), CFG, ranks=8, npool=8) is not None
    assert ws.claim(second, _pw_in(), CFG, ranks=8, npool=8) is None


def test_no_donor_far_away_or_when_the_run_has_its_own_state(tmp_path):
    archive = tmp_path / "dft_attempts"
    _done_run(archive, "a1", _pw_in(x=2.40))  # ~0.7 A RMS away
    work = archive / "new" / "job"
    (work / "tmp" / "pwscf.save").mkdir(parents=True)
    assert ws.claim(work, _pw_in(), CFG, ranks=8, npool=8) is None
    (work / "tmp" / "pwscf.save").rmdir()
    assert ws.claim(work, _pw_in(), CFG, ranks=8, npool=8) is None


def test_a_donor_with_another_outdir_is_found(tmp_path):
    archive = tmp_path / "dft_attempts"
    run = archive / "a1" / "job"
    save = run / "scratch" / "pwscf.save"
    save.mkdir(parents=True)
    (save / "data-file-schema.xml").write_text("<qes/>")
    (run / "pw.in").write_text(_pw_in(x=1.46).replace("'./tmp'", "'./scratch'"))
    (run / "pw.out").write_text(CONVERGED)
    work = archive / "new" / "job"
    work.mkdir(parents=True)
    mine = _pw_in().replace("'./tmp'", "'./scratch'")
    assert ws.claim(work, mine, CFG, ranks=8, npool=8).work_dir == run
    assert (work / "scratch" / "pwscf.save" / "data-file-schema.xml").is_file()


def test_displacement_uses_the_minimum_image_in_a_skewed_cell():
    from ase.build import bulk

    # Hexagonal cell: rounding fractional coordinates would give 3.0 A here, not ~0.
    atoms = bulk("Ti", "hcp", a=3.0, c=4.7)
    moved = atoms.copy()
    moved.positions += atoms.cell[0] * 0.999 + atoms.cell[1] * 0.999
    assert ws._rms_displacement(atoms, moved) < 0.01


def test_extra_search_dirs_are_used(tmp_path):
    other = tmp_path / "earlier-campaign"
    near = _done_run(other, "a1", _pw_in(x=1.46))
    work = tmp_path / "dft_attempts" / "new" / "job"
    work.mkdir(parents=True)
    cfg = CFG.model_copy(update={"search_dirs": [other]})
    assert ws.claim(work, _pw_in(), cfg, ranks=8, npool=8).work_dir == near


# ----- QEBackend.run_one ------------------------------------------------------------------

LAUNCH = ProcessLaunch(
    hosts=("node0",), devices=tuple(range(8)), ranks_per_node=8, threads_per_rank=16
)


def _backend(monkeypatch, pw, **cfg):
    def write_input(atoms, settings, input_path, **kwargs):
        Path(input_path).write_text(_pw_in(max_seconds=3000).replace("  max_seconds = 3000\n", ""))

    def run(argv, **kwargs):
        return SimpleNamespace(returncode=pw(Path(kwargs["cwd"]), Path(argv[4])))

    atoms = Atoms("Cr2", positions=[[0, 0, 0], [1.44, 1.44, 1.44]], cell=[2.88] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((2, 3)))
    monkeypatch.setattr(qe_module, "ase_read", lambda *a, **k: atoms)
    monkeypatch.setattr(qe_module, "write_pw_input", write_input)
    monkeypatch.setattr(qe_module.subprocess, "run", run)
    monkeypatch.setattr(qe_module, "_parse_site_moments", lambda *a: None)
    monkeypatch.setenv("MATSIM_DFT_NPOOL", "8")
    cfg = {"warm_start": {"enabled": True}, "scf_fallback": {"enabled": False}, **cfg}
    backend = qe_module.QEBackend(
        QEBackendConfig(
            pw_bin="/x/pw.x",
            pw_wrapper="/x/w.sh",
            pseudo_dir="/x",
            kpts=(6, 6, 6),
            timeout_sec=3600,
            **cfg,
        )
    )
    monkeypatch.setattr(backend, "_settings_for", lambda atoms: object())
    return backend, atoms


def test_run_one_starts_from_the_donor(tmp_path, monkeypatch):
    archive = tmp_path / "dft_attempts"
    _done_run(archive, "a1", _pw_in(x=1.46))
    seen = []

    def pw(work, input_path):
        seen.append(ck._namelists(input_path.read_text())["electrons"].get("startingwfc"))
        (work / "pw.out").write_text(CONVERGED)
        return 0

    backend, atoms = _backend(monkeypatch, pw)
    result = backend.run_one(DFTJobSpec("cr2", atoms, str(archive / "new" / "job"), launch=LAUNCH))
    assert seen == ["file"]
    assert result.converged and "warm start from" in result.notes


def test_workload_hashes_the_input_that_ran_warm(tmp_path, monkeypatch):
    import hashlib

    archive = tmp_path / "dft_attempts"
    _done_run(archive, "a1", _pw_in(x=1.46))

    def pw(work, input_path):
        (work / "pw.out").write_text(CONVERGED)
        return 0

    backend, atoms = _backend(monkeypatch, pw)
    work = archive / "new" / "job"
    backend.run_one(DFTJobSpec("cr2", atoms, str(work), launch=LAUNCH))
    ran = hashlib.sha256((work / "pw.in").read_bytes()).hexdigest()
    assert json.loads((work / "workload.json").read_text())["input"]["sha256"] == ran
    assert json.loads((work / "outcome.json").read_text())["input_sha256"] == ran


def test_a_failed_warm_launch_starts_cold(tmp_path, monkeypatch):
    archive = tmp_path / "dft_attempts"
    _done_run(archive, "a1", _pw_in(x=1.46))
    seen = []

    def pw(work, input_path):
        start = ck._namelists(input_path.read_text())["electrons"].get("startingwfc")
        seen.append(start)
        if start == "file":
            (work / "pw.out").write_text("     Error in routine read_scf (1):\n")
            return 1
        (work / "pw.out").write_text(CONVERGED)
        return 0

    backend, atoms = _backend(monkeypatch, pw)
    work = archive / "new" / "job"
    result = backend.run_one(DFTJobSpec("cr2", atoms, str(work), launch=LAUNCH))
    assert seen == ["file", None]
    assert result.converged and "warm start" not in (result.notes or "")
    assert (work / "pw.out.warm").is_file()


def test_a_retry_with_checkpoint_history_takes_no_donor(tmp_path, monkeypatch):
    # An earlier launch was killed before pw.x saved anything: the retry must not take a donor,
    # whose save dir checkpoint.prepare would then treat as this run's restart state.
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    archive = tmp_path / "dft_attempts"
    donor = _done_run(archive, "a1", _pw_in(x=1.46))
    seen = []

    def pw(work, input_path):
        lists = ck._namelists(input_path.read_text())
        seen.append((lists["control"].get("restart_mode"), lists["electrons"].get("startingwfc")))
        (work / "pw.out").write_text(CONVERGED)
        return 0

    backend, atoms = _backend(monkeypatch, pw, checkpoint={"enabled": True, "margin_sec": 60})
    work = archive / "new" / "job"
    work.mkdir(parents=True)
    (work / ck.STATE_FILE).write_text(
        json.dumps(
            {
                "schema": ck.SCHEMA,
                "input_sha256": "x",
                "input_file": "pw.in",
                "stdout": "pw.out",
                "segments": [{"segment": 1, "status": "running", "restart": False}],
            }
        )
    )
    backend._write_input = lambda spec, path, fallback: Path(path).write_text(  # type: ignore[method-assign]
        _pw_in().replace("  max_seconds = 3000\n", "")
    )
    import hashlib

    (work / ck.STATE_FILE).write_text(
        (work / ck.STATE_FILE)
        .read_text()
        .replace(
            '"x"',
            json.dumps(
                hashlib.sha256(_pw_in().replace("  max_seconds = 3000\n", "").encode()).hexdigest()
            ),
        )
    )
    backend.run_one(DFTJobSpec("cr2", atoms, str(work), launch=LAUNCH))
    assert seen == [(None, None)]  # from scratch: no restart, no donor wavefunctions
    assert (donor / "tmp" / "pwscf.save" / "data-file-schema.xml").is_file()  # not claimed


def test_an_explicit_restart_input_takes_no_donor(tmp_path):
    archive = tmp_path / "dft_attempts"
    donor = _done_run(archive, "a1", _pw_in(x=1.46))
    work = archive / "new" / "job"
    work.mkdir(parents=True)
    restart = _pw_in().replace(
        "  calculation = 'scf'\n", "  calculation = 'scf'\n  restart_mode = 'restart'\n"
    )
    assert ws.claim(work, restart, CFG, ranks=8, npool=8) is None
    assert (donor / "tmp" / "pwscf.save" / "data-file-schema.xml").is_file()


@pytest.mark.parametrize("warm_on_retry", [True, False])
def test_a_killed_warm_launch_does_not_restart_from_the_donor_state(
    tmp_path, monkeypatch, warm_on_retry
):
    # The first warm launch is killed after checkpoint.prepare recorded it but before pw.x saved:
    # the save dir still holds the donor's state. The retry must start from scratch.
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    archive = tmp_path / "dft_attempts"
    _done_run(archive, "a1", _pw_in(x=1.46))
    calls = []

    def pw(work, input_path):
        lists = ck._namelists(input_path.read_text())
        calls.append((lists["control"].get("restart_mode"), lists["electrons"].get("startingwfc")))
        if len(calls) == 1:
            raise KeyboardInterrupt  # killed: no pw.out, nothing saved, segment left "running"
        (work / "pw.out").write_text(CONVERGED)
        return 0

    backend, atoms = _backend(monkeypatch, pw, checkpoint={"enabled": True, "margin_sec": 60})
    work = archive / "new" / "job"
    spec = DFTJobSpec("cr2", atoms, str(work), launch=LAUNCH)
    with pytest.raises(KeyboardInterrupt):
        backend.run_one(spec)
    assert calls == [(None, "file")]  # the warm launch
    assert (work / "tmp" / "pwscf.save" / "data-file-schema.xml").is_file()  # donor state left
    if not warm_on_retry:
        backend, _ = _backend(
            monkeypatch,
            pw,
            checkpoint={"enabled": True, "margin_sec": 60},
            warm_start={"enabled": False},
        )
    result = backend.run_one(spec)
    assert calls[1] == (None, None)  # cold, not restart_mode='restart' on the donor's state
    assert result.converged
    assert json.loads((work / ws.RECEIVED).read_text())["discarded"]


def test_no_donor_is_a_plain_cold_start(tmp_path, monkeypatch):
    seen = []

    def pw(work, input_path):
        seen.append(ck._namelists(input_path.read_text())["electrons"].get("startingwfc"))
        (work / "pw.out").write_text(CONVERGED)
        return 0

    backend, atoms = _backend(monkeypatch, pw)
    work = tmp_path / "dft_attempts" / "new" / "job"
    result = backend.run_one(DFTJobSpec("cr2", atoms, str(work), launch=LAUNCH))
    assert seen == [None] and result.converged


def test_off_by_default():
    assert not QEBackendConfig(
        pw_bin="/x/pw.x", pw_wrapper="/x/w.sh", pseudo_dir="/x"
    ).warm_start.enabled
