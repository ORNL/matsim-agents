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

"""Per-calculation workload.json and outcome.json sidecars for QE runs.

Outcomes are read from the small pw.x outputs under ``tests/data/dft_outputs/qe`` and from
synthetic outputs written here. No Quantum ESPRESSO run takes place.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from pydantic import ValidationError
from typer.testing import CliRunner

from matsim_agents.backends.dft import qe as qe_module
from matsim_agents.backends.dft import qe_sidecars as sc
from matsim_agents.backends.dft.base import DFTJobSpec
from matsim_agents.backends.dft.config import QEBackendConfig
from matsim_agents.cli import app
from matsim_agents.execution.placement import ProcessLaunch
from matsim_agents.workflows import full_supercell_campaign as fsc
from tests.test_qe_scf_profiles import PROFILE, _config

FIXTURES = Path(__file__).parent / "data" / "dft_outputs" / "qe"

METAL_OUT = """
     Program PWSCF v.7.3 starts on  1Dec2026 at 10: 0: 0
     Number of MPI processes:                 8
     K-points division:     npool     =       8
     number of k points=    36  Methfessel-Paxton smearing, width (Ry)=  0.0200
     iteration #  1     ecut=    90.00 Ry     beta= 0.10
     estimated scf accuracy    <       0.51200000 Ry
     iteration #  2     ecut=    90.00 Ry     beta= 0.10
     estimated scf accuracy    <       0.00012300 Ry
     iteration #  3     ecut=    90.00 Ry     beta= 0.10
     estimated scf accuracy    <          3.4E-10 Ry

     the Fermi energy is    12.3456 ev

!    total energy              =    -250.12345678 Ry
     estimated scf accuracy    <          3.4E-10 Ry

     convergence has been achieved in   3 iterations

     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =     0.00000100    0.00000200   -0.00000300
     atom    2 type  1   force =    -0.00000100   -0.00000200    0.00000300

     Total force =     0.000006     Total SCF correction =     0.000001

     total   stress  (Ry/bohr**3)                   (kbar)     P=      -12.34
     PWSCF        :     1m 5.50s CPU     1m10.25s WALL

   JOB DONE.
"""

NOT_CONVERGED_OUT = """
     iteration #  1     ecut=    90.00 Ry     beta= 0.10
     estimated scf accuracy    <       0.51200000 Ry
     iteration #  2     ecut=    90.00 Ry     beta= 0.10
     estimated scf accuracy    <       0.20000000 Ry
     convergence NOT achieved after   2 iterations: stopping
     PWSCF        :      3.00s CPU      3.50s WALL

   JOB DONE.
"""

ERROR_OUT = """
     iteration #  1     ecut=    90.00 Ry     beta= 0.10

 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
     Error in routine cdiaghg (1024):
      S matrix not positive definite
 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
"""


def _calc_dir(tmp_path: Path, fixture: str | None = None, output: str | None = None) -> Path:
    d = tmp_path / (fixture or "calc")
    d.mkdir()
    if fixture is not None:
        shutil.copy(FIXTURES / fixture / "pw.in", d / "pw.in")
        shutil.copy(FIXTURES / fixture / "pw.out", d / "pw.out")
    if output is not None:
        (d / "pw.out").write_text(output)
    return d


# --- outcome: fixture outputs ------------------------------------------------------------------


def test_outcome_of_a_converged_relaxation(tmp_path):
    d = _calc_dir(tmp_path, "relax_converged")
    out = sc.build_outcome(d, commit="a" * 40)
    assert (out.job_done, out.scf_converged, out.converged) == (True, True, True)
    assert out.n_iterations == 3 and out.scf_iterations_total == 23
    assert out.total_energy_ry == pytest.approx(-16.739814)
    assert out.total_energy_eV == pytest.approx(-16.739814 * 13.605693122994)
    assert out.estimated_scf_accuracy_ry == pytest.approx(9.4e-11)
    assert out.wall_time_sec == pytest.approx(4.77)
    assert out.has_forces and out.has_stress
    assert out.error_text is None and out.fermi_energy_eV is None
    assert out.input_sha256 == sc.build_workload(d / "pw.in").input.sha256
    assert (out.engine_version, out.engine_commit) == (sc.engine_version(), "a" * 40)


def test_outcome_of_a_step_limited_relaxation_is_not_converged(tmp_path):
    out = sc.build_outcome(_calc_dir(tmp_path, "relax_step_limited"))
    assert out.job_done and out.scf_converged and not out.converged
    assert out.total_energy_ry is not None


def test_outcome_of_an_scf_that_did_not_converge(tmp_path):
    out = sc.build_outcome(_calc_dir(tmp_path, "scf_not_converged"), return_code=0)
    assert out.job_done and not out.scf_converged and not out.converged
    assert out.n_iterations == 2
    assert out.estimated_scf_accuracy_ry == pytest.approx(0.0314512)
    assert out.total_energy_ry is None and not out.has_forces and not out.has_stress
    assert out.return_code == 0


def test_outcome_of_a_converged_vc_relaxation(tmp_path):
    out = sc.build_outcome(_calc_dir(tmp_path, "vc_relax_converged"))
    assert out.converged and out.has_stress and out.n_iterations == 10


# --- outcome: synthetic outputs ----------------------------------------------------------------


def test_outcome_of_a_converged_metallic_scf(tmp_path):
    out = sc.build_outcome(_calc_dir(tmp_path, output=METAL_OUT))
    assert out.converged and out.job_done and out.scf_converged
    assert out.n_iterations == 3
    assert out.total_energy_ry == pytest.approx(-250.12345678)
    assert out.estimated_scf_accuracy_ry == pytest.approx(3.4e-10)
    assert out.fermi_energy_eV == pytest.approx(12.3456)
    assert out.wall_time_sec == pytest.approx(70.25)
    assert (out.n_kpoints, out.npool, out.mpi_processes) == (36, 8, 8)
    assert out.has_forces and out.has_stress
    assert out.input_sha256 is None  # no pw.in beside this output


def test_unconverged_scf_with_job_done_is_not_converged(tmp_path):
    out = sc.build_outcome(_calc_dir(tmp_path, output=NOT_CONVERGED_OUT))
    assert out.job_done and not out.scf_converged and not out.converged
    assert out.n_iterations == 2 and out.total_energy_ry is None


def test_error_text_comes_from_the_pw_error_block(tmp_path):
    out = sc.build_outcome(_calc_dir(tmp_path, output=ERROR_OUT), return_code=1)
    assert out.error_text == "Error in routine cdiaghg (1024): S matrix not positive definite"
    assert not out.job_done and not out.converged and out.return_code == 1


def test_missing_and_empty_output_are_unconverged_records(tmp_path):
    missing = sc.build_outcome(_calc_dir(tmp_path), wall_time_sec=12.5)
    assert not missing.output_present and not missing.converged
    assert missing.error_text == "pw.out missing or empty" and missing.wall_time_sec == 12.5
    (tmp_path / "calc" / "pw.out").write_text("")
    assert sc.build_outcome(tmp_path / "calc").error_text == "pw.out missing or empty"


def test_caller_wall_time_is_used_only_when_pw_printed_none(tmp_path):
    with_wall = sc.build_outcome(_calc_dir(tmp_path, output=METAL_OUT), wall_time_sec=1.0)
    assert with_wall.wall_time_sec == pytest.approx(70.25)
    killed = tmp_path / "killed"
    killed.mkdir()
    (killed / "pw.out").write_text("     iteration #  1     ecut=    90.00 Ry     beta= 0.10\n")
    assert sc.build_outcome(killed, wall_time_sec=99.0).wall_time_sec == 99.0


def test_node_hours_are_reported_only_with_a_source(tmp_path):
    d = _calc_dir(tmp_path, output=METAL_OUT)
    out = sc.build_outcome(d, node_hours=2.5, node_hours_source="ledger")
    assert (out.node_hours_consumed, out.node_hours_source) == (2.5, "ledger")
    none = sc.build_outcome(d, node_hours_source="ledger")
    assert (none.node_hours_consumed, none.node_hours_source) == (None, None)
    with pytest.raises(ValidationError):
        sc.build_outcome(d, node_hours=-1.0)


def test_write_outcome_is_next_to_the_existing_files_and_round_trips(tmp_path):
    d = _calc_dir(tmp_path, "relax_converged")
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    path = sc.write_outcome(d)
    assert path == d / "outcome.json"
    for name, data in before.items():
        assert (d / name).read_bytes() == data
    record = sc.OutcomeRecord.model_validate_json(path.read_text())
    assert record.schema_version == sc.OUTCOME_SCHEMA_VERSION == 1
    assert json.loads(path.read_text())["converged"] is True


# --- workload ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    base = tmp_path_factory.mktemp("w1024")
    cfg = _config(base, scf_profile=PROFILE)
    out = base / "out"
    entries = fsc.prepare_campaign(cfg, out, git_revision="f" * 40)
    return out, {e["calc_id"]: e for e in entries}


def test_workload_of_the_1024_atom_pristine_input(prepared):
    out, entries = prepared
    path = out / "pristine_nonmagnetic" / "workload.json"
    w = sc.WorkloadDescriptor.model_validate_json(path.read_text())
    assert w.schema_version == sc.WORKLOAD_SCHEMA_VERSION == 1
    assert (w.code, w.calc_id, w.engine_commit) == ("qe", "pristine_nonmagnetic", "f" * 40)
    assert w.input.path == "pw.in"
    assert w.input.sha256 == entries["pristine_nonmagnetic"]["input_sha256"]
    assert w.system.n_atoms == 1024 and sum(w.system.species.values()) == 1024
    assert set(w.system.species) == {"W", "Ta", "Cr", "V", "Hf", "Mo"}
    assert w.system.species == entries["pristine_nonmagnetic"]["composition"]
    assert (w.system.nspin, w.system.magnetic, w.system.hubbard) == (1, False, False)
    assert w.system.n_electrons == 4.0 * 1024  # synthetic UPF headers carry z_valence 4
    assert w.system.volume_A3 == pytest.approx((8 * 3.16) ** 3, rel=1e-6)
    n = w.numerics
    assert (n.calculation, n.ecutwfc_ry, n.ecutrho_ry) == ("scf", 180.0, 2160.0)
    assert n.kmesh == [3, 3, 3] and n.kmesh_shift == [0, 0, 0]
    assert n.n_kpoints_mesh == 27 and n.n_kpoints is None
    assert (n.occupations, n.smearing) == ("smearing", "mv")
    assert (n.forces, n.stress, n.electron_maxstep) == (True, True, 200)
    assert n.conv_thr_ry == pytest.approx(1e-7)
    assert len(w.pseudopotentials) == 6
    assert all(p.sha256 and p.z_valence == 4.0 and p.paw for p in w.pseudopotentials)
    assert w.probe_allowed_keys == ["electron_maxstep", "outdir", "disk_io"]


def test_workload_of_a_magnetic_input_flags_spin(prepared):
    out, entries = prepared
    magnetic = [k for k in entries if k.startswith("pristine_") and k != "pristine_nonmagnetic"]
    assert magnetic, "the example campaign prepares magnetic pristine states"
    w = sc.WorkloadDescriptor.model_validate_json((out / magnetic[0] / "workload.json").read_text())
    assert w.system.magnetic and w.system.nspin == 2
    assert sum(w.system.species.values()) == w.system.n_atoms


def test_every_prepared_scf_input_has_a_workload_and_neb_has_none(prepared):
    out, entries = prepared
    for calc_id, entry in entries.items():
        has = (out / calc_id / "workload.json").is_file()
        assert has == (entry["kind"] == "scf" and entry["input_sha256"] is not None), calc_id
    assert not any((out / c / "outcome.json").exists() for c in entries)


def test_workload_leaves_input_and_manifest_untouched(prepared):
    out, entries = prepared
    entry = entries["pristine_nonmagnetic"]
    assert (
        sc.build_workload(out / "pristine_nonmagnetic" / "pw.in").input.sha256
        == (entry["input_sha256"])
    )
    manifest = json.loads((out / "campaign_manifest.json").read_text())
    assert not any("workload" in key or "outcome" in key for e in manifest for key in e)


def test_workload_survives_unreadable_pseudopotentials(tmp_path):
    d = _calc_dir(tmp_path, "relax_converged")  # Si_r.upf does not exist
    w = sc.build_workload(d / "pw.in")
    assert w.pseudopotentials[0].sha256 is None and w.system.n_electrons is None
    assert w.system.species == {"Si": 2} and w.numerics.kmesh == [2, 2, 2]


def test_write_workload_needs_a_pw_in(tmp_path):
    assert sc.write_workload(tmp_path) is None
    assert not (tmp_path / "workload.json").exists()


def test_schemas_reject_unknown_fields():
    w = sc.build_workload(FIXTURES / "relax_converged" / "pw.in")
    data = json.loads(w.model_dump_json())
    data["surprise"] = 1
    with pytest.raises(ValidationError):
        sc.WorkloadDescriptor.model_validate(data)


# --- engine identity -----------------------------------------------------------------------------

SHA_A, SHA_B = "a" * 40, "b" * 40


def test_git_head_commit_reads_branch_detached_and_packed_heads(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    assert sc.git_head_commit(repo / "src" / "pkg") is None  # branch has no commit yet
    (repo / ".git" / "refs" / "heads" / "main").write_text(SHA_A + "\n")
    assert sc.git_head_commit(repo / "src" / "pkg") == SHA_A
    (repo / ".git" / "refs" / "heads" / "main").unlink()
    (repo / ".git" / "packed-refs").write_text(f"# pack-refs\n{SHA_B} refs/heads/main\n")
    assert sc.git_head_commit(repo) == SHA_B
    (repo / ".git" / "HEAD").write_text(SHA_A + "\n")
    assert sc.git_head_commit(repo) == SHA_A


def test_git_head_commit_follows_a_linked_worktree(tmp_path):
    main = tmp_path / "main" / ".git"
    (main / "worktrees" / "w" / "x").mkdir(parents=True)
    (main / "refs" / "heads").mkdir(parents=True)
    (main / "refs" / "heads" / "topic").write_text(SHA_B + "\n")
    admin = main / "worktrees" / "w"
    (admin / "HEAD").write_text("ref: refs/heads/topic\n")
    (admin / "commondir").write_text("../..\n")
    work = tmp_path / "work"
    work.mkdir()
    (work / ".git").write_text(f"gitdir: {admin}\n")
    assert sc.git_head_commit(work) == SHA_B


def test_git_head_commit_is_none_outside_a_checkout(tmp_path):
    assert sc.git_head_commit(tmp_path) is None


# --- intended layout ---------------------------------------------------------------------------


def test_intended_layout_from_environment_and_launch():
    env = {"MATSIM_DFT_NPOOL": "4", "OMP_NUM_THREADS": "16"}
    layout = sc.intended_layout(environ=env)
    assert (layout.npool, layout.threads_per_rank, layout.nodes) == (4, 16, None)
    launch = ProcessLaunch(
        hosts=("a", "b"), devices=(0, 1, 2, 3), ranks_per_node=4, threads_per_rank=8
    )
    layout = sc.intended_layout(launch, {"QE_NPOOL": "8", "OMP_NUM_THREADS": "16"})
    assert layout.model_dump() == {
        "nodes": 2,
        "ranks_per_node": 4,
        "total_ranks": 8,
        "threads_per_rank": 8,
        "npool": 8,
    }
    assert sc.intended_layout(environ={"MATSIM_DFT_NPOOL": "many"}).npool is None
    assert sc.intended_layout(environ={}).model_dump() == {
        k: None for k in ("nodes", "ranks_per_node", "total_ranks", "threads_per_rank", "npool")
    }


# --- the QE backend writes both sidecars ---------------------------------------------------------

PW_IN = """&CONTROL
  calculation = 'scf'
  prefix = 'pwscf'
  outdir = './tmp'
/
&SYSTEM
  ibrav = 0
  nat = 2
  ntyp = 1
  ecutwfc = 90
/
&ELECTRONS
  conv_thr = 1e-09
/
ATOMIC_SPECIES
Cr 51.996 Cr.UPF
ATOMIC_POSITIONS angstrom
Cr 0 0 0
Cr 1.4 1.4 1.4
K_POINTS automatic
4 4 4 0 0 0
"""
LAUNCH = ProcessLaunch(hosts=("node0",), devices=(0,), ranks_per_node=1, threads_per_rank=4)


def _backend(monkeypatch, pw_out: str, returncode: int = 0):
    def write_input(atoms, settings, input_path, **kwargs):
        Path(input_path).write_text(PW_IN)

    def run(argv, **kwargs):
        (Path(kwargs["cwd"]) / "pw.out").write_text(pw_out)
        return SimpleNamespace(returncode=returncode)

    atoms = Atoms("Cr2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((2, 3)))
    monkeypatch.setattr(qe_module, "ase_read", lambda *a, **k: atoms)
    monkeypatch.setattr(qe_module, "write_pw_input", write_input)
    monkeypatch.setattr(qe_module.subprocess, "run", run)
    monkeypatch.setattr(qe_module, "_parse_site_moments", lambda *a: None)
    monkeypatch.delenv("MATSIM_DFT_NPOOL", raising=False)
    monkeypatch.delenv("QE_NPOOL", raising=False)
    backend = qe_module.QEBackend(
        QEBackendConfig(pw_bin="/x/pw.x", pw_wrapper="/x/w.sh", pseudo_dir="/x", kpts=(4, 4, 4))
    )
    monkeypatch.setattr(backend, "_settings_for", lambda atoms: object())
    return backend, atoms


def test_backend_writes_workload_and_outcome_next_to_pw_files(tmp_path, monkeypatch):
    backend, atoms = _backend(monkeypatch, METAL_OUT)
    spec = DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=LAUNCH)
    result = backend.run_one(spec)
    job = tmp_path / "job"
    assert sorted(p.name for p in job.iterdir() if p.is_file()) == [
        "outcome.json",
        "pw.in",
        "pw.out",
        "workload.json",
    ]
    assert (job / "pw.in").read_text() == PW_IN
    w = sc.WorkloadDescriptor.model_validate_json((job / "workload.json").read_text())
    assert w.calc_id == "cr2" and w.system.n_atoms == 2
    assert w.intended.model_dump() == {
        "nodes": 1,
        "ranks_per_node": 1,
        "total_ranks": 1,
        "threads_per_rank": 4,
        "npool": None,
    }
    o = sc.OutcomeRecord.model_validate_json((job / "outcome.json").read_text())
    assert o.calc_id == "cr2" and o.input_sha256 == w.input.sha256
    assert o.converged and result.converged
    assert o.return_code == 0 and o.total_energy_ry == pytest.approx(-250.12345678)


def test_backend_records_a_failed_run(tmp_path, monkeypatch):
    backend, atoms = _backend(monkeypatch, ERROR_OUT, returncode=1)
    spec = DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=LAUNCH)
    result = backend.run_one(spec)
    o = sc.OutcomeRecord.model_validate_json((tmp_path / "job" / "outcome.json").read_text())
    assert not result.converged and not o.converged
    assert o.return_code == 1 and "cdiaghg" in o.error_text


def test_a_sidecar_failure_never_fails_the_calculation(tmp_path, monkeypatch):
    backend, atoms = _backend(monkeypatch, METAL_OUT)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(qe_module, "write_workload", boom)
    monkeypatch.setattr(qe_module, "write_outcome", boom)
    spec = DFTJobSpec("cr2", atoms, str(tmp_path / "job"), launch=LAUNCH)
    assert backend.run_one(spec).converged
    assert not (tmp_path / "job" / "outcome.json").exists()


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_write_outcome_and_workload(tmp_path):
    d = _calc_dir(tmp_path, "relax_converged")
    runner = CliRunner()
    res = runner.invoke(
        app, ["dft", "write-outcome", str(d), "--return-code", "0", "--node-hours", "1.5"]
    )
    assert res.exit_code == 0, res.output
    assert res.output.strip().endswith("outcome.json")
    o = sc.OutcomeRecord.model_validate_json((d / "outcome.json").read_text())
    assert o.converged and o.return_code == 0
    assert (o.node_hours_consumed, o.node_hours_source) == (1.5, "caller")
    res = runner.invoke(app, ["dft", "write-workload", str(d), "--calc-id", "x"])
    assert res.exit_code == 0, res.output
    assert json.loads((d / "workload.json").read_text())["calc_id"] == "x"


def test_cli_write_outcome_for_a_directory_without_output(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    res = CliRunner().invoke(app, ["dft", "write-outcome", str(d)])
    assert res.exit_code == 0, res.output
    assert json.loads((d / "outcome.json").read_text())["converged"] is False
    res = CliRunner().invoke(app, ["dft", "write-workload", str(d)])
    assert res.exit_code == 1 and not (d / "workload.json").exists()


# --- overrides field (backward compatible) -----------------------------------------------------


def test_workload_overrides_field_is_optional_and_validated(tmp_path):
    d = _calc_dir(tmp_path, "relax_converged")
    path = sc.write_workload(d)
    data = json.loads(path.read_text())
    assert data["overrides"] is None and data["schema_version"] == 1
    del data["overrides"]  # a file written before the field existed still loads
    assert sc.WorkloadDescriptor.model_validate(data).overrides is None
    record = {"key": "qe.conv_thr_ry", "kind": "physics", "value": 1e-9, "source": "--set"}
    sc.write_workload(d, overrides=[record])
    loaded = sc.WorkloadDescriptor.model_validate_json(path.read_text())
    assert loaded.overrides[0].key == "qe.conv_thr_ry" and loaded.overrides[0].file_value is None
    with pytest.raises(ValueError):
        sc.write_workload(d, overrides=[{"key": "x"}])
