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

import hashlib
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from matsim_agents.backends.dft.config import VASPConfig
from matsim_agents.backends.dft.vasp import (
    _read_vasp_outcar_magmoms,
    _restore_vasp_input_order,
    _validate_effective_vasp_incar,
    vasp_effective_incar,
    vasp_job_incar,
    vasp_magmoms,
    vasp_magnetic_incar,
    vasp_result_magmoms,
)
from matsim_agents.workflows.relaxation import DFTBackendConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("facility", ["aurora", "frontier", "perlmutter"])
@pytest.mark.parametrize("installation", ["facility", "custom"])
def test_explicit_installation_uses_same_placement_wrapper(tmp_path, facility, installation):
    binary = tmp_path / installation / "vasp_std"
    binary.parent.mkdir()
    binary.write_text("#!/bin/bash\nexit 0\n")
    binary.chmod(0o755)
    setup = tmp_path / "runtime.sh"
    setup.write_text("export INSTALLATION_RUNTIME=chosen\n")
    tools = tmp_path / "tools"
    tools.mkdir()
    record = tmp_path / "launch"
    for launcher in ("srun", "mpiexec"):
        tool = tools / launcher
        tool.write_text('#!/bin/bash\nprintf "%s\\n" "$INSTALLATION_RUNTIME" "$@" > "$RECORD"\n')
        tool.chmod(0o755)
    wrapper = ROOT / f"deployments/{facility}/launchers/_vasp-step-{facility}.sh"
    result = subprocess.run(
        ["bash", str(wrapper), str(tmp_path), str(binary), "1", "2", "4"],
        env={
            **os.environ,
            "PATH": f"{tools}:{os.environ['PATH']}",
            "VASP_ENV_SETUP": str(setup),
            "VASP_EXPECTED_SHA256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "MATSIM_ASSIGNED_NODES": "test-node",
            "RECORD": str(record),
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    args = record.read_text().splitlines()
    assert args[0] == "chosen" and args[-1] == str(binary)
    assert "2" in args
    assert "[vasp-runtime]" in result.stdout


@pytest.mark.parametrize("failure", ["setup", "hash", "missing", "setup-exit"])
def test_runtime_errors_abort_before_launch(tmp_path, failure):
    binary = tmp_path / "vasp_std"
    binary.write_text("#!/bin/bash\nexit 0\n")
    binary.chmod(0o755)
    setup = tmp_path / "env.sh"
    setup.write_text("exit 17\n" if failure == "setup-exit" else "export TEST_RUNTIME=1\n")
    env = {
        **os.environ,
        "VASP_BIN": str(binary if failure != "missing" else tmp_path / "missing"),
        "VASP_ENV_SETUP": str(setup if failure != "setup" else tmp_path / "absent"),
    }
    if failure == "hash":
        env["VASP_EXPECTED_SHA256"] = "0" * 64
    result = subprocess.run(
        ["bash", str(ROOT / "deployments/common/vasp-runtime.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0


def test_aurora_default_loads_tested_mpich(tmp_path):
    startup = tmp_path / "bash-env"
    startup.write_text('module() { printf "MODULE %s\\n" "$*"; }\n')
    binary = tmp_path / "vasp_std"
    binary.write_text("#!/bin/bash\n")
    binary.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "deployments/aurora/setup/vasp-runtime-aurora.sh")],
        env={**os.environ, "BASH_ENV": str(startup)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MODULE load mpich/prd/5.0.0.aurora_test.51a9474" in result.stdout


def test_vasp_collinear_magnetic_incar_mapping():
    collinear = SimpleNamespace(
        magnetism_model="collinear",
        initial_moment_vectors_muB=None,
        spin_polarized=True,
        atom_ids=(1, 2),
        initial_moments_muB=(2.2, -2.0),
        qe_starting_magnetization=None,
    )
    assert vasp_magnetic_incar(collinear) == {"ISPIN": 2, "MAGMOM": "2.2 -2"}

    nonmagnetic = SimpleNamespace(
        magnetism_model="collinear",
        initial_moment_vectors_muB=None,
        spin_polarized=False,
        atom_ids=(1, 2),
        initial_moments_muB=(0.0, 0.0),
        qe_starting_magnetization=None,
    )
    assert vasp_magnetic_incar(nonmagnetic) == {"ISPIN": 1, "MAGMOM": "0 0"}

    vector = SimpleNamespace(
        magnetism_model="collinear",
        initial_moment_vectors_muB=((2.2, 0.0, 0.0),),
    )
    with pytest.raises(NotImplementedError, match="vector magnetic moments"):
        vasp_magnetic_incar(vector)


def test_vasp_magnetic_moments_follow_atom_identity_and_poscar_order():
    atoms = Atoms(
        "FeOFe",
        positions=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)),
        cell=(5.0, 5.0, 5.0),
        pbc=True,
    )
    atoms.set_array("atom_id", np.asarray((11, 12, 13), dtype=int))
    config = SimpleNamespace(
        magnetism_model="collinear",
        initial_moment_vectors_muB=None,
        spin_polarized=True,
        atom_ids=(11, 12, 13),
        initial_moments_muB=(2.0, 0.0, -2.0),
    )

    incar = vasp_magnetic_incar(config, atoms)
    assert incar["MAGMOM"] == "2 -2 0"

    poscar_moments = np.asarray((2.0, -2.0, 0.0))
    assert np.allclose(vasp_magmoms(_MomentAtoms(poscar_moments), atoms), (2.0, 0.0, -2.0))


def test_vasp_magnetic_moments_handle_repeated_species_default_argsort():
    atoms = Atoms(
        "FeFeFeO",
        positions=((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)),
        cell=(6.0, 6.0, 6.0),
        pbc=True,
    )
    atoms.set_array("atom_id", np.asarray((21, 22, 23, 24), dtype=int))
    config = SimpleNamespace(
        magnetism_model="collinear",
        initial_moment_vectors_muB=None,
        spin_polarized=True,
        atom_ids=(21, 22, 23, 24),
        initial_moments_muB=(2.0, -1.0, 1.5, 0.0),
    )

    incar = vasp_magnetic_incar(config, atoms)
    assert incar["MAGMOM"] == "2 -1 1.5 0"


def test_vasp_result_geometry_and_forces_restore_input_order():
    input_atoms = Atoms(
        "FeOFe",
        positions=((0, 0, 0), (1, 1, 1), (2, 2, 2)),
        cell=(5.0, 5.0, 5.0),
        pbc=True,
    )
    input_atoms.set_array("atom_id", np.asarray((31, 32, 33), dtype=int))
    poscar_atoms = input_atoms[np.argsort(np.asarray(input_atoms.get_chemical_symbols()))]
    poscar_atoms.arrays["atom_id"] = np.asarray((31, 33, 32), dtype=int)
    poscar_forces = np.asarray(((2.0, 0, 0), (-2.0, 0, 0), (0, 0, 0)))
    poscar_moments = np.asarray((2.0, -2.0, 0.0))

    restored_atoms, restored_forces, restored_moments, _ = _restore_vasp_input_order(
        poscar_atoms,
        input_atoms,
        poscar_forces,
        poscar_moments,
    )

    assert np.asarray(restored_atoms.arrays["atom_id"]).tolist() == [31, 32, 33]
    assert np.allclose(restored_forces, ((2.0, 0, 0), (0, 0, 0), (-2.0, 0, 0)))
    assert np.allclose(restored_moments, (2.0, 0.0, -2.0))


def test_vasp_magmoms_restores_explicit_incar_results_without_config():
    atoms = Atoms(
        "FeOFe",
        positions=((0, 0, 0), (1, 1, 1), (2, 2, 2)),
        cell=(5.0, 5.0, 5.0),
        pbc=True,
    )
    poscar_moments = np.asarray((2.0, -2.0, 0.0))
    assert np.allclose(vasp_magmoms(_MomentAtoms(poscar_moments), atoms), (2.0, 0.0, -2.0))


class _MomentAtoms:
    def __init__(self, moments):
        self.arrays = {"magmoms": np.asarray(moments)}
        self.calc = None

    def __len__(self):
        return len(self.arrays["magmoms"])


def test_vasp_config_validation_runs_before_nonmagnetic_return():
    atoms = Atoms("FeFe", positions=((0, 0, 0), (1, 1, 1)), cell=(4, 4, 4), pbc=True)
    atoms.set_array("atom_id", np.asarray((1, 2), dtype=int))
    config = SimpleNamespace(
        magnetism_model="collinear",
        initial_moment_vectors_muB=None,
        spin_polarized=False,
        atom_ids=(1, 2, 3),
        initial_moments_muB=(0.0, 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="atom_ids"):
        vasp_magnetic_incar(config, atoms)


def test_vasp_nonmagnetic_result_returns_zero_moments(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 1\nLORBIT = 0\n")
    assert vasp_result_magmoms(template, {"ISPIN": 1}, 3, None).tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("template_text", "extra"),
    [
        ("ISPIN = 1\nLNONCOLLINEAR = .TRUE.\n", {}),
        ("LSORBIT = T ! SOC\n", {}),
        ("ISPIN = 1\n", {"lsorbit": ".TRUE."}),
        ("ENCUT = 520; LNONCOLLINEAR = .TRUE.\n", {"ISPIN": 1}),
        ("ISPIN = 1\nLSORBIT = \\\n  .TRUE.\n", {}),
        ("ISPIN = 1\nLNONCOLLINEAR = \\\n  .TRUE.\n", {}),
        ("ISPIN = 1; LSORBIT = \\ ! continued\n\\\n  T; ENCUT = 520\n", {}),
        ("LNONCOLLINEAR = \\\n.TRUE.", {}),
    ],
)
def test_vasp_spinor_result_never_reports_zero_moments(tmp_path, template_text, extra):
    template = tmp_path / "INCAR"
    template.write_text(template_text)
    assert vasp_result_magmoms(template, extra, 3, None) is None
    assert vasp_result_magmoms(template, extra, 3, np.zeros(3)) is None


@pytest.mark.parametrize("flag", ["LSORBIT", "LNONCOLLINEAR"])
def test_vasp_collinear_guard_sees_continued_spinor_flag(tmp_path, flag):
    template = tmp_path / "INCAR"
    template.write_text(f"ISPIN = 2\n{flag} = \\\n  .TRUE.\nLORBIT = 11\n")
    with pytest.raises(NotImplementedError, match=flag):
        _validate_effective_vasp_incar(template, {})


def test_parse_incar_assignments_joins_continued_values():
    from matsim_agents.backends.dft.vasp_io import parse_incar_assignments

    text = "MAGMOM = 1 \\\n  -1 \\ # two lines\n  2; ENCUT = 520\nLSORBIT = \\\n"
    assert parse_incar_assignments(text) == {"MAGMOM": "1 -1 2", "ENCUT": "520", "LSORBIT": ""}


def test_vasp_job_incar_layers_win_by_case_insensitive_tag(tmp_path):
    from matsim_agents.backends.dft.vasp import vasp_job_incar
    from matsim_agents.backends.dft.vasp_io import write_incar

    magnetic = {"ISPIN": 2, "MAGMOM": "2.0 -2.0"}
    extra = vasp_job_incar(
        {"ISPIN": "1", "encut": "400", "MagMom": "0 0"},
        {"ispin": "1", "ENCUT": "520", "magmom": "1 1"},
        magnetic,
    )
    assert extra == {"ISPIN": 2, "ENCUT": "520", "MAGMOM": "2.0 -2.0", "LORBIT": 11}
    template = tmp_path / "INCAR.template"
    template.write_text("ISPIN = 1\nENCUT = 300\n")
    out = write_incar(template, tmp_path / "INCAR", extra=extra)
    assert _incar_tags(out) == {
        "ISPIN": "2",
        "ENCUT": "520",
        "MAGMOM": "2.0 -2.0",
        "LORBIT": "11",
    }
    assert vasp_job_incar({"NSW": "0"}, {"nsw": "5"}, {}) == {"NSW": "5"}


def test_vasp_spinor_flag_switched_off_keeps_nonmagnetic_zeros(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 1\nLSORBIT = .TRUE.\n")
    moments = vasp_result_magmoms(template, {"LSORBIT": ".FALSE."}, 2, None)
    assert moments.tolist() == [0.0, 0.0]


def test_write_incar_keeps_assignments_after_dropped_continuation(tmp_path):
    from matsim_agents.backends.dft.vasp_io import write_incar

    template = tmp_path / "INCAR.template"
    template.write_text(
        "MAGMOM = 1 \\\n"
        "  1; ENCUT = 520 ! must survive\n"
        "ISPIN = 1; MAGMOM = 3 \\\n"
        "  3 \\\n"
        "  3; NSW = 0; LORBIT = 0\n"
        "SYSTEM = a \\\n"
        "  b; ISPIN = 1\n"
    )
    out = write_incar(template, tmp_path / "INCAR", extra={"MAGMOM": "2 -2", "ISPIN": 2})
    assert _incar_tags(out) == {
        "ENCUT": "520",
        "NSW": "0",
        "LORBIT": "0",
        "SYSTEM": "a b",
        "MAGMOM": "2 -2",
        "ISPIN": "2",
    }
    text = Path(out).read_text()
    assert "SYSTEM = a \\\n  b\n" in text  # a kept continued value is left intact
    assert "3" not in text.split("# --- per-job overrides ---")[0].replace("520", "")


def test_vasp_spin_polarized_missing_moments_remain_none(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 2\nLORBIT = 11\n")
    assert vasp_result_magmoms(template, {"ISPIN": 2}, 3, None) is None


def _incar_tags(path):
    from matsim_agents.backends.dft.vasp_io import parse_incar_assignments

    tags = [
        line.split("=", 1)[0].strip().upper()
        for line in Path(path).read_text().splitlines()
        if "=" in line.split("#", 1)[0]
    ]
    assert len(tags) == len(set(tags)), f"INCAR states a tag twice: {tags}"
    return parse_incar_assignments(Path(path).read_text())


def test_write_incar_override_replaces_template_tag(tmp_path):
    from matsim_agents.backends.dft.vasp_io import write_incar

    template = tmp_path / "INCAR.template"
    template.write_text(
        "SYSTEM = {natoms} atoms\n"
        "ISPIN = 1 ! template default\n"
        "ENCUT = 520; LORBIT = 0 # two statements\n"
        "MAGMOM = 1 1 \\\n         1 1\n"
        "NSW = 0\n"
    )
    out = write_incar(
        template,
        tmp_path / "INCAR",
        extra={"ispin": "2", "ISPIN": 2, "LORBIT": 11, "MAGMOM": "2 -2"},
        natoms=2,
    )
    tags = _incar_tags(out)
    assert tags == {
        "SYSTEM": "2 atoms",
        "ENCUT": "520",
        "NSW": "0",
        "ISPIN": "2",
        "LORBIT": "11",
        "MAGMOM": "2 -2",
    }
    assert "1 1" not in Path(out).read_text()  # the continued template MAGMOM is gone


def test_vasp_spin_polarized_job_requests_site_moments_on_example_template(tmp_path):
    from matsim_agents.backends.dft.vasp import vasp_job_incar
    from matsim_agents.backends.dft.vasp_io import write_incar

    template = ROOT / "examples/active_learning/INCAR.template"
    magnetic = {"ISPIN": 2, "MAGMOM": "2 -2"}
    extra = vasp_job_incar({"NCORE": "4"}, None, magnetic)
    assert extra == {"NCORE": "4", "LORBIT": 11, "ISPIN": 2, "MAGMOM": "2 -2"}
    _validate_effective_vasp_incar(template, extra)
    tags = _incar_tags(write_incar(template, tmp_path / "INCAR", extra=extra, natoms=2))
    assert (tags["ISPIN"], tags["LORBIT"], tags["MAGMOM"]) == ("2", "11", "2 -2")

    # Nonmagnetic and unconfigured jobs keep the template's LORBIT = 0 (no PROCAR).
    assert "LORBIT" not in vasp_job_incar({}, None, {"ISPIN": 1, "MAGMOM": "0 0"})
    assert vasp_job_incar({"ISPIN": "2"}, None, {}) == {"ISPIN": "2"}
    plain = _incar_tags(write_incar(template, tmp_path / "INCAR-nm", natoms=2))
    assert plain["LORBIT"] == "0"

    # An explicit LORBIT is never replaced; a value without site moments is refused.
    explicit = vasp_job_incar({"lorbit": "0"}, None, magnetic)
    assert explicit["LORBIT"] == "0"
    with pytest.raises(NotImplementedError, match="LORBIT >= 10"):
        _validate_effective_vasp_incar(template, explicit)


def _real_config(atom_ids, species, groups, moments, mode="antiferromagnetic"):
    from matsim_agents.science.magnetism.config import MagneticConfiguration

    return MagneticConfiguration(
        structure_id="s",
        config_id="c",
        mode=mode,
        atom_ids=atom_ids,
        species=species,
        group_labels=groups,
        spin_polarized=mode != "nonmagnetic",
        initial_moments_muB=moments,
        generation_method="manual",
    )


def test_vasp_real_magnetic_configuration_maps_and_validates():
    atoms = Atoms("FeOFe", positions=((0, 0, 0), (1, 1, 1), (2, 2, 2)), cell=(5, 5, 5), pbc=True)
    atoms.set_array("atom_id", np.asarray((11, 12, 13), dtype=int))
    config = _real_config(
        (13, 12, 11), ("Fe", "O", "Fe"), ("Fe_dn", "O", "Fe_up"), (-2.0, 0.0, 2.0)
    )
    assert vasp_magnetic_incar(config, atoms) == {"ISPIN": 2, "MAGMOM": "2 -2 0"}

    nonmagnetic = _real_config(
        (11, 12, 13), ("Fe", "O", "Fe"), ("Fe", "O", "Fe2"), (0.0, 0.0, 0.0), mode="nonmagnetic"
    )
    assert vasp_magnetic_incar(nonmagnetic, atoms) == {"ISPIN": 1, "MAGMOM": "0 0 0"}

    wrong = atoms.copy()
    wrong.set_array("atom_id", np.asarray((11, 12, 99), dtype=int))
    with pytest.raises(ValueError):
        vasp_magnetic_incar(config, wrong)
    qe_only = config.model_copy(
        update={"initial_moments_muB": None, "qe_starting_magnetization": (-0.5, 0.0, 0.5)}
    )
    with pytest.raises(ValueError, match="initial_moments_muB"):
        vasp_magnetic_incar(qe_only, atoms)


def test_vasp_poscar_permutation_matches_written_poscar(tmp_path):
    """The helper must reproduce ASE's POSCAR order, including non-stable sorts of large cells."""
    from ase.io import read

    from matsim_agents.backends.dft.vasp import _vasp_poscar_indices
    from matsim_agents.backends.dft.vasp_io import write_poscar

    rng = np.random.default_rng(1)
    non_stable = 0
    for _ in range(40):
        n = int(rng.integers(2, 120))
        symbols = [str(s) for s in rng.choice(["Fe", "O", "Cr", "W", "Li", "P"], size=n)]
        positions = rng.random((n, 3)) * 10
        atoms = Atoms(symbols, positions=positions, cell=(10, 10, 10), pbc=True)
        write_poscar(atoms, tmp_path / "POSCAR")
        written = read(tmp_path / "POSCAR", format="vasp")
        indices = _vasp_poscar_indices(atoms)
        non_stable += not np.array_equal(indices, np.argsort(np.asarray(symbols), kind="stable"))
        assert written.get_chemical_symbols() == [symbols[i] for i in indices]
        assert np.allclose(written.positions, positions[indices], atol=1e-6)
        restored, _, _, _ = _restore_vasp_input_order(written, atoms, None, None)
        assert restored.get_chemical_symbols() == symbols
        assert np.allclose(restored.positions, positions, atol=1e-6)
    assert non_stable, "no case exercised a non-stable permutation"


def test_vasp_backend_runs_magnetic_job_end_to_end(tmp_path, monkeypatch):
    """INCAR/POSCAR written for a real config; results come back in input atom order."""
    from matsim_agents.backends.dft import vasp as vasp_module
    from matsim_agents.backends.dft.base import DFTJobSpec
    from matsim_agents.backends.dft.vasp_io import VASPResult
    from matsim_agents.execution.placement import ProcessLaunch

    atoms = Atoms("FeOFe", positions=((0, 0, 0), (1, 1, 1), (2, 2, 2)), cell=(5, 5, 5), pbc=True)
    atoms.set_array("atom_id", np.asarray((11, 12, 13), dtype=int))
    config = _real_config(
        (11, 12, 13), ("Fe", "O", "Fe"), ("Fe_up", "O", "Fe_dn"), (2.0, 0.0, -2.0)
    )

    potcars = tmp_path / "potcars"
    for element in ("Fe", "O"):
        (potcars / element).mkdir(parents=True)
        (potcars / element / "POTCAR").write_text(f"PAW_PBE {element}\n")
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text("#!/bin/bash\nexit 0\n")
    cfg = VASPConfig(
        vasp_bin=tmp_path / "vasp_std",
        vasp_wrapper=wrapper,
        incar_template=ROOT / "examples/active_learning/INCAR.template",
        potcar_dir=potcars,
        extra_incar={"ispin": "1"},
    )
    work = tmp_path / "job"

    order = np.argsort(np.asarray(atoms.get_chemical_symbols()))  # Fe Fe O
    poscar_forces = np.asarray(((1.0, 0, 0), (3.0, 0, 0), (2.0, 0, 0)))

    def fake_parse(work_dir, return_code=0):
        return VASPResult(
            work_dir=str(work_dir),
            return_code=return_code,
            converged=True,
            energy_eV=-1.0,
            forces_eV_per_A=poscar_forces,
            stress_eV_per_A3=None,
            n_atoms=3,
            wall_time_sec=1.0,
            final_atoms=atoms[order],
        )

    monkeypatch.setattr(vasp_module, "parse_vasp_workdir", fake_parse)
    monkeypatch.setattr(
        vasp_module, "_read_vasp_outcar_magmoms", lambda *_: np.asarray((2.1, -2.1, 0.05))
    )
    launch = ProcessLaunch(hosts=("node",), devices=(), ranks_per_node=1, threads_per_rank=1)
    result = vasp_module.VASPBackend(cfg).run_one(
        DFTJobSpec(
            job_id="j", atoms=atoms, work_dir=str(work), launch=launch, magnetic_config=config
        )
    )

    tags = _incar_tags(work / "INCAR")
    assert (tags["ISPIN"], tags["MAGMOM"], tags["LORBIT"]) == ("2", "2 -2 0", "11")
    assert (work / "POSCAR").read_text().splitlines()[5].split() == ["Fe", "O"]
    assert result.final_atoms.get_chemical_symbols() == ["Fe", "O", "Fe"]
    assert np.asarray(result.final_atoms.arrays["atom_id"]).tolist() == [11, 12, 13]
    assert np.allclose(result.magmoms_muB, (2.1, 0.05, -2.1))
    assert np.allclose(result.forces_eV_per_A[:, 0], (1.0, 2.0, 3.0))


def test_vasp_collinear_config_rejects_effective_noncollinear_incar(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 2\nLSORBIT = .TRUE. # SOC\n")
    with pytest.raises(NotImplementedError, match="LSORBIT"):
        _validate_effective_vasp_incar(template, {"ISPIN": 2, "MAGMOM": "2 2"})


def test_vasp_collinear_config_rejects_semicolon_noncollinear_assignment(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 2; LNONCOLLINEAR = .TRUE. ! spinor\n")
    with pytest.raises(NotImplementedError, match="LNONCOLLINEAR"):
        _validate_effective_vasp_incar(template, {"ISPIN": 2})


def test_vasp_nonmagnetic_lorbit_zero_is_allowed(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 1\nLORBIT = 0\n")
    _validate_effective_vasp_incar(template, {"ISPIN": 1})


def test_vasp_spin_polarized_missing_lorbit_is_rejected(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 2\n")
    with pytest.raises(NotImplementedError, match="LORBIT >= 10"):
        _validate_effective_vasp_incar(template, {"ISPIN": 2})


def test_vasp_spin_polarized_lorbit_eleven_is_allowed(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 2\nLORBIT = 11\n")
    _validate_effective_vasp_incar(template, {"ISPIN": 2})


def test_vasp_collinear_config_rejects_lorbit_zero(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 2\nLORBIT = 0 # no site moments\n")
    with pytest.raises(NotImplementedError, match="LORBIT >= 10"):
        _validate_effective_vasp_incar(template, {"ISPIN": 2})


def test_vasp_outcar_moment_fallback(tmp_path, monkeypatch):
    from ase.calculators.singlepoint import SinglePointCalculator

    # The committed static fixture is a non-spin-polarized run: OUTCAR carries no site moments.
    assert _read_vasp_outcar_magmoms(str(ROOT / "tests/data/dft_outputs/vasp/static"), None) is None
    assert _read_vasp_outcar_magmoms(str(tmp_path), None) is None  # no OUTCAR at all

    (tmp_path / "OUTCAR").write_text("placeholder\n")
    atoms = Atoms("Fe2", positions=((0, 0, 0), (1, 1, 1)), cell=(4, 4, 4), pbc=True)
    atoms.calc = SinglePointCalculator(atoms, magmoms=np.asarray((2.2, -2.2)))
    monkeypatch.setattr("ase.io.read", lambda *args, **kwargs: atoms)
    assert _read_vasp_outcar_magmoms(str(tmp_path), None).tolist() == [2.2, -2.2]


def test_config_runtime_fields_are_optional_and_propagated(tmp_path):
    fields = dict(
        vasp_bin=tmp_path / "vasp_std",
        vasp_wrapper=tmp_path / "wrapper",
        incar_template=tmp_path / "INCAR",
        potcar_dir=tmp_path / "potcars",
    )
    assert VASPConfig(**fields).runtime_environment() == {}
    config = VASPConfig(**fields, vasp_env_setup=tmp_path / "setup", vasp_expected_sha256="a" * 64)
    assert config.runtime_environment() == {
        "VASP_ENV_SETUP": str(tmp_path / "setup"),
        "VASP_EXPECTED_SHA256": "a" * 64,
    }


def test_relaxation_propagates_installation_environment():
    config = DFTBackendConfig(
        backend="vasp",
        potcar_dir="/path/to/potcars",
        environment={"VASP_ENV_SETUP": "/path/to/runtime.sh"},
    )
    env = config.launch_environment("vasp_std")
    assert env is not None
    assert env["VASP_ENV_SETUP"] == "/path/to/runtime.sh"
    assert env["PATH"] == os.environ["PATH"]


def test_invalid_executable_pin_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="vasp_expected_sha256"):
        VASPConfig(
            vasp_bin=tmp_path / "binary",
            vasp_wrapper=tmp_path / "wrapper",
            incar_template=tmp_path / "INCAR",
            potcar_dir=tmp_path / "potcars",
            vasp_expected_sha256="not-a-hash",
        )


def _vector_config(atom_ids, species, vectors, model="noncollinear"):
    from matsim_agents.science.magnetism.config import MagneticConfiguration

    return MagneticConfiguration(
        structure_id="s",
        config_id="c",
        mode="custom_collinear",
        magnetism_model=model,
        atom_ids=atom_ids,
        species=species,
        group_labels=tuple(f"g{i}" for i in range(len(atom_ids))),
        spin_polarized=True,
        initial_moment_vectors_muB=vectors,
        generation_method="manual",
    )


def _feofe():
    atoms = Atoms("FeOFe", positions=((0, 0, 0), (1, 1, 1), (2, 2, 2)), cell=(5, 5, 5), pbc=True)
    atoms.set_array("atom_id", np.asarray((11, 12, 13), dtype=int))
    return atoms


VECTORS = ((2.0, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, -2.0, 0.5))


@pytest.mark.parametrize(
    ("model", "lsorbit"), [("noncollinear", ".FALSE."), ("spin_orbit", ".TRUE.")]
)
def test_vasp_spinor_magnetic_incar_writes_vectors_in_poscar_order(tmp_path, model, lsorbit):
    config = _vector_config((11, 12, 13), ("Fe", "O", "Fe"), VECTORS, model)
    magnetic = vasp_magnetic_incar(config, _feofe())
    assert magnetic == {
        "ISPIN": 1,
        "LNONCOLLINEAR": ".TRUE.",
        "LSORBIT": lsorbit,
        "LSPIRAL": ".FALSE.",
        "SAXIS": "0 0 1",
        "MAGMOM": "2 0 0  0 -2 0.5  0 0 0.1",  # POSCAR order: Fe(11) Fe(13) O(12)
    }
    # The magnetic layer wins over a template or job that asks for something else.
    merged = vasp_job_incar({"lsorbit": ".TRUE.", "saxis": "1 0 0"}, {"MAGMOM": "9*0"}, magnetic)
    assert (merged["LSORBIT"], merged["SAXIS"], merged["MAGMOM"]) == (
        lsorbit,
        "0 0 1",
        magnetic["MAGMOM"],
    )
    # VASP 6.5 and later refuse ISPIN = 2 with LNONCOLLINEAR, wherever it was inherited from.
    assert vasp_job_incar({"ispin": "2"}, None, magnetic)["ISPIN"] == 1
    assert vasp_job_incar(None, {"ISPIN": 2}, magnetic)["ISPIN"] == 1
    spin_polarized = tmp_path / "INCAR.ispin2"
    spin_polarized.write_text("ENCUT = 400\nISPIN = 2\n")
    assert vasp_effective_incar(spin_polarized, merged)["ISPIN"] == "1"
    assert merged["LORBIT"] == 11
    assert merged.get("ISYM") == (-1 if model == "spin_orbit" else None)
    assert vasp_job_incar({"isym": "0"}, None, magnetic)["ISYM"] == "0"

    template = tmp_path / "INCAR"
    template.write_text("ENCUT = 400\n")
    _validate_effective_vasp_incar(template, merged, model)


@pytest.mark.parametrize(
    ("extra", "model", "error", "match"),
    [
        ({"LNONCOLLINEAR": ".FALSE."}, "noncollinear", ValueError, "requires LNONCOLLINEAR"),
        ({"LSORBIT": ".TRUE."}, "noncollinear", ValueError, "contradicting LSORBIT"),
        ({"LSORBIT": ".FALSE."}, "spin_orbit", ValueError, "contradicting LSORBIT"),
        ({"LORBIT": "0"}, "noncollinear", NotImplementedError, "LORBIT >= 10"),
        ({"SAXIS": "1 0 0"}, "noncollinear", ValueError, "SAXIS = 0 0 1"),
        (
            {"LSPIRAL": ".TRUE.", "ISYM": "-1", "ENINI": "300"},
            "spin_orbit",
            ValueError,
            "spin-orbit",
        ),
        ({"LSPIRAL": ".TRUE.", "ENINI": "300"}, "noncollinear", ValueError, "ISYM = -1"),
        ({"LSPIRAL": ".TRUE.", "ISYM": "-1"}, "noncollinear", ValueError, "ENINI"),
    ],
)
def test_vasp_spinor_guard_refuses_an_incar_for_another_model(tmp_path, extra, model, error, match):
    template = tmp_path / "INCAR"
    template.write_text("ENCUT = 400\n")
    base = {
        "LNONCOLLINEAR": ".TRUE.",
        "LSORBIT": ".TRUE." if model == "spin_orbit" else ".FALSE.",
        "LORBIT": "11",
    }
    _validate_effective_vasp_incar(template, base, model)
    with pytest.raises(error, match=match):
        _validate_effective_vasp_incar(template, {**base, **extra}, model)


def _outcar_table(axis, rows):
    lines = [f" magnetization ({axis})", "", "# of ion       s       p       d       tot"]
    lines.append("-" * 42)
    for index, total in enumerate(rows, start=1):
        lines.append(f"    {index}        0.001   0.002   {total:.3f}   {total:.3f}")
    if len(rows) > 1:
        lines += ["-" * 50, f"tot          0.000   0.000   0.000   {sum(rows):.3f}"]
    return "\n".join(lines) + "\n\n"


def test_parse_outcar_site_magnetization_takes_the_last_table_of_each_axis():
    from matsim_agents.backends.dft.vasp_io import parse_outcar_site_magnetization

    text = (
        _outcar_table("x", (9.0, 9.0, 9.0))
        + " total charge\n\n# of ion       s       p       d       tot\n"
        + "-" * 42
        + "\n    1        1.000   1.000   1.000   3.000\n\n"
        + _outcar_table("x", (2.0, 0.0, 0.1))
        + _outcar_table("y", (0.0, -2.0, 0.0))
        + _outcar_table("z", (0.0, 0.5, 0.0))
    )
    assert parse_outcar_site_magnetization(text) == {
        "x": [2.0, 0.0, 0.1],
        "y": [0.0, -2.0, 0.0],
        "z": [0.0, 0.5, 0.0],
    }
    assert parse_outcar_site_magnetization(_outcar_table("x", (1.5,))) == {"x": [1.5]}
    assert parse_outcar_site_magnetization(" magnetization (x)\n\n total charge\n") == {}


def _spinor_backend(tmp_path, monkeypatch, **cfg_fields):
    from matsim_agents.backends.dft import vasp as vasp_module
    from matsim_agents.backends.dft.vasp_io import VASPResult

    atoms = _feofe()
    potcars = tmp_path / "potcars"
    for element in ("Fe", "O"):
        (potcars / element).mkdir(parents=True)
        (potcars / element / "POTCAR").write_text(f"PAW_PBE {element}\n")
    cfg = VASPConfig(
        vasp_bin=tmp_path / "vasp_std",
        vasp_wrapper=tmp_path / "wrapper.sh",
        incar_template=ROOT / "examples/active_learning/INCAR.template",
        potcar_dir=potcars,
        **cfg_fields,
    )
    order = np.argsort(np.asarray(atoms.get_chemical_symbols()))  # Fe(11) Fe(13) O(12)
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs["env"]))
        outcar = "".join(
            _outcar_table(axis, column)
            for axis, column in zip(
                "xyz", ((2.1, 0.0, 0.0), (0.0, -2.1, 0.0), (0.0, 0.4, 0.1)), strict=True
            )
        )
        (Path(kwargs["cwd"]) / "OUTCAR").write_text(outcar)
        return SimpleNamespace(returncode=0)

    def fake_parse(work_dir, return_code=0):
        return VASPResult(
            work_dir=str(work_dir),
            return_code=return_code,
            converged=True,
            energy_eV=-1.0,
            forces_eV_per_A=np.zeros((3, 3)),
            stress_eV_per_A3=None,
            n_atoms=3,
            wall_time_sec=1.0,
            final_atoms=atoms[order],
        )

    monkeypatch.setattr(vasp_module.subprocess, "run", fake_run)
    monkeypatch.setattr(vasp_module, "parse_vasp_workdir", fake_parse)
    return vasp_module.VASPBackend(cfg), atoms, calls


def _spinor_spec(tmp_path, atoms, config):
    from matsim_agents.backends.dft.base import DFTJobSpec
    from matsim_agents.execution.placement import ProcessLaunch

    launch = ProcessLaunch(hosts=("node",), devices=(), ranks_per_node=1, threads_per_rank=1)
    return DFTJobSpec(
        job_id="j",
        atoms=atoms,
        work_dir=str(tmp_path / "job"),
        launch=launch,
        magnetic_config=config,
    )


def test_vasp_backend_runs_spin_orbit_job_end_to_end(tmp_path, monkeypatch):
    """Spinor binary, spinor INCAR, and moment vectors returned in input atom order."""
    backend, atoms, calls = _spinor_backend(
        tmp_path,
        monkeypatch,
        vasp_ncl_bin=tmp_path / "vasp_ncl",
        vasp_expected_sha256="a" * 64,
        vasp_ncl_expected_sha256="b" * 64,
    )
    config = _vector_config((11, 12, 13), ("Fe", "O", "Fe"), VECTORS, "spin_orbit")
    result = backend.run_one(_spinor_spec(tmp_path, atoms, config))

    ((argv, env),) = calls
    assert argv[3] == str(tmp_path / "vasp_ncl")
    assert env["VASP_EXPECTED_SHA256"] == "b" * 64
    tags = _incar_tags(tmp_path / "job" / "INCAR")
    assert (tags["LSORBIT"], tags["LNONCOLLINEAR"], tags["SAXIS"]) == (".TRUE.", ".TRUE.", "0 0 1")
    assert (tags["MAGMOM"], tags["LORBIT"], tags["ISYM"]) == (
        "2 0 0  0 -2 0.5  0 0 0.1",
        "11",
        "-1",
    )
    assert result.magmoms_muB is None
    assert np.allclose(
        result.magmom_vectors_muB, ((2.1, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, -2.1, 0.4))
    )


def test_vasp_spinor_config_requires_the_spinor_binary(tmp_path, monkeypatch):
    backend, atoms, calls = _spinor_backend(tmp_path, monkeypatch)
    config = _vector_config((11, 12, 13), ("Fe", "O", "Fe"), VECTORS)
    with pytest.raises(ValueError, match="vasp_ncl_bin"):
        backend.run_one(_spinor_spec(tmp_path, atoms, config))
    assert not calls and not (tmp_path / "job").exists()


def test_vasp_explicit_spinor_incar_keeps_the_configured_binary(tmp_path, monkeypatch):
    backend, atoms, calls = _spinor_backend(
        tmp_path, monkeypatch, extra_incar={"LNONCOLLINEAR": ".TRUE."}
    )
    result = backend.run_one(_spinor_spec(tmp_path, atoms, None))
    assert calls[0][0][3] == str(tmp_path / "vasp_std")
    assert result.magmoms_muB is None
    assert result.magmom_vectors_muB.shape == (3, 3)


def test_vasp_explicit_spinor_incar_with_another_saxis_leaves_moments_unresolved(
    tmp_path, monkeypatch
):
    """With SAXIS off z the printed components are not Cartesian, so no vectors are returned."""
    backend, atoms, _ = _spinor_backend(
        tmp_path, monkeypatch, extra_incar={"LNONCOLLINEAR": ".TRUE.", "SAXIS": "1 0 0"}
    )
    result = backend.run_one(_spinor_spec(tmp_path, atoms, None))
    assert result.magmoms_muB is None and result.magmom_vectors_muB is None


def test_dft_identities_track_the_spinor_executable(tmp_path):
    from matsim_agents.backends.dft.config import DFTConfig
    from matsim_agents.execution.placement import ProcessLaunch
    from matsim_agents.workflows.active_learning.dft_protocol import (
        dft_execution_signature,
        dft_method_signature,
    )

    (tmp_path / "Fe").mkdir()
    (tmp_path / "Fe" / "POTCAR").write_text("PAW_PBE Fe\n")
    for name in ("vasp_std", "vasp_ncl", "vasp_ncl_other"):
        (tmp_path / name).write_text(name)
    launch = ProcessLaunch(hosts=("node",), devices=(), ranks_per_node=1, threads_per_rank=1)

    def identities(**fields):
        block = {
            "vasp_bin": tmp_path / "vasp_std",
            "vasp_wrapper": tmp_path / "wrapper.sh",
            "incar_template": ROOT / "examples/active_learning/INCAR.template",
            "potcar_dir": tmp_path,
            **fields,
        }
        cfg = DFTConfig.model_validate({"backend": "vasp", "vasp": block})
        return dft_method_signature(cfg, {"Fe"}), dft_execution_signature(cfg, launch)

    plain = identities()
    spinor = identities(vasp_ncl_bin=tmp_path / "vasp_ncl")
    other = identities(vasp_ncl_bin=tmp_path / "vasp_ncl_other")
    pinned = identities(vasp_ncl_bin=tmp_path / "vasp_ncl", vasp_ncl_expected_sha256="b" * 64)
    assert len({plain[0], spinor[0], other[0]}) == 3
    assert plain[1] != spinor[1] and other[1] != spinor[1]
    assert pinned[0] == spinor[0] and pinned[1] != spinor[1]
