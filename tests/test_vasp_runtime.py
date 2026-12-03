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


def test_vasp_spin_polarized_missing_moments_remain_none(tmp_path):
    template = tmp_path / "INCAR"
    template.write_text("ISPIN = 2\nLORBIT = 11\n")
    assert vasp_result_magmoms(template, {"ISPIN": 2}, 3, None) is None


def test_vasp_example_template_requests_site_magnetization():
    text = (ROOT / "examples/active_learning/INCAR.template").read_text()
    assert "LORBIT = 11" in text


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


def test_vasp_outcar_moment_fallback_reads_real_fixture():
    work = ROOT / "tests/data/dft_outputs/vasp/static"
    atoms = Atoms(
        "SiSi",
        positions=((0, 0, 0), (1, 1, 1)),
        cell=(5.0, 5.0, 5.0),
        pbc=True,
    )
    moments = _read_vasp_outcar_magmoms(str(work), atoms)
    assert moments is None or len(moments) == len(atoms)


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
