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

"""MATSIM_DFT_NPOOL and MATSIM_DFT_TIMEOUT_SEC: honoured when set, ignored when unset.

pw.x is replaced by a stub; no Quantum ESPRESSO run takes place.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from matsim_agents.backends.dft import launch_env, qe_relax
from matsim_agents.backends.dft import qe as qe_module
from matsim_agents.backends.dft.base import DFTJobSpec
from matsim_agents.backends.dft.config import QEBackendConfig
from matsim_agents.execution.placement import ProcessLaunch
from tests.test_qe_sidecars import LAUNCH, METAL_OUT, PW_IN

CONFIGURED_TIMEOUT = 5400


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in (launch_env.NPOOL_ENV, launch_env.TIMEOUT_ENV, launch_env.LAUNCHER_NPOOL_ENV):
        monkeypatch.delenv(name, raising=False)


# --- parsing -----------------------------------------------------------------------------------


def test_unset_and_empty_values_are_ignored():
    assert launch_env.dft_npool({}) is None
    assert launch_env.dft_npool({"MATSIM_DFT_NPOOL": "  "}) is None
    assert launch_env.dft_timeout_sec(7200, {}) == 7200
    assert launch_env.dft_timeout_sec(7200, {"MATSIM_DFT_TIMEOUT_SEC": ""}) == 7200
    assert launch_env.dft_timeout_sec(None, {}) is None
    assert launch_env.with_npool({"A": "1"}, {}) == {"A": "1"}


def test_set_values_are_accepted():
    assert launch_env.dft_npool({"MATSIM_DFT_NPOOL": "8"}) == 8
    assert launch_env.dft_timeout_sec(7200, {"MATSIM_DFT_TIMEOUT_SEC": " 600 "}) == 600
    assert launch_env.dft_timeout_sec(None, {"MATSIM_DFT_TIMEOUT_SEC": "600"}) == 600
    merged = launch_env.with_npool({"QE_NPOOL": "2", "A": "1"}, {"MATSIM_DFT_NPOOL": "4"})
    assert merged == {"QE_NPOOL": "4", "A": "1"}


@pytest.mark.parametrize("bad", ["0", "-3", "abc", "1.5", "4 pools"])
def test_a_bad_value_names_the_variable(bad):
    with pytest.raises(ValueError, match="MATSIM_DFT_NPOOL must be a positive integer"):
        launch_env.dft_npool({"MATSIM_DFT_NPOOL": bad})
    with pytest.raises(ValueError, match="MATSIM_DFT_TIMEOUT_SEC must be a positive integer"):
        launch_env.dft_timeout_sec(7200, {"MATSIM_DFT_TIMEOUT_SEC": bad})


# --- QEBackend ---------------------------------------------------------------------------------


def _backend(monkeypatch, seen: dict):
    def write_input(atoms, settings, input_path, **kwargs):
        Path(input_path).write_text(PW_IN)

    def run(argv, **kwargs):
        seen["timeout"] = kwargs["timeout"]
        seen["env"] = kwargs["env"]
        (Path(kwargs["cwd"]) / "pw.out").write_text(METAL_OUT)
        return SimpleNamespace(returncode=0)

    atoms = Atoms("Cr2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((2, 3)))
    monkeypatch.setattr(qe_module, "ase_read", lambda *a, **k: atoms)
    monkeypatch.setattr(qe_module, "write_pw_input", write_input)
    monkeypatch.setattr(qe_module.subprocess, "run", run)
    monkeypatch.setattr(qe_module, "_parse_site_moments", lambda *a: None)

    def make():
        backend = qe_module.QEBackend(
            QEBackendConfig(
                pw_bin="/x/pw.x",
                pw_wrapper="/x/w.sh",
                pseudo_dir="/x",
                kpts=(4, 4, 4),
                timeout_sec=CONFIGURED_TIMEOUT,
            )
        )
        monkeypatch.setattr(backend, "_settings_for", lambda atoms: object())
        return backend

    return make, atoms


def test_unset_changes_nothing_in_the_backend(tmp_path, monkeypatch):
    seen: dict = {}
    make, atoms = _backend(monkeypatch, seen)
    backend = make()
    assert backend.timeout_sec == CONFIGURED_TIMEOUT
    backend.run_one(DFTJobSpec("a", atoms, str(tmp_path / "a"), launch=LAUNCH))
    assert seen["timeout"] == CONFIGURED_TIMEOUT
    assert "QE_NPOOL" not in seen["env"]


def test_unset_leaves_a_launcher_pool_setting_alone(tmp_path, monkeypatch):
    seen: dict = {}
    make, atoms = _backend(monkeypatch, seen)
    monkeypatch.setenv("QE_NPOOL", "2")
    make().run_one(DFTJobSpec("a", atoms, str(tmp_path / "a"), launch=LAUNCH))
    assert seen["env"]["QE_NPOOL"] == "2"


def test_set_values_reach_the_launch(tmp_path, monkeypatch):
    seen: dict = {}
    make, atoms = _backend(monkeypatch, seen)
    monkeypatch.setenv("MATSIM_DFT_TIMEOUT_SEC", "900")
    monkeypatch.setenv("MATSIM_DFT_NPOOL", "4")
    backend = make()
    assert backend.timeout_sec == 900
    backend.run_one(DFTJobSpec("a", atoms, str(tmp_path / "a"), launch=LAUNCH))
    assert seen["timeout"] == 900
    assert seen["env"]["QE_NPOOL"] == "4"
    intended = (tmp_path / "a" / "workload.json").read_text()
    assert '"npool": 4' in intended


def test_set_values_override_an_inherited_launcher_pool_setting(tmp_path, monkeypatch):
    seen: dict = {}
    make, atoms = _backend(monkeypatch, seen)
    monkeypatch.setenv("QE_NPOOL", "2")
    monkeypatch.setenv("MATSIM_DFT_NPOOL", "8")
    make().run_one(DFTJobSpec("a", atoms, str(tmp_path / "a"), launch=LAUNCH))
    assert seen["env"]["QE_NPOOL"] == "8"


def test_a_size_aware_layout_sets_the_pools_and_is_recorded(tmp_path, monkeypatch):
    from matsim_agents.execution.qe_layout import QELayout

    seen: dict = {}
    make, atoms = _backend(monkeypatch, seen)
    monkeypatch.setenv("MATSIM_DFT_NPOOL", "4")  # the layout chosen for this job wins
    layout = QELayout(
        nodes=1,
        ranks_per_node=8,
        npool=8,
        devices_per_pool=1,
        kpoints=112,
        pool_units=224,
        memory_gb_per_kpoint=52.0,
        reason="test layout",
    )
    spec = DFTJobSpec("a", atoms, str(tmp_path / "a"), launch=LAUNCH, layout=layout)
    make().run_one(spec)
    assert seen["env"]["QE_NPOOL"] == "8"
    workload = (tmp_path / "a" / "workload.json").read_text()
    assert workload.count('"npool": 8') == 2 and '"pool_units": 224' in workload
    assert '"reason": "test layout"' in workload


def test_pw_in_is_identical_with_and_without_the_variables(tmp_path, monkeypatch):
    seen: dict = {}
    make, atoms = _backend(monkeypatch, seen)
    make().run_one(DFTJobSpec("a", atoms, str(tmp_path / "a"), launch=LAUNCH))
    monkeypatch.setenv("MATSIM_DFT_TIMEOUT_SEC", "900")
    monkeypatch.setenv("MATSIM_DFT_NPOOL", "4")
    make().run_one(DFTJobSpec("b", atoms, str(tmp_path / "b"), launch=LAUNCH))
    assert (tmp_path / "a" / "pw.in").read_bytes() == (tmp_path / "b" / "pw.in").read_bytes()


def test_a_bad_value_fails_at_construction_not_silently(monkeypatch):
    make, _ = _backend(monkeypatch, {})
    monkeypatch.setenv("MATSIM_DFT_TIMEOUT_SEC", "soon")
    with pytest.raises(ValueError, match="MATSIM_DFT_TIMEOUT_SEC"):
        make()


# --- run_pw ------------------------------------------------------------------------------------


def _run_pw(tmp_path, monkeypatch, **kwargs):
    seen: dict = {}

    def launcher(argv, *, cwd, stdout, timeout_sec, env):
        seen.update(timeout=timeout_sec, env=env)
        Path(cwd, "pw.out").write_text(METAL_OUT)
        return 0

    monkeypatch.setattr(qe_relax, "run_launcher", launcher)
    inp = tmp_path / "pw.in"
    inp.write_text(PW_IN)
    qe_relax.run_pw(str(inp), str(tmp_path), ["pw.x"], **kwargs)
    return seen


def test_run_pw_unset_changes_nothing(tmp_path, monkeypatch):
    seen = _run_pw(tmp_path, monkeypatch, timeout_sec=1200)
    assert seen["timeout"] == 1200 and seen["env"] is None
    assert _run_pw(tmp_path, monkeypatch)["timeout"] is None


def test_run_pw_honours_set_values(tmp_path, monkeypatch):
    monkeypatch.setenv("MATSIM_DFT_TIMEOUT_SEC", "300")
    monkeypatch.setenv("MATSIM_DFT_NPOOL", "2")
    seen = _run_pw(tmp_path, monkeypatch, timeout_sec=1200, env={"X": "1"})
    assert seen["timeout"] == 300
    assert seen["env"]["QE_NPOOL"] == "2" and seen["env"]["X"] == "1"


def test_process_launch_is_not_modified():
    launch = ProcessLaunch(hosts=("a",), devices=(0,), ranks_per_node=1, threads_per_rank=1)
    before = launch.model_dump()
    launch_env.with_npool(launch.environment(), {"MATSIM_DFT_NPOOL": "4"})
    assert launch.model_dump() == before
