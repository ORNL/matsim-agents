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

"""Guards for the magnetic-label preparation script (NM/FM/AFM single-point inputs)."""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import pytest
import yaml

prepare = importlib.import_module("benchmarks.magnetic_labels.prepare")

MAGNETISM = {
    "magnetism": {"elements": {"Cr": {"moment_muB": 1.0, "qe_starting_magnetization": 0.1}}}
}


def _arguments(tmp_path, counts, qe=None):
    (tmp_path / "al.yaml").write_text(yaml.safe_dump({"dft": {"qe": qe or {}}}))
    (tmp_path / "campaign.yaml").write_text(yaml.safe_dump(MAGNETISM))
    (tmp_path / "compositions.json").write_text(json.dumps({"c": counts}))
    return [
        "--al-config", str(tmp_path / "al.yaml"),
        "--magnetism-campaign", str(tmp_path / "campaign.yaml"),
        "--pseudo-dir", "p", "--pw-bin", "pw.x", "--pw-wrapper", "w.sh",
        "--compositions", str(tmp_path / "compositions.json"),
        "--magnetic-element", "Cr", "--host", "W", "--lattice-a", "3.16",
        "--seed", "1", "--out", str(tmp_path / "out"),
    ]  # fmt: skip


@pytest.fixture
def fake_qe(monkeypatch):
    written = []
    backend = SimpleNamespace(_settings_for=lambda atoms: {})
    monkeypatch.setattr(prepare, "DFTConfig", lambda **kw: SimpleNamespace(qe=kw["qe"]))
    monkeypatch.setattr(prepare, "QEBackend", lambda qe: backend)
    monkeypatch.setattr(
        prepare,
        "write_pw_input",
        lambda atoms, settings, path, **kw: written.append((path, kw["magnetic_config"])),
    )
    return written


def test_pw_template_configuration_is_refused(tmp_path, fake_qe):
    arguments = _arguments(tmp_path, {"W": 28, "Cr": 4}, qe={"pw_template": "pw.tmpl"})
    with pytest.raises(SystemExit, match="pw_template is not supported"):
        prepare.main(arguments)
    assert fake_qe == []
    assert not (tmp_path / "out").exists()


def test_wrong_atom_count_is_refused(tmp_path, fake_qe):
    with pytest.raises(SystemExit, match="atoms, the cell has 32"):
        prepare.main(_arguments(tmp_path, {"W": 20, "Cr": 4}))
    assert fake_qe == []


def test_fewer_than_two_magnetic_atoms_are_refused(tmp_path, fake_qe):
    with pytest.raises(SystemExit, match="at least 2 Cr"):
        prepare.main(_arguments(tmp_path, {"W": 31, "Cr": 1}))
    assert fake_qe == []


def test_every_state_has_moments_consistent_with_its_pw_input(tmp_path, fake_qe):
    prepare.main(_arguments(tmp_path, {"W": 28, "Cr": 4}))
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    modes = {entry["mode"] for entry in manifest}
    assert {"nonmagnetic", "ferromagnetic", "antiferromagnetic"} <= modes
    assert len(fake_qe) == len(manifest)
    from ase.io import read

    for entry in manifest:
        directory = tmp_path / "out" / entry["dir"]
        atoms = read(directory / "structure.extxyz")
        assert set(atoms.get_chemical_symbols()) == {"W", "Cr"}
        config = next(c for path, c in fake_qe if path == str(directory / "pw.in"))
        assert config.mode == entry["mode"]
        assert (directory / "magnetic_config.json").is_file()
