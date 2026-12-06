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

"""matsim-agents source records written next to trained HydraGNN heads."""

from __future__ import annotations

import json
import re
import subprocess

import pytest

from matsim_agents.core import source_provenance
from matsim_agents.core.source_provenance import (
    SOURCE_RECORD_NAME,
    matsim_agents_source_record,
    write_matsim_agents_source_record,
)


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _checkout(tmp_path):
    root = tmp_path / "repo"
    package = root / "src" / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "mod.py").write_text("x = 1\n")
    (root / ".gitignore").write_text(".venv/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return root, package


def test_records_commit_and_uncommitted_tracked_changes(tmp_path):
    root, package = _checkout(tmp_path)
    clean = matsim_agents_source_record(package)
    assert re.fullmatch(r"[0-9a-f]{40}", clean["commit"])
    assert clean["checkout"] == str(root.resolve())
    assert clean["dirty"] is False and clean["modified_files"] == []

    (package / "untracked.py").write_text("y = 2\n")
    assert matsim_agents_source_record(package)["dirty"] is False
    (package / "mod.py").write_text("x = 2\n")
    dirty = matsim_agents_source_record(package)
    assert dirty["commit"] == clean["commit"]
    assert dirty["dirty"] is True and dirty["modified_files"] == ["src/pkg/mod.py"]

    path = write_matsim_agents_source_record(tmp_path, dirty)
    assert path.name == SOURCE_RECORD_NAME and json.loads(path.read_text()) == dirty


@pytest.mark.parametrize("ignored", [True, False])
def test_refuses_an_installed_copy_inside_the_checkout(tmp_path, ignored):
    import shutil

    root, package = _checkout(tmp_path)
    site = root / (".venv" if ignored else "build") / "lib" / "site-packages"
    site.mkdir(parents=True)
    installed = shutil.copytree(package, site / "pkg")
    with pytest.raises(RuntimeError, match="not tracked source"):
        matsim_agents_source_record(installed)


def test_refuses_a_package_outside_a_git_checkout(tmp_path):
    with pytest.raises(RuntimeError, match="not a readable git checkout"):
        matsim_agents_source_record(tmp_path)


def test_finetune_refuses_untraceable_code_before_any_work(tmp_path, monkeypatch):
    from matsim_agents.backends.mlip.training import finetune_hydragnn_newhead as ft

    def untraceable():
        raise RuntimeError("not a readable git checkout")

    monkeypatch.setattr(ft, "matsim_agents_source_record", untraceable)
    with pytest.raises(RuntimeError, match="not a readable git checkout"):
        ft.finetune_hydragnn_newhead(
            tmp_path / "missing", tmp_path / "out", gfm_logdir=tmp_path, seed=0
        )
    assert not (tmp_path / "out").exists()
    assert source_provenance.matsim_agents_source_record()["commit"]
