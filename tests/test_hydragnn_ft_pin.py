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

"""The head-surgery repo is pinned by commit and file hash, and refused otherwise."""

import hashlib
import json
import subprocess

import pytest

from matsim_agents.backends.mlip import hydragnn_newhead as nh


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def ft_repo(tmp_path, monkeypatch):
    repo = tmp_path / "ft"
    (repo / "utils").mkdir(parents=True)
    path = repo / "utils" / "update_model.py"
    path.write_text("VALUE = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    pin = tmp_path / "pin.json"
    pin.write_text(
        json.dumps(
            {
                "repository": "https://example.invalid/ft.git",
                "commit": commit,
                "files": {"utils/update_model.py": hashlib.sha256(path.read_bytes()).hexdigest()},
            }
        )
    )
    monkeypatch.setattr(nh, "FT_PIN_PATH", pin)
    return repo


def test_pinned_clean_checkout_is_accepted_and_recorded(ft_repo):
    record = nh.verify_ft_repo(ft_repo)
    assert record["commit"] and "utils/update_model.py" in record["files"]
    assert nh.load_update_model(ft_repo).VALUE == 1


def test_modified_file_is_refused(ft_repo):
    (ft_repo / "utils" / "update_model.py").write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="uncommitted"):
        nh.verify_ft_repo(ft_repo)


def test_other_commit_is_refused(ft_repo):
    (ft_repo / "other").write_text("x")
    _git(ft_repo, "add", "other")
    _git(ft_repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "y")
    with pytest.raises(ValueError, match="not the pinned"):
        nh.verify_ft_repo(ft_repo)


def test_unset_repo_is_refused(monkeypatch):
    monkeypatch.delenv("HYDRAGNN_FT_REPO", raising=False)
    with pytest.raises(ValueError, match="HYDRAGNN_FT_REPO"):
        nh.verify_ft_repo(None)


def test_shipped_pin_is_wellformed():
    pin = json.loads(nh.FT_PIN_PATH.read_text())
    assert len(pin["commit"]) == 40 and pin["files"]["utils/update_model.py"]


def test_recorded_surgery_source_must_match(tmp_path, ft_repo):
    verified = nh.verify_ft_repo(ft_repo)
    logdir = tmp_path / "logdir"
    logdir.mkdir()
    nh.check_recorded_ft_repo(logdir, verified)  # no record: older model, accepted
    (logdir / "hydragnn-source.json").write_text(json.dumps({"ft_repo": verified}))
    nh.check_recorded_ft_repo(logdir, verified)
    other = {**verified, "files": {"utils/update_model.py": "0" * 64}}
    (logdir / "hydragnn-source.json").write_text(json.dumps({"ft_repo": other}))
    with pytest.raises(ValueError, match="changing the pin"):
        nh.check_recorded_ft_repo(logdir, verified)
