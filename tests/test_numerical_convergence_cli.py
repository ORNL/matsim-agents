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

from click import unstyle
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.workflows import numerical_convergence


def test_convergence_cli_dispatches_requested_stage(tmp_path, monkeypatch):
    config = tmp_path / "convergence.yaml"
    config.write_text("protocol: test\n")
    manifest = tmp_path / "jobs.jsonl"
    observed = {}

    def fake_main(argv):
        observed["argv"] = argv
        return 0

    monkeypatch.setattr(numerical_convergence, "main", fake_main)
    result = CliRunner().invoke(
        app,
        [
            "numerical-convergence",
            "run",
            str(config),
            "--stage",
            "submit",
            "--job-manifest",
            str(manifest),
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed["argv"] == [
        str(config),
        "submit",
        "--job-manifest",
        str(manifest),
    ]


def test_convergence_cli_requires_manifest_for_scheduler_stages(tmp_path):
    config = tmp_path / "convergence.yaml"
    config.write_text("protocol: test\n")
    result = CliRunner().invoke(
        app,
        ["numerical-convergence", "run", str(config), "--stage", "submit"],
    )
    assert result.exit_code != 0
    # Rich colours each hyphenated part of the option separately under CI (GITHUB_ACTIONS).
    assert "job-manifest" in unstyle(result.output)
