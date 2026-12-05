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

from types import SimpleNamespace

from matsim_agents.backends.dft import qe_relax


def test_run_pw_expands_launcher_placeholders(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "pw.in"
    input_path.touch()
    observed: dict[str, list[str]] = {}

    def fake_run(argv, **kwargs):
        observed["argv"] = argv
        return 0

    result = SimpleNamespace(wall_time_sec=None)
    monkeypatch.setattr(qe_relax, "run_launcher", fake_run)
    monkeypatch.setattr(qe_relax, "parse_pw_stdout", lambda *_args, **_kwargs: result)

    qe_relax.run_pw(
        str(input_path),
        str(tmp_path),
        ["bash", "wrapper.sh", "{work_dir}", "pw.x", "{input}", "1", "4", "16"],
    )

    assert observed["argv"] == [
        "bash",
        "wrapper.sh",
        str(tmp_path),
        "pw.x",
        str(input_path),
        "1",
        "4",
        "16",
    ]


def test_run_pw_expands_work_dir_without_input_placeholder(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "pw.in"
    input_path.touch()
    observed: dict[str, list[str]] = {}

    def fake_run(argv, **kwargs):
        observed["argv"] = argv
        return 0

    result = SimpleNamespace(wall_time_sec=None)
    monkeypatch.setattr(qe_relax, "run_launcher", fake_run)
    monkeypatch.setattr(qe_relax, "parse_pw_stdout", lambda *_args, **_kwargs: result)

    qe_relax.run_pw(
        str(input_path),
        str(tmp_path),
        ["bash", "wrapper.sh", "{work_dir}"],
    )

    assert observed["argv"] == [
        "bash",
        "wrapper.sh",
        str(tmp_path),
        str(input_path),
    ]
