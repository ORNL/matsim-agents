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

import os
import stat

import pytest

from matsim_agents.core.fileio import append_line, atomic_write_text


def test_atomic_write_keeps_the_old_file_when_replace_fails(tmp_path, monkeypatch):
    target = atomic_write_text(tmp_path / "sub" / "state.json", "old")

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr("matsim_agents.core.fileio.os.replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        atomic_write_text(target, "new")
    assert target.read_text() == "old"
    assert [path.name for path in target.parent.iterdir()] == ["state.json"]


def test_atomic_write_uses_ordinary_file_permissions(tmp_path):
    umask = os.umask(0o022)
    os.umask(umask)
    target = atomic_write_text(tmp_path / "report.md", "text")
    assert stat.S_IMODE(target.stat().st_mode) == 0o666 & ~umask


def test_append_line_terminates_each_record_once(tmp_path):
    ledger = tmp_path / "nested" / "events.jsonl"
    append_line(ledger, '{"a": 1}')
    append_line(ledger, '{"b": 2}\n')
    assert ledger.read_text() == '{"a": 1}\n{"b": 2}\n'


def test_append_line_ends_a_line_cut_short_before_adding_the_next(tmp_path):
    ledger = tmp_path / "events.jsonl"
    ledger.write_bytes(b'{"a": 1}\n{"b": ')
    append_line(ledger, '{"c": 3}')
    assert ledger.read_bytes() == b'{"a": 1}\n{"b": \n{"c": 3}\n'
