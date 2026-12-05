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

"""Persistent, uniquely reserved directories for active-learning DFT attempts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from matsim_agents.core.fileio import atomic_write_text

ATTEMPTS_DIR = "dft_attempts"


def read_attempts(root: Path, *, kind: str) -> list[dict[str, Any]]:
    """Read archived attempts of one kind, including failed and interrupted attempts."""
    parent = root / ATTEMPTS_DIR
    if not parent.exists():
        return []
    records = []
    for directory in parent.iterdir():
        if directory.is_dir():
            record = json.loads((directory / "attempt.json").read_text())
            if record["kind"] == kind:
                records.append(record)
    return records


def create_attempt(root: Path, *, iteration: int, kind: str, identity: str) -> Path:
    """Atomically publish an initialized reservation before starting DFT."""
    parent = root.resolve() / ATTEMPTS_DIR
    parent.mkdir(parents=True, exist_ok=True)
    staging = root.resolve() / ".dft_attempt_staging"
    staging.mkdir(parents=True, exist_ok=True)
    while True:
        attempt_id = uuid4().hex
        directory = parent / attempt_id
        if directory.exists() or directory.is_symlink():
            continue
        pending = staging / attempt_id
        try:
            pending.mkdir()
        except FileExistsError:
            continue
        if directory.exists() or directory.is_symlink():
            pending.rmdir()
            continue
        break
    write_attempt(
        pending,
        {
            "attempt_id": attempt_id,
            "iteration": iteration,
            "kind": kind,
            "identity": identity,
            "status": "prepared",
        },
    )
    pending.rename(directory)
    return directory


def write_attempt(directory: Path, record: dict[str, Any]) -> None:
    atomic_write_text(directory / "attempt.json", json.dumps(record, indent=2, sort_keys=True))


def update_attempt(directory: Path, **fields: Any) -> None:
    record = json.loads((directory / "attempt.json").read_text(encoding="utf-8"))
    record.update(fields)
    write_attempt(directory, record)
