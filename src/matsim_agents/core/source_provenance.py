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

"""Record which matsim-agents source produced a run's outputs.

``matsim_agents_source_record()`` reads the git checkout this package is imported from:
its ``HEAD`` commit and the tracked files with uncommitted changes (untracked files are
ignored). The imported package must be tracked source of that checkout: a package from
outside a git checkout, or an installed copy that merely sits inside one (a wheel in a
checkout-local ``.venv``), cannot be traced to a commit and is refused.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from matsim_agents.core.fileio import atomic_write_text

SOURCE_RECORD_NAME = "matsim-agents-source.json"
_PACKAGE_DIR = Path(__file__).resolve().parent.parent


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout


def matsim_agents_source_record(package_dir: Path = _PACKAGE_DIR) -> dict:
    """``{"commit", "checkout", "dirty", "modified_files"}`` for the imported package."""
    try:
        checkout = Path(_git(package_dir, "rev-parse", "--show-toplevel").strip())
        commit = _git(checkout, "rev-parse", "HEAD").strip()
        status = _git(checkout, "status", "--porcelain", "--untracked-files=no")
        tracked = _git(
            checkout, "ls-files", "--", str(package_dir.resolve() / "__init__.py")
        ).strip()
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError(
            f"matsim_agents is imported from {package_dir}, which is not a readable git "
            f"checkout ({exc}); run from a checkout (PYTHONPATH=<checkout>/src) so the "
            "outputs record the commit that produced them"
        ) from exc
    if not tracked:
        # e.g. a wheel installed into a checkout-local .venv: it sits under the checkout,
        # but its code is whatever was installed, not the checkout's HEAD.
        raise RuntimeError(
            f"matsim_agents is imported from {package_dir}, which is not tracked source of "
            f"the git checkout {checkout} (an installed copy?); run from the checkout's "
            "own source (PYTHONPATH=<checkout>/src) so the outputs record the commit "
            "that produced them"
        )
    modified = sorted(line[3:] for line in status.splitlines() if line.strip())
    return {
        "commit": commit,
        "checkout": str(checkout),
        "dirty": bool(modified),
        "modified_files": modified,
    }


def write_matsim_agents_source_record(directory: str | Path, record: dict) -> Path:
    return atomic_write_text(
        Path(directory) / SOURCE_RECORD_NAME, json.dumps(record, indent=2) + "\n"
    )


__all__ = [
    "SOURCE_RECORD_NAME",
    "matsim_agents_source_record",
    "write_matsim_agents_source_record",
]
