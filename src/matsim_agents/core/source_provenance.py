"""Record which matsim-agents source produced a run's outputs.

``matsim_agents_source_record()`` reads the git checkout this package is imported from:
its ``HEAD`` commit and the tracked files with uncommitted changes (untracked files are
ignored). A package imported from outside a git checkout (an installed wheel) cannot be
traced to a commit and is refused.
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
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError(
            f"matsim_agents is imported from {package_dir}, which is not a readable git "
            f"checkout ({exc}); run from a checkout (PYTHONPATH=<checkout>/src) so the "
            "outputs record the commit that produced them"
        ) from exc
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
