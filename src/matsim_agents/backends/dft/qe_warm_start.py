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

"""Start a ``pw.x`` SCF from the converged state of a neighbouring structure.

A converged run keeps its charge density and wavefunctions in ``<outdir>/<prefix>.save``. A new
run of a nearby structure (the next MD frame, a rattled copy) with the *same* input apart from
the atomic positions starts from that state with ``startingpot='file'`` and
``startingwfc='file'``. That skips the atomic+random start (``wfcinit``) and usually needs fewer
SCF iterations; the converged result does not depend on the start (54-atom W-alloy DLM frame on
Lux, cold vs warm: same total energy to all printed digits, max force difference 2e-5 Ry/bohr,
48 instead of 66 iterations, 20% less wall time).

A donor qualifies when:
- its run converged (``convergence has been achieved`` and ``JOB DONE.``) and its save
  directory is complete;
- its input equals this one except the atomic coordinates and run control (``max_seconds``,
  ``restart_mode``, ``startingwfc``, ``startingpot``): same cell, species labels per site,
  magnetization, k-points, cutoffs and thresholds;
- it ran with the same MPI ranks and k-point pools as this run will;
- its atoms are within ``max_rms_displacement_A`` of this structure (minimum image).

The nearest qualifying donor's save directory is *moved* into this run (an atomic rename on the
same file system, no copy of the hundreds of GB of wavefunctions). The rename is the claim:
when two runs pick the same donor, one gets it and the other tries the next or starts cold. The
donor keeps its labels (``pw.in``, ``pw.out``); a marker records where its state went. A run
that gets no donor, or whose warm-started launch fails, starts cold.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.core.fileio import atomic_write_text

DONATED = "warm_start_donated.json"
RECEIVED = "warm_start.json"
# Run control only: never part of the comparison.
_RUN_KEYS = {
    "control": {"max_seconds", "restart_mode"},
    "electrons": {"startingwfc", "startingpot"},
}


class QEWarmStartConfig(BaseModel):
    """Warm start of single points from a converged neighbour (off unless ``enabled``)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    search_dirs: list[Path] = Field(
        default_factory=list,
        description=(
            "Extra roots holding converged runs (``<root>/*/`` or ``<root>/*/*/``). The job's own "
            "attempt archive (two levels above its work directory) is always searched."
        ),
    )
    max_rms_displacement_A: float = Field(
        0.5, gt=0, description="Largest RMS atomic displacement from the donor (minimum image)."
    )
    max_candidates: int = Field(
        500, ge=1, description="Most recent converged save directories examined per run."
    )


@dataclass(frozen=True)
class Donor:
    work_dir: Path
    save: Path
    rms_displacement_A: float


def _namelists(text: str) -> dict[str, dict]:
    from ase.io.espresso import read_fortran_namelist

    lists, _ = read_fortran_namelist(io.StringIO(text))
    return {str(k).lower(): {str(kk).lower(): v for kk, v in b.items()} for k, b in lists.items()}


def signature(text: str) -> str:
    """Hash of an input without its atomic coordinates and run control."""
    lists = _namelists(text)
    kept = {
        block: {k: v for k, v in sorted(keys.items()) if k not in _RUN_KEYS.get(block, set())}
        for block, keys in sorted(lists.items())
    }
    nat = int(lists.get("system", {}).get("nat", 0))
    cards = text[text.upper().find("ATOMIC_SPECIES") :] if "ATOMIC_SPECIES" in text.upper() else ""
    match = re.search(r"(?im)^\s*ATOMIC_POSITIONS[^\n]*\n", cards)
    if match is not None:
        rows = cards[match.end() :].splitlines()
        labels = " ".join(row.split()[0] for row in rows[:nat] if row.split())
        cards = cards[: match.end()] + labels + "\n" + "\n".join(rows[nat:])
    cards = "\n".join(line.strip() for line in cards.splitlines() if line.strip())
    return hashlib.sha256((json.dumps(kept, default=str) + cards).encode()).hexdigest()


def _save_dir(work_dir: Path, text: str) -> Path:
    control = _namelists(text).get("control", {})
    outdir = Path(str(control.get("outdir", "./")))
    prefix = str(control.get("prefix", "pwscf"))
    return (outdir if outdir.is_absolute() else work_dir / outdir) / f"{prefix}.save"


def _layout_of(pw_out: str) -> tuple[int, int]:
    ranks = re.search(r"Number of MPI processes:\s+(\d+)", pw_out)
    npool = re.search(r"K-points division:\s+npool\s*=\s*(\d+)", pw_out)
    return (int(ranks.group(1)) if ranks else 1, int(npool.group(1)) if npool else 1)


def _rms_displacement(a, b) -> float:
    from ase.geometry import find_mic

    # Minimum image in Cartesian space: rounding fractional coordinates misses it in skewed cells.
    vectors, _ = find_mic(b.positions - a.positions, a.cell, pbc=True)
    return float(math.sqrt(np.mean(np.sum(vectors**2, axis=1))))


def _candidates(work_dir: Path, cfg: QEWarmStartConfig) -> list[tuple[Path, Path, str]]:
    """(run directory, save directory, pw.in text) of runs with saved state, newest first."""
    roots = [work_dir.parent.parent, *cfg.search_dirs]
    found: dict[Path, tuple[float, Path, str]] = {}
    for root in roots:
        for pw_in in (*root.glob("*/pw.in"), *root.glob("*/*/pw.in")):
            run = pw_in.parent
            if run in found or run.resolve() == work_dir.resolve():
                continue
            try:
                text = pw_in.read_text()
                save = _save_dir(run, text)  # honours each run's own outdir and prefix
                mtime = (save / "data-file-schema.xml").stat().st_mtime
            except Exception:  # noqa: BLE001 - claimed, removed or unreadable meanwhile
                continue
            found[run] = (mtime, save, text)
    newest = sorted(found, key=lambda run: found[run][0], reverse=True)[: cfg.max_candidates]
    return [(run, found[run][1], found[run][2]) for run in newest]


def find_donor(
    work_dir: str | os.PathLike,
    input_text: str,
    cfg: QEWarmStartConfig,
    *,
    ranks: int,
    npool: int,
) -> list[Donor]:
    """Qualifying donors for the input ``input_text`` of ``work_dir``, nearest first."""
    from ase.io import read

    work = Path(work_dir)
    mine = signature(input_text)
    atoms = None
    donors = []
    for run, save, text in _candidates(work, cfg):
        try:
            if signature(text) != mine:
                continue
            out = (run / "pw.out").read_text(errors="replace")
            if "convergence has been achieved" not in out or "JOB DONE." not in out:
                continue
            if _layout_of(out) != (ranks, npool):
                continue
            if atoms is None:
                atoms = read(io.StringIO(input_text), format="espresso-in")
            rms = _rms_displacement(read(io.StringIO(text), format="espresso-in"), atoms)
        except Exception:  # noqa: BLE001 - an unreadable candidate is skipped
            continue
        if rms <= cfg.max_rms_displacement_A:
            donors.append(Donor(run, save, rms))
    return sorted(donors, key=lambda d: d.rms_displacement_A)


def claim(
    work_dir: str | os.PathLike,
    input_text: str,
    cfg: QEWarmStartConfig,
    *,
    ranks: int,
    npool: int,
) -> Donor | None:
    """Move the nearest free donor's state into this run, or return None (cold start)."""
    work = Path(work_dir)
    control = _namelists(input_text).get("control", {})
    if str(control.get("restart_mode", "from_scratch")).lower() == "restart":
        return None  # pw.x would reload the donor's coordinates from its save dir
    target = _save_dir(work, input_text)
    if target.exists():
        return None  # this run has state of its own (checkpoint restart)
    target.parent.mkdir(parents=True, exist_ok=True)
    for donor in find_donor(work, input_text, cfg, ranks=ranks, npool=npool):
        try:
            os.rename(donor.save, target)
        except OSError:
            continue  # another run claimed it first, or it is on another file system
        when = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        record = {
            "donor": str(donor.work_dir),
            "rms_displacement_A": donor.rms_displacement_A,
            # pw.x rewrites this file when it saves; while it is unchanged the state is the donor's.
            "donor_schema_sha256": _sha256(target / "data-file-schema.xml"),
        }
        atomic_write_text(work / RECEIVED, json.dumps({**record, "claimed": when}, indent=2))
        atomic_write_text(
            donor.work_dir / DONATED,
            json.dumps({"given_to": str(work), "claimed": when}, indent=2),
        )
        return donor
    return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discard_unused_donor_state(work_dir: str | os.PathLike, input_text: str) -> bool:
    """Remove a claimed donor's save dir that this run never overwrote; True if removed.

    A warm launch killed before pw.x saved anything leaves the donor's state in the run's save
    dir. A retry must not restart from it (``restart_mode='restart'`` reloads the donor's
    coordinates), so it starts cold instead.
    """
    import shutil

    work = Path(work_dir)
    record_path = work / RECEIVED
    if not record_path.is_file():
        return False
    record = json.loads(record_path.read_text())
    schema = _save_dir(work, input_text) / "data-file-schema.xml"
    if record.get("discarded") or not schema.is_file():
        return False
    if _sha256(schema) != record.get("donor_schema_sha256"):
        return False  # pw.x saved this run's own state over it
    shutil.rmtree(schema.parent)
    record["discarded"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_write_text(record_path, json.dumps(record, indent=2))
    return True


def warm_keys() -> dict[str, str]:
    return {"startingpot": "'file'", "startingwfc": "'file'"}


__all__ = [
    "DONATED",
    "RECEIVED",
    "Donor",
    "QEWarmStartConfig",
    "claim",
    "discard_unused_donor_state",
    "find_donor",
    "signature",
]
