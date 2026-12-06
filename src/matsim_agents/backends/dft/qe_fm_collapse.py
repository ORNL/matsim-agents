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

"""Stop a ferromagnetic ``pw.x`` start whose total moment has collapsed.

A ferromagnetic start (every nonzero ``starting_magnetization`` of one sign) has no stable
ferromagnetic solution in Cr-rich bcc cells: bcc Cr orders antiferromagnetically (a spin-density
wave; E. Fawcett, Rev. Mod. Phys. 60, 209 (1988)), not ferromagnetically. The SCF then drives
the total moment to about zero. In an ideal cell it ends on the nonmagnetic solution, the NM
label of the same structure. In a rattled or chemically disordered cell small site moments of
both signs remain, and the SCF wanders among nearly degenerate weak-moment states without
reaching ``conv_thr`` until ``electron_maxstep``
(round 0, 2026-12-06: 20 FM runs stopped at 300 iterations after 8-10 h each; 50 more
converged to zero moment, duplicates of their NM labels).

The rule: while ``pw.x`` runs, ``|total magnetization|`` (Bohr mag/cell, printed every SCF
iteration) is read from its output; once it is at most ``max_total_muB_per_cell`` on each of
the last ``window`` iterations, from iteration ``min_iterations`` on, the run is stopped. It
gives no label: the state it was heading to is not ferromagnetic, and the NM and AFM starts of
the structure cover it. No DFT setting or tolerance is changed. The threshold is per cell, not
per atom, so one dilute moment (about 1 muB, e.g. Cr in Ta53Cr1) is never read as a collapse.
On the round-0 runs (0.1 muB/cell, 40, 20) it stops all 20 non-converging FM runs at
iterations 67-107 and none of the FM runs that keep a moment.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.backends.dft.process import TIMEOUT_RETURN_CODE, stop_process_group

STOP_REASON = "fm_collapsed"
_TOTAL_RE = re.compile(r"total magnetization\s*=\s*(-?\d+(?:\.\d*)?(?:[eEdD][-+]?\d+)?)")


class FMCollapseConfig(BaseModel):
    """When a ferromagnetic start counts as collapsed (see the module docstring)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_total_muB_per_cell: float = Field(0.1, gt=0, allow_inf_nan=False)
    min_iterations: int = Field(40, ge=1)
    window: int = Field(20, ge=1)
    poll_sec: float = Field(30.0, gt=0, allow_inf_nan=False)


@dataclass(frozen=True)
class Collapse:
    iteration: int  # SCF iteration (counted in this output) at which the rule held
    window_max_muB: float  # largest |total magnetization| over the window, muB/cell

    def note(self, cfg: FMCollapseConfig) -> str:
        return (
            f"{STOP_REASON}: ferromagnetic start, |total magnetization| <= "
            f"{cfg.max_total_muB_per_cell:g} muB/cell (max {self.window_max_muB:.3g}) on the "
            f"{cfg.window} SCF iterations to {self.iteration}; stopped, no label (not a "
            "ferromagnetic state; the NM/AFM labels of the structure cover it)"
        )


def is_ferromagnetic_start(magnetic_config: Any | None) -> bool:
    """True for a spin-polarized start whose nonzero QE starts all have one sign."""
    if magnetic_config is None or not getattr(magnetic_config, "spin_polarized", False):
        return False
    if getattr(magnetic_config, "mode", None) in ("antiferromagnetic", "ferrimagnetic"):
        return False
    start = getattr(magnetic_config, "qe_starting_magnetization", None)
    if start is None:
        start = getattr(magnetic_config, "initial_moments_muB", None)
    if not start:
        return getattr(magnetic_config, "mode", None) == "ferromagnetic"
    signs = {x > 0 for x in start if x != 0}
    return len(signs) == 1


def total_magnetizations(text: str) -> list[float]:
    """``total magnetization`` of every SCF iteration printed in ``text`` (muB/cell)."""
    return [float(m.replace("d", "e").replace("D", "e")) for m in _TOTAL_RE.findall(text)]


def find_collapse(text: str, cfg: FMCollapseConfig) -> Collapse | None:
    """The first iteration at which the collapse rule holds in ``text``, or None."""
    totals = [abs(x) for x in total_magnetizations(text)]
    start = max(cfg.min_iterations, cfg.window)
    for end in range(start, len(totals) + 1):
        window = totals[end - cfg.window : end]
        if max(window) <= cfg.max_total_muB_per_cell:
            return Collapse(end, max(window))
    return None


def run_watched(
    argv: list[str],
    *,
    cwd: str,
    stdout_path: str,
    timeout_sec: float | None,
    env: Mapping[str, str] | None,
    cfg: FMCollapseConfig,
) -> tuple[int, bool, Collapse | None]:
    """Run the launcher like ``subprocess.run``, reading its output every ``poll_sec``.

    Returns (return code, timed out, collapse). On a collapse or timeout the launcher's
    process group is stopped (SIGTERM, then SIGKILL; srun cancels its step).
    """
    deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
    with open(stdout_path, "w") as logf:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=None if env is None else dict(env),
            start_new_session=True,
        )
        next_check = time.monotonic() + cfg.poll_sec
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    stop_process_group(proc)
                    return TIMEOUT_RETURN_CODE, True, None
                if now >= next_check:
                    next_check = now + cfg.poll_sec
                    logf.flush()
                    found = find_collapse(Path(stdout_path).read_text(errors="replace"), cfg)
                    if found is not None:
                        stop_process_group(proc)
                        return proc.returncode, False, found
                time.sleep(min(1.0, cfg.poll_sec))
        except BaseException:
            if proc.returncode is None:
                stop_process_group(proc)
            raise
    return proc.returncode, False, None


__all__ = [
    "STOP_REASON",
    "Collapse",
    "FMCollapseConfig",
    "find_collapse",
    "is_ferromagnetic_start",
    "run_watched",
    "total_magnetizations",
]
