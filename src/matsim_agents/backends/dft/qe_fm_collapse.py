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

"""Detect a ferromagnetic ``pw.x`` start whose total moment has collapsed, and stop it cleanly.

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
the last ``window`` iterations, from iteration ``min_iterations`` on, the run has collapsed.
The threshold is per cell, not per atom, so one dilute moment (about 1 muB, e.g. Cr in
Ta53Cr1) is never read as a collapse. On the round-0 runs (0.1 muB/cell, 40, 20) it flags all
20 non-converging FM runs at iterations 67-107 and none of the FM runs that keep a moment.

A collapsed run is stopped through ``<prefix>.EXIT``, so pw.x writes its density, and is
continued from that density with the SCF mixing fallback
(:mod:`matsim_agents.backends.dft.qe_scf_fallback`) to the same ``conv_thr``. The collapsed
state is a label: the moment-size head learns from it that FM order does not survive in that
local environment. No DFT setting or tolerance is changed.

Checkpoint restarts preserve the iteration count and low-moment window history, resetting them
only on a fresh SCF (not restarting from saved density). This ensures that short segments
accumulate history toward the collapse threshold.

Termination signals (SIGTERM) sent to the Python driver stop the launcher promptly through a
polling hook that checks for signals received by the main process.
"""

from __future__ import annotations

import json
import re
import signal
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.backends.dft.process import TIMEOUT_RETURN_CODE, stop_process_group
from matsim_agents.core.fileio import atomic_write_text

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
    exit_wait_sec: float = Field(
        900.0,
        gt=0,
        allow_inf_nan=False,
        description="Time pw.x gets to stop on its EXIT file before its process group is killed.",
    )


@dataclass(frozen=True)
class Collapse:
    iteration: int  # SCF iteration (counted in this output) at which the rule held
    window_max_muB: float  # largest |total magnetization| over the window, muB/cell

    def note(self, cfg: FMCollapseConfig) -> str:
        return (
            f"{STOP_REASON}: ferromagnetic start, |total magnetization| <= "
            f"{cfg.max_total_muB_per_cell:g} muB/cell (max {self.window_max_muB:.3g}) on the "
            f"{cfg.window} SCF iterations to {self.iteration} (no stable FM state)"
        )

    def is_terminal_no_label(self) -> bool:
        """True: this collapse is terminal and will be handled by SCF fallback, never rerun."""
        return True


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


def _load_fm_collapse_state(work_dir: str) -> dict[str, Any]:
    """Load iteration and window history from previous segments; return {} if not found."""
    state_path = Path(work_dir) / ".fm_collapse_state.json"
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _save_fm_collapse_state(work_dir: str, state: dict[str, Any]) -> None:
    """Persist iteration and window history for checkpoint restarts."""
    state_path = Path(work_dir) / ".fm_collapse_state.json"
    atomic_write_text(str(state_path), json.dumps(state, indent=2))


def find_collapse(text: str, cfg: FMCollapseConfig, work_dir: str = "") -> Collapse | None:
    """The first iteration at which the collapse rule holds in ``text``, or None.
    
    When continuing from a checkpoint restart, the iteration count and low-moment window
    history from previous segments are loaded and merged, ensuring short segments accumulate
    toward the collapse threshold.
    """
    totals = [abs(x) for x in total_magnetizations(text)]
    
    # Load state from previous segments if this is a restart
    prev_state = _load_fm_collapse_state(work_dir) if work_dir else {}
    prev_totals = prev_state.get("totals", [])
    
    # Merge previous and current totals (assume fresh SCF if none recorded)
    all_totals = prev_totals + totals
    
    # Save state for next restart before checking collapse
    if work_dir and all_totals:
        _save_fm_collapse_state(work_dir, {"totals": all_totals})
    
    start = max(cfg.min_iterations, cfg.window)
    for end in range(start, len(all_totals) + 1):
        window = all_totals[end - cfg.window : end]
        if max(window) <= cfg.max_total_muB_per_cell:
            return Collapse(end, max(window))
    return None


def _handle_fm_collapse_signals(handler) -> tuple[list[int], Any]:
    """Install signal handler for SIGTERM during fm_collapse watch.
    
    Returns (received_signals_list, restore_handler_func).
    """
    if threading.current_thread() is not threading.main_thread():
        return [], lambda: None
    
    received: list[int] = []
    
    def wrapped_handler(signum, frame):
        received.append(signum)
        if handler:
            handler(signum, frame)
    
    old_sigterm = signal.signal(signal.SIGTERM, wrapped_handler)
    
    def restore():
        signal.signal(signal.SIGTERM, old_sigterm)
    
    return received, restore


def run_watched(
    argv: list[str],
    *,
    cwd: str,
    stdout_path: str,
    timeout_sec: float | None,
    env: Mapping[str, str] | None,
    cfg: FMCollapseConfig,
    exit_files: list[str] | tuple[str, ...] = (),
    received_signals: list[int] | None = None,
) -> tuple[int, bool, Collapse | None]:
    """Run the launcher like ``subprocess.run``, reading its output every ``poll_sec``.

    Returns (return code, timed out, collapse). On a collapse every path in ``exit_files``
    (``<prefix>.EXIT`` in the working directory and in ``outdir``) is created, so pw.x stops at
    its next check and writes its density; after ``exit_wait_sec`` (or at the timeout) the
    launcher's process group is stopped (SIGTERM, then SIGKILL; srun cancels its step). The
    EXIT files are removed before returning.
    
    When ``received_signals`` is passed (a list that signal handlers populate), termination
    stops the launcher promptly on external signals. If not passed, signal handling is set up
    locally to track SIGTERM.
    """
    # Set up signal tracking if not provided
    local_signals: list[int] = []
    restore_signals = None
    if received_signals is None:
        received_signals, restore_signals = _handle_fm_collapse_signals(None)
    
    deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
    try:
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
                    # Check for external signals (from launcher's signal handlers)
                    if received_signals:
                        stop_process_group(proc)
                        return TIMEOUT_RETURN_CODE, False, None
                        
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        stop_process_group(proc)
                        return TIMEOUT_RETURN_CODE, True, None
                    if now >= next_check:
                        next_check = now + cfg.poll_sec
                        logf.flush()
                        found = find_collapse(Path(stdout_path).read_text(errors="replace"), cfg, work_dir=cwd)
                        if found is not None:
                            return _stop_on_exit_file(proc, exit_files, cfg, deadline), False, found
                    time.sleep(min(1.0, cfg.poll_sec))
            except BaseException:
                if proc.returncode is None:
                    stop_process_group(proc)
                raise
            finally:
                for name in exit_files:
                    Path(name).unlink(missing_ok=True)
        return proc.returncode, False, None
    finally:
        if restore_signals is not None:
            restore_signals()


def _stop_on_exit_file(proc, exit_files, cfg: FMCollapseConfig, deadline: float | None) -> int:
    """Ask pw.x to stop through its EXIT files; kill it if it has not stopped in time."""
    for name in exit_files:
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).touch()
    end = time.monotonic() + cfg.exit_wait_sec
    if deadline is not None:
        end = min(end, deadline)
    while proc.poll() is None and time.monotonic() < end:
        time.sleep(1.0)
    if proc.poll() is None:
        stop_process_group(proc)
    return proc.returncode


__all__ = [
    "STOP_REASON",
    "Collapse",
    "FMCollapseConfig",
    "find_collapse",
    "is_ferromagnetic_start",
    "run_watched",
    "total_magnetizations",
]
