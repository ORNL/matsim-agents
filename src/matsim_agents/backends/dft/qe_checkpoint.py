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

"""Checkpoint and restart of ``pw.x`` runs of any calculation type (scf, relax, vc-relax, md).

How QE does it (QE 7.x, ``Modules/check_stop.f90``, ``PW/src/run_pwscf.f90``,
``PW/src/electrons.f90``, ``PW/src/c_bands.f90``):
- ``pw.x`` checks ``max_seconds`` (in ``&CONTROL``, wall seconds since start) and a
  ``<prefix>.EXIT`` file in the working directory or ``outdir``. It checks at every SCF
  iteration, every k-point of the diagonalisation and every ionic step.
- When either fires, it stops cleanly:
  - it writes the charge density, the SCF restart data (``restart_e``) and, for relaxations,
    the BFGS history ``<prefix>.bfgs``;
  - it exits with status 255 after printing ``Maximum CPU time exceeded`` (or
    ``Program stopped by user request``).
- A rerun of the same input with ``restart_mode='restart'``, ``startingpot='file'`` and
  ``startingwfc='file'`` continues the SCF or the ionic steps from that state.
  ``startingwfc='file'`` falls back to atomic+random wavefunctions when none were saved; the
  density is still reused.
- QE builds without ``__TERMINATE_GRACEFULLY`` do not trap SIGTERM. A job killed at its wall-time
  limit therefore saves nothing, which is why ``max_seconds`` is set below the time left.
- There is no keyword that writes SCF restart data every N iterations and continues:
  ``electrons_scf`` writes the charge density and mixing history once, after its loop ends
  (QE 7.4 ``PW/src/electrons.f90``). The ``disk_io`` text "save charge to disk at each SCF
  step" in ``INPUT_PW`` does not match that code. A crash (signal, node failure) mid-SCF
  therefore leaves nothing to restart from.

What this module adds:
- ``prepare`` runs before each launch:
  - it compares the freshly written input with the one recorded in ``qe_checkpoint.json``;
  - it refuses a changed input instead of restarting from foreign state;
  - it keeps the previous output as ``<stdout>.segNN``;
  - it sets ``max_seconds`` and, when there is state to continue from, the restart keys.
- ``segment_sec`` (off by default) caps every segment below the time left, so pw.x writes its
  restart state at least that often. A crash then loses at most one segment instead of the
  whole run. ``relaunch_in_place`` tells the caller to start the next segment at once, in the
  same job, when pw.x stopped at that cap.
- ``finish`` runs after each launch and records the segment: ``stopped`` or ``timeout``
  (resumable from saved state), ``done`` or ``failed``.
- ``begin_phase`` replaces the recorded input by a new one for the same structure (the SCF
  mixing fallback, :mod:`matsim_agents.backends.dft.qe_scf_fallback`). Segments of an earlier
  phase are never resumed with ``restart_mode='restart'``: their SCF history belongs to another
  input. The first launch of a phase with ``reuse_density`` starts from the charge density the
  last launch saved (``startingpot='file'``, ``restart_mode='from_scratch'``).

``neb.x`` is not handled here: its driver does not act on ``max_seconds``. NEB restarts are the
explicit stages of :mod:`matsim_agents.backends.dft.qe_neb_stages`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.core.fileio import atomic_write_text

STATE_FILE = "qe_checkpoint.json"
SCHEMA = "matsim-qe-checkpoint/1"
STOP_MARKERS = ("Maximum CPU time exceeded", "Program stopped by user request")
# Keys this module owns while checkpointing is on; an input that already sets one is refused.
_MANAGED = {
    "control": ("max_seconds", "restart_mode"),
    "electrons": ("startingwfc", "startingpot"),
}


class QECheckpointConfig(BaseModel):
    """Checkpoint/restart policy for ``pw.x`` runs (off unless ``enabled``)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    margin_sec: int = Field(
        600,
        ge=0,
        description=(
            "Seconds reserved before the earlier of the process timeout and the job end for "
            "pw.x to finish the current k-point and write its restart files."
        ),
    )
    max_segments: int = Field(
        20, ge=1, description="Launches allowed for one input before the run is refused."
    )
    deadline_env: str = Field(
        "SLURM_JOB_END_TIME",
        description="Environment variable with the job end as Unix seconds (unset: ignored).",
    )
    min_seconds: int = Field(
        60, ge=1, description="Do not launch when less than this is left for the segment."
    )
    segment_sec: int | None = Field(
        None,
        ge=60,
        description=(
            "Upper bound on one segment's max_seconds (unset: the whole time left). pw.x then "
            "writes its restart state at least this often, so a crash loses at most one "
            "segment; a segment stopped at this cap is relaunched in the same job."
        ),
    )


class CheckpointError(RuntimeError):
    """A checkpointed run cannot be (re)started as asked."""


@dataclass
class SegmentPlan:
    """What ``prepare`` decided for the next launch."""

    work_dir: Path
    input_path: Path
    stdout_name: str
    segment: int
    restart: bool
    max_seconds: int
    input_sha256: str
    started: float
    capped: bool = False  # max_seconds came from cfg.segment_sec, not from the time left
    source_text: str = ""  # the input as the caller wrote it, before the managed keys
    reuse_density: bool = False  # started from the saved charge density of an earlier phase


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def state_path(work_dir: str | os.PathLike) -> Path:
    return Path(work_dir) / STATE_FILE


def load_state(work_dir: str | os.PathLike) -> dict[str, Any] | None:
    path = state_path(work_dir)
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if data.get("schema") != SCHEMA:
        raise CheckpointError(f"{path}: unknown schema {data.get('schema')!r}")
    return data


def _save_state(work_dir: Path, state: Mapping[str, Any]) -> None:
    atomic_write_text(state_path(work_dir), json.dumps(state, indent=2, sort_keys=True) + "\n")


def was_stopped(text: str) -> bool:
    """True when a pw.x output ends because of ``max_seconds`` or an EXIT file."""
    return any(marker in text for marker in STOP_MARKERS)


def segment_seconds(
    cfg: QECheckpointConfig,
    timeout_sec: float | None,
    *,
    now: float | None = None,
    environ: Mapping[str, str] | None = None,
) -> int | None:
    """``max_seconds`` for the next launch, or ``None`` when no limit is known.

    The limit is the earlier of the process timeout and the job end (``cfg.deadline_env``),
    less ``cfg.margin_sec``, and at most ``cfg.segment_sec``.
    """
    left = _time_left(cfg, timeout_sec, now=now, environ=environ)
    return _capped(cfg, left)[0]


def _capped(cfg: QECheckpointConfig, left: int | None) -> tuple[int | None, bool]:
    """(max_seconds, whether ``cfg.segment_sec`` set it) for ``left`` seconds of time left."""
    cap = cfg.segment_sec
    if cap is not None and (left is None or cap < left):
        return cap, True
    return left, False


def _time_left(
    cfg: QECheckpointConfig,
    timeout_sec: float | None,
    *,
    now: float | None,
    environ: Mapping[str, str] | None,
) -> int | None:
    now = time.time() if now is None else now
    environ = os.environ if environ is None else environ
    limits = [float(timeout_sec)] if timeout_sec else []
    raw = environ.get(cfg.deadline_env, "").strip()
    if raw:
        try:
            limits.append(float(raw) - now)
        except ValueError as exc:
            raise CheckpointError(f"{cfg.deadline_env}={raw!r} is not Unix seconds") from exc
    if not limits:
        return None
    return int(min(limits) - cfg.margin_sec)


# ----- namelist editing --------------------------------------------------------------------


def _terminator(text: str, pos: int, name: str) -> int:
    """Index of the ``/`` that closes the namelist whose body starts at ``pos``.

    Skips ``/`` inside quoted values and ``!`` comments, so an inline ``&CONTROL ... /`` and a
    commented ``/ ! end`` close their own block.
    """
    quote = None
    i = pos
    while i < len(text):
        c = text[i]
        if quote is not None:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c == "!":
            nl = text.find("\n", i)
            i = len(text) if nl < 0 else nl
            continue
        elif c == "/":
            return i
        i += 1
    raise CheckpointError(f"&{name.upper()} namelist has no closing '/'")


def _block_span(text: str, name: str) -> tuple[int, int] | None:
    """(start of the ``&name`` line, index of its closing ``/``), or None."""
    start = re.search(rf"(?im)^[ \t]*&{name}\b", text)
    if start is None:
        return None
    return start.start(), _terminator(text, start.end(), name)


def _set_keys(text: str, name: str, entries: Mapping[str, str]) -> str:
    """Add ``entries`` to namelist ``&name``; the block is created after the last one if absent."""
    if not entries:
        return text
    lines = "".join(f"  {key} = {value}\n" for key, value in entries.items())
    span = _block_span(text, name)
    if span is None:
        heads = list(re.finditer(r"(?m)^[ \t]*&(\w+)", text))
        if not heads:
            raise CheckpointError("pw.x input has no namelist to append to")
        close = _terminator(text, heads[-1].end(), heads[-1].group(1))
        nl = text.find("\n", close)
        at = len(text) if nl < 0 else nl + 1
        prefix = "" if text[:at].endswith("\n") else "\n"
        return text[:at] + f"{prefix}&{name.upper()}\n{lines}/\n" + text[at:]
    close = span[1]
    line_start = text.rfind("\n", 0, close) + 1
    if text[line_start:close].strip():
        # Inline terminator (``&CONTROL calculation='scf' /``): the keys go on their own lines.
        return text[:close] + "\n" + lines + text[close:]
    return text[:line_start] + lines + text[line_start:]


def _namelists(text: str) -> dict[str, dict[str, Any]]:
    from ase.io.espresso import read_fortran_namelist

    namelists, _ = read_fortran_namelist(io.StringIO(text))
    return {
        str(k).lower(): {str(kk).lower(): vv for kk, vv in v.items()} for k, v in namelists.items()
    }


def _restart_dir(work_dir: Path, control: Mapping[str, Any]) -> Path:
    outdir = Path(str(control.get("outdir", "./")))
    prefix = str(control.get("prefix", "pwscf"))
    return (outdir if outdir.is_absolute() else work_dir / outdir) / f"{prefix}.save"


def saved_density(work_dir: str | os.PathLike, input_text: str) -> bool:
    """True when the save directory of ``input_text`` (run in ``work_dir``) holds a density."""
    save = _restart_dir(Path(work_dir).resolve(), _namelists(input_text).get("control", {}))
    return (save / "data-file-schema.xml").is_file() and any(save.glob("charge-density.*"))


def set_keys(text: str, name: str, entries: Mapping[str, str]) -> str:
    """Set ``entries`` in namelist ``&name``, replacing any assignment of the same keys."""
    span = _block_span(text, name)
    if span is not None and entries:
        start, close = span
        body = text[start:close]
        for key in entries:
            body = re.sub(
                rf"""(?i)(?<![\w(]){re.escape(key)}\s*=\s*('[^']*'|"[^"]*"|[^,\s/!]+)[ \t]*,?""",
                "",
                body,
            )
        body = re.sub(r"(?m)^[ \t]*\n", "", body)
        text = text[:start] + body + text[close:]
    out = _set_keys(text, name, entries)
    got = _namelists(out).get(name.lower(), {})
    if any(key.lower() not in got for key in entries):
        raise CheckpointError(f"could not set {sorted(entries)} in &{name.upper()}")
    return out


# ----- segment bookkeeping -----------------------------------------------------------------


def prepare(
    work_dir: str | os.PathLike,
    input_path: str | os.PathLike,
    cfg: QECheckpointConfig,
    timeout_sec: float | None,
    *,
    stdout_name: str = "pw.out",
    now: float | None = None,
    environ: Mapping[str, str] | None = None,
) -> SegmentPlan:
    """Decide and write the next launch of the input at ``input_path``.

    ``input_path`` must hold the input exactly as the caller rendered it (``from_scratch``).
    Raises :class:`CheckpointError` when the input changed since the recorded segments, when
    ``cfg.max_segments`` launches were used, when the input sets a managed key itself, or when
    less than ``cfg.min_seconds`` is left.
    """
    work = Path(work_dir).resolve()
    inp = Path(input_path)
    text = inp.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    lists = _namelists(text)
    for block, keys in _MANAGED.items():
        clash = sorted(k for k in keys if k in lists.get(block, {}))
        if clash:
            raise CheckpointError(
                f"{inp}: sets {clash} in &{block.upper()}; these are managed when "
                "checkpointing is enabled"
            )

    state = load_state(work)
    if state is not None and state["input_sha256"] != sha:
        raise CheckpointError(
            f"{work}: the input differs from the one its checkpoint was written for "
            f"({state['input_sha256'][:12]} -> {sha[:12]}); move the run to superseded/ "
            "or use a new directory"
        )
    segments = list(state["segments"]) if state else []
    if len(segments) >= cfg.max_segments:
        raise CheckpointError(f"{work}: {len(segments)} segments used (max_segments)")
    phase = state["phases"][-1] if state and state.get("phases") else None
    current = [s for s in segments if s["segment"] >= (phase["first_segment"] if phase else 1)]

    restart = reuse = False
    if current and current[-1]["status"] in ("stopped", "timeout", "running"):
        # "timeout" (the process timeout fired) and "running" left behind (the process was
        # killed) restart only from saved state.
        restart = (_restart_dir(work, lists.get("control", {})) / "data-file-schema.xml").is_file()
    elif phase is not None and phase.get("reuse_density"):
        # A new phase, or one whose last launch ended: start from the last saved density.
        reuse = saved_density(work, text)

    left = _time_left(cfg, timeout_sec, now=now, environ=environ)
    if left is not None and left < cfg.min_seconds:
        raise CheckpointError(f"{work}: only {left} s left for a segment (min_seconds)")
    seconds, capped = _capped(cfg, left)

    stdout = work / stdout_name
    index = len(segments) + 1
    if stdout.exists():
        stdout.rename(work / f"{stdout_name}.seg{index - 1:02d}")

    control: dict[str, str] = {}
    electrons: dict[str, str] = {}
    if seconds is not None:
        control["max_seconds"] = str(seconds)
    if restart:
        control["restart_mode"] = "'restart'"
        electrons.update(startingwfc="'file'", startingpot="'file'")
    elif reuse:
        # The wavefunctions are not reused: they may come from another parallel layout.
        electrons["startingpot"] = "'file'"
    rendered = _set_keys(_set_keys(text, "control", control), "electrons", electrons)
    inp.write_text(rendered)

    record = {
        "segment": index,
        "restart": restart,
        "max_seconds": seconds,
        "capped": capped,
        "started": _now_iso(),
        "status": "running",
        "input_sha256_as_run": hashlib.sha256(rendered.encode()).hexdigest(),
    }
    if reuse:
        record["reuse_density"] = True
    segments.append(record)
    new_state = {
        "schema": SCHEMA,
        "input_sha256": sha,
        "input_file": inp.name,
        "stdout": stdout_name,
        "segments": segments,
    }
    if state and state.get("phases"):
        new_state["phases"] = state["phases"]
    _save_state(work, new_state)
    return SegmentPlan(
        work, inp, stdout_name, index, restart, seconds or 0, sha, time.time(), capped, text, reuse
    )


def current_phase(work_dir: str | os.PathLike) -> dict[str, Any] | None:
    """The phase record ``begin_phase`` wrote last, or None while the first input is in use."""
    state = load_state(work_dir)
    return state["phases"][-1] if state and state.get("phases") else None


def begin_phase(
    work_dir: str | os.PathLike,
    input_path: str | os.PathLike,
    name: str,
    *,
    reason: str,
    reuse_density: bool,
) -> None:
    """Record the input now at ``input_path`` as the run's input from the next segment on.

    ``input_path`` must hold the input as the caller rendered it. The next ``prepare`` does not
    resume the earlier phase's SCF; with ``reuse_density`` it starts from its saved density.
    """
    work = Path(work_dir).resolve()
    inp = Path(input_path)
    sha = hashlib.sha256(inp.read_text().encode()).hexdigest()
    state = load_state(work) or {
        "schema": SCHEMA,
        "input_sha256": sha,
        "input_file": inp.name,
        "stdout": "pw.out",
        "segments": [],
    }
    phases = list(state.get("phases") or [])
    if not phases and state["segments"]:
        phases.append(
            {"name": "primary", "input_sha256": state["input_sha256"], "first_segment": 1}
        )
    phases.append(
        {
            "name": name,
            "input_sha256": sha,
            "first_segment": len(state["segments"]) + 1,
            "reason": reason,
            "reuse_density": bool(reuse_density),
            "started": _now_iso(),
        }
    )
    state["phases"] = phases
    state["input_sha256"] = sha
    _save_state(work, state)


def finish(
    plan: SegmentPlan,
    return_code: int,
    *,
    job_done: bool | None = None,
    timed_out: bool = False,
) -> str:
    """Record the outcome of the launch ``plan`` described; returns the segment status.

    ``stopped``: pw.x stopped at ``max_seconds`` or on an EXIT file and can be resumed.
    ``done``: pw.x finished (``JOB DONE.`` with return code 0, or ``job_done``).
    ``timeout``: the process timeout killed it (``timed_out``); a later ``prepare`` restarts
    from saved state if any.
    ``failed``: anything else; a later ``prepare`` starts from scratch.
    """
    stdout = plan.work_dir / plan.stdout_name
    text = stdout.read_text(errors="replace") if stdout.is_file() else ""
    if was_stopped(text):
        status = "stopped"
    elif (job_done if job_done is not None else "JOB DONE." in text) and return_code == 0:
        status = "done"
    elif timed_out:
        status = "timeout"
    else:
        status = "failed"
    state = load_state(plan.work_dir)
    if state is None:
        raise CheckpointError(f"{plan.work_dir}: checkpoint state vanished")
    seg = state["segments"][-1]
    seg.update(
        status=status,
        return_code=int(return_code),
        ended=_now_iso(),
        wall_sec=round(time.time() - plan.started, 1),
    )
    state["total_wall_sec"] = round(sum(s.get("wall_sec", 0.0) for s in state["segments"]), 1)
    _save_state(plan.work_dir, state)
    return status


def relaunch_in_place(plan: SegmentPlan, status: str) -> bool:
    """True when the caller should start the next segment now, in the same job.

    That is when pw.x stopped at the ``segment_sec`` cap (``Maximum CPU time exceeded``) and
    wrote its restart state. The input is then put back as the caller wrote it, so the next
    ``prepare`` sees the recorded input and adds the restart keys. A stop on an EXIT file (the
    user asked pw.x to stop), a stop at the job end, and any other status return False.
    """
    if status != "stopped" or not plan.capped:
        return False
    stdout = plan.work_dir / plan.stdout_name
    text = stdout.read_text(errors="replace") if stdout.is_file() else ""
    if STOP_MARKERS[0] not in text:
        return False
    lists = _namelists(plan.input_path.read_text())
    if not (
        _restart_dir(plan.work_dir, lists.get("control", {})) / "data-file-schema.xml"
    ).is_file():
        return False
    plan.input_path.write_text(plan.source_text)
    return True


def status_note(plan: SegmentPlan, status: str) -> str:
    """One line for a result's notes."""
    how = (
        "restart"
        if plan.restart
        else "from the saved density"
        if plan.reuse_density
        else "from scratch"
    )
    tail = "; rerun the same input to resume" if status in ("stopped", "timeout") else ""
    return (
        f"checkpoint segment {plan.segment} ({how}, max_seconds {plan.max_seconds}): {status}{tail}"
    )
