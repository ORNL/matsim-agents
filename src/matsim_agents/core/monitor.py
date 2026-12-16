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

"""Report run, phase and agent-step events to an external campaign monitor.

Set ``MATSIM_MONITOR_URL`` to the monitor's base URL to turn reporting on; unset, every call here
returns at once. Events are queued and posted in batches from a daemon thread, so a slow or
unreachable monitor never delays or fails a run; the only wait is the flush at exit, which is
bounded. Events carry names, states, counts and timings;
the agent callback also sends the first 2000 characters of each LLM reply.

``MATSIM_MONITOR_CAMPAIGN``
    Campaign name the events are filed under (default ``default``).
``MATSIM_MONITOR_TOKEN``
    Sent as ``X-Campaign-Token`` when the monitor requires one.
``MATSIM_MONITOR_STAGE``
    Stage id of the launcher that started this process, copied into every event.
"""

from __future__ import annotations

import atexit
import contextlib
import http.client
import json
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

MONITOR_URL_ENV = "MATSIM_MONITOR_URL"
MONITOR_CAMPAIGN_ENV = "MATSIM_MONITOR_CAMPAIGN"
MONITOR_TOKEN_ENV = "MATSIM_MONITOR_TOKEN"
MONITOR_STAGE_ENV = "MATSIM_MONITOR_STAGE"
TOKEN_HEADER = "X-Campaign-Token"
DEFAULT_SOURCE = "workflow"

_MAX_PENDING = 20000
_MAX_BODY_BYTES = 1 << 20
_BATCH_SECONDS = 0.5
_POST_TIMEOUT_SECONDS = 5.0
_FLUSH_TIMEOUT_SECONDS = 5.0

log = logging.getLogger(__name__)


class _Reporter:
    """Owns the queue and the one thread that posts; nothing else does network I/O."""

    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/") + "/api/events"
        self.campaign = os.environ.get(MONITOR_CAMPAIGN_ENV, "default")
        self.token = os.environ.get(MONITOR_TOKEN_ENV)
        self.stage = os.environ.get(MONITOR_STAGE_ENV)
        self.job = os.environ.get("SLURM_JOB_ID", "local")
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._pending: list[bytes] = []
        self._wake = threading.Event()
        self._cond = threading.Condition()
        self._cycle = 0
        self._sending = False
        self._ok = True
        self._warned = False
        threading.Thread(target=self._run, name="matsim-monitor", daemon=True).start()
        atexit.register(self.flush)

    def emit(self, kind: str, source: str, data: dict[str, Any]) -> None:
        self._queue.put(
            {
                "campaign": self.campaign,
                "ts": time.time(),
                "source": source,
                "kind": kind,
                "job": self.job,
                "stage": self.stage,
                "data": data,
            }
        )

    def flush(self, timeout: float = _FLUSH_TIMEOUT_SECONDS) -> bool:
        """Wait at most ``timeout`` seconds for the sender to post what is queued now."""
        deadline = time.monotonic() + timeout
        with self._cond:
            target = self._cycle + (2 if self._sending else 1)
            self._wake.set()
            while self._cycle < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return self._ok

    def _run(self) -> None:
        while True:
            self._wake.wait(_BATCH_SECONDS)
            self._wake.clear()
            with self._cond:
                self._sending = True
            try:
                ok = self._send_pending()
            except Exception as error:  # noqa: BLE001
                ok = False
                self._warn("Campaign monitor reporting failed (%s); events are dropped.", error)
            with self._cond:
                self._sending = False
                self._cycle += 1
                self._ok = ok
                self._cond.notify_all()

    def _send_pending(self) -> bool:
        while True:
            try:
                encoded = json.dumps(self._queue.get_nowait(), default=str).encode()
            except queue.Empty:
                break
            if len(encoded) > _MAX_BODY_BYTES:
                self._warn("Campaign monitor event over %d bytes dropped.", _MAX_BODY_BYTES)
                continue
            self._pending.append(encoded)
        while self._pending:
            count, size = 0, 2
            while count < len(self._pending) and (
                count == 0 or size + len(self._pending[count]) + 1 <= _MAX_BODY_BYTES
            ):
                size += len(self._pending[count]) + 1
                count += 1
            try:
                self._post(b"[" + b",".join(self._pending[:count]) + b"]")
            except urllib.error.HTTPError as error:
                if 400 <= error.code < 500:
                    self._warn("Campaign monitor refused events (%s); they are dropped.", error)
                    del self._pending[:count]
                    continue
                return self._failed(error)
            except (OSError, ValueError, http.client.HTTPException) as error:
                return self._failed(error)
            del self._pending[:count]
        return True

    def _failed(self, error: Exception) -> bool:
        self._warn("Campaign monitor unreachable (%s); events are dropped.", error)
        del self._pending[:-_MAX_PENDING]
        return False

    def _warn(self, message: str, detail: object) -> None:
        if not self._warned:
            log.warning(message, detail)
            self._warned = True

    def _post(self, body: bytes) -> None:
        request = urllib.request.Request(self.url, data=body, method="POST")
        request.add_header("Content-Type", "application/json")
        if self.token:
            request.add_header(TOKEN_HEADER, self.token)
        with urllib.request.urlopen(request, timeout=_POST_TIMEOUT_SECONDS) as response:
            response.read()


_reporter: _Reporter | None = None
_reporter_url: str | None = None
_reporter_lock = threading.Lock()


def _forget_reporter() -> None:
    global _reporter, _reporter_url, _reporter_lock
    _reporter, _reporter_url, _reporter_lock = None, None, threading.Lock()


# A forked child has no sender thread: it starts its own on its first event.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_reporter)


def _current() -> _Reporter | None:
    global _reporter, _reporter_url
    url = os.environ.get(MONITOR_URL_ENV, "").strip()
    if not url:
        return None
    if url != _reporter_url:
        with _reporter_lock:
            if url != _reporter_url:
                _reporter, _reporter_url = _Reporter(url), url
    return _reporter


def enabled() -> bool:
    """Whether ``MATSIM_MONITOR_URL`` names a monitor."""
    return _current() is not None


def emit(kind: str, *, source: str = DEFAULT_SOURCE, **data: Any) -> None:
    """Queue one event; does nothing when no monitor is configured."""
    reporter = _current()
    if reporter is not None:
        reporter.emit(kind, source, data)


def phase_start(name: str, *, source: str = DEFAULT_SOURCE, **data: Any) -> None:
    emit("workflow.phase.start", source=source, phase=name, **data)


def phase_end(name: str, *, status: str = "ok", source: str = DEFAULT_SOURCE, **data: Any) -> None:
    emit("workflow.phase.end", source=source, phase=name, status=status, **data)


@contextlib.contextmanager
def phase(name: str, *, source: str = DEFAULT_SOURCE, **data: Any) -> Iterator[None]:
    """Report the enclosed block as one named phase, with ``status="error"`` when it raises."""
    phase_start(name, source=source, **data)
    try:
        yield
    except BaseException as error:
        phase_end(name, status="error", source=source, error=repr(error))
        raise
    phase_end(name, source=source)


class PhaseSequence:
    """Consecutive phases of one unit of work: entering a phase ends the one before it."""

    def __init__(self, *, source: str = DEFAULT_SOURCE, **data: Any) -> None:
        self._source = source
        self._data = data
        self._name: str | None = None

    def enter(self, name: str) -> None:
        self.close()
        self._name = name
        phase_start(name, source=self._source, **self._data)

    def close(self, status: str = "ok") -> None:
        if self._name is not None:
            phase_end(self._name, status=status, source=self._source)
            self._name = None


def flush(timeout: float = _FLUSH_TIMEOUT_SECONDS) -> bool:
    """Wait up to ``timeout`` seconds for queued events to be sent; ``False`` when they were not."""
    reporter = _current()
    return True if reporter is None else reporter.flush(timeout)


__all__ = [
    "DEFAULT_SOURCE",
    "MONITOR_CAMPAIGN_ENV",
    "MONITOR_STAGE_ENV",
    "MONITOR_TOKEN_ENV",
    "MONITOR_URL_ENV",
    "PhaseSequence",
    "emit",
    "enabled",
    "flush",
    "phase",
    "phase_end",
    "phase_start",
]
