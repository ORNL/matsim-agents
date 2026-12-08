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

"""Resource limits an external launcher passes to Quantum ESPRESSO runs through the environment.

``MATSIM_DFT_NPOOL``
    Number of k-point pools. When set, the QE launch environment gets ``QE_NPOOL`` with this
    value, which the step launchers turn into ``pw.x -nk``. Unset: nothing is exported and the
    launcher's own default applies.
``MATSIM_DFT_TIMEOUT_SEC``
    Timeout of one ``pw.x`` launch in seconds. When set it replaces the configured
    ``timeout_sec``. Unset: the configured value is used unchanged.

An empty value counts as unset. A value that is not a positive integer raises ``ValueError``
naming the variable: a limit that was asked for is never dropped silently.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

NPOOL_ENV = "MATSIM_DFT_NPOOL"
TIMEOUT_ENV = "MATSIM_DFT_TIMEOUT_SEC"
LAUNCHER_NPOOL_ENV = "QE_NPOOL"


def _positive_int(name: str, environ: Mapping[str, str]) -> int | None:
    raw = environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def dft_npool(environ: Mapping[str, str] | None = None) -> int | None:
    """Pools requested through ``MATSIM_DFT_NPOOL``, or ``None`` when it is unset."""
    return _positive_int(NPOOL_ENV, os.environ if environ is None else environ)


def dft_timeout_sec(default: int | None, environ: Mapping[str, str] | None = None) -> int | None:
    """``MATSIM_DFT_TIMEOUT_SEC`` when set, otherwise *default*."""
    value = _positive_int(TIMEOUT_ENV, os.environ if environ is None else environ)
    return default if value is None else value


def with_npool(env: Mapping[str, str], environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """A copy of *env* with ``QE_NPOOL`` set from ``MATSIM_DFT_NPOOL``; unchanged when unset."""
    merged = dict(env)
    npool = dft_npool(environ)
    if npool is not None:
        merged[LAUNCHER_NPOOL_ENV] = str(npool)
    return merged


__all__ = [
    "LAUNCHER_NPOOL_ENV",
    "NPOOL_ENV",
    "TIMEOUT_ENV",
    "dft_npool",
    "dft_timeout_sec",
    "with_npool",
]
