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

"""An external node-hour cap passed through ``MATSIM_MAX_NODE_HOURS``.

A launcher or scheduler that owns the allocation can set ``MATSIM_MAX_NODE_HOURS`` to bound the
node-hours a run may spend, whatever the campaign's own ``max_node_hours`` says. The stricter of
the two applies: the campaign can lower the cap but never raise it. Unset or empty means no
external cap, and behaviour is unchanged. A value that is not a positive finite number raises
``ValueError`` naming the variable.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping

MAX_NODE_HOURS_ENV = "MATSIM_MAX_NODE_HOURS"


def _positive(value: float, source: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{source} must be a positive number of node-hours, got {value!r}")
    return float(value)


def stricter_node_hour_cap(*caps: float | None) -> float | None:
    """The smallest of the caps that are set, or ``None`` when none is."""
    present = [cap for cap in caps if cap is not None]
    return min(present) if present else None


def external_node_hour_cap(
    cli_value: float | None = None, environ: Mapping[str, str] | None = None
) -> float | None:
    """The external node-hour cap: ``MATSIM_MAX_NODE_HOURS`` and/or *cli_value*, stricter wins.

    Returns ``None`` when neither is set.
    """
    env = os.environ if environ is None else environ
    raw = env.get(MAX_NODE_HOURS_ENV, "").strip()
    from_env: float | None = None
    if raw:
        try:
            number = float(raw)
        except ValueError:
            number = math.nan
        from_env = _positive(number, MAX_NODE_HOURS_ENV)
    from_cli = None if cli_value is None else _positive(cli_value, "max node-hours")
    return stricter_node_hour_cap(from_env, from_cli)


__all__ = ["MAX_NODE_HOURS_ENV", "external_node_hour_cap", "stricter_node_hour_cap"]
