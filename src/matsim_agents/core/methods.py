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

"""Method identity helpers for physics evidence and mixed-method rejection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def method_signature(payload: Mapping[str, Any]) -> str:
    """Canonical SHA-256-backed identity for a structured scientific method."""
    encoded = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def require_matching_method_signature(
    expected: str | None,
    actual: str | None,
    *,
    scope: str,
) -> None:
    """Reject missing or different signatures when composing a physical comparison."""
    if not expected:
        raise ValueError(f"{scope} requires an expected method signature")
    if not actual:
        raise ValueError(f"{scope} requires an actual method signature")
    if expected != actual:
        raise ValueError(f"{scope} method mismatch: expected {expected!r}, received {actual!r}")


__all__ = ["method_signature", "require_matching_method_signature"]
