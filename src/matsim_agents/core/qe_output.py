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

"""Per-site magnetic moments printed by Quantum ESPRESSO ``pw.x``.

``pw.x`` (``report_mag``) prints, for a collinear spin-polarized run (``nspin=2``)::

         Magnetic moment per site  (integrated on atomic sphere of radius R)
         atom   1 (R=0.168)  charge= 15.4309  magn=  1.1895
         atom   2 (R=0.168)  charge= 15.4313  magn= -1.1900   constr=  0.0000

one line per site in input order, after the converged SCF (and at every iteration with
``verbosity='high'``); the last block belongs to the final state. Non-collinear runs print a
different multi-line layout that is not parsed here. Older ``pw.x`` versions printed
``atom: 1 charge: ... magn: ...``; that layout is refused, not parsed.
"""

from __future__ import annotations

import re
from typing import Literal

SpinMode = Literal["unpolarized", "collinear", "noncollinear"]

_HEADER = "Magnetic moment per site"
_SITE_RE = re.compile(
    r"^\s*atom\s*(\d+)\s+\(R=\s*[-\d.]+\)\s+charge=\s*(-?\d+\.\d+)\s+magn=\s*(-?\d+\.\d+)"
    r"(?:\s+constr=\s*-?\d+\.\d+)?\s*$"
)


def qe_spin_mode(text: str) -> SpinMode:
    """Spin treatment of a ``pw.x`` run, from the lines its summary prints."""
    lowered = text.lower()
    if any(token in lowered for token in ("noncollinear", "spin-orbit", "lspinorb")):
        return "noncollinear"
    if "Starting magnetic structure" in text:
        return "collinear"
    return "unpolarized"


def qe_collinear_site_moments(text: str, nat: int) -> tuple[float, ...] | None:
    """The last complete block of ``nat`` collinear site moments (Bohr magnetons).

    Returns ``None`` when no block is printed or the last one is cut short (a killed run).
    Raises ``ValueError`` when a block's lines are not in the format above.
    """
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if _HEADER in line]
    for start in reversed(starts):
        block = lines[start + 1 : start + 1 + nat]
        if len(block) < nat:
            continue
        moments: list[float] = []
        for expected, line in enumerate(block, start=1):
            match = _SITE_RE.match(line)
            if match is None:
                if expected == 1:
                    raise ValueError(f"unrecognized pw.x site-moment line: {line.strip()!r}")
                break
            if int(match.group(1)) != expected:
                raise ValueError(f"pw.x site-moment block is out of order at {line.strip()!r}")
            moments.append(float(match.group(3)))
        if len(moments) == nat:
            return tuple(moments)
    return None
