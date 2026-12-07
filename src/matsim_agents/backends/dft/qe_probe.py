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

"""The pw.x input keys an external tool may change on a timing probe.

A timing probe is a short copy of a prepared ``pw.in`` that an external launcher or scheduler runs
to measure speed and memory before committing a large allocation (for example a handful of SCF
iterations). A probe is never a result. It may change how long the run lasts and where it writes,
and nothing that defines the physics.

``PROBE_ALLOWED_KEYS`` is the complete allow-list. It is published here so that a launcher can
check a probe against the engine's own list instead of keeping a copy:

``electron_maxstep``
    ``&ELECTRONS``: number of SCF iterations, so a probe can stop after a few.
``outdir``
    ``&CONTROL``: scratch location, so a probe never writes into the calculation directory.
``disk_io``
    ``&CONTROL``: how much wavefunction/charge-density data pw.x writes.

Cutoffs, k-points, smearing, functional, species, magnetism, Hubbard terms, SCF-solver mixing and
convergence thresholds are not on the list. Generated ``pw.in`` files do not depend on it.
"""

from __future__ import annotations

from collections.abc import Iterable

PROBE_ALLOWED_KEYS: tuple[str, ...] = ("electron_maxstep", "outdir", "disk_io")


def disallowed_probe_keys(keys: Iterable[str]) -> list[str]:
    """The sorted keys in *keys* (case-insensitive) that a probe may not change."""
    return sorted({key for key in keys if key.strip().lower() not in PROBE_ALLOWED_KEYS})


def check_probe_keys(keys: Iterable[str]) -> None:
    """Raise ``ValueError`` naming every key in *keys* that is not in ``PROBE_ALLOWED_KEYS``."""
    bad = disallowed_probe_keys(keys)
    if bad:
        raise ValueError(
            f"probe may not change {', '.join(bad)}; allowed keys: {', '.join(PROBE_ALLOWED_KEYS)}"
        )


__all__ = ["PROBE_ALLOWED_KEYS", "check_probe_keys", "disallowed_probe_keys"]
