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

"""Hand out whole nodes of a pool to jobs that each need a different number of them."""

from __future__ import annotations

import threading
from collections.abc import Sequence


class NodeLeases:
    """Thread-safe pool of host names; a job takes the hosts it needs and gives them back.

    ``try_take(n)`` returns *n* free hosts in pool order, or ``None`` when fewer are free, so
    a job never shares a host and the caller never blocks a worker waiting for one.
    """

    def __init__(self, hosts: Sequence[str]) -> None:
        self._order = {host: index for index, host in enumerate(hosts)}
        self._free = list(hosts)
        self._lock = threading.Lock()

    def try_take(self, count: int) -> tuple[str, ...] | None:
        if count < 1 or count > len(self._order):
            raise ValueError(f"a job needs {count} node(s); the pool has {len(self._order)}")
        with self._lock:
            if len(self._free) < count:
                return None
            taken, self._free = self._free[:count], self._free[count:]
            return tuple(taken)

    def give_back(self, hosts: Sequence[str]) -> None:
        with self._lock:
            self._free = sorted({*self._free, *hosts}, key=self._order.__getitem__)


__all__ = ["NodeLeases"]
