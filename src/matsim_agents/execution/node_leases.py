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

    ``take(n)`` blocks until *n* hosts are free and returns them in pool order, so a job
    never shares a host with another job. A request larger than the pool fails at once.
    """

    def __init__(self, hosts: Sequence[str]) -> None:
        self._order = {host: index for index, host in enumerate(hosts)}
        self._free = list(hosts)
        self._cond = threading.Condition()

    def take(self, count: int) -> tuple[str, ...]:
        if count < 1 or count > len(self._order):
            raise ValueError(f"a job needs {count} node(s); the pool has {len(self._order)}")
        with self._cond:
            while len(self._free) < count:
                self._cond.wait()
            taken, self._free = self._free[:count], self._free[count:]
            return tuple(taken)

    def give_back(self, hosts: Sequence[str]) -> None:
        with self._cond:
            self._free = sorted({*self._free, *hosts}, key=self._order.__getitem__)
            self._cond.notify_all()


__all__ = ["NodeLeases"]
