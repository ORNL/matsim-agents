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

"""Verlet (skin) neighbour list for MD: pairs within ``cutoff``, rebuilt only when needed.

Candidates within ``cutoff + skin`` are found once and filtered to ``cutoff`` on every call. The
candidate list stays complete while no atom has moved more than ``skin / 2`` since it was built
(two atoms approach each other by at most ``skin``), so every call returns exactly the pairs a
fresh search would. A change of cell, atom count, species or periodicity rebuilds the list.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SKIN_A = 1.0


def full_neighbour_list(atoms, cutoff: float):
    """Return ordered pairs within ``cutoff``, with integer cell shifts."""
    if all(atoms.pbc):
        try:
            import vesin

            return vesin.ase_neighbor_list("ijS", a=atoms, cutoff=float(cutoff))
        except ImportError:
            pass
    from ase.neighborlist import neighbor_list

    return neighbor_list("ijS", atoms, float(cutoff))


def max_neighbour_count(atoms, cutoff: float) -> int:
    """Largest number of neighbours any atom has within ``cutoff``."""
    i = full_neighbour_list(atoms, cutoff)[0]
    return int(np.bincount(i, minlength=len(atoms)).max()) if len(i) else 0


class SkinNeighbourList:
    """Pairs within ``cutoff``, reusing a ``cutoff + skin`` candidate list."""

    def __init__(self, cutoff: float, skin: float = DEFAULT_SKIN_A) -> None:
        if not cutoff > 0 or skin < 0:
            raise ValueError("need cutoff > 0 and skin >= 0")
        self.cutoff = float(cutoff)
        self.skin = float(skin)
        self.rebuilds = 0
        self.calls = 0
        self._key = None
        self._ref = None
        self._candidates = None

    def _identity(self, atoms):
        return (
            len(atoms),
            atoms.numbers.tobytes(),
            tuple(bool(p) for p in atoms.pbc),
            np.asarray(atoms.cell.array, dtype=float).tobytes(),
        )

    def needs_rebuild(self, atoms) -> bool:
        if self.skin == 0.0:
            return True
        if self._candidates is None or self._identity(atoms) != self._key:
            return True
        moved = np.max(np.linalg.norm(atoms.positions - self._ref, axis=1)) if len(atoms) else 0.0
        return 2.0 * moved > self.skin

    def candidates(self, atoms):
        """``(i, j, S)`` within ``cutoff + skin`` around the positions of the last rebuild."""
        self.calls += 1
        if self.needs_rebuild(atoms):
            self._candidates = full_neighbour_list(atoms, self.cutoff + self.skin)
            self._key = self._identity(atoms)
            self._ref = atoms.positions.copy()
            self.rebuilds += 1
        return self._candidates

    def pairs(self, atoms):
        """``(i, j, d, D)`` of all ordered pairs within ``cutoff`` at the current positions."""
        i, j, s = self.candidates(atoms)
        vec = (
            atoms.positions[j] - atoms.positions[i] + s @ np.asarray(atoms.cell.array, dtype=float)
        )
        d = np.linalg.norm(vec, axis=1)
        keep = d < self.cutoff
        return i[keep], j[keep], d[keep], vec[keep]


__all__ = ["DEFAULT_SKIN_A", "SkinNeighbourList", "full_neighbour_list"]
