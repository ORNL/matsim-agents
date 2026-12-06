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

"""Deterministic integer apportionment of a target composition onto a finite site count.

``AlloySpec`` takes exact integer counts. A target composition given as atomic fractions is
exact only on site counts where every ``fraction * n_sites`` is an integer; on other cells the
counts must be rounded, and the rounded cell is a *different composition*, not a finite-size
version of the target. ``apportion_composition`` makes that rounding deterministic and records
it, so smaller- and larger-cell tiers can be compared knowing which differences are
compositional.

Method: largest remainder (Hamilton). Each element first gets ``floor(fraction * n_sites)``
(raised to ``min_count`` if requested); the remaining sites go one each to the largest
fractional remainders. Ties break by larger target fraction, then by element symbol, so the
result never depends on dict order. Arithmetic is exact (``fractions.Fraction``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from pymatgen.core import Element

#: Tolerance on ``sum(fractions) - 1`` for float input; fractions are not renormalized silently.
FRACTION_SUM_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Apportionment:
    """Integer counts for one site count and how far they are from the target fractions."""

    n_sites: int
    target: Mapping[str, Fraction]
    counts: Mapping[str, int]
    min_count: int

    @property
    def exact(self) -> bool:
        """True when every count equals ``target * n_sites`` exactly."""
        return all(self.counts[s] == self.target[s] * self.n_sites for s in self.target)

    @property
    def fractions(self) -> dict[str, float]:
        """Actual atomic fractions of the apportioned cell."""
        return {s: self.counts[s] / self.n_sites for s in self.counts}

    @property
    def fraction_errors(self) -> dict[str, float]:
        """Actual minus target atomic fraction per element."""
        return {
            s: float(Fraction(self.counts[s], self.n_sites) - self.target[s]) for s in self.target
        }

    @property
    def max_abs_fraction_error(self) -> float:
        return max(abs(e) for e in self.fraction_errors.values())

    @property
    def dropped(self) -> tuple[str, ...]:
        """Elements with a nonzero target fraction but zero atoms in this cell."""
        return tuple(s for s in self.target if self.target[s] > 0 and self.counts[s] == 0)

    @property
    def exact_site_count(self) -> int:
        """Smallest site count on which the target composition is exact."""
        return math.lcm(*(f.denominator for f in self.target.values()))

    def metadata(self) -> dict[str, Any]:
        """JSON-ready finite-size/composition record for manifests."""
        return {
            "n_sites": self.n_sites,
            "method": "largest_remainder",
            "min_count": self.min_count,
            "target_fractions": {s: float(f) for s, f in self.target.items()},
            "counts": dict(self.counts),
            "actual_fractions": self.fractions,
            "fraction_errors": self.fraction_errors,
            "max_abs_fraction_error": self.max_abs_fraction_error,
            "exact": self.exact,
            "dropped_elements": list(self.dropped),
            "exact_site_count": self.exact_site_count,
        }


def _as_fraction(value: object) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"fraction must be finite, got {value!r}")
        # Shortest decimal representation: 0.09375 -> 3/32, 0.1 -> 1/10 (not the binary float).
        return Fraction(repr(value))
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError(f"fraction must be int, float, str or Fraction, got {type(value).__name__}")


def normalize_target(fractions: Mapping[str, object]) -> dict[str, Fraction]:
    """Validate symbols and fractions; return exact fractions summing to one, sorted by symbol.

    Zero fractions are dropped. Fractions must sum to one (within ``FRACTION_SUM_TOLERANCE``
    for float input); they are not rescaled.
    """
    target: dict[str, Fraction] = {}
    for symbol, value in fractions.items():
        try:
            Element(symbol)
        except ValueError as exc:
            raise ValueError(f"unknown element symbol: {symbol!r}") from exc
        f = _as_fraction(value)
        if f < 0:
            raise ValueError(f"fraction for {symbol} must be nonnegative, got {value!r}")
        if f > 0:
            target[symbol] = f
    if not target:
        raise ValueError("composition must contain at least one element")
    total = sum(target.values())
    if abs(float(total) - 1.0) > FRACTION_SUM_TOLERANCE:
        raise ValueError(f"fractions sum to {float(total)!r}, not 1")
    if total != 1:
        # Float input within tolerance: the residual goes on the largest fraction (ties: the
        # first symbol). That fraction is at least 1/len(target), so it stays positive; putting
        # the residual on a trace element could push it to zero or below.
        largest = min(target, key=lambda sym: (-target[sym], sym))
        target[largest] += 1 - total
        if target[largest] <= 0:
            raise ValueError(f"fractions sum to {float(total)!r}, not 1")
    return dict(sorted(target.items()))


def apportion_composition(
    fractions: Mapping[str, object], n_sites: int, *, min_count: int = 0
) -> Apportionment:
    """Integer counts summing to ``n_sites`` closest to ``fractions`` (largest remainder).

    ``min_count`` (default 0) guarantees at least that many atoms of every target element,
    e.g. 1 to keep every element present in a small cell; this moves the cell further from
    the target, and the error is recorded. Raises if ``n_sites`` cannot hold ``min_count`` of
    every element.
    """
    if isinstance(n_sites, bool) or not isinstance(n_sites, int) or n_sites <= 0:
        raise ValueError(f"n_sites must be a positive integer, got {n_sites!r}")
    if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 0:
        raise ValueError(f"min_count must be a nonnegative integer, got {min_count!r}")
    target = normalize_target(fractions)
    if min_count * len(target) > n_sites:
        raise ValueError(
            f"{n_sites} sites cannot hold {min_count} atom(s) of each of {len(target)} elements"
        )
    ideal = {s: f * n_sites for s, f in target.items()}
    counts = {s: max(math.floor(q), min_count) for s, q in ideal.items()}
    left = n_sites - sum(counts.values())
    # Rank by remainder above the current count; ties: larger target fraction, then symbol.
    order = sorted(target, key=lambda s: (-(ideal[s] - counts[s]), -target[s], s))
    if left >= 0:
        for s in order[:left]:
            counts[s] += 1
    else:  # min_count overshoot: take back from the most over-represented elements
        while left < 0:
            s = min(
                (s for s in target if counts[s] > min_count),
                key=lambda s: (ideal[s] - counts[s], -target[s], s),
            )
            counts[s] -= 1
            left += 1
    assert sum(counts.values()) == n_sites
    return Apportionment(
        n_sites=n_sites,
        target=MappingProxyType(target),
        counts=MappingProxyType(dict(sorted(counts.items()))),
        min_count=min_count,
    )
