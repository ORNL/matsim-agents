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

"""Retention counts per recipe, worst-case ranking, phase-order validation and repeat checks.

One independent arrangement is one observation, however many frames it has. Outcomes are
``retained``, ``transformed``, ``unresolved`` (diagnostics disagree) or ``failed`` (numerical).
``rank_recipes`` reports a lead only if it survives the worst case: every unresolved case of the
leader counted as transformed and every unresolved case of the runner-up counted as retained.
Failed runs are excluded from the denominator and listed, never counted as transformations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from matsim_agents.core.stats import wilson_interval

Outcome = Literal["retained", "transformed", "unresolved", "failed"]


class RetentionRecord(BaseModel):
    recipe: str
    planned: int
    retained: int
    transformed: int
    unresolved: int
    failed: int
    interval: tuple[float, float]
    bounds: tuple[float, float]

    @property
    def classified(self) -> int:
        return self.retained + self.transformed + self.unresolved


def retention_record(
    recipe: str, outcomes: Sequence[Outcome], planned: int | None = None
) -> RetentionRecord:
    counts = {
        k: sum(o == k for o in outcomes)
        for k in ("retained", "transformed", "unresolved", "failed")
    }
    n = counts["retained"] + counts["transformed"] + counts["unresolved"]
    lo = counts["retained"] / n if n else 0.0
    hi = (counts["retained"] + counts["unresolved"]) / n if n else 1.0
    return RetentionRecord(
        recipe=recipe,
        planned=planned if planned is not None else len(outcomes),
        interval=wilson_interval(counts["retained"], n),
        bounds=(lo, hi),
        **counts,
    )


class Ranking(BaseModel):
    records: list[RetentionRecord]
    leader: str | None
    decision: Literal["lead", "tie", "resolve_unresolved", "insufficient"]
    reasons: list[str] = Field(default_factory=list)


def rank_recipes(records: Sequence[RetentionRecord], *, min_classified: int = 3) -> Ranking:
    recs = sorted(records, key=lambda r: (r.bounds[0] + r.bounds[1]) / 2, reverse=True)
    reasons = [
        f"{r.recipe}: {r.failed} failed run(s) excluded; investigate before ranking"
        for r in recs
        if r.failed
    ]
    if len(recs) < 2 or any(r.classified < min_classified for r in recs):
        reasons.append(f"every recipe needs at least {min_classified} classified arrangements")
        return Ranking(records=recs, leader=None, decision="insufficient", reasons=reasons)
    best, second = recs[0], recs[1]
    nominal = sum(best.bounds) / 2 - sum(second.bounds) / 2
    worst = best.bounds[0] - second.bounds[1]
    if worst > 0:
        return Ranking(records=recs, leader=best.recipe, decision="lead", reasons=reasons)
    if nominal > 0 and (best.unresolved or second.unresolved):
        reasons.append(
            f"{best.recipe} leads nominally but the unresolved cases can erase the lead: "
            "resolve their phase assignment first"
        )
        return Ranking(records=recs, leader=None, decision="resolve_unresolved", reasons=reasons)
    reasons.append(f"{best.recipe} and {second.recipe} are tied on the sampled arrangements")
    return Ranking(records=recs, leader=None, decision="tie", reasons=reasons)


class PhasePair(BaseModel):
    """Energy gap ``E_a - E_b`` (meV/atom) of two phases at identical composition."""

    label: str
    model_gap_meV: float
    reference_gap_meV: float


class PhaseOrderReport(BaseModel):
    resolved: int
    ties: int
    correct: int
    fraction_correct: float | None
    force_rmse_eV_A: float | None
    passed: bool
    reasons: list[str]


def phase_order_validation(
    pairs: Sequence[PhasePair],
    *,
    resolution_meV: float,
    force_rmse_eV_A: float | None,
    min_resolved: int = 20,
    min_fraction_correct: float = 0.9,
    max_force_rmse_eV_A: float = 0.15,
) -> PhaseOrderReport:
    """Reference gaps within ``resolution_meV`` of zero are ties: excluded and counted."""
    resolved = [p for p in pairs if abs(p.reference_gap_meV) > resolution_meV]
    ties = len(pairs) - len(resolved)
    correct = sum((p.model_gap_meV > 0) == (p.reference_gap_meV > 0) for p in resolved)
    frac = correct / len(resolved) if resolved else None
    reasons = []
    if len(resolved) < min_resolved:
        reasons.append(f"{len(resolved)} resolved pairs, need {min_resolved}")
    if frac is not None and frac < min_fraction_correct:
        reasons.append(f"{correct}/{len(resolved)} correct order, need {min_fraction_correct:.0%}")
    if force_rmse_eV_A is None:
        reasons.append("force RMSE not supplied")
    elif force_rmse_eV_A > max_force_rmse_eV_A:
        reasons.append(f"force RMSE {force_rmse_eV_A:.3f} > {max_force_rmse_eV_A} eV/A")
    return PhaseOrderReport(
        resolved=len(resolved),
        ties=ties,
        correct=correct,
        fraction_correct=frac,
        force_rmse_eV_A=force_rmse_eV_A,
        passed=not reasons,
        reasons=reasons,
    )


def dft_gap_tolerance(gaps_by_setting: Sequence[Mapping[str, float]]) -> float:
    """Largest absolute change of any gap between the last two settings of a convergence series."""
    if len(gaps_by_setting) < 2:
        raise ValueError("need at least two settings")
    a, b = gaps_by_setting[-2], gaps_by_setting[-1]
    if set(a) != set(b):
        raise ValueError("both settings must report the same gaps")
    return max(abs(b[k] - a[k]) for k in a)


class RepeatReport(BaseModel):
    same_leader: bool
    max_gap_change_meV: float | None
    passed: bool
    reasons: list[str]


def repeat_check(
    first: Ranking,
    second: Ranking,
    mean_gaps_first: Mapping[str, float],
    mean_gaps_second: Mapping[str, float],
    *,
    tolerance_meV: float,
) -> RepeatReport:
    """Independent samples must give the same leader and mean gaps within ``tolerance_meV``."""
    reasons = []
    same = first.leader is not None and first.leader == second.leader
    if not same:
        reasons.append(f"leaders differ or are missing: {first.leader} vs {second.leader}")
    common = set(mean_gaps_first) & set(mean_gaps_second)
    if set(mean_gaps_first) != set(mean_gaps_second):
        reasons.append("the two samples report different gap keys")
    change = max((abs(mean_gaps_first[k] - mean_gaps_second[k]) for k in common), default=None)
    if change is not None and change > tolerance_meV:
        worst = max(common, key=lambda k: abs(mean_gaps_first[k] - mean_gaps_second[k]))
        reasons.append(f"{worst} changed by {change:.2f} meV/atom > {tolerance_meV}: sample more")
    return RepeatReport(
        same_leader=same, max_gap_change_meV=change, passed=not reasons, reasons=reasons
    )


__all__ = [
    "Outcome",
    "PhaseOrderReport",
    "PhasePair",
    "Ranking",
    "RepeatReport",
    "RetentionRecord",
    "dft_gap_tolerance",
    "phase_order_validation",
    "rank_recipes",
    "repeat_check",
    "retention_record",
]
