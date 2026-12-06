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

"""Mean-field (rate-theory) sink strengths of a microstructure, in m^-2.

Internal sinks add: dislocations ``k^2 = Z rho``, dislocation loops ``k^2 = 2 pi r N Z``
(toroidal, dilute), cavities ``k^2 = 4 pi r N`` (dilute, no overlap correction). Boundaries
that enclose the internal sinks do not add simply; they are solved exactly for a defect
diffusing among the internal sinks with uniform generation:

* spherical grain of radius R: ``k_tot^2 = k^2 / (1 - 3 (x coth x - 1) / x^2)``, ``x = k R``;
  it tends to ``15 / R^2`` with no internal sinks and to ``k^2 + 3 k / R`` with strong ones;
* foil of thickness t with two free surfaces: ``k_tot^2 = k^2 / (1 - tanh(x) / x)``,
  ``x = k t / 2``; it tends to ``12 / t^2`` with no internal sinks.

The capture-efficiency bias Z (interstitials greater than vacancies) is an input. It is
material- and model-specific and is not defaulted. A sink rate is ``D k^2`` per defect.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.science.kinetics.cluster_dynamics import SinkTerm

SINK_LIMITATION = (
    "Mean-field sink strengths: dilute, randomly distributed sinks, no spatial correlation, "
    "no elastic interaction beyond the supplied bias factors."
)


class InternalSinks(BaseModel):
    """Microstructure in SI units; a sink type is absent when its density is zero."""

    model_config = ConfigDict(frozen=True)

    dislocation_density_m2: float = Field(0.0, ge=0, allow_inf_nan=False)
    dislocation_bias: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    loop_radius_m: float = Field(0.0, ge=0, allow_inf_nan=False)
    loop_density_m3: float = Field(0.0, ge=0, allow_inf_nan=False)
    loop_bias: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    cavity_radius_m: float = Field(0.0, ge=0, allow_inf_nan=False)
    cavity_density_m3: float = Field(0.0, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _require_active_sink_biases(self) -> InternalSinks:
        if self.dislocation_density_m2 > 0 and self.dislocation_bias is None:
            raise ValueError("dislocation_bias is required when dislocation sinks are present")
        if self.loop_density_m3 > 0 and self.loop_bias is None:
            raise ValueError("loop_bias is required when loop sinks are present")
        return self


class SinkBreakdown(BaseModel):
    dislocations_m2: float
    loops_m2: float
    cavities_m2: float
    internal_m2: float
    boundary_m2: float
    total_m2: float
    boundary: str | None
    limitations: list[str] = Field(default_factory=lambda: [SINK_LIMITATION])


def internal_sink_strengths(sinks: InternalSinks) -> tuple[float, float, float]:
    """``(dislocations, loops, cavities)`` sink strengths in m^-2."""
    disl = (sinks.dislocation_bias or 0.0) * sinks.dislocation_density_m2
    loops = 2 * math.pi * sinks.loop_radius_m * sinks.loop_density_m3 * (sinks.loop_bias or 0.0)
    cav = 4 * math.pi * sinks.cavity_radius_m * sinks.cavity_density_m3
    return disl, loops, cav


def _x_coth_x_minus_1(x: float) -> float:
    if x < 1e-3:
        return x * x / 3 - x**4 / 45
    return x / math.tanh(x) - 1


def grain_total_sink_strength(internal_m2: float, grain_radius_m: float) -> float:
    """Exact total sink strength of a spherical grain with absorbing boundary (m^-2)."""
    if not (grain_radius_m > 0 and math.isfinite(grain_radius_m)):
        raise ValueError("grain radius must be positive and finite")
    if internal_m2 < 0:
        raise ValueError("internal sink strength must be nonnegative")
    if internal_m2 == 0:
        return 15.0 / grain_radius_m**2
    k = math.sqrt(internal_m2)
    x = k * grain_radius_m
    if x < 1e-2:  # series: k^2 / (x^2/15 - 2 x^4/315) = (15/R^2) / (1 - 2 x^2/21)
        return 15.0 / grain_radius_m**2 / (1 - 2 * x * x / 21)
    return internal_m2 / (1 - 3 * _x_coth_x_minus_1(x) / (x * x))


def foil_total_sink_strength(internal_m2: float, thickness_m: float) -> float:
    """Exact total sink strength of a foil with two absorbing free surfaces (m^-2)."""
    if not (thickness_m > 0 and math.isfinite(thickness_m)):
        raise ValueError("foil thickness must be positive and finite")
    if internal_m2 < 0:
        raise ValueError("internal sink strength must be nonnegative")
    half = thickness_m / 2
    if internal_m2 == 0:
        return 3.0 / half**2
    x = math.sqrt(internal_m2) * half
    if x < 1e-2:  # 1 - tanh(x)/x = x^2/3 - 2 x^4/15
        return 3.0 / half**2 / (1 - 2 * x * x / 5)
    return internal_m2 / (1 - math.tanh(x) / x)


def sink_strengths(
    sinks: InternalSinks,
    *,
    grain_radius_m: float | None = None,
    foil_thickness_m: float | None = None,
) -> SinkBreakdown:
    """Internal sinks plus at most one enclosing boundary (grain or foil)."""
    if grain_radius_m is not None and foil_thickness_m is not None:
        raise ValueError("give a grain radius or a foil thickness, not both")
    disl, loops, cav = internal_sink_strengths(sinks)
    internal = disl + loops + cav
    if grain_radius_m is not None:
        total, boundary = grain_total_sink_strength(internal, grain_radius_m), "grain_boundary"
    elif foil_thickness_m is not None:
        total, boundary = foil_total_sink_strength(internal, foil_thickness_m), "free_surface"
    else:
        total, boundary = internal, None
    return SinkBreakdown(
        dislocations_m2=disl,
        loops_m2=loops,
        cavities_m2=cav,
        internal_m2=internal,
        boundary_m2=total - internal,
        total_m2=total,
        boundary=boundary,
    )


def sink_rate_per_s(diffusivity_m2_s: float, sink_strength_m2: float) -> float:
    """First-order loss rate ``D k^2`` of one mobile defect."""
    if diffusivity_m2_s < 0 or sink_strength_m2 < 0:
        raise ValueError("diffusivity and sink strength must be nonnegative")
    return diffusivity_m2_s * sink_strength_m2


def sink_terms(
    state_key: str,
    diffusivity_m2_s: float,
    breakdown: SinkBreakdown,
    *,
    basis: str,
) -> list[SinkTerm]:
    """One cluster-dynamics ``SinkTerm`` per nonzero sink type (rates ``D k_i^2``)."""
    parts = {
        "dislocations": breakdown.dislocations_m2,
        "loops": breakdown.loops_m2,
        "cavities": breakdown.cavities_m2,
    }
    if breakdown.boundary is not None:
        parts[breakdown.boundary] = breakdown.boundary_m2
    return [
        SinkTerm(
            state_key=state_key,
            rate_per_s=sink_rate_per_s(diffusivity_m2_s, k2),
            sink=name,
            basis=f"{basis}; D k^2 with k^2 = {k2:.4g} m^-2 (mean-field)",
        )
        for name, k2 in parts.items()
        if k2 > 0 and diffusivity_m2_s > 0
    ]


__all__ = [
    "SINK_LIMITATION",
    "InternalSinks",
    "SinkBreakdown",
    "foil_total_sink_strength",
    "grain_total_sink_strength",
    "internal_sink_strengths",
    "sink_rate_per_s",
    "sink_strengths",
    "sink_terms",
]
