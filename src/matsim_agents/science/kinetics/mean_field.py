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

"""Mean-field (rate-theory) association between evolving cluster populations.

Populations are cluster counts ``N`` in a stated volume ``V``. A bimolecular reaction
``a + b -> p`` fires at

* ``R = k_ab N_a N_b / V`` for ``a != b``, consuming one ``a`` and one ``b``;
* ``R = k_aa N_a^2 / (2 V)`` for ``a == b``, consuming two ``a``.

``k`` is in m^3/s. It is either a tabulated coefficient at the network temperature or the
diffusion-limited (Smoluchowski) value ``k_ab = 4 pi r_ab (D_a + D_b)``, where the capture
radius ``r_ab`` comes with its own evidence and each diffusivity ``D`` comes from a per-state
:class:`Mobility` record. There is no default capture radius, diffusivity or prefactor; a
diffusion-limited reaction whose reactants have no mobility record cannot be evaluated.

Mean-field rates assume well-mixed, spatially uncorrelated populations. They do not describe
correlated recombination inside one cascade, spatial gradients or surfaces; those remain
model-form error of this description.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from matsim_agents.science.kinetics.rates import KB_EV_PER_K

RateQualification = Literal["synthetic", "exploratory", "qualified"]


class MeanFieldError(ValueError):
    """A mean-field rate cannot be evaluated from the supplied evidence."""


class Mobility(BaseModel):
    """Diffusivity of one cluster state: a table value or ``D0 exp(-Em / kT)``."""

    model_config = ConfigDict(frozen=True)

    state_key: str = Field(min_length=1)
    evidence_ref: str = Field(min_length=1)
    qualification: RateQualification
    diffusivity_m2_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    table_temperature_K: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    migration_barrier_eV: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    prefactor_m2_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @property
    def barrier_based(self) -> bool:
        return self.migration_barrier_eV is not None

    @model_validator(mode="after")
    def _one_basis(self) -> Mobility:
        table = self.diffusivity_m2_s is not None
        barrier = self.migration_barrier_eV is not None
        if table == barrier:
            raise ValueError("give either a table diffusivity or a migration barrier, not both")
        if table and self.table_temperature_K is None:
            raise ValueError("a table diffusivity needs the temperature it was tabulated at")
        if barrier and self.prefactor_m2_s is None:
            raise ValueError("a migration barrier needs an explicit diffusion prefactor")
        return self

    def diffusivity(
        self, temperature_K: float, barrier_shift_eV: float = 0.0, log10_scale: float = 0.0
    ) -> float:
        """D in m^2/s. A table value does not change with ``temperature_K``."""
        scale = 10.0**log10_scale
        if self.diffusivity_m2_s is not None:
            return self.diffusivity_m2_s * scale
        assert self.prefactor_m2_s is not None and self.migration_barrier_eV is not None
        barrier = max(0.0, self.migration_barrier_eV + barrier_shift_eV)
        return self.prefactor_m2_s * scale * math.exp(-barrier / (KB_EV_PER_K * temperature_K))


class BimolecularReaction(BaseModel):
    """``a + b -> product`` (``product_key=None``: nothing remains, e.g. recombination)."""

    model_config = ConfigDict(frozen=True)

    mechanism: str = Field(min_length=1)
    reactant_keys: tuple[str, str]
    product_key: str | None = None
    evidence_ref: str = Field(min_length=1)
    qualification: RateQualification
    capture_radius_m: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    rate_coefficient_m3_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    table_temperature_K: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @field_validator("reactant_keys")
    @classmethod
    def _sorted(cls, value: tuple[str, str]) -> tuple[str, str]:
        if not all(value):
            raise ValueError("reactant keys must be nonempty")
        return tuple(sorted(value))  # type: ignore[return-value]

    @model_validator(mode="after")
    def _one_basis(self) -> BimolecularReaction:
        radius = self.capture_radius_m is not None
        table = self.rate_coefficient_m3_s is not None
        if radius == table:
            raise ValueError("give either a capture radius or a table rate coefficient")
        if table and self.table_temperature_K is None:
            raise ValueError("a table rate coefficient needs its tabulation temperature")
        return self

    @property
    def identical(self) -> bool:
        return self.reactant_keys[0] == self.reactant_keys[1]

    @property
    def diffusion_limited(self) -> bool:
        return self.capture_radius_m is not None

    @property
    def reaction_id(self) -> str:
        a, b = self.reactant_keys
        return f"{self.mechanism}:{a}+{b}->{self.product_key or 'none'}"


def diffusion_limited_coefficient(radius_m: float, d_a: float, d_b: float) -> float:
    """Smoluchowski ``4 pi r (D_a + D_b)`` in m^3/s."""
    if radius_m <= 0 or d_a < 0 or d_b < 0:
        raise MeanFieldError("capture radius must be positive and diffusivities nonnegative")
    return 4.0 * math.pi * radius_m * (d_a + d_b)


__all__ = [
    "RateQualification",
    "BimolecularReaction",
    "MeanFieldError",
    "Mobility",
    "diffusion_limited_coefficient",
]
