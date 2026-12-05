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

"""Finite-size extrapolation contracts for neutral point-defect energies."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FiniteSizeExtrapolation(BaseModel):
    """Linear ``E(L) = E_inf + A / L`` extrapolation over supercells."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    supercell_lengths_A: tuple[float, ...] = Field(min_length=2)
    formation_energies_eV: tuple[float, ...] = Field(min_length=2)
    corrected_formation_energy_eV: float = Field(allow_inf_nan=False)
    slope_eV_A: float = Field(allow_inf_nan=False)
    rms_residual_eV: float = Field(ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate(self) -> FiniteSizeExtrapolation:
        if len(self.supercell_lengths_A) != len(self.formation_energies_eV):
            raise ValueError("supercell lengths and formation energies must have matching coverage")
        if len(set(self.supercell_lengths_A)) != len(self.supercell_lengths_A):
            raise ValueError("supercell lengths must be distinct")
        if any(not math.isfinite(value) or value <= 0 for value in self.supercell_lengths_A):
            raise ValueError("supercell lengths must be finite and positive")
        if any(not math.isfinite(value) for value in self.formation_energies_eV):
            raise ValueError("formation energies must be finite")
        intercept, slope, rms = self._fit_statistics(
            self.supercell_lengths_A,
            self.formation_energies_eV,
        )
        supplied = (
            self.corrected_formation_energy_eV,
            self.slope_eV_A,
            self.rms_residual_eV,
        )
        expected = (intercept, slope, rms)
        if any(
            not math.isclose(actual, calculated, rel_tol=1e-8, abs_tol=1e-10)
            for actual, calculated in zip(supplied, expected, strict=True)
        ):
            raise ValueError("extrapolation statistics do not match the supplied samples")
        return self

    @staticmethod
    def _fit_statistics(
        supercell_lengths_A: tuple[float, ...],
        formation_energies_eV: tuple[float, ...],
    ) -> tuple[float, float, float]:
        inverse_length = np.asarray([1.0 / length for length in supercell_lengths_A], dtype=float)
        values = np.asarray(formation_energies_eV, dtype=float)
        design = np.column_stack((inverse_length, np.ones(len(supercell_lengths_A))))
        slope, intercept = np.linalg.lstsq(design, values, rcond=None)[0]
        fitted = slope * inverse_length + intercept
        rms = float(np.sqrt(np.mean((values - fitted) ** 2)))
        return float(intercept), float(slope), rms

    @classmethod
    def fit(
        cls,
        supercell_lengths_A: tuple[float, ...] | list[float],
        formation_energies_eV: tuple[float, ...] | list[float],
    ) -> FiniteSizeExtrapolation:
        """Fit ``E(L)`` against ``1/L`` and return the infinite-length intercept."""
        lengths = tuple(float(value) for value in supercell_lengths_A)
        energies = tuple(float(value) for value in formation_energies_eV)
        if len(lengths) != len(energies):
            raise ValueError("supercell lengths and formation energies must have matching coverage")
        if len(lengths) < 2:
            raise ValueError("at least two supercell sizes are required")
        if any(not math.isfinite(value) or value <= 0 for value in lengths):
            raise ValueError("supercell lengths must be finite and positive")
        if len(set(lengths)) != len(lengths):
            raise ValueError("supercell lengths must be distinct")
        if any(not math.isfinite(value) for value in energies):
            raise ValueError("formation energies must be finite")

        intercept, slope, rms = cls._fit_statistics(lengths, energies)
        return cls(
            supercell_lengths_A=lengths,
            formation_energies_eV=energies,
            corrected_formation_energy_eV=intercept,
            slope_eV_A=slope,
            rms_residual_eV=rms,
        )


__all__ = ["FiniteSizeExtrapolation"]
