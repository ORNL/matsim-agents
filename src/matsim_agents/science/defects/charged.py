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

"""Conservative charged-point-defect electrostatic evidence and corrections.

The neutral-formation term is unchanged. Charged formation energies add
``q * (VBM + epsilon_F)`` plus Freysoldt potential alignment and an isotropic
Makov-Payne image-charge term. Values use signed eV corrections and a dielectric
constant relative to vacuum.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

COULOMB_CONSTANT_EV_A = 14.399645478425668


def freysoldt_potential_alignment_from_profiles(
    host_potential_profile_eV: Sequence[float],
    defect_potential_profile_eV: Sequence[float],
    bulk_grid_indices: Sequence[int],
) -> float:
    """Host-minus-defect mean electrostatic-potential alignment in a bulk region."""
    host = tuple(float(value) for value in host_potential_profile_eV)
    defect = tuple(float(value) for value in defect_potential_profile_eV)
    if len(host) != len(defect):
        raise ValueError("host and defect potential profiles must have matching grid coverage")
    if not host:
        raise ValueError("potential profiles must not be empty")
    indices = tuple(int(index) for index in bulk_grid_indices)
    if not indices:
        raise ValueError("bulk_grid_indices must identify at least one bulk-grid point")
    if len(set(indices)) != len(indices):
        raise ValueError("bulk_grid_indices must be distinct")
    if any(index < 0 or index >= len(host) for index in indices):
        raise ValueError("bulk_grid_indices fall outside the potential profile")
    if any(not math.isfinite(value) for value in (*host, *defect)):
        raise ValueError("potential profiles must contain finite values")
    alignment = sum(host[index] - defect[index] for index in indices) / len(indices)
    if not math.isfinite(alignment):
        raise ValueError("potential alignment must be finite")
    return float(alignment)


class ChargedDefectEvidence(BaseModel):
    """Method-matched evidence required to evaluate one charged defect state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    charge: StrictInt
    method_id: str = Field(min_length=1)
    valence_band_max_eV: float = Field(allow_inf_nan=False)
    conduction_band_min_eV: float = Field(allow_inf_nan=False)
    fermi_level_from_vbm_eV: float = Field(ge=0.0, allow_inf_nan=False)
    dielectric_constant: float = Field(gt=0.0, allow_inf_nan=False)
    supercell_volume_A3: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    supercell_length_A: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    madelung_constant: float = Field(default=2.837297, ge=0.0, allow_inf_nan=False)
    potential_alignment_eV: float = Field(default=0.0, allow_inf_nan=False)
    quadrupole_correction_eV: float = Field(default=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_geometry_and_band_edges(self) -> ChargedDefectEvidence:
        if self.charge == 0:
            raise ValueError("charged_evidence requires charge != 0")
        if not math.isfinite(self.valence_band_max_eV):
            raise ValueError("valence_band_max_eV must be finite")
        if not math.isfinite(self.conduction_band_min_eV):
            raise ValueError("conduction_band_min_eV must be finite")
        gap = self.conduction_band_min_eV - self.valence_band_max_eV
        if gap <= 0:
            raise ValueError("conduction_band_min_eV must exceed valence_band_max_eV")
        if self.fermi_level_from_vbm_eV > gap:
            raise ValueError("fermi_level_from_vbm_eV must lie inside the band gap")
        if self.supercell_volume_A3 is None and self.supercell_length_A is None:
            raise ValueError("supercell_volume_A3 or supercell_length_A is required")
        if self.supercell_volume_A3 is not None and self.supercell_length_A is not None:
            volume_length = self.supercell_length_A**3
            if not math.isclose(
                volume_length,
                self.supercell_volume_A3,
                rel_tol=1e-5,
                abs_tol=1e-8,
            ):
                raise ValueError("supercell_volume_A3 and supercell_length_A disagree")
        return self

    @property
    def supercell_length_resolved_A(self) -> float:
        if self.supercell_length_A is not None:
            return self.supercell_length_A
        assert self.supercell_volume_A3 is not None
        return self.supercell_volume_A3 ** (1.0 / 3.0)

    def makov_payne_correction_eV(self) -> float:
        """Signed isotropic first-order Makov-Payne image correction added to formation energy."""
        length = self.supercell_length_resolved_A
        image = (
            self.charge**2
            * self.madelung_constant
            * COULOMB_CONSTANT_EV_A
            / (2.0 * self.dielectric_constant * length)
        )
        return image + self.quadrupole_correction_eV

    def freysoldt_potential_alignment_correction_eV(self) -> float:
        """Signed potential-alignment term; ``potential_alignment_eV`` is host-minus-defect."""
        return -self.charge * self.potential_alignment_eV

    def formation_correction_eV(self) -> float:
        """Charge term plus Fermi-level, potential-alignment and image corrections."""
        fermi = self.valence_band_max_eV + self.fermi_level_from_vbm_eV
        return (
            self.charge * fermi
            + self.freysoldt_potential_alignment_correction_eV()
            + self.makov_payne_correction_eV()
        )

    @classmethod
    def from_potential_profiles(
        cls,
        *,
        charge: int,
        method_id: str,
        valence_band_max_eV: float,
        conduction_band_min_eV: float,
        fermi_level_from_vbm_eV: float,
        dielectric_constant: float,
        host_potential_profile_eV: Sequence[float],
        defect_potential_profile_eV: Sequence[float],
        bulk_grid_indices: Sequence[int],
        supercell_volume_A3: float | None = None,
        supercell_length_A: float | None = None,
        madelung_constant: float = 2.837297,
        quadrupole_correction_eV: float = 0.0,
    ) -> ChargedDefectEvidence:
        """Construct charged evidence and derive Freysoldt alignment from planar profiles."""
        alignment = freysoldt_potential_alignment_from_profiles(
            host_potential_profile_eV,
            defect_potential_profile_eV,
            bulk_grid_indices,
        )
        return cls(
            charge=charge,
            method_id=method_id,
            valence_band_max_eV=valence_band_max_eV,
            conduction_band_min_eV=conduction_band_min_eV,
            fermi_level_from_vbm_eV=fermi_level_from_vbm_eV,
            dielectric_constant=dielectric_constant,
            supercell_volume_A3=supercell_volume_A3,
            supercell_length_A=supercell_length_A,
            madelung_constant=madelung_constant,
            potential_alignment_eV=alignment,
            quadrupole_correction_eV=quadrupole_correction_eV,
        )


__all__ = [
    "ChargedDefectEvidence",
    "COULOMB_CONSTANT_EV_A",
    "freysoldt_potential_alignment_from_profiles",
]
