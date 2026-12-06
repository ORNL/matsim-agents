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

"""Energy-reference labels shared by datasets and MLIP backends."""

from __future__ import annotations

FORMATION_ENERGY_REFERENCE = "dft:declared_elemental_formation_energy"
# HydraGNN OMat24 pretraining label: the VASP total energy minus a per-element linear fit,
# ``E_VASP - sum_i c_{Z_i}``, with the coefficients stored in the ADIOS dataset.
HYDRAGNN_PRETRAINING_LABEL = "hydragnn:omat24_linear_fit_label"


def native_total_energy(backend: str) -> str:
    """The ``energy_reference`` of raw DFT total energies from ``backend``."""
    return f"{backend}:native_total_energy"


__all__ = ["FORMATION_ENERGY_REFERENCE", "HYDRAGNN_PRETRAINING_LABEL", "native_total_energy"]
