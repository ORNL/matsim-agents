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

# ruff: noqa: E501
"""Generic EU-DEMO-class tokamak, one toroidal sector: parameters and layer stack (single source of truth).

Every number here is justified in docs/external/fusion-neutronics-model.md (with its verification
status). This is a literature-informed GENERIC model, not a design-basis one.
"""

from __future__ import annotations

import math

# --- plasma / machine (verified against Federici et al. 2019, see the document) -----------------
R0_M = 9.0  # "R0 ~ 9.0 m"
ASPECT = 3.1  # Table 1
A_M = R0_M / ASPECT  # 2.903 m
KAPPA = 1.69  # kappa_95 of the DEMO-1 column; used as the LCFS elongation (see the document)
DELTA = 0.33  # delta_95
FUSION_POWER_W = 2.0e9  # 2000 MW
N_TF_COILS = 16  # Table 3
SECTOR_DEG = 360.0 / N_TF_COILS  # 22.5 degrees, one TF-coil sector
DT_ENERGY_J = 17.6e6 * 1.602176634e-19  # D + T -> He4 (3.5 MeV) + n (14.1 MeV)
SOURCE_RATE_TOTAL_PER_S = FUSION_POWER_W / DT_ENERGY_J  # one neutron per fusion
SOURCE_RATE_SECTOR_PER_S = SOURCE_RATE_TOTAL_PER_S * SECTOR_DEG / 360.0

# --- radial build: (tag, thickness m), from the plasma outward; constant-thickness offsets -------
# Blanket total 0.87 m = mean of the inboard 0.755 m and outboard 0.982 m of Table 3 (verified).
# Everything else is an assumption flagged in the document.
LAYERS: list[tuple[str, float]] = [
    ("tungsten", 0.002),
    ("eurofer_first_wall", 0.025),
    ("hcpb_breeder_zone", 0.7515),
    ("eurofer_back_plate", 0.090),
    ("shield", 0.300),
    ("vacuum_vessel", 0.300),
]
BLANKET_TOTAL_M = sum(t for tag, t in LAYERS[:4])


def plasma_boundary(n: int = 120) -> list[tuple[float, float]]:
    """Closed D-shaped last closed flux surface in the (R, Z) plane (Miller-type parametrisation)."""
    pts = []
    for i in range(n):
        th = 2.0 * math.pi * i / n
        pts.append(
            (
                R0_M + A_M * math.cos(th + math.asin(DELTA) * math.sin(th)),
                KAPPA * A_M * math.sin(th),
            )
        )
    return pts
