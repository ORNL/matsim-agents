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

"""Collinear magnetic configurations: define, generate, parse, compare.

Where to start:

- ``config``: ``MagneticConfiguration``, the validated per-atom starting moments.
- ``generators``: FM, AFM, ferrimagnetic and random-collinear starting states.
- ``policies``: material-specific starting-state rules that pick generators.
- ``results``: parse QE magnetic output and classify converged moments.
- ``competition``: rank converged states of one structure by energy.
- ``consistency``: compare magnetic outcomes across codes or settings.
- ``defects``: moments on defect cells and along migration paths.

Results are evaluated starting states, never a claim of the global magnetic ground state.
"""

from matsim_agents.science.magnetism.advanced import DLMEnsembleRequest, SpinSpiralRequest
from matsim_agents.science.magnetism.config import (
    MAGNETIC_MODES,
    UNSUPPORTED_MAGNETISM,
    MagneticConfiguration,
    MagneticMode,
    QualificationStatus,
    qe_polarization_from_moment,
    reject_unsupported,
)

__all__ = [
    "MAGNETIC_MODES",
    "UNSUPPORTED_MAGNETISM",
    "MagneticConfiguration",
    "MagneticMode",
    "QualificationStatus",
    "DLMEnsembleRequest",
    "SpinSpiralRequest",
    "qe_polarization_from_moment",
    "reject_unsupported",
]
