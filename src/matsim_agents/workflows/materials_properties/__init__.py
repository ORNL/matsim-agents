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

"""MLIP materials-properties workflow: lattice, phonons/QHA, extended defects, alloy MC, diffusion.

Split by stage: ``config`` (YAML schema), ``calculators`` (one shared model behind the
science callables), ``equilibrium``, ``phonon_stage``, ``defect_stage``, ``alloy_stage``,
``diffusion_stage`` and ``runner`` (ordering, resume and output files).
"""

from matsim_agents.workflows.materials_properties.config import (
    MaterialsPropertiesConfig,
    load_materials_properties_config,
)
from matsim_agents.workflows.materials_properties.runner import plan_properties, run_properties

__all__ = [
    "MaterialsPropertiesConfig",
    "load_materials_properties_config",
    "plan_properties",
    "run_properties",
]
