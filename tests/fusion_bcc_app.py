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

"""The fusion 1,024-site BCC example application, loaded for tests."""

from pathlib import Path

from matsim_agents.core.application import load_application

APP_DIR = Path(__file__).resolve().parents[1] / "examples" / "fusion_bcc_1024"
APP = load_application(APP_DIR / "application.yaml")
CAMPAIGN = APP.resolve(APP.workflow_config)
TARGET = APP.target
COMPOSITION = dict(TARGET.composition)
REPEATS = tuple(TARGET.supercell)
SITES = TARGET.expected_sites
HOST = APP.parameters["transmutation"]["host"]
PRODUCTS = tuple(APP.parameters["transmutation"]["products"])
RADIATION_SPECIES = tuple(APP.parameters["radiation_species"])
