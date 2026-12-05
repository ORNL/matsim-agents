#!/usr/bin/env python3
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

"""Extract the PKA recoil matrices a material needs from the official pkas.zip.

Run on a login node (compute nodes have no internet). Example:
    PYTHONPATH=src python scripts/spectra_pka_fetch_data.py --dest $DATA --elements W,Fe,Cu
See docs/external/spectra-pka-data.md.
"""

from matsim_agents.backends.external.spectra_pka.data_fetch import main

if __name__ == "__main__":
    raise SystemExit(main())
