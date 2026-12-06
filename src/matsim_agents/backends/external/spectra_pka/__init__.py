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

"""Optional interface to an externally installed SPECTRA-PKA (GPL-3.0, Fortran).

MATSIM-AGENTS does not implement SPECTRA-PKA's nuclear physics. It provides an optional
interface to externally installed SPECTRA-PKA software. Importing this package never
requires SPECTRA-PKA; use ``availability.check_availability`` to find out whether it is
present.
"""
