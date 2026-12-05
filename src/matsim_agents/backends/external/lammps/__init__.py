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

"""Optional interface to an externally installed LAMMPS executable.

MATSIM-AGENTS does not bundle, build, or download LAMMPS or any interatomic potential. The
user supplies the executable (``LAMMPS_EXECUTABLE`` or ``lmp`` on ``PATH``) and the explicit
``pair_style``/``pair_coeff`` lines. A successful process is not a validated result.
"""
