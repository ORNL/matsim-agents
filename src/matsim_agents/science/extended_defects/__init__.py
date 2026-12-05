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

"""Extended defects: surfaces, stacking faults, prismatic dislocation loops, grain boundaries.

Structure builders and energy definitions are backend-free; energies and relaxations are
injected callables, as in :mod:`matsim_agents.science.properties.elasticity`. ``sinks`` turns
microstructure (dislocation density, loops, cavities, grain size, foil thickness) into
mean-field sink strengths for :mod:`matsim_agents.science.kinetics.cluster_dynamics`.
"""
