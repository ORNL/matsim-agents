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

"""Vibrational modes and harmonic / quasi-harmonic thermodynamics.

Frozen-phonon finite differences on a supercell (``force_constants``), mode analysis and
dynamical stability (``modes``), harmonic thermodynamic functions (``thermo``), the
quasi-harmonic approximation (``qha``), and the bridge from minimum and saddle modes to
harmonic transition-state theory (``transition``). Forces are injected, so the same code
serves DFT and MLIP backends.
"""
