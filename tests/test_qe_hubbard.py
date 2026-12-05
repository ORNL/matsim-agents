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

"""Validation contracts for Quantum ESPRESSO Hubbard inputs."""

import pytest

from matsim_agents.backends.dft.qe_hubbard import validate_hubbard


def test_validate_hubbard_accepts_force_safe_projectors() -> None:
    for projector in ("atomic", "ortho-atomic"):
        validate_hubbard({"Fe": 3.0}, {"Fe": "3d"}, projector, ("Fe",))


def test_validate_hubbard_rejects_projectors_without_force_support() -> None:
    for projector in ("norm-atomic", "pseudo"):
        with pytest.raises(ValueError, match="hubbard_projector"):
            validate_hubbard({"Fe": 3.0}, {"Fe": "3d"}, projector, ("Fe",))
