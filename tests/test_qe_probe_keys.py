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

"""The published allow-list of pw.x keys a timing probe may change."""

from __future__ import annotations

import pytest

from matsim_agents.backends.dft.qe_probe import (
    PROBE_ALLOWED_KEYS,
    check_probe_keys,
    disallowed_probe_keys,
)

PHYSICS_KEYS = (
    "ecutwfc",
    "ecutrho",
    "K_POINTS",
    "smearing",
    "degauss",
    "input_dft",
    "nspin",
    "starting_magnetization",
    "mixing_beta",
    "mixing_ndim",
    "conv_thr",
    "nat",
    "calculation",
)


def test_allow_list_is_exactly_the_documented_keys():
    assert PROBE_ALLOWED_KEYS == ("electron_maxstep", "outdir", "disk_io")


def test_allow_list_holds_no_physics_key():
    assert not set(PHYSICS_KEYS) & set(PROBE_ALLOWED_KEYS)


def test_allowed_keys_pass_case_insensitively():
    check_probe_keys(["electron_maxstep", "OUTDIR", " disk_io "])
    assert disallowed_probe_keys(PROBE_ALLOWED_KEYS) == []


def test_other_keys_are_refused_by_name():
    assert disallowed_probe_keys(["electron_maxstep", "ecutwfc", "conv_thr", "ecutwfc"]) == [
        "conv_thr",
        "ecutwfc",
    ]
    with pytest.raises(ValueError, match="conv_thr, ecutwfc.*allowed keys: electron_maxstep"):
        check_probe_keys(["electron_maxstep", "ecutwfc", "conv_thr"])


def test_empty_probe_is_allowed():
    check_probe_keys([])
