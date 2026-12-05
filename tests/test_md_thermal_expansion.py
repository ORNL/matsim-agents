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

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from ase.calculators.emt import EMT

SPEC = importlib.util.spec_from_file_location(
    "md_te", Path(__file__).resolve().parents[1] / "scripts/diagnostics/md_thermal_expansion.py"
)
md_te = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(md_te)


def test_emt_copper_expands_and_series_fit_is_positive():
    rows = [
        md_te.mean_lattice_constant(
            EMT(), "Cu", "fcc", 3.59, t, cells=3, steps=600, bulk_modulus_GPa=140.0, dt_fs=5.0
        )
        for t in (300.0, 900.0)
    ]
    assert rows[1]["a_A"] > rows[0]["a_A"]
    alpha = md_te.alpha_from_series(rows)
    assert 5.0 < alpha < 60.0  # real Cu is 17e-6/K; EMT is a toy, only the sign and order matter


def test_compare_and_degenerate_series():
    assert md_te.compare(10.0, 11.0, 0.3)["passed"]
    assert not md_te.compare(20.0, 10.0, 0.3)["passed"]
    assert md_te.compare(10.0, None, 0.3)["judged"] is False
    with pytest.raises(ValueError):
        md_te.alpha_from_series([{"T_K": 300.0, "a_A": 3.0}])
