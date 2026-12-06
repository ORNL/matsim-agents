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

"""Alloy elastic constants: random-cell construction and the cubic averages (EMT stand-in model)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from ase.calculators.emt import EMT

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "alloy_elastic", ROOT / "scripts" / "diagnostics" / "alloy_elastic.py"
)
ae = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ae)


def test_counts_are_parsed_strictly():
    assert ae.parse_counts("Cu:16,Ni:16") == {"Cu": 16, "Ni": 16}
    for bad in ("Cu", "Cu:0", "Cu:2,Cu:3", "Cu:x"):
        with pytest.raises(ValueError):
            ae.parse_counts(bad)


def test_cell_has_the_requested_composition_and_seed_changes_the_arrangement():
    counts = {"Cu": 16, "Ni": 16}
    first = ae.build_alloy("fcc", 3.55, 2, counts, seed=0)
    again = ae.build_alloy("fcc", 3.55, 2, counts, seed=0)
    other = ae.build_alloy("fcc", 3.55, 2, counts, seed=1)
    assert sorted(first.get_chemical_symbols()).count("Cu") == 16
    assert first.get_chemical_symbols() == again.get_chemical_symbols()
    assert first.get_chemical_symbols() != other.get_chemical_symbols()
    with pytest.raises(ValueError, match="sum"):
        ae.build_alloy("fcc", 3.55, 2, {"Cu": 16, "Ni": 8}, seed=0)


def test_cuni_alloy_stiffness_is_physical_and_converged():
    result = ae.alloy_elastic(
        EMT(), lattice="fcc", a=3.55, cells=2, counts={"Cu": 16, "Ni": 16}, seeds=[0, 1]
    )
    assert result["converged"] and result["mechanically_stable"]
    assert result["c11_GPa"] > result["c12_GPa"] > 0
    assert 50 < result["c44_GPa"] < 200  # Cu ~75 and Ni ~125 GPa
    assert result["c44_std_GPa"] is not None
    assert len(result["runs"]) == 2
