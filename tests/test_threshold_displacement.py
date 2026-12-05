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

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "threshold_displacement", ROOT / "scripts/cascade/threshold_displacement.py"
)
td = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td)


def _cell():
    return bulk("Cu", "fcc", a=3.61, cubic=True).repeat((4, 4, 4))


def test_wigner_seitz_counts():
    a = _cell()
    ref = a.get_positions()
    assert td.count_frenkel_pairs(ref, a.cell, a.pbc, ref + 0.1) == 0
    moved = ref.copy()
    moved[0] = moved[1] + np.array(
        [1.8, 0.0, 0.0]
    )  # on top of atom 1's octahedral neighbourhood: site 0 empties
    assert td.count_frenkel_pairs(ref, a.cell, a.pbc, moved) == 1


def test_low_energy_pka_leaves_no_defect_and_high_energy_does():
    a = _cell()
    kw = dict(steps=400, dt_fs=0.5)
    assert td.surviving_pairs(EMT(), a, 0, (1, 0, 0), 2.0, **kw) == 0
    assert td.surviving_pairs(EMT(), a, 0, (1, 0, 0), 30.0, **kw) >= 1


def test_threshold_search_is_monotone_grid_minimum():
    a = _cell()
    ed = td.displacement_threshold(
        EMT(), a, (1, 0, 0), [5.0, 30.0], 1, steps=400, dt_fs=0.5, rng=np.random.default_rng(0)
    )
    assert ed == 30.0
