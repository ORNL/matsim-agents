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

"""Relaxation on an energy with a kink at its minimum (a ReLU-like model)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from matsim_agents.workflows.materials_properties.calculators import ModelCalls
from matsim_agents.workflows.materials_properties.config import RelaxSettings

CENTRE = np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]])


class KinkedWell(Calculator):
    """E = sum |x - c| + 0.5 |x - c|^2: the minimum is a cusp, |F| >= 1 eV/A next to it."""

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = atoms.positions - CENTRE
        self.results = {
            "energy": float(np.abs(d).sum() + 0.5 * (d**2).sum()),
            "forces": -(np.sign(d) + d),
        }


def _start():
    return Atoms("W2", positions=CENTRE + [[0.3, -0.2, 0.1], [-0.1, 0.25, 0.2]], cell=[8] * 3)


def test_fmax_is_never_met_on_a_cusp():
    calls = ModelCalls(KinkedWell, RelaxSettings(fmax_eV_A=0.01, max_steps=300, optimizer="FIRE"))
    _, _, ok = calls.relax(_start())
    assert not ok and calls.plateau_relaxations == 0


def test_energy_plateau_accepts_the_cusp_and_is_counted():
    settings = RelaxSettings(
        fmax_eV_A=0.01,
        max_steps=300,
        optimizer="FIRE",
        energy_plateau_meV_atom=5.0,
        plateau_window=20,
    )
    calls = ModelCalls(KinkedWell, settings)
    out, energy, ok = calls.relax(_start())
    assert ok
    assert calls.counts()["plateau_relaxations"] == 1
    assert energy == pytest.approx(0.0, abs=0.01)
    np.testing.assert_allclose(out.positions, CENTRE, atol=0.01)
