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

"""Extensivity gate in a magnetic state: every cell carries the requested per-site moments."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.neighborlist import neighbor_list

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "hydragnn_extensivity_gate_magnetic", ROOT / "scripts/diagnostics/hydragnn_extensivity_gate.py"
)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

A_CR = 2.885


class Heisenberg(Calculator):
    """E = J * sum over nearest-neighbour pairs of m_i m_j, from initial_magmoms; zero forces.

    Constant per atom only if every cell holds the same moment pattern (no tiling defect).
    Records each structure's moments.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self):
        super().__init__()
        self.seen = []

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        m = atoms.get_initial_magnetic_moments()
        self.seen.append(m.copy())
        i, j = neighbor_list("ij", atoms, 2.7)  # bcc Cr: 1st shell 2.50 A, 2nd 2.885 A
        self.results = {
            "energy": 0.5 * float(np.sum(m[i] * m[j])),
            "forces": np.zeros((len(atoms), 3)),
        }


def test_afm_cells_are_balanced_and_antiparallel_on_every_supercell():
    calc = Heisenberg()
    res = gate._lattice_series(calc, "Cr", "bcc", A_CR, ("afm", 0.8))
    sizes = [r["natoms"] for r in res["cells"]]
    assert sizes == [2 * n**3 for n in gate.REPEATS]  # no primitive one-atom cell
    for m in calc.seen:
        assert np.allclose(np.abs(m), 0.8)
        assert m.sum() == pytest.approx(0.0)
    assert all(r["total_initial_moment_muB"] == pytest.approx(0.0) for r in res["cells"])
    # 8 antiparallel nearest neighbours per site: E/atom = -4 M^2 on every cell, so no spread.
    assert res["cells"][0]["energy_per_atom"] == pytest.approx(-4 * 0.8**2)
    assert res["energy_per_atom_spread"] == pytest.approx(0.0, abs=1e-12)


def test_fm_keeps_the_primitive_cell_and_sets_every_site():
    calc = Heisenberg()
    res = gate._lattice_series(calc, "Cr", "bcc", A_CR, ("fm", 1.5))
    assert res["cells"][0]["natoms"] == 1
    assert all(np.allclose(m, 1.5) for m in calc.seen)
    assert res["energy_per_atom_spread"] == pytest.approx(0.0, abs=1e-12)


def test_nm_sets_explicit_zeros_and_no_state_sets_nothing():
    calc = Heisenberg()
    gate._lattice_series(calc, "Cr", "bcc", A_CR, ("nm", 0.0))
    assert all(np.allclose(m, 0.0) for m in calc.seen)

    seen = []

    class NoMoments(Heisenberg):
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            seen.append("initial_magmoms" in atoms.arrays)
            super().calculate(atoms, properties, system_changes)

    res = gate._lattice_series(NoMoments(), "W", "bcc", 3.165)
    assert not any(seen)  # unchanged default: no moments on the cells
    assert "total_initial_moment_muB" not in res["cells"][0]


def test_eos_cells_carry_the_afm_pattern():
    calc = Heisenberg()
    out = gate._eos(calc, "Cr", "bcc", A_CR, ("afm", 0.8))
    assert len(calc.seen) == 13
    for m in calc.seen:
        assert len(m) == 54 and m.sum() == pytest.approx(0.0) and np.allclose(np.abs(m), 0.8)
    assert "energies_per_atom" in out


def test_held_out_frames_are_evaluated_at_their_dft_moments():
    ref = bulk("Cr", "bcc", a=A_CR, cubic=True).repeat((2, 2, 2))
    dft = np.where(np.arange(len(ref)) % 2 == 0, 0.7, -0.7)
    ref.calc = SinglePointCalculator(ref, energy=-1.0, forces=np.zeros((len(ref), 3)), magmoms=dft)
    calc = Heisenberg()
    gate._test_errors(calc, [ref], "dft_total_energy")
    assert np.allclose(calc.seen[0], dft)

    explicit = ref.copy()
    explicit.set_initial_magnetic_moments(np.full(len(ref), 0.3))
    explicit.calc = SinglePointCalculator(
        explicit, energy=-1.0, forces=np.zeros((len(ref), 3)), magmoms=dft
    )
    calc = Heisenberg()
    gate._test_errors(calc, [explicit], "dft_total_energy")
    assert np.allclose(calc.seen[0], dft)  # the starting guess never replaces the DFT moments

    unlabelled = bulk("Cr", "bcc", a=A_CR, cubic=True).repeat((2, 2, 2))
    unlabelled.set_initial_magnetic_moments(np.full(len(unlabelled), 0.3))
    unlabelled.calc = SinglePointCalculator(
        unlabelled, energy=-1.0, forces=np.zeros((len(unlabelled), 3))
    )
    calc = Heisenberg()
    gate._test_errors(calc, [unlabelled], "dft_total_energy")
    assert not np.any(calc.seen[0])  # no DFT moments: the starting guess is still dropped


def test_measure_records_the_state():
    args = argparse.Namespace(element="Cr", lattice="bcc", a=A_CR, magnetic="afm=0.8")
    out = gate.measure(Heisenberg(), args, [], "dft_total_energy")
    assert out["magnetic"] == {"state": "afm", "moment_muB": 0.8}
    args.magnetic = None
    assert gate.measure(Heisenberg(), args, [], "dft_total_energy")["magnetic"] is None


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--lattice", "fcc", "--magnetic", "afm=0.8"], "bcc only"),
        (["--lattice", "bcc", "--magnetic", "ferro"], "magnetic state must be"),
        (["--lattice", "bcc", "--magnetic", "fm=-1"], "must be positive"),
    ],
)
def test_bad_magnetic_states_are_refused_before_any_model_is_built(extra, message, capsys):
    argv = ["--logdir", "/nonexistent", "--element", "Cr", "--a", "2.885", "--out", "x.json"]
    with pytest.raises(SystemExit) as exc:
        gate.main(argv + extra)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
