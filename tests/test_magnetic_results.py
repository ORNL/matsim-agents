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

"""Synthetic-output tests for magnetic result parsing and classification (M5)."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from matsim_agents.science.magnetism import generators as gen
from matsim_agents.science.magnetism.results import (
    ClassificationTolerances,
    classify_moments,
    compare_with_request,
    parse_qe_magnetic_output,
    result_from_moments,
    result_from_vectors,
    spin_reversed_equivalent,
    validate_magnetic_result,
)

A = 2.87


def _atoms(n=2):
    atoms = bulk("Fe", "bcc", a=A, cubic=True) * (n, 1, 1)
    atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
    return atoms


_HEADER = "     Magnetic moment per site  (integrated on atomic sphere of radius R)"


def _site(i, m):
    """One pw.x report_mag line (format 1020, with a constrained-moment column)."""
    return f"     atom{i + 1:4d} (R=0.168)  charge={7.0:8.4f}  magn={m:8.4f}   constr={0.0:8.4f}"


def _out(moments, total=None, converged=True):
    absolute = sum(abs(m) for m in moments)
    lines = ["     iteration #  1", "     total magnetization       =     9.99 Bohr mag/cell"]
    lines += [_HEADER]
    lines += [_site(i, m) for i, m in enumerate(moments)]
    lines += [
        "     iteration #  2",
        f"     total magnetization       =     {sum(moments) if total is None else total:.2f}"
        " Bohr mag/cell",
        f"     absolute magnetization    =     {absolute:.2f} Bohr mag/cell",
        _HEADER,
    ]
    lines += [_site(i, m) for i, m in enumerate(moments)]
    lines += [
        "     convergence has been achieved in   9 iterations"
        if converged
        else "     convergence NOT achieved after 100 iterations: stopping",
        "     JOB DONE.",
    ]
    return "\n".join(lines)


def test_parses_last_block_and_totals():
    res = parse_qe_magnetic_output(_out([2.2, 2.1, 2.3, 2.2]), _atoms(2))
    assert res.converged
    assert res.local_moments_muB == (2.2, 2.1, 2.3, 2.2)
    assert res.atom_ids == (0, 1, 2, 3)


def test_parses_two_atom_cell_exactly():
    atoms = _atoms(1)
    res = parse_qe_magnetic_output(_out([2.2, -2.1]), atoms)
    assert res.local_moments_muB == (2.2, -2.1)
    assert res.total_magnetization_muB == pytest.approx(0.1)
    assert res.absolute_magnetization_muB == pytest.approx(4.3)
    assert res.atom_ids == (0, 1)


def test_noncollinear_output_is_not_classified_as_collinear():
    text = "Noncollinear calculation\n" + _out([2.2, -2.1])
    res = parse_qe_magnetic_output(text, _atoms(1))
    assert res.magnetism_model == "noncollinear"
    assert res.local_moments_muB == ()
    assert classify_moments(res) == "insufficient_evidence"


def test_vector_magnetic_results_are_validated_and_keep_atoms_explicit():
    result = result_from_vectors(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        (0, 1),
        magnetism_model="noncollinear",
    )
    assert validate_magnetic_result(result).local_magnetic_vectors_muB == (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    )
    assert classify_moments(result) == "insufficient_evidence"

    with pytest.raises(ValueError, match="same length"):
        validate_magnetic_result(result_from_vectors(((1.0, 0.0, 0.0),), (0, 1)))
    for malformed in ((1.0, 0.0), (1.0, 0.0, 0.0, 0.0)):
        with pytest.raises(ValueError, match="exactly three components"):
            result_from_vectors((malformed,), (0,))


def test_not_converged_and_missing_sites():
    atoms = _atoms(1)
    assert classify_moments(parse_qe_magnetic_output(_out([2, 2], converged=False), atoms)) == (
        "not_converged"
    )
    res = parse_qe_magnetic_output(
        "convergence has been achieved in 5 iterations\n     total magnetization = 0.0",
        atoms,
    )
    assert classify_moments(res) == "insufficient_evidence"
    assert res.notes


@pytest.mark.parametrize(
    ("moments", "expected"),
    [
        ([0.02, -0.03], "nonmagnetic"),
        ([2.2, 2.1], "fm_like"),
        ([2.2, -2.2], "afm_like"),
        ([2.2, -1.0], "ferrimagnetic_like"),
        ([2.2, 0.05], "fm_like"),
    ],
)
def test_classification(moments, expected):
    res = result_from_moments(moments, [0, 1])
    assert classify_moments(res) == expected


def test_zero_total_magnetization_is_not_afm_by_itself():
    zero = result_from_moments([0.0, 0.0], [0, 1])
    assert classify_moments(zero) == "nonmagnetic"
    res = parse_qe_magnetic_output(_out([0.01, -0.02]), _atoms(1))
    assert classify_moments(res) == "nonmagnetic"


def test_tolerances_are_configurable():
    res = result_from_moments([2.2, -1.5], [0, 1])  # net fraction about 0.19
    assert classify_moments(res) == "ferrimagnetic_like"
    loose = ClassificationTolerances(afm_net_fraction=0.2)
    assert classify_moments(res, loose) == "afm_like"


def test_comparison_collapse_reversal_and_change():
    atoms = _atoms(1)
    cfg = gen.bcc_afm(atoms, "s", A, {"Fe": 2.0})
    signs = np.sign(cfg.initial_moments_muB)
    same = result_from_moments(list(2.2 * signs), cfg.atom_ids)
    assert compare_with_request(cfg, same).relation == "same_arrangement"
    flipped = result_from_moments(list(-2.2 * signs), cfg.atom_ids)
    assert compare_with_request(cfg, flipped).relation == "same_up_to_global_reversal"
    nm = result_from_moments([0.0, 0.0], cfg.atom_ids)
    assert compare_with_request(cfg, nm).relation == "collapsed_to_nonmagnetic"
    fm = result_from_moments([2.0, 2.0], cfg.atom_ids)
    assert compare_with_request(cfg, fm).relation == "different_arrangement"
    bad = result_from_moments([2.0, 2.0], cfg.atom_ids, converged=False)
    assert compare_with_request(cfg, bad).relation == "indeterminate"


def test_comparison_uses_qe_polarizations_without_initial_moments():
    cfg = gen.bcc_afm(_atoms(1), "s", A, {"Fe": 2.0}).model_copy(
        update={"initial_moments_muB": None, "qe_starting_magnetization": (0.4, -0.4)}
    )
    same = result_from_moments([2.2, -2.2], cfg.atom_ids)
    assert compare_with_request(cfg, same).relation == "same_arrangement"
    fm = result_from_moments([2.2, 2.2], cfg.atom_ids)
    assert compare_with_request(cfg, fm).relation == "different_arrangement"


def test_spin_reversal_equivalence():
    a = result_from_moments([2.0, -2.0], [0, 1])
    assert spin_reversed_equivalent(a, result_from_moments([-2.0, 2.0], [0, 1]))
    assert spin_reversed_equivalent(a, result_from_moments([2.01, -2.0], [0, 1]))
    assert not spin_reversed_equivalent(a, result_from_moments([2.0, 2.0], [0, 1]))
    assert not spin_reversed_equivalent(a, result_from_moments([2.0, -2.0], [0, 2]))


def test_with_converged_does_not_change_mode():
    atoms = _atoms(1)
    cfg = gen.bcc_afm(atoms, "s", A, {"Fe": 2.0})
    res = result_from_moments([2.0, 2.0], cfg.atom_ids)
    cmp = compare_with_request(cfg, res)
    updated = cfg.with_converged(res.local_moments_muB, cmp.classification)
    assert updated.mode == "antiferromagnetic"
    assert updated.converged_classification == "fm_like"
