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

"""Per-element DFT-code offsets and the supplement-frame label conversion."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from matsim_agents.backends.mlip.training.hydragnn_supplement import (
    fit_code_offsets,
    load_offsets,
    load_supplement_frames,
)

DELTA = {"W": -1840.25, "Ta": -1612.5}  # eV/atom: QE minus VASP
COEFF = {"W": -10.7488, "Ta": -10.6846}


def _frame(symbols, e_vasp, *, family, noise=0.0, stress=None):
    a = bulk("W", "bcc", a=3.2, cubic=True).repeat((len(symbols) // 2, 1, 1))
    a.set_chemical_symbols(symbols)
    e_qe = e_vasp + sum(DELTA[s] for s in symbols) + noise
    a.calc = SinglePointCalculator(
        a,
        energy=e_qe,
        forces=np.full((len(a), 3), 0.1),
        stress=np.arange(6) * 1e-3 if stress is None else stress,
    )
    a.info["family"] = family
    a.info["anchor_dft_total_energy"] = e_vasp
    return a


def test_offsets_recover_per_element_constants_and_report_residuals():
    anchors = [
        _frame(["W", "W"], -26.0, family="anchor"),
        _frame(["Ta", "Ta"], -23.5, family="anchor"),
        _frame(["W", "Ta", "W", "Ta"], -49.0, family="anchor", noise=0.004),
    ]
    rec = fit_code_offsets(anchors, code="qe")
    for el, d in DELTA.items():
        assert rec["delta_eV_per_atom"][el] == pytest.approx(d, abs=2e-3)
    assert 0 < rec["residual_meV_per_atom"]["max_abs"] < 1.0


def test_offsets_need_compositions_that_separate_the_elements():
    with pytest.raises(ValueError, match="do not determine"):
        fit_code_offsets([_frame(["W", "Ta"], -25.0, family="anchor")], code="qe")


def test_supplement_frames_get_the_subset_label_and_skip_anchors(tmp_path):
    frames = [
        _frame(["W", "W"], -26.0, family="eos"),
        _frame(["W", "W", "Ta", "Ta"], -49.0, family="rattle"),
        _frame(["Ta", "Ta"], -23.5, family="anchor"),
    ]
    path = tmp_path / "labelled.extxyz"
    write(path, frames, format="extxyz")
    rec = fit_code_offsets(
        [_frame(["W", "W"], -26.0, family="anchor"), _frame(["Ta", "Ta"], -23.5, family="anchor")],
        code="qe",
    )
    out = load_supplement_frames([path], rec, COEFF, (0.0, 1.0), repeat=2)
    assert len(out) == 4  # two non-anchor frames, twice
    first = out[0]
    assert first.info["energy"] == pytest.approx(-26.0 - 2 * COEFF["W"], abs=1e-6)
    assert out[1].info["energy"] == pytest.approx(
        -49.0 - 2 * COEFF["W"] - 2 * COEFF["Ta"], abs=1e-6
    )
    assert (first.info["charge"], first.info["spin"]) == (0.0, 1.0)
    np.testing.assert_allclose(first.info["stress"], np.arange(6) * 1e-3)
    np.testing.assert_allclose(first.arrays["forces"], 0.1)
    assert first.calc is None


def test_supplement_refuses_elements_without_offsets(tmp_path):
    path = tmp_path / "l.extxyz"
    write(path, [_frame(["W", "W"], -26.0, family="eos")], format="extxyz")
    rec = {"delta_eV_per_atom": {"Ta": 1.0}}
    with pytest.raises(ValueError, match="no offset"):
        load_supplement_frames([path], rec, COEFF, (0.0, 1.0))


def test_offsets_record_schema_is_checked(tmp_path):
    p = tmp_path / "o.json"
    p.write_text('{"schema": "other"}')
    with pytest.raises(ValueError, match="not a"):
        load_offsets(p)


def test_supplement_repeats_stay_out_of_the_random_validation_split():
    pytest.importorskip("torch")
    from matsim_agents.backends.mlip.training.finetune_hydragnn_newhead import (
        _split_training_only,
    )

    subset = [f"subset-{i}" for i in range(10)]
    supplement = ["supp-0", "supp-0", "supp-1", "supp-1"]  # supplement_repeat=2
    train, val = _split_training_only(subset, supplement, 0.2, seed=0)
    assert val and all(g.startswith("subset-") for g in val)
    assert sorted(train + val) == sorted(subset + supplement)
    assert train[-len(supplement) :] == supplement
