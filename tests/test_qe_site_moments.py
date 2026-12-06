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

"""pw.x site-moment parsing (core.qe_output) and its use in the QE DFT result."""

from __future__ import annotations

import numpy as np
import pytest

from matsim_agents.backends.dft.qe import _parse_site_moments
from matsim_agents.core.qe_output import qe_collinear_site_moments, qe_spin_mode

HEADER = "     Magnetic moment per site  (integrated on atomic sphere of radius R)"


def _site(i, m, constr=False):
    line = f"     atom{i:4d} (R=0.168)  charge={15.43:8.4f}  magn={m:8.4f}"
    return line + (f"   constr={0.0:8.4f}" if constr else "")


def _block(moments, constr=False):
    return [HEADER] + [_site(i + 1, m, constr) for i, m in enumerate(moments)]


def _text(*blocks, polarized=True):
    lines = ["     Starting magnetic structure", "     atomic species   magnetization"]
    lines = lines if polarized else []
    for block in blocks:
        lines += ["", "     total energy = -1.0 Ry"] + block
    return "\n".join(lines + ["     JOB DONE."])


def test_last_complete_block_wins():
    text = _text(_block([1.0, -1.0, 0.0]), _block([1.1895, -1.19, 0.0003]))
    assert qe_collinear_site_moments(text, 3) == (1.1895, -1.19, 0.0003)


def test_constrained_column_is_not_the_moment():
    text = _text(_block([0.5, -0.4], constr=True))
    assert qe_collinear_site_moments(text, 2) == (0.5, -0.4)


def test_truncated_last_block_falls_back_to_previous():
    full, cut = _block([2.0, -2.0]), _block([2.1, -2.1])[:2]
    assert qe_collinear_site_moments(_text(full, cut), 2) == (2.0, -2.0)


def test_four_digit_site_numbers():
    moments = [0.01 * (i % 3) for i in range(1000)]
    assert qe_collinear_site_moments(_text(_block(moments)), 1000) == tuple(moments)


def test_no_block_is_none_and_old_layout_is_refused():
    assert qe_collinear_site_moments(_text(), 2) is None
    old = [HEADER, "     atom:    1    charge:    7.0000    magn:    2.2000    constr:    0.0000"]
    with pytest.raises(ValueError, match="unrecognized"):
        qe_collinear_site_moments(_text(old), 1)


def test_spin_mode():
    assert qe_spin_mode(_text(polarized=False)) == "unpolarized"
    assert qe_spin_mode(_text()) == "collinear"
    assert qe_spin_mode("     Noncollinear calculation without spin-orbit\n") == "noncollinear"


def test_dft_result_moments(tmp_path):
    out = tmp_path / "pw.out"
    out.write_text(_text(polarized=False))
    np.testing.assert_array_equal(_parse_site_moments(str(out), 2, []), np.zeros(2))

    out.write_text(_text(_block([1.0, -1.0])))
    np.testing.assert_array_equal(_parse_site_moments(str(out), 2, []), [1.0, -1.0])

    notes: list[str] = []
    out.write_text(_text())
    assert _parse_site_moments(str(out), 2, notes) is None
    assert notes == ["spin-polarized run printed no complete site-moment block"]
    assert _parse_site_moments(str(out), None, []) is None
