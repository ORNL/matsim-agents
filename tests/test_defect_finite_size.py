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

"""Finite-size extrapolation tests for neutral defect formation energies."""

import pytest

from matsim_agents.science.defects.finite_size import FiniteSizeExtrapolation


def test_linear_supercell_extrapolation_recovers_intercept():
    fit = FiniteSizeExtrapolation.fit(
        (10.0, 20.0, 30.0),
        (1.3, 1.15, 1.10),
    )
    assert fit.corrected_formation_energy_eV == pytest.approx(1.0, abs=1e-6)
    assert fit.slope_eV_A == pytest.approx(3.0, abs=1e-6)
    assert fit.rms_residual_eV >= 0.0


def test_finite_size_fit_rejects_incomplete_or_duplicate_evidence():
    with pytest.raises(ValueError, match="matching coverage"):
        FiniteSizeExtrapolation.fit((10.0, 20.0), (1.0,))
    with pytest.raises(ValueError, match="at least two"):
        FiniteSizeExtrapolation.fit((10.0,), (1.0,))
    with pytest.raises(ValueError, match="distinct"):
        FiniteSizeExtrapolation.fit((10.0, 10.0), (1.0, 1.1))


def test_finite_size_fit_rejects_nonfinite_or_nonpositive_lengths():
    with pytest.raises(ValueError, match="finite and positive"):
        FiniteSizeExtrapolation.fit((10.0, 0.0), (1.0, 1.1))
    with pytest.raises(ValueError, match="finite"):
        FiniteSizeExtrapolation.fit((10.0, 20.0), (1.0, float("inf")))


def test_supplied_fit_statistics_must_match_samples():
    fit = FiniteSizeExtrapolation.fit((10.0, 20.0, 30.0), (1.3, 1.15, 1.1))
    evidence = fit.model_dump(mode="json")
    evidence["corrected_formation_energy_eV"] = 100.0
    with pytest.raises(ValueError, match="statistics do not match"):
        FiniteSizeExtrapolation.model_validate(evidence)
