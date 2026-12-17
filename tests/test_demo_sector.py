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
import math
from pathlib import Path

import pytest

NEUTRONICS = Path(__file__).resolve().parents[1] / "scripts" / "neutronics"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, NEUTRONICS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g = _load("demo_sector_geometry")
merge_mod = _load("merge_spectra")


def test_parameters_match_the_cited_values():
    assert g.R0_M == 9.0 and g.ASPECT == 3.1 and g.N_TF_COILS == 16
    assert pytest.approx(9.0 / 3.1) == g.A_M
    assert pytest.approx(22.5) == g.SECTOR_DEG
    # blanket total is the mean of the inboard 0.755 m and outboard 0.982 m of Federici 2019 Table 3
    assert pytest.approx((0.755 + 0.982) / 2, abs=1e-3) == g.BLANKET_TOTAL_M


def test_source_rate_is_2gw_of_dt():
    assert pytest.approx(7.09e20, rel=1e-2) == g.SOURCE_RATE_TOTAL_PER_S
    assert pytest.approx(g.SOURCE_RATE_TOTAL_PER_S / 16) == g.SOURCE_RATE_SECTOR_PER_S


def test_plasma_boundary_extent():
    pts = g.plasma_boundary()
    rs = [r for r, _ in pts]
    zs = [z for _, z in pts]
    assert max(rs) == pytest.approx(g.R0_M + g.A_M, rel=1e-3)
    assert max(zs) == pytest.approx(g.KAPPA * g.A_M, rel=1e-3)
    assert min(rs) < g.R0_M - 0.9 * g.A_M and math.isclose(min(zs), -max(zs), rel_tol=1e-3)


def _doc(seed, flux, std):
    return {
        "identity": "x",
        "energy_boundaries": [1.0, 2.0, 3.0],
        "flux": flux,
        "provenance": {
            "particles": 10,
            "batches": 2,
            "seed": seed,
            "statepoint_sha256": f"h{seed}",
            "flux_standard_deviation": std,
        },
    }


def test_merge_averages_and_combines_errors():
    m = merge_mod.merge([_doc(1, [2.0, 4.0], [0.3, 0.4]), _doc(2, [4.0, 8.0], [0.4, 0.3])])
    assert m["flux"] == [3.0, 6.0]
    assert m["provenance"]["flux_standard_deviation"][0] == pytest.approx(0.25)
    assert m["provenance"]["particles_total"] == 40


def test_merge_rejects_mismatched_histories():
    bad = _doc(2, [1.0, 1.0], [0.1, 0.1])
    bad["provenance"]["particles"] = 99
    with pytest.raises(ValueError):
        merge_mod.merge([_doc(1, [1.0, 1.0], [0.1, 0.1]), bad])


def _run_module():
    pytest.importorskip("openmc")
    return _load("run_demo_sector")


def test_armour_defaults_to_pure_tungsten_and_validates_an_alloy():
    run = _run_module()
    assert run.armour_composition(None) == {"W": 1.0}
    alloy = run.armour_composition(
        '{"W": 0.625, "Ta": 0.125, "Cr": 0.0625, "V": 0.09375, "Hf": 0.03125, "Mo": 0.0625}'
    )
    assert alloy["Ta"] == 0.125
    for bad in ('{"W": 0.5}', '{"W": 1.2, "Ta": -0.2}', "{}"):
        with pytest.raises(ValueError):
            run.armour_composition(bad)


def test_nrt_dpa_rate_uses_the_composition_weighted_threshold():
    run = _run_module()
    # 0.8 x 1e6 eV/s / (2 x 90 eV) over 1e3 atoms.
    assert run.nrt_dpa_rate(1e6, 1e3, {"W": 1.0}) == pytest.approx(0.8 * 1e6 / 180.0 / 1e3)
    half = run.nrt_dpa_rate(1e6, 1e3, {"W": 0.5, "Cr": 0.5})
    assert half == pytest.approx(0.8 * 1e6 / (2 * 65.0) / 1e3)
    vcrti = run.nrt_dpa_rate(1e6, 1e3, {"V": 0.92, "Cr": 0.04, "Ti": 0.04})
    assert vcrti == pytest.approx(0.8 * 1e6 / (2 * 39.6) / 1e3)
    with pytest.raises(ValueError):
        run.nrt_dpa_rate(1e6, 1e3, {"Xx": 1.0})
