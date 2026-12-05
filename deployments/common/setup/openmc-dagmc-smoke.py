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

"""Smoke test for a DAGMC-enabled OpenMC: transport through a CAD (DAGMC .h5m) geometry.

Uses the DAGMC model from OpenMC's own regression tests (``tests/regression_tests/dagmc/legacy/
dagmc.h5m`` in the source tree: a fuel volume named "no-void fuel" and a water volume with
material id 41). Two short runs:

1. eigenvalue: k-effective must be finite and plausible (0.5-2; the regression reference is
   1.083 with another nuclear-data library, so equality is not expected);
2. fixed source (14.1 MeV, as the spectrum path uses): the group flux tallied in DAGMC cell 1
   must be finite, non-negative and non-zero.

  python openmc-dagmc-smoke.py <dagmc.h5m>   (OPENMC_CROSS_SECTIONS must be set)
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import openmc
import openmc.lib

K_RANGE = (0.5, 2.0)


def _model(h5m: Path, run_mode: str) -> openmc.Model:
    openmc.reset_auto_ids()
    fuel = openmc.Material(material_id=40, name="no-void fuel")
    fuel.add_nuclide("U235", 1.0, "ao")
    fuel.set_density("g/cm3", 11.0)
    water = openmc.Material(material_id=41, name="water")
    water.add_nuclide("H1", 2.0, "ao")
    water.add_nuclide("O16", 1.0, "ao")
    water.set_density("g/cm3", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")
    model = openmc.Model(
        geometry=openmc.Geometry(openmc.DAGMCUniverse(h5m)),
        materials=openmc.Materials([fuel, water]),
    )
    box = openmc.stats.Box([-4, -4, -4], [4, 4, 4])
    s = model.settings
    s.run_mode, s.batches, s.particles, s.seed = run_mode, 5, 200, 20261204
    if run_mode == "eigenvalue":
        s.inactive = 1
        s.source = openmc.IndependentSource(space=box)
    else:
        s.source = openmc.IndependentSource(space=box, energy=openmc.stats.Discrete([14.1e6], [1]))
    tally = openmc.Tally(name="flux")
    tally.filters = [openmc.CellFilter([1]), openmc.EnergyFilter([1e-5, 1e5, 1e6, 2e7])]
    tally.scores = ["flux"]
    model.tallies = [tally]
    return model


def main(argv: list[str]) -> int:
    xs_xml = os.environ.get("OPENMC_CROSS_SECTIONS", "")
    if len(argv) != 1 or not Path(argv[0]).is_file() or not Path(xs_xml).is_file():
        print(__doc__.split("\n\n")[-1].strip(), file=sys.stderr)
        return 2
    if not openmc.lib._dagmc_enabled():
        print("FAIL: libopenmc was built without DAGMC", file=sys.stderr)
        return 1
    openmc.config["cross_sections"] = xs_xml
    h5m = Path(argv[0]).resolve()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("eigenvalue", "fixed source"):
            work = Path(tmp) / mode.replace(" ", "-")
            work.mkdir()
            sp_path = _model(h5m, mode).run(cwd=work, output=False)
            with openmc.StatePoint(sp_path) as sp:
                flux = sp.get_tally(name="flux").mean.ravel()
                if mode == "eigenvalue":
                    k = sp.keff
                    good = math.isfinite(k.n) and K_RANGE[0] < k.n < K_RANGE[1]
                    print(f"eigenvalue: k = {k.n:.5f} +/- {k.s:.5f}  {'ok' if good else 'BAD'}")
                    ok &= good
                good = all(math.isfinite(x) and x >= 0 for x in flux) and flux.sum() > 0
                groups = " ".join(f"{x:.4e}" for x in flux)
                print(
                    f"{mode}: cell-1 flux by group (1e-5-1e5-1e6-2e7 eV) = {groups}  "
                    f"{'ok' if good else 'BAD'}"
                )
                ok &= good
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
