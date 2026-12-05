#!/usr/bin/env python3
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

"""Writes pw.x -> pp.x/dos.x/projwfc.x/bands.x test chains and their step list (pp-tests.txt)."""

import os
from pathlib import Path

FT = Path(os.environ.get("QE_LUX") or Path(os.environ.get("MATSIM_DIR") or Path(__file__).resolve().parents[4]) / "external/quantum-espresso/lux" / "feature-tests")
PATH = """K_POINTS {tpiba_b}
 5
 0.0 0.0 0.0 6
 1.0 0.0 0.0 6
 1.0 0.5 0.0 6
 0.5 0.5 0.5 6
 0.0 0.0 0.0 1
"""
MESH = """K_POINTS {automatic}
 4 4 4 1 1 1
"""

# name: (system namelist body, species + positions, nbnd for the bands run, extra pp.x plots, spin-polarized)
SUITES = {
    "si_nc": ("""    ibrav=2, celldm(1)=10.20, nat=2, ntyp=1,
    ecutwfc=20.0, nbnd=8,
""", """ATOMIC_SPECIES
 Si 28.086 Si.pz-vbc.UPF
ATOMIC_POSITIONS {alat}
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
""", {}, False),
    "ni_us_lsda": ("""    ibrav=2, celldm(1)=6.48, nat=1, ntyp=1,
    nspin=2, starting_magnetization(1)=0.7,
    ecutwfc=24.0, ecutrho=288.0, nbnd=12,
    occupations='smearing', smearing='marzari-vanderbilt', degauss=0.02,
""", """ATOMIC_SPECIES
 Ni 58.69 Ni.pz-nd-rrkjus.UPF
ATOMIC_POSITIONS {alat}
 Ni 0.0 0.0 0.0
""", {"spin": 6}, True),
    "ni_paw_lsda": ("""    ibrav=2, celldm(1)=6.65, nat=1, ntyp=1,
    nspin=2, starting_magnetization(1)=0.5,
    ecutwfc=27.0, ecutrho=300.0, nbnd=14,
    occupations='smearing', smearing='mv', degauss=0.02,
""", """ATOMIC_SPECIES
 Ni 58.6934 Ni.pbe-spn-kjpaw_psl.1.0.0.UPF
ATOMIC_POSITIONS {alat}
 Ni 0.0 0.0 0.0
""", {"spin": 6, "paw": 17}, True),
    "pt_us_so": ("""    ibrav=2, celldm(1)=7.42, nat=1, ntyp=1,
    lspinorb=.true., noncolin=.true., starting_magnetization=0.0,
    ecutwfc=30.0, ecutrho=250.0, nbnd=24,
    occupations='smearing', smearing='mp', degauss=0.02,
""", """ATOMIC_SPECIES
 Pt 79.90 Pt.rel-pz-n-rrkjus.UPF
ATOMIC_POSITIONS {alat}
 Pt 0.0 0.0 0.0
""", {}, False),
}


def pw_input(name, calculation, system, cell, kpoints):
    return f""" &control
    calculation='{calculation}'
    prefix='{name}'
    pseudo_dir='../../pseudo/'
 /
 &system
{system} /
 &electrons
    conv_thr=1.0e-10
 /
{cell}{kpoints}"""


def pp_input(name, tag, plot_num):
    return f""" &inputpp
    prefix='{name}', filplot='{tag}.dat', plot_num={plot_num}
 /
 &plot
    iflag=3, output_format=6, fileout='{tag}.cube'
 /
"""


def main():
    steps = []
    for name, (system, cell, plots, polarized) in SUITES.items():
        suite = FT / "pp-suites" / name
        suite.mkdir(parents=True, exist_ok=True)
        files = {
            "scf.in": pw_input(name, "scf", system, cell, MESH),
            "pp-rho.in": pp_input(name, "rho", 0),
            "dos.in": f" &dos\n    prefix='{name}', fildos='{name}.dos', Emin=-10.0, Emax=30.0, DeltaE=0.1, degauss=0.02\n /\n",
            "projwfc.in": f" &projwfc\n    prefix='{name}', filpdos='{name}', Emin=-10.0, Emax=30.0, DeltaE=0.1, degauss=0.02\n /\n",
            "bands.in": pw_input(name, "bands", system, cell, PATH),
            "bandspp.in": f" &bands\n    prefix='{name}', filband='{name}.bands', lsym=.true."
                          + (", spin_component=1" if polarized else "") + "\n /\n",
        }
        chain = [("pw", "scf.in"), ("pp", "pp-rho.in")]
        for tag, plot_num in plots.items():
            files[f"pp-{tag}.in"] = pp_input(name, tag, plot_num)
            chain.append(("pp", f"pp-{tag}.in"))
        chain += [("dos", "dos.in"), ("projwfc", "projwfc.in"), ("pw", "bands.in"), ("bands", "bandspp.in")]
        for filename, text in files.items():
            (suite / filename).write_text(text)
        steps += [f"{name} 0 {program} {filename}" for program, filename in chain]
    (FT / "pp-tests.txt").write_text("\n".join(steps) + "\n")
    print(len(steps), "steps in", len(SUITES), "suites")


if __name__ == "__main__":
    main()
