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

"""Thermal expansion from NPT molecular dynamics, to check the quasi-harmonic (QHA) alpha_L.

    python scripts/diagnostics/md_thermal_expansion.py --mlip-config mlip.yaml --element W \\
        --lattice bcc --a 3.184 --temperatures 300 600 900 1200 --qha-alpha 4.5 --out md-exp.json

``mlip_physics_eval.py`` gives alpha_L(T) in the quasi-harmonic approximation only: no anharmonic
phonon-phonon terms, which grow with temperature. This runs Berendsen NPT at zero pressure for
each temperature, averages the cubic lattice constant over the second half of the trajectory and
fits alpha_L = d ln a / dT. Classical MD has no zero-point motion, so it matches QHA only above
about the Debye temperature (W: ~400 K); compare at the high-T end, or pass ``--qha-alpha`` from
the same T range. The verdict is the relative difference to ``--qha-alpha`` against
``--tolerance`` (default 0.3); without ``--qha-alpha`` the numbers are only reported.
Exit 0 when within tolerance (or no QHA value given), 1 when not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase import units
from ase.build import bulk
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary


def mean_lattice_constant(
    calc,
    element: str,
    lattice: str,
    a0: float,
    temperature_K: float,
    *,
    cells: int = 4,
    steps: int = 2000,
    dt_fs: float = 2.0,
    bulk_modulus_GPa: float = 150.0,
    taut_fs: float = 100.0,
    taup_fs: float = 1000.0,
    seed: int = 0,
) -> dict:
    """Average cubic lattice constant of a periodic cell in zero-pressure NPT at one temperature."""
    atoms = bulk(element, lattice, a=a0, cubic=True).repeat((cells,) * 3)
    atoms.calc = calc
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K, rng=rng)
    Stationary(atoms)
    dyn = NPTBerendsen(
        atoms,
        timestep=dt_fs * units.fs,
        temperature_K=temperature_K,
        taut=taut_fs * units.fs,
        pressure_au=0.0,
        taup=taup_fs * units.fs,
        compressibility_au=1.0 / (bulk_modulus_GPa * units.GPa),
    )
    a_samples: list[float] = []
    n_cell = cells**3

    def sample():
        a_samples.append(float(atoms.get_volume() / n_cell) ** (1 / 3))

    dyn.attach(sample, interval=10)
    dyn.run(steps)
    tail = np.array(a_samples[len(a_samples) // 2 :])
    return {
        "T_K": temperature_K,
        "a_A": float(tail.mean()),
        "a_std_A": float(tail.std(ddof=1)) if tail.size > 1 else None,
        "n_samples": int(tail.size),
    }


def alpha_from_series(rows: list[dict]) -> float:
    """alpha_L in 1e-6/K from a linear fit of ln a against T."""
    t = np.array([r["T_K"] for r in rows])
    ln_a = np.log([r["a_A"] for r in rows])
    if len(rows) < 2 or np.ptp(t) <= 0:
        raise ValueError("need at least two distinct temperatures")
    return float(np.polyfit(t, ln_a, 1)[0] * 1e6)


def compare(alpha_md: float, alpha_qha: float | None, tolerance: float) -> dict:
    if alpha_qha is None:
        return {"alpha_L_md_1e-6_per_K": alpha_md, "judged": False}
    rel = (alpha_md - alpha_qha) / abs(alpha_qha)
    return {
        "alpha_L_md_1e-6_per_K": alpha_md,
        "alpha_L_qha_1e-6_per_K": alpha_qha,
        "rel_diff": rel,
        "tolerance": tolerance,
        "judged": True,
        "passed": abs(rel) <= tolerance,
    }


def main(argv=None) -> int:
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.core.fileio import atomic_write_text

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mlip-config", required=True, type=Path)
    ap.add_argument("--element", required=True)
    ap.add_argument("--lattice", default="bcc", choices=["bcc", "fcc"])
    ap.add_argument("--a", required=True, type=float)
    ap.add_argument("--temperatures", nargs="+", type=float, required=True)
    ap.add_argument("--cells", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dt-fs", type=float, default=2.0)
    ap.add_argument("--bulk-modulus-GPa", type=float, default=150.0)
    ap.add_argument("--qha-alpha", type=float, default=None, help="alpha_L from QHA, 1e-6/K")
    ap.add_argument("--tolerance", type=float, default=0.3)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    calc = make_mlip_calculator(load_mlip_config(args.mlip_config))
    rows = [
        mean_lattice_constant(
            calc,
            args.element,
            args.lattice,
            args.a,
            t,
            cells=args.cells,
            steps=args.steps,
            dt_fs=args.dt_fs,
            bulk_modulus_GPa=args.bulk_modulus_GPa,
        )
        for t in args.temperatures
    ]
    verdict = compare(alpha_from_series(rows), args.qha_alpha, args.tolerance)
    out = {"element": args.element, "lattice": args.lattice, "points": rows, **verdict}
    atomic_write_text(args.out, json.dumps(out, indent=2) + "\n")
    print(json.dumps(verdict, indent=2))
    return 0 if verdict.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
