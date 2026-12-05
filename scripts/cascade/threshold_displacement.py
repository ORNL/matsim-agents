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

"""Threshold displacement energy E_d of a potential, with the cascades' short-range repulsion.

    python scripts/cascade/threshold_displacement.py --mlip-config mlip.yaml \\
        --element W --lattice bcc \\
        --a 3.17 --short-range zbl --zbl-justification "..." [--reference-eV 90] --out ed.json

A primary knock-on atom (PKA) of kinetic energy E is launched along each direction in an NVE
run of a periodic supercell; after ``--steps`` the surviving Frenkel pairs are counted by
Wigner-Seitz occupation of the ideal sites. ``E_d(direction)`` is the lowest energy on the grid
(``--emin``..``--emax``, step ``--estep``) that leaves at least one pair, averaged over
``--seeds`` PKA atoms and 0.05 A random displacement of the lattice. The grid is coarse and
the cell small: this is a screen of the potential, not a replacement for a converged study.
``--reference-eV`` (e.g. the ASTM E521 value or a DFT/literature average) is compared with the
direction-averaged value; ``--window`` makes it pass/fail (exit 1 outside), else it only reports.

The calculator is the same one the cascade stage builds: base model plus additive ZBL when
``--short-range zbl`` (needs a written justification, as in the engine). ``--short-range none``
shows what the model does alone, which is the comparison that justifies ZBL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase import units
from ase.build import bulk
from ase.md.verlet import VelocityVerlet

DIRECTIONS = {"100": (1, 0, 0), "110": (1, 1, 0), "111": (1, 1, 1)}


def count_frenkel_pairs(ref_positions, cell, pbc, positions) -> int:
    """Wigner-Seitz: sites with no atom (vacancies); equals the number of interstitials."""
    from ase.geometry import get_distances

    _, d = get_distances(positions, ref_positions, cell=cell, pbc=pbc)
    nearest = d.argmin(axis=1)
    occupancy = np.bincount(nearest, minlength=len(ref_positions))
    return int((occupancy == 0).sum())


def surviving_pairs(
    calc, atoms0, pka: int, direction, energy_eV, *, steps, dt_fs, relax_steps=100
) -> int:
    from ase.optimize import FIRE

    atoms = atoms0.copy()
    atoms.calc = calc
    u = np.array(direction, float)
    u /= np.linalg.norm(u)
    v = np.sqrt(2.0 * energy_eV / atoms.get_masses()[pka])  # sqrt(eV/amu) -> ASE velocity unit
    vel = np.zeros((len(atoms), 3))
    vel[pka] = v * u
    atoms.set_velocities(vel)
    VelocityVerlet(atoms, timestep=dt_fs * units.fs).run(steps)
    if relax_steps:
        FIRE(atoms, logfile=None).run(fmax=0.05, steps=relax_steps)
    return count_frenkel_pairs(
        atoms0.get_positions(), atoms0.cell, atoms0.pbc, atoms.get_positions()
    )


def displacement_threshold(
    calc, atoms0, direction, energies, seeds, *, steps, dt_fs, rng
) -> float | None:
    """Mean over PKAs of the lowest grid energy leaving >= 1 pair.

    None when some PKA displaces nothing within the grid.
    """
    found = []
    for _ in range(seeds):
        pka = int(rng.integers(len(atoms0)))
        cell = atoms0.copy()
        cell.positions += rng.normal(scale=0.05, size=cell.positions.shape)
        for e in energies:
            if surviving_pairs(calc, cell, pka, direction, e, steps=steps, dt_fs=dt_fs) >= 1:
                found.append(e)
                break
    return float(np.mean(found)) if len(found) == seeds else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mlip-config", required=True, type=Path)
    ap.add_argument("--element", required=True)
    ap.add_argument("--lattice", default="bcc", choices=["bcc", "fcc"])
    ap.add_argument("--a", required=True, type=float)
    ap.add_argument("--cells", type=int, default=6, help="cubic supercell repeats")
    ap.add_argument("--short-range", choices=["none", "zbl"], default="zbl")
    ap.add_argument("--zbl-justification", default="")
    ap.add_argument("--directions", nargs="+", default=list(DIRECTIONS), choices=list(DIRECTIONS))
    ap.add_argument("--emin", type=float, default=20.0)
    ap.add_argument("--emax", type=float, default=200.0)
    ap.add_argument("--estep", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--dt-fs", type=float, default=0.5)
    ap.add_argument("--reference-eV", type=float, default=None)
    ap.add_argument("--window", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.core.fileio import atomic_write_text
    from matsim_agents.science.cascade.zbl import build_short_range_calculator

    base = load_mlip_config(args.mlip_config).build_calculator()
    calc, sr = build_short_range_calculator(
        base,
        native_short_range=False,
        additive_zbl=args.short_range == "zbl",
        justification=args.zbl_justification,
    )
    atoms0 = bulk(args.element, args.lattice, a=args.a, cubic=True).repeat((args.cells,) * 3)
    rng = np.random.default_rng(args.rng_seed)
    grid = list(np.arange(args.emin, args.emax + 1e-9, args.estep))
    per_dir = {
        d: displacement_threshold(
            calc,
            atoms0,
            DIRECTIONS[d],
            grid,
            args.seeds,
            steps=args.steps,
            dt_fs=args.dt_fs,
            rng=rng,
        )
        for d in args.directions
    }
    vals = [v for v in per_dir.values() if v is not None]
    mean = float(np.mean(vals)) if len(vals) == len(per_dir) else None
    out = {
        "element": args.element,
        "lattice": args.lattice,
        "a": args.a,
        "n_atoms": len(atoms0),
        "short_range": sr.policy,
        "short_range_justification": sr.justification,
        "grid_eV": [grid[0], grid[-1], args.estep],
        "seeds": args.seeds,
        "steps": args.steps,
        "dt_fs": args.dt_fs,
        "Ed_eV": per_dir,
        "Ed_mean_eV": mean,
        "reference_eV": args.reference_eV,
        "window_eV": args.window,
        "note": "None = no displacement up to --emax. Coarse grid, small cell: a screen only.",
    }
    ok = mean is not None
    if mean is not None and args.reference_eV:
        out["ratio_to_reference"] = mean / args.reference_eV
    if args.window is not None:
        ok = ok and args.window[0] <= mean <= args.window[1]
    out["within_window"] = None if args.window is None else bool(ok)
    atomic_write_text(args.out, json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("short_range", "Ed_eV", "Ed_mean_eV", "within_window")}))
    return 0 if (args.window is None or ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
