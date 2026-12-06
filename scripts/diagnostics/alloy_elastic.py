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

"""Zero-temperature elastic constants of a random substitutional alloy cell.

    python scripts/diagnostics/alloy_elastic.py --mlip-config mlip.yaml --lattice fcc --a 3.55 \\
        --cells 4 --counts Cu:128,Ni:128 --seeds 0 1 2 --out alloy-elastic.json

For each seed a random arrangement of ``--counts`` fills an ``--cells``^3 cubic cell; the cell is
relaxed (positions and shape) and its stiffness is taken by central differences with relaxed ions
(:func:`~matsim_agents.science.properties.elasticity.compute_elastic_tensor`). A random alloy is
cubic only on average, so ``c11``, ``c12`` and ``c44`` are the means of the equivalent tensor
entries; the spread over seeds is reported as ``*_std_GPa``. This is a single-realisation-per-seed
average, not an ensemble over the alloy's short-range order, and it carries the MLIP's error.
Exit 0 when every seed is converged and mechanically stable, 1 otherwise (the file is still
written).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk

LIMITATION = (
    "zero-temperature small-strain stiffness of random-arrangement cells; no short-range order, "
    "no thermal softening, carries the MLIP error"
)


def parse_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in text.split(","):
        symbol, _, n = item.partition(":")
        if not symbol or not n.isdigit() or int(n) < 1 or symbol in counts:
            raise ValueError(f"bad --counts entry {item!r}: use SYMBOL:N once per element")
        counts[symbol] = int(n)
    return counts


def build_alloy(lattice: str, a: float, cells: int, counts: dict[str, int], seed: int) -> Atoms:
    first = next(iter(counts))
    atoms = bulk(first, lattice, a=a, cubic=True).repeat((cells,) * 3)
    if sum(counts.values()) != len(atoms):
        raise ValueError(f"counts sum to {sum(counts.values())}, the cell has {len(atoms)} sites")
    symbols = [s for s, n in counts.items() for _ in range(n)]
    np.random.default_rng(seed).shuffle(symbols)
    atoms.set_chemical_symbols(symbols)
    return atoms


def elastic_of_realisation(
    atoms: Atoms, calc, *, cells: int, fmax: float, steps: int, amplitudes
) -> dict:
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    from matsim_agents.science.properties.elasticity import (
        ElasticSettings,
        ase_stress_fn,
        compute_elastic_tensor,
    )

    atoms = atoms.copy()
    atoms.calc = calc
    relaxed = bool(BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=fmax, steps=steps))

    def relax(a):
        a = a.copy()
        a.calc = calc
        return a, bool(BFGS(a, logfile=None).run(fmax=fmax, steps=steps))

    res = compute_elastic_tensor(
        atoms,
        ase_stress_fn(lambda: calc),
        ElasticSettings(amplitudes=list(amplitudes), relax_ions=True),
        relax_fn=relax,
    )
    c = np.asarray(res.stiffness_GPa)
    return {
        "cell_relaxed": relaxed,
        "lattice_parameter_A": float(atoms.cell.lengths().mean() / cells),
        "c11_GPa": float(np.mean([c[0, 0], c[1, 1], c[2, 2]])),
        "c12_GPa": float(np.mean([c[0, 1], c[0, 2], c[1, 2]])),
        "c44_GPa": float(np.mean([c[3, 3], c[4, 4], c[5, 5]])),
        "stiffness_GPa": c.tolist(),
        "moduli": res.moduli,
        "mechanically_stable": res.mechanically_stable,
        "converged": bool(res.converged and relaxed),
        "convergence": res.convergence,
        "problems": res.problems,
    }


def alloy_elastic(
    calc,
    *,
    lattice: str,
    a: float,
    cells: int,
    counts: dict[str, int],
    seeds,
    fmax: float = 1e-3,
    steps: int = 300,
    amplitudes=(0.0025, 0.005, 0.01),
) -> dict:
    if not seeds:
        raise ValueError("at least one seed is required")
    runs = []
    for seed in seeds:
        atoms = build_alloy(lattice, a, cells, counts, seed)
        runs.append(
            {"seed": seed}
            | elastic_of_realisation(
                atoms, calc, cells=cells, fmax=fmax, steps=steps, amplitudes=amplitudes
            )
        )
    out: dict = {
        "lattice": lattice,
        "cells": cells,
        "n_atoms": sum(counts.values()),
        "counts": counts,
        "seeds": list(seeds),
        "runs": runs,
        "converged": all(r["converged"] for r in runs),
        "mechanically_stable": all(r["mechanically_stable"] for r in runs),
        "limitations": [LIMITATION],
    }
    for key in ("c11", "c12", "c44"):
        values = [r[f"{key}_GPa"] for r in runs]
        out[f"{key}_GPa"] = float(np.mean(values))
        out[f"{key}_std_GPa"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return out


def main(argv=None) -> int:
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.core.fileio import atomic_write_text

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mlip-config", required=True, type=Path)
    ap.add_argument("--lattice", required=True, choices=["bcc", "fcc"])
    ap.add_argument("--a", required=True, type=float, help="starting lattice parameter (A)")
    ap.add_argument("--cells", required=True, type=int, help="cubic cells per direction")
    ap.add_argument("--counts", required=True, help="SYMBOL:N,... summing to the site count")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--fmax", type=float, default=1e-3)
    ap.add_argument("--relax-steps", type=int, default=300)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    counts = parse_counts(args.counts)
    calc = make_mlip_calculator(load_mlip_config(args.mlip_config))
    if "stress" not in getattr(calc, "implemented_properties", ()):
        raise SystemExit("the MLIP does not implement stress")
    result = alloy_elastic(
        calc,
        lattice=args.lattice,
        a=args.a,
        cells=args.cells,
        counts=counts,
        seeds=args.seeds,
        fmax=args.fmax,
        steps=args.relax_steps,
    )
    result["mlip_config"] = str(args.mlip_config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.out, json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"c44 {result['c44_GPa']:.1f} GPa (converged={result['converged']}) -> {args.out}")
    return 0 if result["converged"] and result["mechanically_stable"] else 1


if __name__ == "__main__":
    sys.exit(main())
