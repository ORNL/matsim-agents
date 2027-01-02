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

"""Check HydraGNN analytic stress and forces against central finite differences of the energy.

    python scripts/diagnostics/hydragnn_stress_check.py --logdir MODEL_DIR \
        --element W --lattice bcc --a 3.17 [--device cpu] [--out report.json]

Stress: ``σ_ij = (1/V) ∂E/∂ε_ij`` is compared with ``[E(+h) - E(-h)] / (2 h V)`` for each of
the six symmetric strain components of a rattled, pre-strained supercell (a generic,
non-symmetric state so off-diagonal terms are non-zero). Forces: ``-∂E/∂x`` versus the
central difference on three atoms. Both are pure consistency checks of the autograd
path (no reference data); a model whose graph changes discontinuously under small
deformations (e.g. a ``max_neighbours`` cap that splits an equidistant shell) fails them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matsim_agents.science.properties.consistency import finite_difference_check, strained


def run(calc, atoms, h_strain: float, h_pos: float) -> dict:
    return finite_difference_check(calc, atoms, h_strain=h_strain, h_pos=h_pos)


def main(argv=None) -> int:
    from ase.build import bulk

    from matsim_agents.backends.mlip.calculator import make_mlip_calculator

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logdir", required=True, type=Path)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--element", required=True)
    ap.add_argument("--lattice", required=True)
    ap.add_argument("--a", type=float, required=True)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--rattle", type=float, default=0.03)
    ap.add_argument("--prestrain", type=float, default=0.01)
    ap.add_argument("--h-strain", type=float, default=1e-4)
    ap.add_argument("--h-pos", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--precision", default="fp64")
    ap.add_argument("--max-neighbours", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    mlip = {
        "backend": "hydragnn",
        "logdir": str(args.logdir),
        "device": args.device,
        "precision": args.precision,
    }
    if args.checkpoint:
        mlip["checkpoint"] = args.checkpoint
    if args.max_neighbours is not None:
        mlip["max_neighbours"] = args.max_neighbours
    calc = make_mlip_calculator(mlip)
    atoms = bulk(args.element, args.lattice, a=args.a, cubic=True).repeat(args.repeat)
    rng = np.random.default_rng(args.seed)
    atoms.positions += rng.normal(scale=args.rattle, size=atoms.positions.shape)
    pre = rng.normal(scale=args.prestrain, size=(3, 3))
    atoms = strained(atoms, 0.5 * (pre + pre.T))
    report = {"logdir": str(args.logdir), "element": args.element, "natoms": len(atoms)}
    report.update(run(calc, atoms, args.h_strain, args.h_pos))
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        from matsim_agents.core.fileio import atomic_write_text

        atomic_write_text(args.out, text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
