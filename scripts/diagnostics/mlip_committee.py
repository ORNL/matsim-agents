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

"""Flag frames where a committee of MLIP variants disagrees (out-of-training-data detector).

    python scripts/diagnostics/mlip_committee.py --members a.yaml b.yaml c.yaml \\
        --frames traj.extxyz --energy-tol 0.01 --force-tol 0.3 --out committee.json

``--members`` are YAML files with an ``mlip`` block (two or more). ``--frames`` is any ASE
readable file (MD, cascade or NEB-image trajectory); ``--stride`` thins it. The tolerances
should come from the spread on held-out frames (run once on the test split and take a high
quantile); they have no safe default. Exit 1 when any frame is flagged, so a stage can stop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ase.io import read

from matsim_agents.backends.mlip.committee import scan
from matsim_agents.backends.mlip.config import load_mlip_config
from matsim_agents.core.fileio import atomic_write_text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--members", nargs="+", required=True, type=Path)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--energy-tol", required=True, type=float, help="eV/atom")
    ap.add_argument("--force-tol", required=True, type=float, help="eV/A")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    calcs = [load_mlip_config(m).build_calculator() for m in args.members]
    frames = read(args.frames, index=f"::{args.stride}")
    res = scan(
        calcs, frames, energy_tol_eV_per_atom=args.energy_tol, force_tol_eV_per_A=args.force_tol
    )
    rows = [
        {
            "frame": i * args.stride,
            "energy_std_per_atom": r.energy_std_per_atom,
            "force_std_max": r.force_std_max,
            "flagged": r.flagged,
            "reasons": list(r.reasons),
        }
        for i, r in enumerate(res)
    ]
    n_bad = sum(r.flagged for r in res)
    atomic_write_text(
        args.out,
        json.dumps(
            {
                "members": [str(m) for m in args.members],
                "n_frames": len(rows),
                "n_flagged": n_bad,
                "frames": rows,
            },
            indent=1,
        )
        + "\n",
    )
    print(f"{n_bad}/{len(rows)} frames flagged; {args.out}")
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
