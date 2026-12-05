#!/usr/bin/env python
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

"""Run the pending decks of a numerical-convergence plan inside one Slurm allocation.

The ``numerical_convergence`` submit stage sends one scheduler job per deck. On Lux that books
a whole 8-GPU node for one 2-atom CPU run. This script instead runs the decks of the plan
side by side inside the current allocation, ``--slots`` at a time, each through the config's
``resources.launcher``. When it finishes, run the ``collect`` and ``analyse`` stages as usual.

A deck counts as done when its pw.out ends in JOB DONE. Decks are taken largest first, so the
long runs do not trail at the end. ``--max-atoms`` and ``--min-atoms`` split a plan across jobs.

    python scripts/diagnostics/qe_convergence_packed.py <config.yaml> --slots 8
"""

from __future__ import annotations

import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from matsim_agents.workflows.numerical_convergence import PlannedRun, load_config, plan


def _done(run: PlannedRun) -> bool:
    path = run.output_path
    return path.is_file() and "JOB DONE" in path.read_text(errors="replace")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--min-atoms", type=int, default=0)
    parser.add_argument("--max-atoms", type=int, default=10**6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    runs = [
        r for r in plan(config) if args.min_atoms <= r.natoms <= args.max_atoms and not _done(r)
    ]
    runs.sort(key=lambda r: (-r.natoms, -r.ecutwfc_ry, -(r.kpts[0] * r.kpts[1] * r.kpts[2])))
    print(f"{len(runs)} pending decks, {args.slots} slots", flush=True)
    if args.dry_run:
        for r in runs:
            print(r.scan, r.value, r.case, r.natoms, r.kpts)
        return 0

    def execute(run: PlannedRun) -> int:
        command = [
            part.format(input=str(run.input_path), output=str(run.output_path))
            for part in config.resources.launcher
        ]
        start = time.time()
        code = subprocess.call(command, cwd=run.directory)
        status = "done" if _done(run) else f"failed rc={code}"
        print(
            f"{run.scan} {run.value} {run.case}: {status} in {time.time() - start:.0f} s",
            flush=True,
        )
        return 0 if status == "done" else 1

    with ThreadPoolExecutor(max_workers=args.slots) as pool:
        failures = sum(pool.map(execute, runs))
    print(f"{failures} of {len(runs)} decks failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
