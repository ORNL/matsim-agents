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

"""Compares GPU test-suite runs with the CPU reference build and QE's benchmark outputs."""

import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("QE_LUX") or Path(os.environ.get("MATSIM_DIR") or Path(__file__).resolve().parents[4]) / "external/quantum-espresso/lux")
FT = ROOT / "feature-tests"
# (label, pattern, tolerance against the CPU build, QE test-suite tolerance against its benchmark)
QUANTITIES = [
    ("energy", re.compile(r"^!!?\s+total energy\s+=\s+(-?[\d.]+)", re.M), 1e-5, 8e-4),
    ("force", re.compile(r"Total force =\s+(-?[\d.]+)"), 1e-4, 1e-3),
    ("pressure", re.compile(r"P=\s*(-?[\d.]+)"), 0.1, 2.0),
    ("magnetization", re.compile(r"total magnetization\s+=\s+(-?[\d.]+)"), 1e-2, 5e-2),
    ("fermi", re.compile(r"(?:the Fermi energy is|highest occupied level \(ev\):)\s+(-?[\d.]+)"), 1e-3, 8e-2),
]


def parse(path):
    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    values = {"done": "JOB DONE" in text}
    for label, pattern, _, _ in QUANTITIES:
        found = pattern.findall(text)
        if found:
            values[label] = float(found[-1])
    return values


def kernels(run):
    trace = run / "prof" / "trace_kernel_trace.csv"
    if not trace.is_file():
        return 0, 0
    total = openmp = 0
    with trace.open() as handle:
        for line in handle:
            if line.startswith('"KERNEL_DISPATCH"'):
                total += 1
                openmp += '"__omp_offloading_' in line
    return total, openmp


def differences(values, reference, column, require=None):
    worst = []
    for label, _, *tolerances in QUANTITIES:
        if label not in reference:
            continue
        if label not in values:
            # Benchmarks from other QE versions print quantities this version does not.
            if require is None or label in require:
                worst.append(f"{label} missing")
            continue
        delta = abs(values[label] - reference[label])
        if delta > tolerances[column]:
            worst.append(f"{label} {values[label]:.6f} vs {reference[label]:.6f}")
    return worst


def main():
    list_file = Path(sys.argv[1]) if len(sys.argv) > 1 else FT / "tests.txt"
    status = {}
    for line in (FT / f"runs/gpu{os.environ.get('RUN_SUFFIX', '')}/status.txt").read_text().split("\n"):
        if line.strip():
            suite, name, code, seconds = line.split()
            status[(suite, name)] = (int(code), float(seconds))
    counts = {"pass": 0, "fail": 0}
    for line in list_file.read_text().split("\n"):
        if not line.strip():
            continue
        suite, name = line.split()
        stem = name[:-3]
        gpu_run = FT / f"runs/gpu{os.environ.get('RUN_SUFFIX', '')}" / suite / stem
        gpu = parse(gpu_run / "out")
        cpu = parse(FT / "runs/cpu" / suite / stem / "out")
        bench = parse(ROOT / "src/test-suite" / suite / f"benchmark.out.git.inp={name}")
        code, seconds = status.get((suite, name), (None, 0.0))
        total, openmp = kernels(gpu_run)
        problems = []
        if gpu is None or not gpu["done"] or code != 0:
            problems.append(f"GPU run did not finish (exit {code})")
        else:
            if cpu is None or not cpu["done"]:
                problems.append("no CPU reference")
            else:
                problems += [f"vs CPU: {item}" for item in differences(gpu, cpu, 0)]
            if bench is not None:
                problems += [f"vs benchmark: {item}" for item in differences(gpu, bench, 1, require=cpu or {})]
            if openmp == 0:
                problems.append("no OpenMP target kernels")
        verdict = "fail" if problems else "pass"
        counts[verdict] += 1
        energy = f"{gpu['energy']:.8f}" if gpu and "energy" in gpu else "-"
        print(f"{verdict.upper():4s} {suite}/{name:34s} E={energy:>16s} t={seconds:6.1f}s kernels={total:7d} omp={openmp:7d} "
              + "; ".join(problems))
    print(f"\n{counts['pass']} passed, {counts['fail']} failed")


if __name__ == "__main__":
    main()
