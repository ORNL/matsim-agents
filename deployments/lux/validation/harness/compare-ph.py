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

"""Compares GPU phonon-chain runs with the CPU reference build and QE's benchmark outputs."""

import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("QE_LUX") or Path(os.environ.get("MATSIM_DIR") or Path(__file__).resolve().parents[4]) / "external/quantum-espresso/lux")
FT = ROOT / "feature-tests"
ARGS = {"pw": "1", "ph": "2"}
# QE's test-suite absolute tolerances: energy (Ry), phonon frequencies (cm-1), dielectric tensor, effective charges.
TOLERANCE = {"energy": 5e-5, "freq": 2.0, "diel": 5e-2, "born": 5e-2}
FREQ = re.compile(r"^\s+freq \(\s*\d+\) =\s+-?[\d.]+ \[THz\] =\s+(-?[\d.]+) \[cm-1\]", re.M)
ENERGY = re.compile(r"^!!?\s+total energy\s+=\s+(-?[\d.]+)", re.M)
BORN = re.compile(r"^\s+E[x-z]\s+\(\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*\)", re.M)


def parse(path):
    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    values = {"done": "JOB DONE" in text, "freq": [float(x) for x in FREQ.findall(text)]}
    values["energy"] = [float(x) for x in ENERGY.findall(text)[-1:]]
    values["born"] = [float(x) for row in BORN.findall(text) for x in row]
    values["diel"] = []
    block = re.search(r"Dielectric constant in cartesian axis\s*\n\s*\n((?:\s*\(.*\)\s*\n){3})", text)
    if block:
        values["diel"] = [float(x) for x in re.findall(r"-?\d+\.\d+", block.group(1))]
    return values


def worst(values, reference):
    out = {}
    for key in TOLERANCE:
        if reference[key] and len(values[key]) == len(reference[key]):
            out[key] = max(abs(a - b) for a, b in zip(values[key], reference[key]))
        elif reference[key]:
            out[key] = float("inf")
    return out


def kernels(prof):
    total = openmp = 0
    for trace in prof.glob("**/*kernel_trace.csv"):
        with trace.open() as handle:
            for line in handle:
                if line.startswith('"KERNEL_DISPATCH"'):
                    total += 1
                    openmp += '"__omp_offloading_' in line
    return total, openmp


def describe(diffs):
    return " ".join(f"{key}={value:.2g}" for key, value in diffs.items())


SUFFIX = os.environ.get("RUN_SUFFIX", "")


def main():
    list_file = Path(sys.argv[1]) if len(sys.argv) > 1 else FT / "ph-tests.txt"
    seconds = {}
    for mode in ("gpu", "cpu"):
        for line in (FT / f"runs/ph-{mode}{SUFFIX if mode == 'gpu' else ''}/status.txt").read_text().split("\n"):
            if line.strip():
                suite, program, name, code, elapsed = line.split()
                seconds[(mode, suite, name)] = (int(code), float(elapsed))
    counts = {"pass": 0, "fail": 0}
    for line in list_file.read_text().split("\n"):
        if not line.strip():
            continue
        suite, program, name = line.split()
        gpu_dir = FT / f"runs/ph-gpu{SUFFIX}/suites" / suite
        gpu = parse(gpu_dir / f"{name}.out")
        cpu = parse(FT / "runs/ph-cpu/suites" / suite / f"{name}.out")
        bench = parse(ROOT / "src/test-suite" / suite / f"benchmark.out.git.inp={name}.args={ARGS[program]}")
        code, elapsed = seconds.get(("gpu", suite, name), (None, 0.0))
        cpu_elapsed = seconds.get(("cpu", suite, name), (None, 0.0))[1]
        problems, notes = [], []
        if gpu is None or not gpu["done"] or code != 0:
            problems.append(f"GPU run did not finish (exit {code})")
        else:
            for label, reference in (("CPU", cpu), ("benchmark", bench)):
                if reference is None or not reference["done"]:
                    if label == "CPU":
                        problems.append("no CPU reference")
                    continue
                diffs = worst(gpu, reference)
                notes.append(f"vs {label}: {describe(diffs)}")
                problems += [f"{key} differs from {label} by {value:.3g}" for key, value in diffs.items()
                             if value > TOLERANCE[key]]
        total, openmp = kernels(gpu_dir / f"prof-{name}")
        verdict = "fail" if problems else "pass"
        counts[verdict] += 1
        traced = f" kernels={total} omp={openmp}" if total else ""
        print(f"{verdict.upper():4s} {suite}/{name:22s} {program} gpu={elapsed:6.1f}s cpu={cpu_elapsed:6.1f}s{traced} | "
              + ("; ".join(problems) if problems else "; ".join(notes)))
    print(f"\n{counts['pass']} passed, {counts['fail']} failed")


if __name__ == "__main__":
    main()
