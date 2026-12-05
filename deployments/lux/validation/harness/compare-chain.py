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

"""Compares run-chain.sh results (GPU install) with the CPU install and QE's benchmarks.

usage: compare-chain.py <tag> <list-file>

hp and epw chains are compared with QE's own extract scripts and test-suite tolerances; pp chains
have no benchmarks, so every data file written by the post-processing tools is compared with the
CPU run number by number.
"""

import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("QE_LUX") or Path(os.environ.get("MATSIM_DIR") or Path(__file__).resolve().parents[4]) / "external/quantum-espresso/lux")
FT = ROOT / "feature-tests"
SUITE = ROOT / "src/test-suite"
SECTION = {"hp": "HP", "epw": "EPW", "phtools": "PH"}
EXTRACT = {"phtools": "ph"}  # test-suite/extract-<name>.sh, when it differs from the tag
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?")
PP_TOLERANCE = (1e-4, 1e-4)  # absolute, relative


def tolerances(section):
    text = (SUITE / "userconfig.tmp").read_text()
    block = re.search(rf"^\[{section}\]\n(.*?)(?=^\[|\Z)", text, re.S | re.M).group(1)
    body = re.search(r"tolerance\s*=\s*(\(.*?\)\s*\))\s*\n\S", block, re.S).group(1)
    return {name: (absolute, relative) for absolute, relative, name in ast.literal_eval(body)}


def extract(tag, path, name, code):
    """Runs QE's extract script; returns {label: [values]}."""
    with tempfile.TemporaryDirectory() as tmp:
        link = Path(tmp) / f"benchmark.out.git.inp={name}.args={code}"
        link.symlink_to(path.resolve())
        text = subprocess.run(["bash", str(SUITE / f"extract-{EXTRACT.get(tag, tag)}.sh"), str(link)], capture_output=True,
                              text=True, cwd=tmp).stdout
    # A label line is followed by its values, on one line (hp, epw) or one per line (ph).
    values, label = {}, None
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            numbers = [float(token.replace("D", "E")) for token in line.split()]
        except ValueError:
            numbers = None
        if numbers is None or label is None:
            label = line.strip()
            values[label] = []
        else:
            values[label].extend(numbers)
    return values


def within(a, b, tolerance):
    absolute, relative = tolerance
    ok = True
    if absolute is not None:
        ok = ok and abs(a - b) <= absolute
    if relative is not None:
        ok = ok and abs(a - b) <= relative * max(abs(b), 1e-300)
    return ok


def compare_values(values, reference, limits):
    problems, worst = [], {}
    for label, expected in reference.items():
        got = values.get(label)
        if expected is None or label not in limits:
            continue
        if got is None or len(got) != len(expected):
            problems.append(f"{label}: {0 if got is None else len(got)} values, expected {len(expected)}")
            continue
        delta = max((abs(a - b) for a, b in zip(got, expected)), default=0.0)
        worst[label] = delta
        if not all(within(a, b, limits[label]) for a, b in zip(got, expected)):
            problems.append(f"{label} differs by {delta:.3g}")
    return problems, worst


def data_numbers(path):
    return [float(token.replace("D", "E").replace("d", "e")) for token in NUMBER.findall(path.read_text(errors="replace"))]


def compare_data_files(gpu_dir, cpu_dir):
    problems, checked, worst = [], 0, 0.0
    skip = (".in", ".out", ".err", ".xml", ".gather", ".hubbard")
    for cpu_file in sorted(cpu_dir.iterdir()):
        if not cpu_file.is_file() or cpu_file.suffix in skip or cpu_file.name in ("CRASH",):
            continue
        gpu_file = gpu_dir / cpu_file.name
        if not gpu_file.is_file():
            problems.append(f"{cpu_file.name} missing")
            continue
        a, b = data_numbers(gpu_file), data_numbers(cpu_file)
        checked += 1
        if len(a) != len(b):
            problems.append(f"{cpu_file.name}: {len(a)} numbers vs {len(b)}")
            continue
        delta = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
        worst = max(worst, delta)
        # Either tolerance suffices here: the files hold values that are zero to rounding.
        if not all(abs(x - y) <= PP_TOLERANCE[0] or abs(x - y) <= PP_TOLERANCE[1] * abs(y) for x, y in zip(a, b)):
            problems.append(f"{cpu_file.name} differs by {delta:.3g}")
    return problems, checked, worst


def kernels(prof):
    total = openmp = 0
    for trace in prof.glob("**/*kernel_trace.csv"):
        with trace.open() as handle:
            for line in handle:
                if line.startswith('"KERNEL_DISPATCH"'):
                    total += 1
                    openmp += '"__omp_offloading_' in line
    return total, openmp


def main():
    tag, list_file = sys.argv[1], Path(sys.argv[2])
    limits = tolerances(SECTION[tag]) if tag in SECTION else {}
    status = {}
    for mode in dict.fromkeys(("gpu", "cpu", os.environ.get("CHAIN_SUBJECT", "gpu"))):
        counter = {}
        for line in (FT / f"runs/{tag}-{mode}/status.txt").read_text().split("\n"):
            if line.strip():
                suite, code, program, name, where, exit_code, seconds = line.split()
                counter[suite] = counter.get(suite, 0) + 1
                status[(mode, suite, counter[suite])] = (where, int(exit_code), float(seconds))
    counts = {"pass": 0, "fail": 0}
    counter, suites = {}, []
    for line in list_file.read_text().split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        suite, code, program, name = line.split()
        counter[suite] = counter.get(suite, 0) + 1
        if suite not in suites:
            suites.append(suite)
        out = f"{counter[suite]:02d}_{name}"
        # CHAIN_SUBJECT=cpu checks the CPU install itself against QE's benchmarks.
        subject = os.environ.get("CHAIN_SUBJECT", "gpu")
        gpu_dir, cpu_dir = (FT / f"runs/{tag}-{mode}/suites/{suite}" for mode in (subject, "cpu"))
        where, exit_code, seconds = status.get((subject, suite, counter[suite]), ("?", None, 0.0))
        cpu_seconds = status.get(("cpu", suite, counter[suite]), ("?", None, 0.0))[2]
        suffix = ".hubbard" if program == "hp" else ".out"
        gpu_out, cpu_out = gpu_dir / (out + suffix), cpu_dir / (out + suffix)
        marker = "EPW.bib" if program == "epw" else "JOB DONE"  # epw.x does not print JOB DONE
        if program == "matdyn" and code == "8":
            marker = "freq"  # the benchmarked output is matdyn.modes
        done = (gpu_dir / (out + ".out")).is_file() and marker in (gpu_dir / (out + ".out")).read_text(errors="replace")
        problems, notes = [], []
        bench = SUITE / suite / f"benchmark.out.git.inp={name}.args={code}"
        stop = "The Fermi energy shift too big"
        text = (gpu_dir / (out + ".out")).read_text(errors="replace") if (gpu_dir / (out + ".out")).is_file() else ""
        if program == "hp" and stop in text and bench.is_file() and stop in bench.read_text(errors="replace"):
            # QE's benchmark for this case is the same controlled stop.
            notes.append("stops with 'Fermi energy shift too big', as QE's benchmark does")
        elif exit_code != 0 or not done:
            problems.append(f"run did not finish (exit {exit_code})")
        elif tag in SECTION:
            values = extract(tag, gpu_out, name, code)
            references = [("CPU", cpu_out)]
            if bench.is_file():
                references.append(("benchmark", bench))
            for label, path in references:
                if not path.is_file():
                    problems.append(f"no {label} output")
                    continue
                found, worst = compare_values(values, extract(tag, path, name, code), limits)
                problems += [f"vs {label}: {item}" for item in found]
                notes.append(f"vs {label}: " + (" ".join(f"{k}={v:.2g}" for k, v in worst.items()) or "nothing to compare"))
        total, openmp = kernels(gpu_dir / f"prof-{out}")
        verdict = "fail" if problems else "pass"
        counts[verdict] += 1
        traced = f" kernels={total} omp={openmp}" if (gpu_dir / f"prof-{out}").is_dir() else ""
        print(f"{verdict.upper():4s} {suite}/{out:24s} {program:8s} on {where} gpu-run={seconds:6.1f}s cpu-run={cpu_seconds:6.1f}s{traced} | "
              + ("; ".join(problems) if problems else "; ".join(notes)))
    if tag not in SECTION:
        for suite in suites:
            gpu_dir, cpu_dir = (FT / f"runs/{tag}-{mode}/suites/{suite}" for mode in (os.environ.get("CHAIN_SUBJECT", "gpu"), "cpu"))
            problems, checked, worst = compare_data_files(gpu_dir, cpu_dir)
            verdict = "fail" if problems or not checked else "pass"
            counts[verdict] += 1
            print(f"{verdict.upper():4s} {suite}: {checked} data files, largest difference {worst:.3g} | " + "; ".join(problems))
    print(f"\n{counts['pass']} passed, {counts['fail']} failed")


if __name__ == "__main__":
    main()
