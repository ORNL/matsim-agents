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

"""Compares a development GPU run (runs/<label>) with the CPU reference (runs/<reference>, default
cpu) for the inputs of a list.

usage: hub-dev-compare.py <label> <list-file> [reference]

Prints the largest difference of every quantity QE's extract script would check, with tolerances
far tighter than the test suite's: the Hubbard code changes where sums are done, not what is summed.
"""

import re
import sys
import os
from pathlib import Path

FT = Path(os.environ.get("QE_LUX") or Path(os.environ.get("MATSIM_DIR") or Path(__file__).resolve().parents[4]) / "external/quantum-espresso/lux" / "feature-tests")
QUANTITIES = [
    ("energy", re.compile(r"^!!?\s+total energy\s+=\s+(-?[\d.]+)", re.M), 2e-7),
    ("hubbard_energy", re.compile(r"Hubbard energy\s+=\s+(-?[\d.]+)"), 2e-7),
    ("force", re.compile(r"^\s+atom\s+\d+ type\s+\d+\s+force =\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", re.M), 2e-6),
    ("total_force", re.compile(r"Total force =\s+(-?[\d.]+)"), 2e-6),
    ("pressure", re.compile(r"P=\s*(-?[\d.]+)"), 0.02),
    # Rows of the stress tensor: three components in Ry/bohr**3, then the same in kbar.
    ("stress", re.compile(r"^\s+(-?\d+\.\d{8})\s+(-?\d+\.\d{8})\s+(-?\d+\.\d{8})\s+-?\d+\.\d\d\s+-?\d+\.\d\d\s+-?\d+\.\d\d\s*$", re.M), 2e-7),
    ("magnetization", re.compile(r"total magnetization\s+=\s+(-?[\d.]+)"), 2e-4),
    ("fermi", re.compile(r"(?:the Fermi energy is|highest occupied level \(ev\):)\s+(-?[\d.]+)"), 2e-4),
    ("occupation_trace", re.compile(r"Tr\[ns\([^\]]*\]\s*(?:\(up, down, total\))?\s*=\s+(-?[\d.]+)(?:\s+(-?[\d.]+)\s+(-?[\d.]+))?"), 2e-5),
]


def parse(path):
    text = path.read_text(errors="replace") if path.is_file() else ""
    values = {"done": "JOB DONE" in text}
    for label, pattern, _ in QUANTITIES:
        found = pattern.findall(text)
        flat = []
        for item in found:
            flat += [float(x) for x in (item if isinstance(item, tuple) else (item,)) if x]
        if flat:
            values[label] = flat
    return values


def main():
    label, list_file = sys.argv[1], Path(sys.argv[2])
    reference = sys.argv[3] if len(sys.argv) > 3 else "cpu"
    failed = total = 0
    for line in list_file.read_text().split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        directory, name = line.split()
        stem = name[:-3]
        got = parse(FT / "runs" / label / directory / stem / "out")
        ref = parse(FT / "runs" / reference / directory / stem / "out")
        problems, notes = [], []
        if not ref["done"]:
            notes.append("reference did not finish")
        if got["done"] != ref["done"]:
            problems.append(f"finished: {got['done']} vs reference {ref['done']}")
        for quantity, _, tolerance in QUANTITIES:
            if quantity not in ref:
                continue
            if quantity not in got or len(got[quantity]) != len(ref[quantity]):
                problems.append(f"{quantity}: {len(got.get(quantity, []))} values vs {len(ref[quantity])}")
                continue
            delta = max(abs(a - b) for a, b in zip(got[quantity], ref[quantity]))
            notes.append(f"{quantity}={delta:.1g}")
            if delta > tolerance:
                problems.append(f"{quantity} differs by {delta:.3g}")
        total += 1
        failed += bool(problems)
        print(f"{'FAIL' if problems else 'PASS'} {directory}/{name:40s} | " + ("; ".join(problems) + " | " if problems else "") + " ".join(notes))
    print(f"\n{total - failed} passed, {failed} failed")


if __name__ == "__main__":
    main()
