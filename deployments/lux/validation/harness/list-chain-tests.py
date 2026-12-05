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

"""Lists the steps of QE's hp_* or epw_* test suites in execution order: <suite> <code> <program> <input>.

usage: list-chain-tests.py <hp|epw> [suite...]
"""

import ast
import re
import sys
import os
from pathlib import Path

ROOT = Path(os.environ.get("QE_LUX") or Path(os.environ.get("MATSIM_DIR") or Path(__file__).resolve().parents[4]) / "external/quantum-espresso/lux")
# Argument codes of test-suite/run-hp.sh and run-epw.sh.
PROGRAMS = {
    "hp": {"1": "pw", "2": "pw", "3": "hp", "4": "hp"},
    "epw": {"0": "pw", "1": "pw", "2": "ph", "3": "epw", "4": "q2r", "5": "epw"},
}


def main():
    kind, wanted = sys.argv[1], sys.argv[2:]
    text = (ROOT / "src/test-suite/jobconfig").read_text()
    pattern = rf"^\[({kind}_[^/\]*]+)/\]\s*\n(?:.*\n)*?inputs_args\s*=\s*(.*)$"
    for match in re.finditer(pattern, text, re.M):
        suite, items = match.group(1), ast.literal_eval(f"[{match.group(2).strip().rstrip(',')}]")
        if wanted and suite not in wanted:
            continue
        if any(code not in PROGRAMS[kind] for _, code in items):
            print(f"# {suite}: uses steps this runner does not support", file=sys.stderr)
            continue
        if kind == "hp":
            # Suites repeat the chain with k-point pools (codes 2 and 4); keep the first variant.
            first = {"1", "3"} if any(code == "1" for _, code in items) else {"2", "4"}
            items = [item for item in items if item[1] in first]
        for name, code in items:
            print(suite, code, PROGRAMS[kind][code], name)


if __name__ == "__main__":
    main()
