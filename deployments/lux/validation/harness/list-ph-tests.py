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

"""Lists the pw.x and ph.x steps of QE's phonon test suites, in execution order: <suite> <pw|ph> <input>."""

import ast
import re
import sys
import os
from pathlib import Path

ROOT = Path(os.environ.get("QE_LUX") or Path(os.environ.get("MATSIM_DIR") or Path(__file__).resolve().parents[4]) / "external/quantum-espresso/lux")
PROGRAMS = {"1": "pw", "2": "ph"}


def main():
    wanted = sys.argv[1:]
    text = (ROOT / "src/test-suite/jobconfig").read_text()
    for match in re.finditer(r"^\[(ph_[^/\]]+)/\]\s*\n(?:.*\n)*?inputs_args\s*=\s*(.*)$", text, re.M):
        suite, items = match.group(1), ast.literal_eval(f"[{match.group(2).strip().rstrip(',')}]")
        if wanted and suite not in wanted:
            continue
        for name, code in items:
            if code in PROGRAMS:
                print(suite, PROGRAMS[code], name)


if __name__ == "__main__":
    main()
