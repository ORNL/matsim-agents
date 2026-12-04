#!/usr/bin/env python3
"""Lists the pw.x and ph.x steps of QE's phonon test suites, in execution order: <suite> <pw|ph> <input>."""

import ast
import re
import sys
from pathlib import Path

ROOT = Path("/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux")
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
