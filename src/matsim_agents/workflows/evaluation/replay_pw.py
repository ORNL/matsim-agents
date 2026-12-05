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

"""Stands in for pw.x by replaying a recorded known-answer run.

    replay_pw.py REPLAY_DIR WORK_DIR INPUT

The step is the ``relax-<fidelity>-NNN`` component of WORK_DIR nearest to it. The recorded
``REPLAY_DIR/<step>/pw.in`` must equal INPUT, except for an explicitly supplied
replay pseudopotential directory; the recorded ``pw.out`` goes to stdout.
Standalone (no package imports) so it runs from any interpreter.
"""

import re
import sys
from pathlib import Path

replay, work_dir, input_path = (Path(arg) for arg in sys.argv[1:4])
step = next(
    (part for part in reversed(work_dir.parts) if re.fullmatch(r"relax-\w+-\d{3}", part)), None
)
if step is None:
    sys.exit(f"no relax step in {work_dir}")
recorded = replay / step
if not (recorded / "pw.in").is_file():
    sys.exit(f"no recorded run for {step} in {replay}")
expected = (recorded / "pw.in").read_text()
if len(sys.argv) == 6:
    original, replacement = sys.argv[4:6]
    original_line = f"  pseudo_dir    = '{original}'"
    if expected.count(original_line) != 1:
        sys.exit(f"recorded pseudopotential directory differs from {original!r}")
    expected = expected.replace(original_line, f"  pseudo_dir    = '{replacement}'", 1)
elif len(sys.argv) != 4:
    sys.exit("expected REPLAY_DIR WORK_DIR INPUT [ORIGINAL_PSEUDO_DIR REPLAY_PSEUDO_DIR]")
if expected != input_path.read_text():
    sys.exit(f"{input_path} differs from the recorded {recorded / 'pw.in'}")
sys.stdout.write((recorded / "pw.out").read_text())
