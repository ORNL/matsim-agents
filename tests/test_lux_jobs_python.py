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

"""Lux job scripts take their Python from MATSIM_PY (a pinned worktree has no .venv)."""

import re
from pathlib import Path

JOBS = Path(__file__).resolve().parents[1] / "deployments" / "lux" / "jobs"


def test_every_lux_job_python_honours_matsim_py():
    bare = re.compile(r"(?<!:-)\$\{?REPO\}?/\.venv/bin/python")
    offenders = [
        f"{p.name}:{i}"
        for p in sorted(JOBS.glob("*.sh"))
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if bare.search(line) and not line.lstrip().startswith("#")
    ]
    assert not offenders, offenders
