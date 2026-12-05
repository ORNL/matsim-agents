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

import importlib.util
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "examples" / "fusion_pfc" / "synthetic_demo.py"


def test_synthetic_demo_runs(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("fusion_demo", DEMO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(tmp_path)
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out.upper()
    assert "nothing dispatched" in out
    assert (tmp_path / "ledger.jsonl").read_text().strip()
