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

"""Packed in-allocation runner for numerical-convergence plans. Software verification only."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from ase.build import bulk
from ase.io import write
from synthetic_upf import write_synthetic_upf

from matsim_agents.workflows import numerical_convergence as nc

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnostics/qe_convergence_packed.py"
_spec = importlib.util.spec_from_file_location("qe_convergence_packed", _SCRIPT)
assert _spec and _spec.loader
packed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(packed)


def _config(tmp_path: Path, launcher: list[str]) -> Path:
    pseudo = tmp_path / "pp"
    write_synthetic_upf(pseudo, "Cu.upf", "Cu", wfc=30.0, rho=240.0)
    write(tmp_path / "small.xyz", bulk("Cu", "fcc", a=3.6))
    write(tmp_path / "big.xyz", bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1)))
    config = {
        "protocol": "synthetic",
        "out_dir": str(tmp_path / "out"),
        "label": nc.SOFTWARE_ONLY,
        "base": {
            "pseudo_dir": str(pseudo),
            "pseudopotentials": {"Cu": "Cu.upf"},
            "ecutwfc_ry": 40.0,
            "ecutrho_ry": 320.0,
            "kspacing_inv_A": 0.5,
        },
        "cases": [
            {"name": "small", "structure": str(tmp_path / "small.xyz")},
            {"name": "big", "structure": str(tmp_path / "big.xyz")},
        ],
        "scans": [{"parameter": "cutoff", "values": [[40, 320], [50, 400], [60, 480]]}],
        "resources": {"launcher": launcher, "account": "acct"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(config))
    return path


def test_runs_each_pending_deck_once_through_the_launcher(tmp_path):
    log = tmp_path / "calls.txt"
    launcher = [
        sys.executable,
        "-c",
        f"import sys; open({str(log)!r}, 'a').write(sys.argv[1] + '\\n'); "
        "open(sys.argv[2], 'w').write('JOB DONE.\\n')",
        "{input}",
        "{output}",
    ]
    config = _config(tmp_path, launcher)
    assert packed.main([str(config), "--slots", "2"]) == 0
    assert len(log.read_text().splitlines()) == 6
    # Finished decks are skipped on a rerun; --min-atoms filters by cell size.
    assert packed.main([str(config), "--slots", "2"]) == 0
    assert len(log.read_text().splitlines()) == 6


def test_atom_filter_and_failure_exit_code(tmp_path):
    config = _config(tmp_path, [sys.executable, "-c", "raise SystemExit(3)"])
    assert packed.main([str(config), "--min-atoms", "8"]) == 1
    runs = nc.plan(nc.load_config(config))
    assert not any(r.output_path.is_file() for r in runs)
    assert packed.main([str(config), "--min-atoms", "100"]) == 0
