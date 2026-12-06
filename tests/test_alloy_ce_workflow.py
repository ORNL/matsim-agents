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

import json

import numpy as np
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.workflows.alloy_cluster_expansion import (
    ClusterExpansionConfig,
    build_template,
    plan_training,
    run_workflow,
)

CFG = {
    "species": ["Fe", "Cr"],
    "fractions": [0.5, 0.5],
    "lattice": {"lattice_parameter_A": 2.87, "repeats": 4},
    "cluster_space": {"pair_shells": 2},
    "training": {"n_structures": 40, "composition_spread": 0.1},
    "monte_carlo": {
        "settings": {
            "temperatures_K": [3000, 500],
            "equilibration_sweeps": 20,
            "production_sweeps": 40,
            "n_blocks": 4,
        }
    },
}


def test_dry_run_plans_without_evaluating(tmp_path):
    cfg = ClusterExpansionConfig.model_validate(CFG)
    summary = run_workflow(cfg, tmp_path, dry_run=True)
    assert summary["status"] == "exploratory" and summary["dry_run"]
    assert (tmp_path / "plan.json").exists() and not (tmp_path / "fit.json").exists()
    assert summary["n_reference_energy_evaluations"] == 40


def test_fit_and_mc_from_energies_file(tmp_path):
    cfg = ClusterExpansionConfig.model_validate(CFG)
    lattice, occ = plan_training(cfg)
    spin = np.where(occ == 0, 1.0, -1.0)
    from ase.neighborlist import neighbor_list

    i, j, d = neighbor_list("ijd", build_template(cfg), 2.6)
    nn = d < 2.6
    energies = [0.5 * 0.02 * float(np.sum(s[i[nn]] * s[j[nn]])) for s in spin]
    (tmp_path / "e.json").write_text(json.dumps(energies))
    cfg = cfg.model_copy(
        update={"training": cfg.training.model_copy(update={"energies_file": tmp_path / "e.json"})}
    )
    summary = run_workflow(cfg, tmp_path / "run")
    assert summary["fit"]["cv_rmse_meV_atom"] < 1e-3
    assert summary["stages"]["monte_carlo"] == "done"
    mc = json.loads((tmp_path / "run" / "mc.json").read_text())
    assert mc["status"] == "exploratory"


def test_cli_dry_run(tmp_path):
    import yaml

    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(CFG))
    result = CliRunner().invoke(
        app, ["alloy-ce", "run", str(path), "--out", str(tmp_path / "o"), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "o" / "plan.json").exists()


def test_dry_run_does_not_read_energies_file(tmp_path):
    cfg = ClusterExpansionConfig.model_validate(
        {**CFG, "training": {**CFG["training"], "energies_file": str(tmp_path / "missing.json")}}
    )
    summary = run_workflow(cfg, tmp_path / "o", dry_run=True)
    assert summary["stages"]["fit"].startswith("skipped")
