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

"""Software verification of the transmutation timeline on constructed inventories."""

import json

import pytest
from typer.testing import CliRunner

from matsim_agents.backends.external.openmc_activation.inventory import (
    OpenMCInventory,
    OpenMCStep,
)
from matsim_agents.cli import app
from matsim_agents.science.kinetics.cluster_dynamics import ClusterState
from matsim_agents.workflows.radiation.transmutation_inventory import (
    ChainDeclaration,
    ChainError,
)
from matsim_agents.workflows.radiation.transmutation_timeline import (
    SECONDS_PER_YEAR,
    build_depletion_input,
    build_timeline,
)

DECLARED = ChainDeclaration("hard", "constructed test citation")
YEAR = SECONDS_PER_YEAR


def step(irr, cool, atoms):
    return OpenMCStep(
        irradiation_time_s=irr,
        cooling_time_s=cool,
        atoms=atoms,
        mass_kg=2.0,
        activity_bq=1.0,
        decay_heat_w=0.5,
    )


def inventory(chain="chain_hard_test.xml", steps=None):
    steps = steps or [
        step(0, 0, {"W184": 1e6, "Ta181": 1e5}),
        step(YEAR, 0, {"W184": 1e6, "Ta181": 1e5, "Re187": 100.0, "He4": 20.0, "H1": 10.0}),
        step(
            2 * YEAR,
            0,
            {"W184": 1e6, "Ta181": 1e5, "Re187": 300.0, "Os188": 5.0, "He4": 40.0, "H1": 30.0},
        ),
        step(2 * YEAR, 1000, {"W184": 1e6, "Ta181": 1e5}),
    ]
    return OpenMCInventory(
        openmc_version="0.0",
        nuclear_data_library="constructed",
        material_name="W",
        flux_cm2_s=1e14,
        temperature_K=300.0,
        input_sha256={chain: "0" * 64},
        steps=tuple(steps),
    )


def test_timeline_reports_products_per_initial_atom():
    t = build_timeline(inventory(), DECLARED)
    assert t["elements"] == ["H", "He", "Os", "Re"]
    assert [r["irradiation_time_years"] for r in t["timeline"]] == [0.0, 1.0, 2.0]
    total0 = 1.1e6
    last = t["timeline"][-1]["elements"]["Re"]
    assert last["atoms_per_initial_atom"] == pytest.approx(300.0 / total0)
    assert last["appm_of_initial"] == pytest.approx(300.0 / total0 * 1e6)
    assert t["timeline"][0]["elements"]["Re"]["atoms_per_initial_atom"] == 0.0
    assert t["intervals"][1]["atoms_per_initial_atom_per_s"]["Re"] == pytest.approx(
        200.0 / total0 / YEAR
    )


def test_cooled_steps_are_not_rows_and_initial_elements_are_optional():
    t = build_timeline(inventory(), DECLARED, elements=["Ta", "Re"])
    assert len(t["timeline"]) == 3
    assert t["elements"] == ["Ta", "Re"]


def test_unknown_requested_element_is_refused():
    with pytest.raises(ChainError):
        build_timeline(inventory(), DECLARED, elements=["Pt"])


def test_thermal_chain_makes_timeline_advisory_and_blocks_depletion():
    t = build_timeline(inventory(chain="chain_endfb80_pwr.xml"), DECLARED)
    assert not t["chain"]["usable_for_declared_spectrum"]
    assert any(c.startswith("advisory only") for c in t["caveats"])
    with pytest.raises(ChainError):
        build_depletion_input(t, {}, provenance="x")


def test_no_irradiated_step_is_refused():
    inv = inventory(steps=[step(0, 0, {"W184": 1e6})])
    with pytest.raises(ChainError):
        build_timeline(inv, DECLARED)


def _target(element):
    return {
        "state": ClusterState(
            n_vacancies=0, n_helium=0, n_hydrogen=0, environment="bulk", solutes={element: 1}
        ),
        "n_target_atoms": 54,
        "reservoir": "bulk",
    }


def test_depletion_input_uses_mean_rate_and_refuses_gas():
    t = build_timeline(inventory(), DECLARED)
    dep = build_depletion_input(t, {"Re": _target("Re")}, provenance="constructed")
    assert dep.products[0].rate_per_target_atom_per_s == pytest.approx(300.0 / 1.1e6 / (2 * YEAR))
    with pytest.raises(ChainError):
        build_depletion_input(
            t,
            {
                "He": {
                    "state": ClusterState(
                        n_vacancies=0, n_helium=1, n_hydrogen=0, environment="bulk"
                    ),
                    "n_target_atoms": 54,
                    "reservoir": "bulk",
                }
            },
            provenance="constructed",
        )


def test_negative_net_rate_is_refused():
    steps = [
        step(0, 0, {"W184": 1e6, "Ta181": 1e5}),
        step(YEAR, 0, {"W184": 1e6, "Re187": 10.0}),
        step(2 * YEAR, 0, {"W184": 1e6, "Re187": 20.0}),
    ]
    t = build_timeline(inventory(steps=steps), DECLARED, elements=["Ta"])
    with pytest.raises(ChainError):
        build_depletion_input(t, {"Ta": _target("Ta")}, provenance="constructed")


def test_cli_writes_timeline_and_depletion(tmp_path):
    path = tmp_path / "inventory.json"
    path.write_text(inventory().model_dump_json(), encoding="utf-8")
    out = tmp_path / "timeline.json"
    dep = tmp_path / "depletion.json"
    result = CliRunner().invoke(
        app,
        [
            "inventory",
            "transmutation-timeline",
            str(path),
            "--spectrum-kind",
            "hard",
            "--citation",
            "constructed",
            "--output",
            str(out),
            "--depletion-output",
            str(dep),
            "--depletion-elements",
            "Re,Os",
            "--n-target-atoms",
            "54",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["schema"].endswith("transmutation_timeline.v1")
    assert [p["solute"] for p in json.loads(dep.read_text())["products"]] == ["Re", "Os"]


def test_cli_thermal_chain_with_depletion_exits_2(tmp_path):
    path = tmp_path / "inventory.json"
    path.write_text(inventory(chain="chain_endfb80_pwr.xml").model_dump_json(), encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "inventory",
            "transmutation-timeline",
            str(path),
            "--spectrum-kind",
            "hard",
            "--citation",
            "c",
            "--depletion-output",
            str(tmp_path / "d.json"),
            "--depletion-elements",
            "Re",
            "--n-target-atoms",
            "54",
        ],
    )
    assert result.exit_code == 2
    assert not (tmp_path / "d.json").exists()
