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

"""Materials-properties workflow wiring, run end to end with EMT in place of an MLIP."""

from __future__ import annotations

import json
import math

import pytest
from ase.calculators.emt import EMT
from typer.testing import CliRunner

from matsim_agents.workflows.materials_properties import (
    MaterialsPropertiesConfig,
    plan_properties,
    run_properties,
)
from matsim_agents.workflows.materials_properties.diffusion_stage import defect_cell

A_GUESS = 3.65  # deliberately off the EMT Cu value (about 3.59 A)


def config(tmp_path, **stages):
    base = {
        "material": {"symbol": "Cu", "lattice": "fcc", "lattice_parameter_A": A_GUESS},
        "mlip": {"backend": "test-emt"},
        "output_dir": tmp_path / "out",
        "relaxation": {"fmax_eV_A": 0.05, "max_steps": 200},
        "equilibrium": {
            "supercell": [1, 1, 1],
            "linear_strains": [-0.04, -0.03, -0.02, -0.01, 0.0, 0.01],
        },
    }
    base.update(stages)
    return MaterialsPropertiesConfig.model_validate(base)


class CountingEMT:
    def __init__(self):
        self.made = 0

    def __call__(self):
        self.made += 1
        return EMT()


def test_equilibrium_phonons_surfaces_and_faults_with_resume(tmp_path):
    cfg = config(
        tmp_path,
        phonons={
            "enabled": True,
            "supercell": [2, 2, 2],
            "thermo_temperatures_K": [300.0, 600.0],
            "qha_linear_strains": [-0.01, -0.005, 0.0, 0.005, 0.01],
            "qha_temperatures_K": [100.0, 300.0, 500.0],
        },
        surfaces={"enabled": True, "millers": [[1, 1, 1], [1, 0, 0]], "layer_counts": [3, 4, 5]},
        stacking_faults=[
            {
                "enabled": True,
                "name": "isf",
                "directions": [[1, -1, 0], [1, 1, -2], [1, 1, 1]],
                "size": [1, 1, 3],
                "path_in_a": [0.0, math.sqrt(6) / 2],
                "n_points": 7,
                "max_closure_J_m2": 0.05,
            }
        ],
    )
    factory = CountingEMT()
    summary = run_properties(cfg, factory, model_identity="emt", log=lambda _: None)
    assert not summary["aborted"]
    status = {s["name"]: s for s in summary["stages"]}
    assert set(status) == {
        "equilibrium",
        "phonons",
        "surface_111",
        "surface_100",
        "stacking_fault_isf",
    }
    assert all(s["status"] == "done" for s in status.values()), status
    assert factory.made == 1  # one model, shared by every stage

    out = cfg.output_dir
    eq = json.loads((out / "equilibrium.json").read_text())
    assert eq["converged"], eq["problems"]
    assert eq["lattice_parameter_A"] == pytest.approx(3.59, abs=0.02)
    assert 100 < eq["bulk_modulus_GPa"] < 200

    ph = json.loads((out / "phonons.json").read_text())
    assert ph["dynamically_stable"] and ph["n_imaginary"] == 0
    assert 5 < ph["max_frequency_THz"] < 10
    assert len(ph["qha"]) == 3
    alpha = ph["qha"][1]["thermal_expansion_per_K"]
    assert alpha is not None and alpha > 0

    s111 = json.loads((out / "surface_111.json").read_text())
    s100 = json.loads((out / "surface_100.json").read_text())
    assert 0.5 < s111["gamma_fit_J_m2"] < s100["gamma_fit_J_m2"] < 2.5

    sf = json.loads((out / "stacking_fault_isf.json").read_text())
    assert sf["unstable_J_m2"] > 0
    assert sf["stable_faults"], "the intrinsic fault is a local minimum of the GSF line"

    again = CountingEMT()
    summary2 = run_properties(cfg, again, model_identity="emt", log=lambda _: None)
    assert all(s["status"] == "cached" for s in summary2["stages"])
    assert summary2["model_calls_this_run"]["force_calls"] == 0

    # A different model, or one that cannot be identified, reuses nothing.
    for identity in ("emt-retrained", None):
        rerun = run_properties(cfg, CountingEMT(), model_identity=identity, log=lambda _: None)
        assert all(s["status"] == "done" for s in rerun["stages"]), identity

    changed = cfg.model_copy(
        update={"relaxation": cfg.relaxation.model_copy(update={"fmax_eV_A": 0.04})}
    )
    summary3 = run_properties(changed, CountingEMT(), model_identity="emt", log=lambda _: None)
    assert all(s["status"] == "done" for s in summary3["stages"])


def test_alloy_loops_and_diffusion_stages(tmp_path):
    cfg = config(
        tmp_path,
        equilibrium={"enabled": False},
        alloy={
            "enabled": True,
            "species": ["Cu", "Ni"],
            "training_compositions": [[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]],
            "structures_per_composition": 6,
            "training_supercell": [2, 2, 2],
            "max_loo_meV_atom": 10.0,
            "mc_composition": [0.5, 0.5],
            "mc_supercell": [3, 3, 3],
            "mc_temperatures_K": [1500.0, 600.0],
            "equilibration_sweeps": 10,
            "production_sweeps": 40,
        },
        diffusion={
            "enabled": True,
            "defect": "vacancy",
            "supercell": [2, 2, 2],
            "temperatures_K": [900.0, 1100.0, 1300.0],
            "equilibration_steps": 20,
            "production_steps": 200,
            "sample_every": 2,
            "min_msd_A2": 0.01,
        },
    )
    summary = run_properties(cfg, CountingEMT(), log=lambda _: None)
    status = {s["name"]: s for s in summary["stages"]}
    assert status["reference"]["status"] == "done"
    assert status["alloy"]["status"] == "done", status["alloy"]
    assert status["diffusion_vacancy"]["status"] == "done", status["diffusion_vacancy"]
    alloy = json.loads((cfg.output_dir / "alloy.json").read_text())
    assert alloy["training_structures"] == 18
    assert alloy["final_configuration_check"]["ok"]
    assert len(alloy["monte_carlo"]["temperatures"]) == 2
    diff = json.loads((cfg.output_dir / "diffusion_vacancy.json").read_text())
    assert set(diff["temperatures"]) == {"900", "1100", "1300"}
    assert diff["n_atoms"] == 31
    assert isinstance(diff["start_relaxed"], bool) and isinstance(diff["notes"], list)
    for row in diff["temperatures"].values():
        assert row["equilibration_steps_run"] >= 20
        assert row["equilibration_temperature_K"] > 0
    # Per-temperature trajectories are cached individually.
    keys = [
        json.loads(line)["key"]
        for line in (cfg.output_dir / "stages.jsonl").read_text().splitlines()
    ]
    assert sum(k.startswith("diffusion_vacancy/T=") for k in keys) == 3


def test_loop_stage_and_failed_stage_does_not_stop_the_rest(tmp_path):
    cfg = config(
        tmp_path,
        equilibrium={"enabled": False},
        loops={
            "enabled": True,
            "kind": "vacancy",
            "burgers_in_a": [0.5, 0.5, 0.0],
            "supercell": [4, 4, 4],
            "radii_A": [1.5, 3.0, 4.0, 5.0],
        },
        grain_boundaries=[{"enabled": True, "name": "bad", "axis": [0, 0, 1], "normal": [0, 0, 1]}],
    )
    summary = run_properties(cfg, CountingEMT(), log=lambda _: None)
    status = {s["name"]: s for s in summary["stages"]}
    assert status["grain_boundary_bad"]["status"] == "error"
    assert (cfg.output_dir / "grain_boundary_bad.error.txt").is_file()
    assert status["loops_vacancy"]["status"] == "done"
    loops = json.loads((cfg.output_dir / "loops_vacancy.json").read_text())
    sizes = [x["n_defects"] for x in loops["loops"]]
    assert sizes == sorted(set(sizes))
    assert all(x["formation_energy_eV"] > 0 for x in loops["loops"])


def test_dumbbell_cell_and_plan(tmp_path):
    cfg = config(
        tmp_path,
        phonons={"enabled": True, "supercell": [2, 2, 2]},
        diffusion={
            "enabled": True,
            "defect": "dumbbell",
            "supercell": [2, 2, 2],
            "temperatures_K": [300, 400, 500],
        },
    )
    cell = defect_cell(cfg.material, 3.6, cfg.diffusion)
    assert len(cell) == 33
    plan = plan_properties(cfg)
    stages = {s["stage"]: s for s in plan["stages"]}
    assert stages["phonons"]["force_calls"] == 1 + 6 * 32
    assert stages["diffusion_dumbbell"]["md_steps"] == 3 * (1000 + 10000)


def test_config_validation(tmp_path):
    with pytest.raises(ValueError):
        config(tmp_path, phonons={"enabled": True, "qha_linear_strains": [0.0, 0.01]})
    with pytest.raises(ValueError):
        config(
            tmp_path,
            alloy={
                "enabled": True,
                "species": ["Cu", "Ni"],
                "training_compositions": [[0.5, 0.4], [0.5, 0.5]],
                "mc_composition": [0.5, 0.5],
                "mc_temperatures_K": [300],
            },
        )
    with pytest.raises(ValueError):
        config(tmp_path, unknown_stage={})


def test_cli_plan_reads_yaml_with_mlip_block(tmp_path, monkeypatch):
    from matsim_agents.cli import app
    from matsim_agents.workflows.materials_properties import config as config_module

    class FakeMLIP:
        def model_dump(self, mode="python"):
            return {"backend": "fake"}

    monkeypatch.setattr(
        "matsim_agents.backends.mlip.config.load_mlip_config", lambda path: FakeMLIP()
    )
    path = tmp_path / "p.yaml"
    path.write_text(
        "vars:\n  ELEMENT: Cu\n"
        "mlip:\n  backend: hydragnn\n"
        "material: {symbol: '${ELEMENT}', lattice: fcc, lattice_parameter_A: 3.6}\n"
        "output_dir: run\n"
        "surfaces: {enabled: true, millers: [[1, 1, 1]], layer_counts: [3, 4, 5]}\n"
    )
    cfg = config_module.load_materials_properties_config(path)
    assert cfg.material.symbol == "Cu"
    assert cfg.output_dir == (tmp_path / "run").resolve()
    result = CliRunner().invoke(app, ["properties", "plan", str(path)])
    assert result.exit_code == 0, result.output
    assert "surface_111" in result.output


def test_agent_executor_runs_a_properties_task_with_the_run_mlip(tmp_path, monkeypatch):
    from matsim_agents.agents.roles import executor
    from matsim_agents.agents.state import MatSimState, TaskSpec

    monkeypatch.delenv("MATSIM_TEST_UNSET_LOGDIR", raising=False)
    path = tmp_path / "props.yaml"
    path.write_text(
        # The run's selection replaces this block, so its unset variable must not matter.
        "mlip: {backend: hydragnn, logdir: '${MATSIM_TEST_UNSET_LOGDIR}'}\n"
        "material: {symbol: Cu, lattice: fcc, lattice_parameter_A: 3.6}\n"
        "output_dir: run\n"
        "equilibrium: {supercell: [1, 1, 1]}\n"
    )

    class RunMLIP:
        def model_dump(self, mode="python"):
            return {"backend": "run-selection"}

    seen = {}

    def fake_run(cfg, calc_factory=None, *, log=print):
        seen["mlip"] = cfg.mlip
        return run_properties(cfg, EMT, log=log)

    monkeypatch.setattr(executor, "_mlip_config", lambda cfg: RunMLIP())
    monkeypatch.setattr("matsim_agents.workflows.materials_properties.run_properties", fake_run)
    state = MatSimState(
        objective="x", pending_tasks=[TaskSpec(kind="properties", config_path=str(path))]
    )
    out = executor.executor_node(state)
    assert seen["mlip"] == {"backend": "run-selection"}
    assert out["pending_tasks"] == []
    assert out["property_runs"][0]["stages"][0]["name"] == "equilibrium"
    assert "equilibrium=done" in out["messages"][0].content
    assert (tmp_path / "run" / "equilibrium.json").is_file()


def test_model_identity_hashes_the_pinned_hydragnn_files(tmp_path, monkeypatch):
    from matsim_agents.backends.mlip import hydragnn_source
    from matsim_agents.workflows.materials_properties.runner import _mlip_identity

    commit = {"value": "a" * 40}
    monkeypatch.setattr(
        hydragnn_source, "verify_hydragnn_source", lambda logdir: {"commit": commit["value"]}
    )
    logdir = tmp_path / "logdir"
    logdir.mkdir()
    (logdir / "config.json").write_text("{}")
    (logdir / "model.pk").write_bytes(b"weights-1")
    mlip = {"backend": "hydragnn", "logdir": str(logdir), "inference_head": "OMat24"}
    unpinned, reason = _mlip_identity(mlip)
    assert unpinned is None and "mlip.checkpoint" in reason

    pinned = {**mlip, "checkpoint": "model.pk"}
    first, reason = _mlip_identity(pinned)
    assert reason is None and str(logdir / "model.pk") in first["files"]
    (logdir / "model.pk").write_bytes(b"weights-2")  # retrained in place: same config
    second, _ = _mlip_identity(pinned)
    assert second["identifier"] == first["identifier"] and second != first
    assert second["source"] == {"hydragnn_commit": "a" * 40}
    commit["value"] = "b" * 40  # same files, different HydraGNN source: no reuse
    third, _ = _mlip_identity(pinned)
    assert third["files"] == second["files"] and third != second


def test_unverified_hydragnn_source_disables_reuse(tmp_path, monkeypatch):
    from matsim_agents.backends.mlip import hydragnn_source
    from matsim_agents.workflows.materials_properties.runner import _mlip_identity

    def refuse(logdir):
        raise ValueError("HydraGNN at /x has uncommitted changes to tracked files")

    monkeypatch.setattr(hydragnn_source, "verify_hydragnn_source", refuse)
    logdir = tmp_path / "logdir"
    logdir.mkdir()
    (logdir / "config.json").write_text("{}")
    (logdir / "model.pk").write_bytes(b"weights")
    mlip = {
        "backend": "hydragnn",
        "logdir": str(logdir),
        "inference_head": "OMat24",
        "checkpoint": "model.pk",
    }
    identity, reason = _mlip_identity(mlip)
    assert identity is None and "uncommitted changes" in reason


def test_training_snapshot_is_part_of_the_reuse_identity(tmp_path, monkeypatch):
    from matsim_agents.backends.mlip import hydragnn_source
    from matsim_agents.workflows.materials_properties.runner import _mlip_identity

    monkeypatch.setattr(hydragnn_source, "verify_hydragnn_source", lambda logdir: {"commit": "c"})
    logdir = tmp_path / "logdir"
    snapshot = logdir / "training-reference"
    snapshot.mkdir(parents=True)
    (logdir / "config.json").write_text("{}")
    (logdir / "model.pk").write_bytes(b"weights")
    (logdir / "energy-convention.json").write_text(json.dumps({"checkpoint": "model.pk"}))
    for name in ("energy-convention.json", "elemental-references.json", "formation.extxyz"):
        (snapshot / name).write_text(name)
    mlip = {"backend": "hydragnn", "logdir": str(logdir), "inference_head": "OMat24"}
    before, reason = _mlip_identity(mlip)
    assert reason is None
    (snapshot / "formation.extxyz").write_text("edited")
    edited, _ = _mlip_identity(mlip)
    assert edited is not None and edited != before
    (snapshot / "elemental-references.json").unlink()
    assert _mlip_identity(mlip)[0] not in (None, before, edited)
    for path in snapshot.iterdir():
        path.unlink()
    identity, reason = _mlip_identity(mlip)
    assert identity is None and "training-reference" in reason


def test_qha_drops_volumes_whose_mode_analysis_reports_problems(monkeypatch):
    from types import SimpleNamespace

    from matsim_agents.workflows.materials_properties import phonon_stage
    from matsim_agents.workflows.materials_properties.config import PhononStage

    stage = PhononStage(
        supercell=[1, 1, 1],
        qha_linear_strains=[-0.02, -0.01, 0.0, 0.01, 0.02, 0.03],
        qha_temperatures_K=[300.0],
    )
    calls_made = {"n": 0}

    def fake_modes(atoms, stage, calls):
        calls_made["n"] += 1
        flagged = calls_made["n"] == 4  # the third strained volume (strain 0)
        fc = SimpleNamespace(problems=[], limitations=[], converged=True, calculations=1)
        modes = SimpleNamespace(
            problems=["2 soft imaginary modes dropped"] if flagged else [],
            limitations=[],
            n_imaginary=0,
            kind="stable",
            dynamically_stable=True,
            real_frequencies_hz=[1e12, 2e12, 3e12],
            frequencies_hz=[1e12, 2e12, 3e12],
        )
        return fc, modes

    captured = {}

    def fake_qha(inp, temperatures):
        captured["volumes"] = len(inp.volumes)
        raise ValueError("stop here")

    monkeypatch.setattr(phonon_stage, "_modes", fake_modes)
    monkeypatch.setattr(phonon_stage, "quasi_harmonic", fake_qha)
    calls = SimpleNamespace(energy=lambda atoms: (-1.0, True))
    from matsim_agents.workflows.materials_properties.config import MaterialSpec

    out = phonon_stage.run_phonons(
        MaterialSpec(symbol="Cu", lattice="fcc", lattice_parameter_A=3.6), 3.6, stage, calls
    )
    assert captured.get("volumes") == 5, out["problems"]
    assert any("strain +0.000" in p and "soft imaginary" in p for p in out["problems"])
    assert out["converged"] is False


def test_fallback_planner_queues_properties_configs_and_skips_other_yaml(tmp_path, monkeypatch):
    from matsim_agents.agents.roles.planner import planner_node
    from matsim_agents.agents.state import MatSimState

    monkeypatch.delenv("MATSIM_TEST_UNSET_LOGDIR", raising=False)
    good = tmp_path / "props.yaml"
    good.write_text(
        "mlip: {backend: hydragnn, logdir: '${MATSIM_TEST_UNSET_LOGDIR}'}\n"
        "material: {symbol: Cu, lattice: fcc, lattice_parameter_A: 3.6}\noutput_dir: run\n"
    )
    other = tmp_path / "other.yaml"
    other.write_text("not_a_properties_key: 1\n")
    state = MatSimState(
        objective=f"Compute the properties in {good} and {other}",
        llm_provider="nonexistent_provider",
    )
    out = planner_node(state)
    assert [(t.kind, t.config_path) for t in out["plan"]] == [("properties", str(good))]
    assert str(other) in out["messages"][0].content


def test_properties_only_objective_is_analyzed_and_reported():
    from matsim_agents.agents.roles.analyst import _deterministic_summary
    from matsim_agents.agents.state import MatSimState
    from matsim_agents.cli.objective import _property_run_summary

    run = {
        "config_path": "w.yaml",
        "aborted": False,
        "mlip": {"backend": "hydragnn"},
        "stages": [
            {"name": "equilibrium", "status": "done", "converged": True, "problems": []},
            {"name": "phonons", "status": "cached", "converged": False, "problems": ["x"]},
            {"name": "alloy", "status": "error", "converged": False, "error": "boom"},
        ],
    }
    summary = _deterministic_summary(MatSimState(objective="x", property_runs=[run]))
    assert "No relaxation results" not in summary
    assert "w.yaml: 2/3 stage(s) finished; unconverged: phonons; failed: alloy." in summary
    assert _property_run_summary(run)["stages"][2] == {
        "name": "alloy",
        "status": "error",
        "converged": False,
        "error": "boom",
    }
