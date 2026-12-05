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

"""Spectrum-derived defect acquisition, NEB preparation and AL labelling."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from ase.build import bulk
from ase.io import read
from ase.io.jsonio import encode

from matsim_agents.backends.dft.base import DFTResult
from matsim_agents.backends.dft.config import DFTConfig, QEBackendConfig
from matsim_agents.backends.dft.qe_neb import QENebConfig
from matsim_agents.backends.mlip.config import MACEConfig
from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.defects.wigner_seitz import wigner_seitz_analysis
from matsim_agents.science.irradiation.contracts import (
    IrradiationScenario,
    PKASourceProvenance,
    PKASpectrum,
    RecoilSpecies,
    SpeciesSpectrum,
)
from matsim_agents.science.magnetism.survey import ElementStart, MagneticSurvey
from matsim_agents.workflows import runner
from matsim_agents.workflows.active_learning import labelling, loop, surrogate
from matsim_agents.workflows.active_learning.config import TrainingReferences
from matsim_agents.workflows.radiation import integrated
from matsim_agents.workflows.radiation.defect_discovery import (
    build_candidates,
    prepare_pathways,
    run_discovery,
    select_defects,
    validate_al_config,
)
from tests.integration.test_al_loop_dryrun import _make_cfg
from tests.synthetic_upf import write_synthetic_upf


def _record(tasks: Path, index: int, probability: float, shift: float = 0.0) -> dict:
    parent = bulk("Fe", "bcc", a=2.86, cubic=True).repeat((3, 3, 3))
    final = parent.copy()
    final.positions[0] = parent.positions[1] + [0.513 + shift, -1.055, 1.237]
    ws = wigner_seitz_analysis(parent, final)
    assert ws.vacant_sites == (0,) and ws.interstitial_atoms == (0,) and ws.n_ambiguous == 0
    artifacts = {}
    for name, atoms in (("reference", parent), ("final", final)):
        path = tasks / f"{index}-{name}.json"
        path.write_text(encode(atoms))
        artifacts[name] = {"path": path.name, "sha256": sha256_file(path)}
    return {
        "id": index,
        "event_id": f"event-{index}",
        "spectrum_sha256": "synthetic-spectrum",
        "spectrum_channel": "elastic",
        "recoil_species": "Fe56",
        "energy_eV": 100.0,
        "event_probability": probability,
        "event_probability_basis": "sampled_species_energy_bin_probability",
        "spectrum_bin": [0, index],
        "spectrum_bin_low_mev": 1e-6 * (index + 1),
        "spectrum_bin_high_mev": 1e-6 * (index + 2),
        "seed": index,
        "temperature_K": 100.0,
        "execution_fingerprint": "synthetic-fingerprint",
        "qualification": "exploratory_unqualified",
        "numerically_stable": True,
        "boundary_ok": True,
        "n_vacancies": 1,
        "n_interstitials": 1,
        "n_antisites": 0,
        "wigner_seitz": asdict(ws),
        "defect_structures": artifacts,
    }


@pytest.fixture
def inputs(tmp_path):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    records = [_record(tasks, i, rate, shift=i * 0.01) for i, rate in enumerate((0.8, 0.15, 0.05))]
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    write_synthetic_upf(pseudo, "Fe.upf", "Fe")
    neb = QENebConfig(
        n_images=6,
        species=("Fe",),
        pseudo_dir=str(pseudo),
        pseudopotentials={"Fe": "Fe.upf"},
        ecutwfc_ry=50,
        ecutrho_ry=400,
        occupations="smearing",
        degauss_ry=0.02,
        kpts=(2, 2, 2),
        nspin=1,
    )
    survey = MagneticSurvey(
        elements={"Fe": ElementStart(moment_muB=1, qe_starting_magnetization=0.5)}
    )
    return tasks, records, pseudo, neb, survey


def test_selection_covers_rare_and_damage_then_uncertainty(inputs):
    tasks, records, _, _, _ = inputs
    records[0]["n_vacancies"] = 4
    candidates, rejected = build_candidates(
        records, tasks, campaign_id="test", potential_id="synthetic-potential"
    )
    assert not rejected
    selected = select_defects(
        candidates,
        np.array([0.1, 0.9, 0.2]),
        3,
        max_candidates=3,
        coverage_quota=1,
        damage_quota=1,
    )
    assert [item.provenance["cascade_task_id"] for item in selected] == [2, 0, 1]
    records[1]["wigner_seitz"]["n_ambiguous"] = 1
    records[2]["boundary_ok"] = False
    records[0]["n_vacancies"] = records[0]["n_interstitials"] = 0
    candidates, rejected = build_candidates(
        records, tasks, campaign_id="test", potential_id="synthetic-potential"
    )
    assert not candidates
    assert {item["reasons"][0] for item in rejected} == {
        "no observed defects",
        "ambiguous Wigner-Seitz assignments",
        "boundary contaminated",
    }


def test_neb_preparation_is_restart_safe_and_rejects_complex_defects(inputs, tmp_path):
    tasks, records, _, neb, survey = inputs
    candidates, _ = build_candidates(
        records, tasks, campaign_id="test", potential_id="synthetic-potential"
    )
    records[1]["wigner_seitz"]["interstitial_atoms"] = [1]
    args = (candidates, records, tasks, tmp_path / "neb", neb, 3, survey, 2.65)
    plans = prepare_pathways(*args)
    assert {plan["magnetic_state"] for plan in plans[:3]} == {
        "nonmagnetic",
        "ferromagnetic",
        "antiferromagnetic",
    }
    assert all(plan["status"] == "planned" for plan in plans[:3]), plans
    assert all(plan["pathway_state"] == "endpoint_relaxation_pending" for plan in plans[:3])
    assert plans[3]["status"] == "unsupported"
    assert plans[4]["status"] == "budget_exhausted"
    afm_plan = json.loads((Path(plans[2]["directory"]) / "neb-workflow.json").read_text())
    text = Path(afm_plan["input_path"]).read_text()
    assert "Fe1" in text and "Fe2" in text
    assert "starting_magnetization(2)" in text
    assert not list((tmp_path / "neb").rglob("*.out"))
    assert prepare_pathways(*args) == plans
    changed = MagneticSurvey(
        elements={"Fe": ElementStart(moment_muB=1, qe_starting_magnetization=0.25)}
    )
    with pytest.raises(ValueError, match="NEB configuration changed"):
        prepare_pathways(candidates, records, tasks, tmp_path / "neb", neb, 3, changed, 2.65)


def test_neb_budget_cannot_partially_prepare_a_magnetic_survey(inputs, tmp_path):
    tasks, records, _, neb, survey = inputs
    candidates, _ = build_candidates(
        records, tasks, campaign_id="test", potential_id="synthetic-potential"
    )
    plans = prepare_pathways(candidates, records, tasks, tmp_path / "neb", neb, 2, survey, 2.65)
    assert all(plan["status"] == "budget_exhausted" for plan in plans)
    assert not list((tmp_path / "neb").rglob("neb-workflow.json"))


def _al_config(tmp_path, pseudo):
    config = _make_cfg(tmp_path)
    checkpoint = tmp_path / "foundation.pt"
    checkpoint.write_text("synthetic checkpoint")
    config.mlip = MACEConfig(family="checkpoint", model=str(checkpoint), device="cpu")
    config.loop.resume = True
    config.loop.max_dft_calculations = 9
    config.acquisition.strategy = "mc_dropout"
    config.acquisition.n_select = 3
    config.dft = DFTConfig(
        backend="qe",
        qe=QEBackendConfig(
            pw_bin=tmp_path / "pw.x",
            pw_wrapper=tmp_path / "wrap.sh",
            pseudo_dir=pseudo,
            pseudopotentials={"Fe": "Fe.upf"},
        ),
    )
    return config


def _runtime(monkeypatch, *, fail_once=False):
    calls = []
    failure = {"remaining": fail_once}

    class FakeQE:
        name = "qe"
        timeout_sec = 60

        def run_one(self, spec):
            mode = spec.magnetic_config.mode
            calls.append((mode, spec.work_dir))
            failed = mode == "ferromagnetic" and failure["remaining"]
            if failed:
                failure["remaining"] = False
            Path(spec.work_dir).mkdir(parents=True, exist_ok=True)
            (Path(spec.work_dir) / "pw.in").write_text(mode)
            (Path(spec.work_dir) / "pw.out").write_text(mode)
            return DFTResult(
                backend="qe",
                work_dir=spec.work_dir,
                return_code=0,
                converged=not failed,
                energy_eV=(
                    None
                    if failed
                    else {"nonmagnetic": -1, "ferromagnetic": -2, "antiferromagnetic": -3}[mode]
                ),
                forces_eV_per_A=np.zeros((len(spec.atoms), 3)),
                stress_eV_per_A3=None,
                n_atoms=len(spec.atoms),
                wall_time_sec=0.01,
                final_atoms=spec.atoms.copy(),
                magmoms_muB=None,
                notes=None,
            )

    monkeypatch.setattr(labelling, "make_backend", lambda cfg: FakeQE())
    monkeypatch.setattr(surrogate, "make_mlip_calculator", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        labelling,
        "select_candidates",
        lambda candidates, *args, **kwargs: (
            list(candidates),
            np.linspace(0.1, 0.9, len(candidates)),
        ),
    )
    return calls


def test_approved_discovery_labels_all_three_spins_and_trains_on_lowest(
    inputs, tmp_path, monkeypatch
):
    tasks, records, pseudo, neb, survey = inputs
    config = _al_config(tmp_path, pseudo)
    calls = _runtime(monkeypatch)
    kwargs = dict(
        campaign_id="test",
        potential_id="synthetic-potential",
        al_config=config,
        max_candidates=3,
        coverage_quota=1,
        damage_quota=1,
        neb_config=neb,
        neb_budget=3,
        magnetic_survey=survey,
        magnetic_nn_cutoff_A=2.65,
    )
    root = tmp_path / "discovery"
    preview = run_discovery(records, tasks, root, dispatch=False, approved_by=None, **kwargs)
    assert preview["state"] == "awaiting_approval"
    paths = [plan for plan in preview["neb_pathways"] if "magnetic_state" in plan]
    states = {plan["magnetic_state"] for plan in paths}
    assert states == {
        "nonmagnetic",
        "ferromagnetic",
        "antiferromagnetic",
    }
    assert not calls
    with pytest.raises(PermissionError, match="approver"):
        run_discovery(records, tasks, root, dispatch=True, approved_by=None, **kwargs)
    report = run_discovery(records, tasks, root, dispatch=True, approved_by="reviewer", **kwargs)
    assert report["state"] == "complete"
    assert len(calls) == 9
    assert {mode for mode, _ in calls} == {"nonmagnetic", "ferromagnetic", "antiferromagnetic"}
    assert len({str(Path(path).parent) for _, path in calls}) == 9
    frames = read(root / "active_learning" / "dataset.extxyz", index=":")
    assert len(frames) == 3
    assert {frame.info["magnetic_state"] for frame in frames} == {"antiferromagnetic"}
    assert all(frame.info["pka_spectrum_sha256"] == "synthetic-spectrum" for frame in frames)
    assert all(frame.info["sampling_method"] == "cascade" for frame in frames)
    state = json.loads((root / "active_learning/iteration_0000/state.json").read_text())
    assert set(state["candidate_uncertainty"]) == set(state["selected_candidate_ids"])
    run_discovery(records, tasks, root, dispatch=True, approved_by="reviewer", **kwargs)
    assert len(calls) == 9


@pytest.mark.parametrize("budget,retry_succeeds", [(9, False), (10, True)])
def test_failed_magnetic_calculation_survives_and_retry_respects_attempt_budget(
    inputs, tmp_path, monkeypatch, budget, retry_succeeds
):
    tasks, records, pseudo, neb, survey = inputs
    config = _al_config(tmp_path, pseudo)
    config.loop.max_dft_calculations = budget
    calls = _runtime(monkeypatch, fail_once=True)
    root = tmp_path / "discovery"
    kwargs = dict(
        campaign_id="test",
        potential_id="synthetic-potential",
        al_config=config,
        max_candidates=3,
        coverage_quota=1,
        damage_quota=1,
        neb_config=neb,
        neb_budget=1,
        magnetic_survey=survey,
        magnetic_nn_cutoff_A=2.65,
        dispatch=True,
        approved_by="reviewer",
    )
    with pytest.raises(ValueError, match="incomplete magnetic surveys"):
        run_discovery(records, tasks, root, **kwargs)
    assert len(calls) == 9
    assert not (root / "active_learning" / "dataset.extxyz").exists()
    attempts = root / "active_learning" / "dft_attempts"
    assert len(list(attempts.iterdir())) == 9
    assert (
        len(
            [
                p
                for p in attempts.iterdir()
                if json.loads((p / "attempt.json").read_text())["status"] == "failed"
            ]
        )
        == 1
    )
    if retry_succeeds:
        report = run_discovery(records, tasks, root, **kwargs)
        assert report["state"] == "complete"
        assert len(calls) == 10
        assert len(list(attempts.iterdir())) == 10
    else:
        with pytest.raises(ValueError, match="attempt budget exhausted"):
            run_discovery(records, tasks, root, **kwargs)
        assert len(calls) == 9


def test_missing_cascade_element_reference_blocks_dft(inputs, tmp_path, monkeypatch):
    tasks, records, pseudo, neb, survey = inputs
    config = _al_config(tmp_path, pseudo)
    manifest = tmp_path / "references.json"
    manifest.write_text(json.dumps({"references": {"Si": {}}}))
    config.trainer.enabled = True
    config.trainer.validation_reference_set = manifest
    calls = _runtime(monkeypatch)
    with pytest.raises(ValueError, match="do not cover seed elements.*Fe"):
        run_discovery(
            records,
            tasks,
            tmp_path / "discovery",
            campaign_id="test",
            potential_id="synthetic-potential",
            al_config=config,
            max_candidates=3,
            coverage_quota=1,
            damage_quota=1,
            neb_config=neb,
            neb_budget=1,
            magnetic_survey=survey,
            magnetic_nn_cutoff_A=2.65,
            dispatch=True,
            approved_by="reviewer",
        )
    assert not calls


def test_reference_phase_dft_cannot_bypass_discovery_budget(inputs, tmp_path):
    tasks, records, pseudo, neb, survey = inputs
    config = _al_config(tmp_path, pseudo)
    phase_plan = tmp_path / "phase-plan.yaml"
    phase_plan.write_text("synthetic: true\n")
    config.trainer.training_references = TrainingReferences(
        phase_plan=phase_plan,
        cache_dir=tmp_path / "reference-cache",
        phases_approved=True,
        dft_approved=True,
        max_dft_calculations=3,
    )
    al_path = tmp_path / "al.yaml"
    data = config.model_dump(mode="json")
    data["resources"] = config.resources.model_dump(mode="json", exclude_unset=True)
    al_path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="reference DFT is outside"):
        validate_al_config(al_path, minimum_candidates=3, spin_count=3)
    with pytest.raises(ValueError, match="reference DFT is outside"):
        run_discovery(
            records,
            tasks,
            tmp_path / "discovery",
            campaign_id="test",
            potential_id="initial",
            al_config=config,
            max_candidates=3,
            coverage_quota=1,
            damage_quota=1,
            neb_config=neb,
            neb_budget=1,
            magnetic_survey=survey,
            magnetic_nn_cutoff_A=2.65,
            dispatch=True,
            approved_by="reviewer",
        )


@pytest.mark.parametrize("interrupt", [False, True])
def test_multiple_rounds_use_promoted_model_and_share_dft_budget(
    inputs, tmp_path, monkeypatch, interrupt
):
    tasks, records, pseudo, neb, survey = inputs
    config = _al_config(tmp_path, pseudo)
    config.loop.n_iterations = 2
    config.loop.max_dft_calculations = 18
    base = tmp_path / "base.pt"
    promoted = tmp_path / "promoted.pt"
    base.write_text("base")
    promoted.write_text("promoted")
    config.mlip = MACEConfig(family="checkpoint", model=str(base), device="cpu")
    calls = _runtime(monkeypatch)

    def promote(cfg, state, iteration, *args, **kwargs):
        if iteration == 0:
            cfg.mlip = cfg.mlip.with_checkpoint(promoted)
            state.model_promoted = True
            state.new_logdir = str(promoted)

    monkeypatch.setattr(loop, "_compare_and_promote", promote)
    seen = []

    def next_round(cfg, iteration, calculator):
        seen.append((iteration, cfg.mlip.model_reference))
        if interrupt and len(seen) == 1:
            raise RuntimeError("interrupted cascade round")
        return (
            [
                {**record, "event_id": f"round-{iteration}-{record['event_id']}"}
                for record in records
            ],
            tasks,
            cfg.mlip.model_identifier(),
        )

    root = tmp_path / "discovery"
    kwargs = dict(
        campaign_id="test",
        potential_id="initial",
        al_config=config,
        max_candidates=3,
        coverage_quota=1,
        damage_quota=1,
        neb_config=neb,
        neb_budget=1,
        magnetic_survey=survey,
        magnetic_nn_cutoff_A=2.65,
        dispatch=True,
        approved_by="reviewer",
        round_sampler=next_round,
    )
    if interrupt:
        with pytest.raises(RuntimeError, match="interrupted cascade round"):
            run_discovery(records, tasks, root, **kwargs)
        assert len(calls) == 9
        config.mlip = MACEConfig(family="checkpoint", model=str(base), device="cpu")
    report = run_discovery(records, tasks, root, **kwargs)
    assert report["state"] == "complete"
    assert [entry["n_dft_converged"] for entry in report["rounds"]] == [9, 9]
    assert seen == [(1, str(promoted))] * (2 if interrupt else 1)
    assert len(calls) == 18
    assert len(list((root / "active_learning" / "dft_attempts").iterdir())) == 18
    report = run_discovery(records, tasks, root, **kwargs)
    assert report["state"] == "complete"
    assert len(calls) == 18
    if not interrupt:
        selection = root / "rounds/round-0001/selection.json"
        selection.write_text(json.dumps([{"candidate_id": "changed"}]))
        with pytest.raises(ValueError, match="selection does not match"):
            run_discovery(records, tasks, root, **kwargs)
        assert len(calls) == 18
    else:
        promoted.unlink()
        with pytest.raises(ValueError, match="promoted model is missing on resume"):
            run_discovery(records, tasks, root, **kwargs)
        assert len(calls) == 18


def test_round_stops_before_cascades_when_budget_cannot_cover_quotas(inputs, tmp_path, monkeypatch):
    tasks, records, pseudo, neb, survey = inputs
    config = _al_config(tmp_path, pseudo)
    config.loop.n_iterations = 2
    config.loop.max_dft_calculations = 15
    calls = _runtime(monkeypatch)

    def unexpected_round(*args):
        pytest.fail("insufficient DFT budget must stop before another cascade")

    report = run_discovery(
        records,
        tasks,
        tmp_path / "discovery",
        campaign_id="test",
        potential_id="initial",
        al_config=config,
        max_candidates=3,
        coverage_quota=1,
        damage_quota=1,
        neb_config=neb,
        neb_budget=1,
        magnetic_survey=survey,
        magnetic_nn_cutoff_A=2.65,
        dispatch=True,
        approved_by="reviewer",
        round_sampler=unexpected_round,
    )
    assert len(calls) == 9
    assert report["state"] == "partial"
    assert report["stopping"] == {
        "reason": "insufficient_dft_attempt_budget",
        "remaining_attempts": 6,
        "minimum_attempts": 9,
    }


@pytest.mark.parametrize("mode", ["single", "promoted", "unpromoted", "interrupted"])
def test_cascade_runner_plans_then_resumes_with_explicit_approval(
    inputs, tmp_path, monkeypatch, mode
):
    from typer.testing import CliRunner

    from matsim_agents.cli import app

    tasks, records, pseudo, neb, survey = inputs
    config = _al_config(tmp_path, pseudo)
    promoted = tmp_path / "promoted.pt"
    if mode != "single":
        config.loop.n_iterations = 2
        config.loop.max_dft_calculations = 19 if mode == "interrupted" else 18
        base_model = tmp_path / "base.pt"
        base_model.write_text("base")
        promoted.write_text("promoted")
        config.mlip = MACEConfig(family="checkpoint", model=str(base_model), device="cpu")

        def promote(cfg, state, iteration, *args, **kwargs):
            if mode == "promoted" and iteration == 0:
                cfg.mlip = cfg.mlip.with_checkpoint(promoted)
                state.model_promoted = True
                state.new_logdir = str(promoted)

        monkeypatch.setattr(loop, "_compare_and_promote", promote)
    al_path = tmp_path / "al.yaml"
    al_data = config.model_dump(mode="json")
    al_data["resources"] = config.resources.model_dump(mode="json", exclude_unset=True)
    al_path.write_text(yaml.safe_dump(al_data))
    calls = _runtime(monkeypatch, fail_once=mode == "interrupted")
    monkeypatch.setattr(runner, "backend_blockers", lambda names: [])
    isotope = RecoilSpecies(element="Fe", mass_number=56)
    spectrum = PKASpectrum(
        scenario=IrradiationScenario(
            scenario_id="synthetic",
            parent_alloy_id="synthetic",
            composition={"Fe": 1.0},
            neutron_spectrum_identity="synthetic",
            flux_normalization="synthetic",
        ),
        spectra=(
            SpeciesSpectrum(
                species=isotope,
                parent=isotope,
                bin_low_mev=(1e-6, 2e-6, 3e-6),
                bin_high_mev=(2e-6, 3e-6, 4e-6),
                rates=(0.8, 0.15, 0.05),
            ),
        ),
        rate_unit="synthetic",
        provenance=PKASourceProvenance(source="synthetic", nuclear_data_identity="synthetic"),
    )
    spectrum_file = tmp_path / "spectrum.json"
    spectrum_file.write_text(
        integrated.DisplacementSpectrum(channel="elastic", spectrum=spectrum).model_dump_json()
    )
    base = integrated.IntegratedCascadeConfig.from_yaml(
        Path(__file__).parents[1] / "examples/radiation_damage/integrated_cascade_demo.yaml"
    )
    cfg = base.model_copy(
        update={
            "material": integrated.MaterialSpec(element="Fe", lattice_parameter_A=2.86, n_cells=3),
            "pka": integrated.PKASpec(spectrum_file=spectrum_file, temperature_K=100),
            "ensemble": integrated.EnsembleSpec(
                initial_realizations=3, max_realizations=3, relative_ci_half_width=0.1
            ),
            "spectrum_coverage": integrated.SpectrumCoverageSpec(coverage_cascades=1),
            "defect_discovery": integrated.DefectDiscoverySpec(
                active_learning_config_file=al_path,
                max_dft_candidates=3,
                rare_bin_quota=1,
                high_damage_quota=1,
                max_neb_preparations=1,
                neb=neb,
                magnetic_survey=survey,
                magnetic_nn_cutoff_A=2.65,
                promoted_cascade=(
                    integrated.PromotedCascadeSpec(native_short_range=False, short_range="none")
                    if mode != "single"
                    else None
                ),
            ),
        }
    )
    config_path = tmp_path / "campaign.yaml"
    data = cfg.model_dump(mode="json")
    data["defect_discovery"]["active_learning_config_file"] = "al.yaml"
    data["defect_discovery"]["neb"]["pseudo_dir"] = "pseudo"
    config_path.write_text(yaml.safe_dump(data))
    loaded = integrated.IntegratedCascadeConfig.from_yaml(config_path)
    assert loaded.defect_discovery.active_learning_config_file == al_path
    assert loaded.defect_discovery.neb.pseudo_dir == str(pseudo)
    data["defect_discovery"]["neb"]["pseudo_manifest"] = "manifest.json"
    config_path.write_text(yaml.safe_dump(data))
    loaded = integrated.IntegratedCascadeConfig.from_yaml(config_path)
    assert loaded.defect_discovery.neb.pseudo_manifest == str(tmp_path / "manifest.json")
    data["defect_discovery"]["neb"]["pseudo_manifest"] = None
    config_path.write_text(yaml.safe_dump(data))

    def fake_task(task, calculators, out_dir, *, spectrum=None):
        source = records[task["id"]]
        copied = dict(source)
        copied.update(task)
        copied["event_id"] = f"{source['event_id']}-{task['seed']}"
        copied["spectrum_sha256"] = sha256_file(spectrum_file)
        copied["spectrum_channel"] = "elastic"
        copied["boundary_findings"] = []
        copied["n_frenkel_pairs"] = 1
        copied["defect_structures"] = {
            key: {
                "path": str((tasks / value["path"]).resolve()),
                "sha256": value["sha256"],
            }
            for key, value in source["defect_structures"].items()
        }
        (out_dir / f"task-{task['id']:05d}.json").write_text(json.dumps(copied))
        return copied

    monkeypatch.setattr(integrated.cascade_study, "run_task", fake_task)
    run_dir, record = runner.run(config_path, runs_dir=tmp_path / "runs")
    assert record.state == "partial", record.failure_reason
    assert record.summary["defect_discovery"]["state"] == "awaiting_approval"
    assert not calls
    blocked = CliRunner().invoke(app, ["resume", str(run_dir), "--dispatch"])
    assert blocked.exit_code != 0 and "approved-by" in blocked.output and not calls
    _, completed = runner.resume(
        run_dir, options=runner.RunOptions(dispatch=True, approved_by="reviewer")
    )
    if mode == "interrupted":
        assert completed.state == "failed"
        assert len(calls) == 9
        original_al = al_path.read_text()
        altered = yaml.safe_load(original_al)
        altered["random_seed"] += 1
        al_path.write_text(yaml.safe_dump(altered))
        _, refused = runner.resume(run_dir, options=runner.RunOptions(dispatch=True))
        assert refused.state == "failed"
        assert "approval does not match" in refused.failure_reason
        assert len(calls) == 9
        al_path.write_text(original_al)
        pseudo_file = pseudo / "Fe.upf"
        original_pseudo = pseudo_file.read_text()
        pseudo_file.write_text(original_pseudo + "\n")
        _, refused = runner.resume(run_dir, options=runner.RunOptions(dispatch=True))
        assert refused.state == "failed"
        assert "approval does not match" in refused.failure_reason
        assert len(calls) == 9
        pseudo_file.write_text(original_pseudo)
        _, completed = runner.resume(run_dir, options=runner.RunOptions(dispatch=True))
    assert completed.state == "complete", completed.failure_reason
    expected = 9 if mode == "single" else 18
    assert completed.summary["defect_discovery"]["n_dft_converged"] == expected
    assert len(calls) == expected + (1 if mode == "interrupted" else 0)
    if mode != "single":
        round_report = json.loads(
            (run_dir / "cascade/defect_discovery/cascades/round-0001/report.json").read_text()
        )
        assert round_report["potential"]["backend"] == ("mlip" if mode == "promoted" else "emt")
        if mode == "promoted":
            assert round_report["potential"]["mlip_file_sha256"] == {
                str(promoted): sha256_file(promoted)
            }
