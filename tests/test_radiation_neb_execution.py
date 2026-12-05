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

"""Separately approved, restart-safe cascade NEB execution."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase.io import read as ase_read

from matsim_agents.backends.dft.base import DFTResult
from matsim_agents.backends.dft.qe import QEBackend
from matsim_agents.backends.dft.qe_neb import QENebConfig
from matsim_agents.backends.dft.qe_neb_stages import load_history
from matsim_agents.backends.dft.qe_relax import write_pw_input
from matsim_agents.science.kinetics.cluster_dynamics import ClusterState
from matsim_agents.science.magnetism.survey import ElementStart, MagneticSurvey
from matsim_agents.science.neb.serialization import read_pathway
from matsim_agents.workflows.radiation import defect_discovery, neb_execution
from matsim_agents.workflows.radiation.cluster_kinetics import (
    ClusterKineticsSpec,
    NebClusterMapping,
    run_cluster_kinetics,
)
from matsim_agents.workflows.radiation.defect_discovery import build_candidates, prepare_pathways
from matsim_agents.workflows.radiation.source_terms import CascadeSourceSpec, ClusterSourceSpec
from tests.synthetic_upf import write_synthetic_upf
from tests.test_neb_workflow import _fake
from tests.test_radiation_defect_discovery import _al_config, _record, _runtime


@pytest.fixture
def ready_paths(tmp_path):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    records = [_record(tasks, 0, 1.0)]
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    write_synthetic_upf(pseudo, "Fe.upf", "Fe")
    executable = tmp_path / "neb.x"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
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
        neb_executable=str(executable),
    )
    survey = MagneticSurvey(
        elements={"Fe": ElementStart(moment_muB=1, qe_starting_magnetization=0.5)}
    )
    config = _al_config(tmp_path, pseudo)
    config.dft.qe.pw_bin.write_text("synthetic pw")
    config.dft.qe.pw_wrapper.write_text("synthetic wrapper")
    candidates, _ = build_candidates(
        records[:1], tasks, campaign_id="test", potential_id="synthetic-potential"
    )
    root = tmp_path / "discovery"
    root.mkdir()
    plans = prepare_pathways(candidates, records, tasks, root / "neb", neb, 3, survey, 2.65)
    assert all(plan["status"] == "planned" for plan in plans)
    candidate = candidates[0]
    (root / "selection.json").write_text(
        json.dumps([{"candidate_id": candidate.candidate_id, "provenance": candidate.provenance}])
    )
    (root / "selected-records.json").write_text(
        json.dumps({"tasks_dir": str(tasks), "records": records[:1]})
    )
    (root / "selection-report.json").write_text(json.dumps({"neb_pathways": plans}))
    spec = neb_execution.NebExecutionSpec(
        max_endpoint_checks=6,
        max_neb_attempts=3,
        mlip_fmax_eV_per_A=0.02,
        mlip_max_steps=50,
        qe_fmax_eV_per_A=0.05,
        neb_timeout_sec=60,
    )
    return root, config, spec


def _mock_calculations(monkeypatch, *, fail_afm):
    calls = []

    def relax(initial_path, final_path, out_dir, *, mlip_config, config):
        for role in ("initial", "final"):
            directory = out_dir / "endpoints" / role
            directory.mkdir(parents=True)
            (directory / f"{role}_optimization.csv").write_text(
                "step,energy_eV,max_force_eV_per_A\n0,-1,0.01\n"
            )
        return ase_read(initial_path), ase_read(final_path)

    class FakeQE:
        name = "qe"
        timeout_sec = 60

        def run_one(self, job):
            values = job.magnetic_config.qe_starting_magnetization
            if values is None:
                mode = "nonmagnetic"
            elif min(values) < 0:
                mode = "antiferromagnetic"
            else:
                mode = "ferromagnetic"
            calls.append(mode)
            work = Path(job.work_dir)
            work.mkdir(parents=True, exist_ok=True)
            (work / "pw.in").write_text("synthetic input")
            (work / "pw.out").write_text("synthetic output")
            force = 0.1 if fail_afm and mode == "antiferromagnetic" else 0.0
            return DFTResult(
                backend="qe",
                work_dir=str(work),
                return_code=0,
                converged=True,
                energy_eV=-1.0,
                forces_eV_per_A=np.full((len(job.atoms), 3), force),
                stress_eV_per_A3=None,
                n_atoms=len(job.atoms),
                wall_time_sec=0.0,
                final_atoms=job.atoms.copy(),
                magmoms_muB=None,
            )

    real_dispatch = neb_execution.dispatch_neb_workflow

    def dispatch(plan, config, **kwargs):
        return real_dispatch(plan, config, launcher=_fake(), **kwargs)

    monkeypatch.setattr(neb_execution, "_relax_endpoints", relax)
    monkeypatch.setattr(neb_execution, "make_backend", lambda cfg: FakeQE())
    monkeypatch.setattr(neb_execution, "dispatch_neb_workflow", dispatch)
    return calls


def test_separate_approval_checks_all_states_and_runs_only_passing(ready_paths, monkeypatch):
    root, config, spec = ready_paths
    calls = _mock_calculations(monkeypatch, fail_afm=True)
    rounds = [{"iteration": 0}]
    pending = neb_execution.run_checked_neb(root, rounds, config, spec, approved_by=None)
    assert pending["state"] == "awaiting_approval"
    assert not calls and not (root / "neb_execution").exists()

    report = neb_execution.run_checked_neb(root, rounds, config, spec, approved_by="reviewer")
    states = {item["magnetic_state"]: item for item in report["paths"]}
    assert states["nonmagnetic"]["status"] == "converged_unqualified", report
    assert states["ferromagnetic"]["status"] == "converged_unqualified"
    assert states["antiferromagnetic"]["status"] == "endpoint_check_failed"
    assert len(calls) == 5
    assert "exceeds" in states["antiferromagnetic"]["endpoint_checks"]["initial"]["reason"]

    resumed = neb_execution.run_checked_neb(root, rounds, config, spec, approved_by="reviewer")
    assert len(calls) == 6
    assert all(item.get("reused") for item in resumed["paths"][:2])
    assert len(neb_execution.read_attempts(root / "neb_execution", kind="radiation_neb")) == 2
    with pytest.raises(ValueError, match="different approver"):
        neb_execution.run_checked_neb(root, rounds, config, spec, approved_by="other")
    geometry = next((root / "neb").glob("*-nonmagnetic/pathway/initial.extxyz"))
    original = geometry.read_text()
    geometry.write_text(original + "\n")
    with pytest.raises(ValueError, match="recorded hash"):
        neb_execution.run_checked_neb(root, rounds, config, spec, approved_by="reviewer")
    geometry.write_text(original)
    config.mlip.model_files()[0].write_text("changed model")
    with pytest.raises(ValueError, match="approval does not match"):
        neb_execution.run_checked_neb(root, rounds, config, spec, approved_by="reviewer")


def test_neb_budget_does_not_spend_checks_for_unrunnable_paths(ready_paths, monkeypatch):
    root, config, spec = ready_paths
    spec = spec.model_copy(update={"max_neb_attempts": 1})
    calls = _mock_calculations(monkeypatch, fail_afm=False)
    report = neb_execution.run_checked_neb(
        root, [{"iteration": 0}], config, spec, approved_by="reviewer"
    )
    assert [item["status"] for item in report["paths"]] == [
        "converged_unqualified",
        "budget_exhausted",
        "budget_exhausted",
    ]
    assert calls == ["nonmagnetic", "nonmagnetic"]


def test_cluster_kinetics_uses_neb_without_inventing_pair_sources(ready_paths, monkeypatch):
    root, config, neb_spec = ready_paths
    _mock_calculations(monkeypatch, fail_afm=True)
    neb_report = neb_execution.run_checked_neb(
        root, [{"iteration": 0}], config, neb_spec, approved_by="reviewer"
    )
    candidate = neb_report["paths"][0]["candidate_id"]

    def state(v, i, env):
        return ClusterState(
            n_vacancies=v, n_interstitials=i, n_helium=0, n_hydrogen=0, environment=env
        )

    vacancy = state(1, 0, "bulk")
    pair_nm = state(1, 1, "nm")
    pair_afm = state(1, 1, "afm")
    recombined = state(0, 0, "bulk")
    source_spec = CascadeSourceSpec(
        observables=("vacancies",),
        minimum_bin_realizations=2,
        on_uncovered="error",
        spectrum_relative_sigma=0,
        cluster_sources={
            "vacancies": ClusterSourceSpec(state=vacancy, n_target_atoms=100, reservoir="cascade")
        },
    )
    source_report = {
        "observables": {
            "vacancies": {
                "cluster_source": {
                    "state_key": vacancy.key,
                    "rate_per_s": 2.0,
                    "reservoir": "cascade",
                    "basis": "synthetic",
                }
            }
        }
    }
    mappings = tuple(
        NebClusterMapping(
            candidate_id=candidate if mode == "nonmagnetic" else None,
            selection_index=0 if mode == "antiferromagnetic" else None,
            magnetic_state=mode,
            initial_state_key=pair.key,
            final_state_key=recombined.key,
            attempt_frequency_hz=1,
            prefactor_note="synthetic prefactor",
        )
        for mode, pair in (("nonmagnetic", pair_nm), ("antiferromagnetic", pair_afm))
    )
    spec = ClusterKineticsSpec(
        states=(vacancy, pair_nm, pair_afm, recombined),
        source_round=0,
        source_observables=("vacancies",),
        initial_populations={pair_nm.key: 10, pair_afm.key: 10},
        duration_s=1,
        neb_mappings=mappings,
    )
    pending = run_cluster_kinetics(
        spec,
        source_spec,
        source_report,
        temperature_K=10000,
        neb_root=root / "neb_execution",
        neb_report={"state": "awaiting_approval"},
    )
    assert pending["state"] == "partial"
    assert not pending["neb_evidence"]
    assert pending["final_populations"][pair_nm.key] == 10
    result = run_cluster_kinetics(
        spec,
        source_spec,
        source_report,
        temperature_K=10000,
        neb_root=root / "neb_execution",
        neb_report=neb_report,
    )
    assert result["state"] == "partial"
    assert result["final_populations"][vacancy.key] == pytest.approx(2)
    assert 0 < result["final_populations"][pair_nm.key] < 10
    assert result["final_populations"][pair_afm.key] == 10
    assert result["final_populations"][recombined.key] == pytest.approx(
        10 - result["final_populations"][pair_nm.key]
    )
    assert result["neb_evidence"][0]["magnetic_state"] == "nonmagnetic"
    assert result["unavailable_neb_paths"][0]["magnetic_state"] == "antiferromagnetic"
    assert result["unavailable_neb_paths"][0]["candidate_id"] == candidate
    duplicate = spec.model_dump()
    duplicate["neb_mappings"][1]["magnetic_state"] = "nonmagnetic"
    with pytest.raises(ValueError, match="resolve to the same magnetic path"):
        run_cluster_kinetics(
            ClusterKineticsSpec.model_validate(duplicate),
            source_spec,
            source_report,
            temperature_K=10000,
            neb_root=root / "neb_execution",
            neb_report=neb_report,
        )
    wrong_state = spec.model_dump()
    wrong_state["neb_mappings"][0]["initial_state_key"] = vacancy.key
    with pytest.raises(ValueError, match="single Frenkel pair"):
        run_cluster_kinetics(
            ClusterKineticsSpec.model_validate(wrong_state),
            source_spec,
            source_report,
            temperature_K=10000,
            neb_root=root / "neb_execution",
            neb_report=neb_report,
        )
    result_file = (
        root
        / "neb_execution"
        / "dft_attempts"
        / result["neb_evidence"][0]["attempt_id"]
        / "neb"
        / "neb-result.json"
    )
    result_file.write_text(result_file.read_text() + "\n")
    with pytest.raises(ValueError, match="missing or changed"):
        run_cluster_kinetics(
            spec,
            source_spec,
            source_report,
            temperature_K=10000,
            neb_root=root / "neb_execution",
            neb_report=neb_report,
        )


def test_real_mlip_relaxation_wrapper_preserves_endpoint_evidence(ready_paths, monkeypatch):
    from ase.calculators.calculator import Calculator, all_changes

    from matsim_agents.backends.mlip.relaxation import CalculatorCache

    class ZeroForce(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": 0.0, "forces": np.zeros((len(self.atoms), 3))}

    root, config, spec = ready_paths
    spec = spec.model_copy(update={"max_neb_attempts": 1})
    actual_relax = neb_execution._relax_endpoints
    _mock_calculations(monkeypatch, fail_afm=False)
    monkeypatch.setattr(neb_execution, "_relax_endpoints", actual_relax)
    monkeypatch.setattr(CalculatorCache, "get", lambda self, args: ZeroForce())
    report = neb_execution.run_checked_neb(
        root, [{"iteration": 0}], config, spec, approved_by="reviewer"
    )
    assert report["paths"][0]["status"] == "converged_unqualified", report
    [attempt] = neb_execution.read_attempts(root / "neb_execution", kind="neb_mlip_relax")
    assert attempt["status"] == "converged"
    assert attempt["max_force_eV_per_A"] == {"initial": 0.0, "final": 0.0}


def test_unprepared_selected_candidates_are_reported(ready_paths):
    root, config, spec = ready_paths
    path = root / "selection-report.json"
    report = json.loads(path.read_text())
    candidate = report["neb_pathways"][0]["candidate_id"]
    report["neb_pathways"].append({"candidate_id": candidate, "status": "budget_exhausted"})
    path.write_text(json.dumps(report))
    selected = neb_execution._selected_paths(root, [{"iteration": 0}])
    assert selected[-1]["status"] == "budget_exhausted"
    report["neb_pathways"] = [report["neb_pathways"][-1]]
    path.write_text(json.dumps(report))
    result = neb_execution.run_checked_neb(root, [{"iteration": 0}], config, spec, approved_by=None)
    assert result["state"] == "no_eligible_paths"
    assert result["reasons"] == ["budget_exhausted"]
    assert result["paths"] == [
        {
            "candidate_id": candidate,
            "magnetic_state": None,
            "status": "budget_exhausted",
            "reason": "budget_exhausted",
        }
    ]


def test_interrupted_endpoint_attempt_consumes_budget(ready_paths, monkeypatch):
    root, config, spec = ready_paths
    spec = spec.model_copy(update={"max_endpoint_checks": 2})
    calls = _mock_calculations(monkeypatch, fail_afm=False)
    neb_execution.create_attempt(
        root / "neb_execution", iteration=0, kind="neb_endpoint_check", identity="interrupted"
    )
    report = neb_execution.run_checked_neb(
        root, [{"iteration": 0}], config, spec, approved_by="reviewer"
    )
    assert calls == ["nonmagnetic"]
    assert all(item["status"] == "endpoint_check_failed" for item in report["paths"])
    assert not neb_execution.read_attempts(root / "neb_execution", kind="radiation_neb")


def test_endpoint_check_rejects_unconverged_malformed_and_changed_geometry():
    from ase import Atoms

    atoms = Atoms("Fe", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True)
    result = DFTResult(
        backend="qe",
        work_dir="test",
        return_code=0,
        converged=True,
        energy_eV=-1.0,
        forces_eV_per_A=np.array([[0.05, 0, 0]]),
        stress_eV_per_A3=None,
        n_atoms=1,
        wall_time_sec=0.0,
        final_atoms=atoms.copy(),
        magmoms_muB=None,
    )
    assert neb_execution._check_result(result, atoms, 0.05)[0]
    assert not neb_execution._check_result(replace(result, converged=False), atoms, 0.05)[0]
    assert not neb_execution._check_result(
        replace(result, forces_eV_per_A=[[float("nan"), 0, 0]]), atoms, 0.05
    )[0]
    changed = atoms.copy()
    changed.positions[0, 0] += 0.01
    assert not neb_execution._check_result(replace(result, final_atoms=changed), atoms, 0.05)[0]


def test_endpoint_scf_uses_neb_magnetic_and_electronic_settings(ready_paths, tmp_path):
    root, al, _ = ready_paths
    afm = next((root / "neb").glob("*-antiferromagnetic"))
    pathway = read_pathway(afm / "pathway")
    config = QENebConfig.model_validate(load_history(afm / "qe").stages[0].config)
    endpoint = neb_execution._qe_config(config, al).qe
    assert endpoint is not None
    backend = QEBackend(endpoint)
    path = tmp_path / "pw.in"
    write_pw_input(
        pathway.initial,
        backend._settings_for(pathway.initial),
        str(path),
        magnetic_config=config.magnetic_config,
    )
    text = path.read_text()
    assert "Fe1" in text and "Fe2" in text
    assert "starting_magnetization(2)" in text
    assert endpoint.ecutwfc_ry == config.ecutwfc_ry
    assert endpoint.ecutrho_ry == config.ecutrho_ry
    assert endpoint.kpts == config.kpts
    assert endpoint.extra_electrons["conv_thr"] == config.conv_thr_ry


def test_endpoint_scf_honors_explicit_pseudopotential_filename(ready_paths, tmp_path):
    root, al, _ = ready_paths
    afm = next((root / "neb").glob("*-antiferromagnetic"))
    pathway = read_pathway(afm / "pathway")
    config = QENebConfig.model_validate(load_history(afm / "qe").stages[0].config)
    pseudo = tmp_path / "custom-pseudo"
    pseudo.mkdir()
    write_synthetic_upf(pseudo, "custom.upf", "Fe")
    config = QENebConfig.model_validate(
        {
            **config.model_dump(mode="json"),
            "pseudo_dir": str(pseudo),
            "pseudopotentials": {"Fe": "custom.upf"},
        }
    )
    backend_config = neb_execution._qe_config(config, al).qe
    assert backend_config is not None
    settings = QEBackend(backend_config)._settings_for(pathway.initial)
    assert settings.pseudopotentials == {"Fe": "custom.upf"}


def test_collapsed_frenkel_pair_is_rejected(ready_paths):
    root, _, _ = ready_paths
    metadata = json.loads((root / "selected-records.json").read_text())
    record = metadata["records"][0]
    parent = neb_execution.decode(
        (Path(metadata["tasks_dir"]) / record["defect_structures"]["reference"]["path"]).read_text()
    )
    pathway = read_pathway(next((root / "neb").glob("*-nonmagnetic")) / "pathway")
    with pytest.raises(ValueError, match="no longer represents"):
        neb_execution._check_mechanism(
            parent,
            pathway.final,
            pathway.final,
            record,
            pathway.transition.mechanism.moving_atom_ids[0],
        )


def test_discovery_waits_for_separate_neb_approval(ready_paths, tmp_path, monkeypatch):
    root, config, spec = ready_paths
    tasks = tmp_path / "tasks"
    records = [
        _record(tasks, index, probability) for index, probability in enumerate((0.8, 0.15, 0.05))
    ]
    sample = next((root / "neb").glob("*-nonmagnetic"))
    stage = load_history(sample / "qe").stages[0]
    neb = QENebConfig.model_validate({**stage.config, "magnetic_config": None, "workdir": "."})
    survey = MagneticSurvey(
        elements={"Fe": ElementStart(moment_muB=1, qe_starting_magnetization=0.5)}
    )
    dft_calls = _runtime(monkeypatch)
    approvals = []

    def checked(directory, rounds, al, execution, *, approved_by):
        approvals.append(approved_by)
        return {"state": "complete" if approved_by else "awaiting_approval"}

    monkeypatch.setattr(defect_discovery, "run_checked_neb", checked)
    kwargs = {
        "campaign_id": "test",
        "potential_id": "synthetic-potential",
        "al_config": config,
        "max_candidates": 3,
        "coverage_quota": 1,
        "damage_quota": 1,
        "neb_config": neb,
        "neb_budget": 3,
        "magnetic_survey": survey,
        "magnetic_nn_cutoff_A": 2.65,
        "dispatch": True,
        "approved_by": "dft-reviewer",
        "neb_execution": spec,
    }
    discovery = tmp_path / "integrated"
    pending = defect_discovery.run_discovery(records, tasks, discovery, **kwargs)
    assert pending["state"] == "partial"
    assert pending["neb_execution"]["state"] == "awaiting_approval"
    assert len(dft_calls) == 9
    completed = defect_discovery.run_discovery(
        records, tasks, discovery, neb_approved_by="neb-reviewer", **kwargs
    )
    assert completed["state"] == "complete"
    assert approvals == [None, "neb-reviewer"]
    assert len(dft_calls) == 9


def test_incomplete_discovery_blocks_checked_neb(ready_paths, tmp_path, monkeypatch):
    root, config, spec = ready_paths
    config.loop.n_iterations = 2
    tasks = tmp_path / "tasks"
    records = [_record(tasks, index, 1 / 3) for index in range(3)]
    stage = load_history(next((root / "neb").glob("*-nonmagnetic")) / "qe").stages[0]
    neb = QENebConfig.model_validate({**stage.config, "magnetic_config": None, "workdir": "."})
    survey = MagneticSurvey(
        elements={"Fe": ElementStart(moment_muB=1, qe_starting_magnetization=0.5)}
    )
    _runtime(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("incomplete discovery must not run checked NEB")

    monkeypatch.setattr(defect_discovery, "run_checked_neb", forbidden)
    summary = defect_discovery.run_discovery(
        records,
        tasks,
        tmp_path / "incomplete",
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
        dispatch=True,
        approved_by="dft-reviewer",
        neb_execution=spec,
        neb_approved_by="neb-reviewer",
        round_sampler=forbidden,
    )
    assert summary["state"] == "partial"
    assert summary["neb_execution"] == {
        "state": "blocked",
        "reason": "active-learning discovery is incomplete",
    }
