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

"""End-to-end integrated cascade workflow: gate, ensemble, ledger, revision, report."""

import json
import math
from pathlib import Path

import pytest

from matsim_agents.backends.mlip.config import MACEConfig
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.execution.ledger import EvidenceLedger
from matsim_agents.science.cascade.qualification import Level
from matsim_agents.science.irradiation.contracts import (
    RATE_BASIS_PER_ATOM_PER_S,
    IrradiationScenario,
    PKASourceProvenance,
    PKASpectrum,
    RecoilSpecies,
    SpeciesSpectrum,
)
from matsim_agents.science.kinetics.cluster_dynamics import ClusterState, SinkTerm
from matsim_agents.workflows import runner
from matsim_agents.workflows.radiation import integrated as integ
from matsim_agents.workflows.radiation.cluster_kinetics import ClusterKineticsSpec
from matsim_agents.workflows.radiation.source_terms import ClusterSourceSpec, build_cascade_sources

CONFIG = Path(__file__).parents[1] / "examples/radiation_damage/integrated_cascade_demo.yaml"


@pytest.fixture(scope="module")
def cfg():
    return integ.IntegratedCascadeConfig.from_yaml(CONFIG)


@pytest.fixture(scope="module")
def report_and_dir(cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("cascade")
    return integ.run_investigation(cfg, out), out


def test_demo_runs_the_full_chain(report_and_dir):
    report, out = report_and_dir
    assert report["classification"] == integ.EXPLORATORY_LABEL
    assert report["gate"]["level"] == "UNASSESSED"
    stats = report["statistics"]
    assert stats["n_run"] >= 2 and stats["n_usable"] <= stats["n_run"]
    assert (out / "gate.json").is_file() and (out / "report.json").is_file()
    assert json.loads((out / "report.json").read_text()) == report
    # Every task record carries the explicit qualification label.
    records = [json.loads(p.read_text()) for p in sorted((out / "tasks").glob("task-*.json"))]
    assert records and all(r["qualification"] == integ.EXPLORATORY_LABEL for r in records)


def test_evidence_and_revision_are_in_a_verifiable_ledger(report_and_dir):
    report, out = report_and_dir
    ledger = EvidenceLedger(out / "ledger.jsonl")
    evidence = ledger.get(report["evidence_id"])
    revision = ledger.get(report["hypothesis_revision_id"])
    assert evidence is not None and revision is not None
    assert f"classification: {integ.EXPLORATORY_LABEL}" in evidence.physical_assumptions
    assert revision.evidence_ids == [report["evidence_id"]]
    assert revision.status.value == report["hypothesis_status"]
    assert report["hypothesis_status"] in ("unresolved", "proposed")


def test_production_is_refused_without_cascade_qualification(cfg, tmp_path):
    production = cfg.model_copy(update={"classification": "production"})
    with pytest.raises(integ.GateRefusal, match="CASCADE_QUALIFIED"):
        integ.run_investigation(production, tmp_path)
    # The refusal is recorded, not silent.
    assert json.loads((tmp_path / "gate.json").read_text())["level"] == "UNASSESSED"


def test_gate_resolves_a_recorded_domain(cfg, tmp_path):
    checks = [
        {"name": n, "passed": True, "criterion": "test", "value": 0.0, "dataset": "synthetic"}
        for level in integ.Level
        if level > Level.UNASSESSED
        for n in __import__(
            "matsim_agents.science.cascade.qualification", fromlist=["REQUIRED_CHECKS"]
        ).REQUIRED_CHECKS[level]
    ]
    record = {
        "checkpoint": cfg.potential.checkpoint,
        "domain": {
            "elements": ["Cu"],
            "temperature_K": [0.0, 600.0],
            "recoil_energy_eV": [0.0, 100.0],
            "n_atoms": [1, 10000],
            "precision": cfg.potential.precision,
            "short_range_model": cfg.potential.short_range,
        },
        "checks": checks,
    }
    path = tmp_path / "qualification.json"
    path.write_text(json.dumps(record))
    qualified = cfg.model_copy(
        update={"potential": cfg.potential.model_copy(update={"qualification_record": path})}
    )
    assert integ.resolve_gate(qualified).level is Level.CASCADE_QUALIFIED
    production = qualified.model_copy(update={"classification": "production"})
    config_path = tmp_path / "production.json"
    config_path.write_text(json.dumps(production.model_dump(mode="json")))
    kind, preflight = runner.validate(config_path)
    assert kind == "cascade"
    assert any("exploratory only" in blocker for blocker in preflight.blockers)
    # Outside the recorded domain the level collapses to UNASSESSED.
    hot = qualified.model_copy(update={"pka": qualified.pka.model_copy(update={"energy_eV": 1e4})})
    assert integ.resolve_gate(hot).level is Level.UNASSESSED


def test_qualification_rejects_non_boolean_passed(cfg, tmp_path):
    record = {
        "checkpoint": cfg.potential.checkpoint,
        "domain": {
            "elements": ["Cu"],
            "temperature_K": [0.0, 600.0],
            "recoil_energy_eV": [0.0, 100.0],
            "n_atoms": [1, 10000],
            "precision": cfg.potential.precision,
            "short_range_model": cfg.potential.short_range,
        },
        "checks": [
            {"name": "lattice", "passed": "false", "criterion": "test", "dataset": "synthetic"}
        ],
    }
    path = tmp_path / "qualification.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="boolean 'passed'"):
        integ.load_qualification_record(path)


def test_required_realizations_formula():
    assert integ.required_realizations([5.0, 5.0, 5.0], 0.2) == 2  # zero variance
    assert integ.required_realizations([5.0], 0.2) is None
    assert integ.required_realizations([0.0, 0.0], 0.2) is None  # zero mean: inapplicable
    n = integ.required_realizations([4.0, 6.0], 0.1)
    assert n == pytest.approx((integ.Z_95 * (2.0) ** 0.5 / 0.5) ** 2, abs=1), n


def test_eam_fs_integrated_run_and_restart_identity(cfg, tmp_path):
    potential = tmp_path / "synthetic.fs"
    potential.write_text(
        "synthetic\nsynthetic\nsynthetic\n"
        "1 W\n5 1.0 5 1.0 4.0\n74 183.84 3.14 BCC\n"
        "0 0 0 0 0\n0 0 0 0 0\n0 0 0 0 0\n"
    )
    spec = integ.PotentialSpec(
        backend="eam_fs",
        checkpoint=f"sha256:{sha256_file(potential)}",
        potential_file=potential,
    )
    config = cfg.model_copy(
        update={
            "material": integ.MaterialSpec(element="W", lattice_parameter_A=3.14, n_cells=3),
            "potential": spec,
            "phases": integ.PhaseDurations(ballistic_fs=0.1, thermal_spike_fs=0.1, cooling_fs=0.1),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.5
            ),
        }
    )
    config_path = tmp_path / "cascade.json"
    config_path.write_text(json.dumps(config.model_dump(mode="json")))
    run_dir, run_record = runner.run(config_path, runs_dir=tmp_path / "runs")
    assert run_record.kind == "cascade"
    assert run_record.state in {"complete", "partial"}
    out = run_dir / "cascade"
    report = json.loads((out / "report.json").read_text())
    assert report["classification"] == integ.EXPLORATORY_LABEL
    assert report["potential"]["checkpoint"] == spec.checkpoint
    assert report["statistics"]["n_run"] == 2
    evidence = EvidenceLedger(out / "ledger.jsonl").get(report["evidence_id"])
    assert evidence.method.model == spec.checkpoint
    assert evidence.method.model_sha256 == spec.checkpoint[7:]
    assert evidence.evidence_level.value == "empirical_potential_prediction"
    revision = EvidenceLedger(out / "ledger.jsonl").get(report["hypothesis_revision_id"])
    assert "qualification record" in revision.proposed_tests[0]
    assert revision.falsifiable_prediction is None
    changed = config.model_copy(update={"seed": config.seed + 1})
    with pytest.raises(ValueError, match="different settings"):
        integ.run_investigation(changed, out)
    wrong_species = config.model_copy(
        update={"material": integ.MaterialSpec(element="Cu", lattice_parameter_A=3.615, n_cells=3)}
    )
    with pytest.raises(ValueError, match="does not cover elements"):
        integ.run_investigation(wrong_species, tmp_path / "wrong-species")
    potential.write_text(potential.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        integ.run_investigation(config, tmp_path / "other")


def test_mlip_integrated_run_records_and_checks_model_identity(cfg, tmp_path, monkeypatch):
    from ase.calculators.emt import EMT

    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("synthetic checkpoint")
    mlip = MACEConfig(family="checkpoint", model=str(checkpoint), device="cpu")
    monkeypatch.setattr(MACEConfig, "build_calculator", lambda self: EMT())
    potential = integ.PotentialSpec(
        backend="mlip", checkpoint=mlip.model_identifier(), mlip=mlip, native_short_range=False
    )
    config = cfg.model_copy(
        update={
            "potential": potential,
            "phases": integ.PhaseDurations(ballistic_fs=0.1, thermal_spike_fs=0.1, cooling_fs=0.1),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.5
            ),
        }
    )
    out = tmp_path / "cascade"
    report = integ.run_investigation(config, out)
    assert report["potential"]["mlip_file_sha256"] == {str(checkpoint): sha256_file(checkpoint)}
    evidence = EvidenceLedger(out / "ledger.jsonl").get(report["evidence_id"])
    assert evidence.evidence_level.value == "mlip_prediction"
    checkpoint.write_text("changed checkpoint")
    with pytest.raises(ValueError, match="different settings"):
        integ.run_investigation(config, out)
    with pytest.raises(ValueError, match="explicit justification"):
        integ.PotentialSpec(
            backend="mlip",
            checkpoint=mlip.model_identifier(),
            mlip=mlip,
            short_range="zbl",
            native_short_range=False,
        )


def test_eam_fs_rejects_production_even_if_record_claims_qualification(cfg, tmp_path):
    spec = integ.PotentialSpec(
        backend="eam_fs",
        checkpoint="sha256:" + "0" * 64,
        potential_file=tmp_path / "not-needed.fs",
    )
    config = cfg.model_copy(update={"potential": spec, "classification": "production"})
    with pytest.raises(integ.GateRefusal, match="exploratory only"):
        integ.classify(config, integ.Resolution(Level.CASCADE_QUALIFIED, (), {}))
    with pytest.raises(integ.GateRefusal, match="exploratory only"):
        integ.classify(
            cfg.model_copy(update={"classification": "production"}),
            integ.Resolution(Level.CASCADE_QUALIFIED, (), {}),
        )


def test_ensemble_excludes_unstable_and_boundary_contaminated_tasks(cfg, tmp_path, monkeypatch):
    results = [
        {
            "numerically_stable": True,
            "boundary_ok": True,
            "boundary_findings": [],
            "n_frenkel_pairs": 2,
        },
        {
            "numerically_stable": False,
            "boundary_ok": True,
            "boundary_findings": [],
            "n_frenkel_pairs": 9,
        },
        {
            "numerically_stable": True,
            "boundary_ok": False,
            "boundary_findings": ["boundary contaminated"],
            "n_frenkel_pairs": 8,
        },
    ]

    def run_task(task, calculators, out_dir):
        return {"id": task["id"], **results[task["id"]]}

    monkeypatch.setattr(integ.cascade_study, "run_task", run_task)
    config = cfg.model_copy(
        update={
            "ensemble": integ.EnsembleSpec(
                initial_realizations=3, max_realizations=3, relative_ci_half_width=0.5
            )
        }
    )
    report = integ.run_investigation(config, tmp_path)
    assert report["statistics"]["n_usable"] == 1
    assert report["statistics"]["n_excluded"] == 2
    assert report["statistics"]["mean"] == 2
    assert report["excluded"] == [
        {"id": 1, "reasons": ["numerically unstable"]},
        {"id": 2, "reasons": ["boundary contaminated"]},
    ]
    evidence = EvidenceLedger(tmp_path / "ledger.jsonl").get(report["evidence_id"])
    assert next(v.value for v in evidence.values if v.name == "n_realizations") == 1


def test_cascade_task_failure_is_recorded_as_failed_by_runner(cfg, tmp_path, monkeypatch):
    def fail_task(task, calculators, out_dir):
        raise RuntimeError("synthetic dynamics failure")

    monkeypatch.setattr(integ.cascade_study, "run_task", fail_task)
    config_path = tmp_path / "cascade.json"
    config_path.write_text(json.dumps(cfg.model_dump(mode="json")))
    run_dir, record = runner.run(config_path, runs_dir=tmp_path / "runs")
    assert record.state == "failed"
    assert "synthetic dynamics failure" in record.failure_reason
    assert not (run_dir / "cascade" / "report.json").exists()


def test_stopping_recalculates_target_after_the_last_allowed_task(cfg, tmp_path, monkeypatch):
    values = [3, 7, 5]

    def run_task(task, calculators, out_dir):
        return {
            "id": task["id"],
            "numerically_stable": True,
            "boundary_ok": True,
            "boundary_findings": [],
            "n_frenkel_pairs": values[task["id"]],
        }

    monkeypatch.setattr(integ.cascade_study, "run_task", run_task)
    config = cfg.model_copy(
        update={
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=3, relative_ci_half_width=0.5
            )
        }
    )
    statistics = integ.run_investigation(config, tmp_path)["statistics"]
    assert statistics["n_run"] == 3
    assert statistics["required_realizations_95"] == integ.required_realizations(values, 0.5)
    assert statistics["stopping"] == "target_met"


def test_saved_channel_spectrum_runs_through_runner_and_ledger(cfg, tmp_path):
    isotope = RecoilSpecies(element="Cu", mass_number=63)
    spectrum = PKASpectrum(
        scenario=IrradiationScenario(
            scenario_id="synthetic",
            parent_alloy_id="synthetic-cu",
            composition={"Cu": 1.0},
            neutron_spectrum_identity="synthetic",
            flux_normalization="synthetic",
        ),
        spectra=(
            SpeciesSpectrum(
                species=isotope,
                parent=isotope,
                bin_low_mev=(1e-6,),
                bin_high_mev=(2e-6,),
                rates=(1.0,),
            ),
        ),
        rate_unit="synthetic",
        provenance=PKASourceProvenance(source="synthetic", nuclear_data_identity="synthetic"),
    )
    source = integ.DisplacementSpectrum(channel="elastic", spectrum=spectrum)
    source_path = tmp_path / "spectrum.json"
    source_path.write_text(source.model_dump_json())
    config = cfg.model_copy(
        update={
            "pka": integ.PKASpec(spectrum_file=source_path, temperature_K=100.0),
            "phases": integ.PhaseDurations(ballistic_fs=0.1, thermal_spike_fs=0.1, cooling_fs=0.1),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.5
            ),
        }
    )
    config_path = tmp_path / "cascade.json"
    config_path.write_text(json.dumps(config.model_dump(mode="json")))
    run_dir, record = runner.run(config_path, runs_dir=tmp_path / "runs")
    assert record.state in {"complete", "partial"}, record.failure_reason
    out = run_dir / "cascade"
    report = json.loads((out / "report.json").read_text())
    assert report["gate"]["level"] == "UNASSESSED"
    assert report["pka_source"]["sha256"] == sha256_file(source_path)
    assert report["pka_source"]["channel"] == "elastic"
    tasks = [json.loads(p.read_text()) for p in (out / "tasks").glob("task-*.json")]
    assert len(tasks) == 2
    assert all(t["recoil_species"] == isotope.key and 1 <= t["energy_eV"] <= 2 for t in tasks)
    assert all(
        t["event_probability_basis"] == "sampled_species_energy_bin_probability" for t in tasks
    )
    identity = config.model_dump(
        mode="json", exclude={"spectrum_coverage", "defect_discovery", "cluster_kinetics"}
    )
    identity["pka"].pop("nuclear")
    identity.pop("step_controls")
    identity["spectrum_pka_placement"] = "central-40-percent-v1"
    assert all(
        t["execution_fingerprint"]
        == sha256_json({"config": identity, "spectrum_sha256": sha256_file(source_path)})
        for t in tasks
    )
    evidence = EvidenceLedger(out / "ledger.jsonl").get(report["evidence_id"])
    assert evidence.method.settings["spectrum_sha256"] == sha256_file(source_path)
    assert evidence.input_sha256["pka_spectrum"] == sha256_file(source_path)

    task_path = out / "tasks" / "task-00000.json"
    original_task = task_path.read_text()
    legacy_identity = dict(identity)
    legacy_identity.pop("spectrum_pka_placement")
    legacy_task = json.loads(original_task)
    legacy_task["execution_fingerprint"] = sha256_json(
        {"config": legacy_identity, "spectrum_sha256": sha256_file(source_path)}
    )
    task_path.write_text(json.dumps(legacy_task))
    with pytest.raises(ValueError, match="different settings"):
        integ.run_investigation(config, out)
    task_path.write_text(original_task)

    source_path.write_text(source.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="different settings"):
        integ.run_investigation(config, out)

    ambiguous = source.model_copy(
        update={
            "spectrum": spectrum.model_copy(
                update={"spectra": (spectrum.spectra[0].model_copy(update={"parent": None}),)}
            )
        }
    )
    source_path.write_text(ambiguous.model_dump_json())
    with pytest.raises(ValueError, match="unchanged isotope"):
        integ.run_investigation(config, tmp_path / "ambiguous")

    source_path.write_text(spectrum.model_dump_json())
    with pytest.raises(ValueError, match="channel"):
        integ.run_investigation(config, tmp_path / "no-channel")


def test_spectrum_weighted_sources_use_all_usable_cascades_and_report_uncovered(
    cfg, tmp_path, monkeypatch
):
    isotope = RecoilSpecies(element="Cu", mass_number=63)
    spectrum = PKASpectrum(
        scenario=IrradiationScenario(
            scenario_id="synthetic",
            parent_alloy_id="synthetic",
            composition={"Cu": 1.0},
            neutron_spectrum_identity="synthetic",
            flux_normalization="synthetic",
        ),
        spectra=(
            SpeciesSpectrum(
                species=isotope,
                parent=isotope,
                bin_low_mev=(1e-6, 2e-6),
                bin_high_mev=(2e-6, 3e-6),
                rates=(0.8, 0.2),
            ),
        ),
        rate_unit="per atom per second",
        rate_basis=RATE_BASIS_PER_ATOM_PER_S,
        provenance=PKASourceProvenance(source="synthetic", nuclear_data_identity="synthetic"),
    )
    spectrum_file = tmp_path / "spectrum.json"
    spectrum_file.write_text(
        integ.DisplacementSpectrum(channel="elastic", spectrum=spectrum).model_dump_json()
    )
    source_spec = integ.CascadeSourceSpec(
        observables=("vacancies",),
        minimum_bin_realizations=2,
        on_uncovered="exclude",
        spectrum_relative_sigma=0,
        cluster_sources={
            "vacancies": ClusterSourceSpec(
                state=ClusterState(
                    n_vacancies=1, n_interstitials=0, n_helium=0, n_hydrogen=0, environment="bulk"
                ),
                n_target_atoms=100,
                reservoir="cascade",
            )
        },
    )
    vacancy = source_spec.cluster_sources["vacancies"].state
    kinetics = ClusterKineticsSpec(
        states=(vacancy,),
        source_round=0,
        source_observables=("vacancies",),
        initial_populations={},
        duration_s=2,
        sinks=(SinkTerm(state_key=vacancy.key, rate_per_s=0.5, sink="surface", basis="test"),),
    )
    config = cfg.model_copy(
        update={
            "pka": integ.PKASpec(spectrum_file=spectrum_file, temperature_K=100),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=5, max_realizations=5, relative_ci_half_width=0.1
            ),
            "cascade_sources": source_spec,
            "cluster_kinetics": kinetics,
        }
    )
    config = integ.IntegratedCascadeConfig.model_validate(config.model_dump())
    fingerprints = []

    def fake_task(task, calculators, out_dir, *, spectrum=None):
        if "execution_fingerprint" in task:
            fingerprints.append(task["execution_fingerprint"])
        i = task["id"]
        return {
            "id": i,
            "event_id": f"event-{i}",
            "numerically_stable": i != 2,
            "boundary_ok": i != 4,
            "boundary_findings": ["boundary contaminated"] if i == 4 else [],
            "spectrum_bin": [0, 0 if i < 3 else 1],
            "n_vacancies": [2, 4, 100, 3, 100][i],
            "largest_vacancy_cluster": 1,
            "n_frenkel_pairs": 1,
        }

    monkeypatch.setattr(integ.cascade_study, "run_task", fake_task)
    report = integ.run_investigation(config, tmp_path / "cascade")
    identity = config.model_dump(mode="json", exclude={"spectrum_coverage", "defect_discovery"})
    identity["pka"].pop("nuclear")
    identity.pop("step_controls")
    identity["spectrum_pka_placement"] = "central-40-percent-v1"
    identity["cascade_sources"].pop("pair_source")
    identity["cascade_sources"].pop("species_interstitial_sources")
    identity["cascade_sources"].pop("species_substitutional_sources")
    identity["cluster_kinetics"].pop("pair_source_classes")
    identity["cluster_kinetics"].pop("species_source_classes")
    assert fingerprints
    assert all(
        fingerprint
        == sha256_json({"config": identity, "spectrum_sha256": sha256_file(spectrum_file)})
        for fingerprint in fingerprints
    )
    source = report["cascade_sources"]["observables"]["vacancies"]
    assert source["yield_bins"][0]["estimate"]["n"] == 2
    assert source["yield_bins"][0]["estimate"]["mean"] == pytest.approx(3)
    assert source["source"]["rate_per_target_atom_per_s"] == pytest.approx(2.4)
    assert source["source"]["standard_error"] == pytest.approx(0.8)
    assert source["source"]["excluded_rate_fraction"] == pytest.approx(0.2)
    assert source["cluster_source"]["rate_per_s"] == pytest.approx(240)
    assert report["cluster_kinetics"]["final_populations"][vacancy.key] == pytest.approx(
        480 * (1 - math.exp(-1))
    )
    assert report["cluster_kinetics"]["qualification"] == "exploratory_unqualified"
    config_path = tmp_path / "source-kinetics.json"
    config_path.write_text(json.dumps(config.model_dump(mode="json")))
    run_dir, run = runner.run(config_path, runs_dir=tmp_path / "runs")
    assert run.state == "complete", run.failure_reason
    assert run.summary["cluster_kinetics"]["state"] == "complete"
    saved = json.loads((run_dir / "cascade" / "report.json").read_text())
    assert saved["cluster_kinetics"]["final_populations"] == pytest.approx(
        report["cluster_kinetics"]["final_populations"]
    )
    zero_records = [fake_task({"id": i}, None, tmp_path) for i in range(2)]
    for record in zero_records:
        record["n_vacancies"] = 0
        record["largest_vacancy_cluster"] = 0
    zero = build_cascade_sources(
        spectrum, zero_records, source_spec, temperature_K=100, cascade_provenance="synthetic"
    )
    assert zero["observables"]["vacancies"]["cluster_source"]["rate_per_s"] == 0
    second_isotope = RecoilSpecies(element="Cu", mass_number=65)
    isotope_entry = spectrum.spectra[0].model_copy(
        update={"species": second_isotope, "parent": second_isotope}
    )
    mixed = spectrum.model_copy(update={"spectra": (*spectrum.spectra, isotope_entry)})
    with pytest.raises(ValueError, match="multiple isotope spectra"):
        build_cascade_sources(
            mixed,
            [fake_task({"id": 0}, None, tmp_path)],
            source_spec,
            temperature_K=100,
            cascade_provenance="synthetic",
        )
    strict = config.model_copy(
        update={"cascade_sources": source_spec.model_copy(update={"on_uncovered": "error"})}
    )
    strict_report = integ.run_investigation(strict, tmp_path / "strict")
    assert strict_report["cluster_kinetics"]["state"] == "partial"
    assert "no yield covers" in strict_report["cluster_kinetics"]["reason"]

    def clustered_task(task, calculators, out_dir, *, spectrum=None):
        record = fake_task(task, calculators, out_dir, spectrum=spectrum)
        if task["id"] == 1:
            record["largest_vacancy_cluster"] = 2
        return record

    monkeypatch.setattr(integ.cascade_study, "run_task", clustered_task)
    with pytest.raises(ValueError, match="contains clustered vacancies"):
        integ.run_investigation(config, tmp_path / "clustered")

    def targeted_task(task, calculators, out_dir, *, spectrum=None):
        i = task["id"]
        return {
            "id": i,
            "event_id": f"targeted-event-{i}",
            "numerically_stable": i != 2,
            "boundary_ok": True,
            "boundary_findings": [],
            "spectrum_bin": task.get("target_spectrum_bin", [0, 0]),
            "n_vacancies": [2, 4, 100, 5, 7][i],
            "largest_vacancy_cluster": 1,
            "n_frenkel_pairs": 1,
        }

    monkeypatch.setattr(integ.cascade_study, "run_task", targeted_task)
    covered = strict.model_copy(
        update={
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.1
            ),
            "spectrum_coverage": integ.SpectrumCoverageSpec(coverage_cascades=3),
        }
    )
    covered_report = integ.run_investigation(covered, tmp_path / "covered")
    assert covered_report["spectrum_coverage"]["supplementary_tasks"] == [2, 3, 4]
    covered_source = covered_report["cascade_sources"]["observables"]["vacancies"]["source"]
    assert covered_source["rate_per_target_atom_per_s"] == pytest.approx(3.6)
    assert covered_source["excluded_rate_fraction"] == 0


def test_spectrum_coverage_retains_structures_separately(cfg, tmp_path):
    from ase.io.jsonio import decode

    isotope = RecoilSpecies(element="Cu", mass_number=63)
    spectrum = PKASpectrum(
        scenario=IrradiationScenario(
            scenario_id="synthetic",
            parent_alloy_id="synthetic",
            composition={"Cu": 1.0},
            neutron_spectrum_identity="synthetic",
            flux_normalization="synthetic",
        ),
        spectra=(
            SpeciesSpectrum(
                species=isotope,
                parent=isotope,
                bin_low_mev=(1e-6, 2e-6),
                bin_high_mev=(2e-6, 3e-6),
                rates=(1.0, 1e-12),
            ),
        ),
        rate_unit="synthetic",
        provenance=PKASourceProvenance(source="synthetic", nuclear_data_identity="synthetic"),
    )
    source_path = tmp_path / "spectrum.json"
    source_path.write_text(
        integ.DisplacementSpectrum(channel="elastic", spectrum=spectrum).model_dump_json()
    )
    config = cfg.model_copy(
        update={
            "pka": integ.PKASpec(spectrum_file=source_path, temperature_K=100.0),
            "phases": integ.PhaseDurations(ballistic_fs=0.1, thermal_spike_fs=0.1, cooling_fs=0.1),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.5
            ),
            "spectrum_coverage": integ.SpectrumCoverageSpec(coverage_cascades=1),
        }
    )
    out = tmp_path / "run"
    report = integ.run_investigation(config, out)
    assert report["statistics"]["n_run"] == 2
    assert report["spectrum_coverage"]["supplementary_tasks"] == [2]
    tasks = out / "tasks"
    targeted = json.loads((tasks / "task-00002.json").read_text())
    assert targeted["target_spectrum_bin"] == [0, 1]
    assert targeted["spectrum_bin"] == [0, 1]
    assert targeted["event_probability"] == pytest.approx(1e-12 / (1 + 1e-12))
    for artifact in targeted["defect_structures"].values():
        path = tasks / artifact["path"]
        assert sha256_file(path) == artifact["sha256"]
        assert len(decode(path.read_text())) == targeted["n_atoms"]
    assert "atom_site" in targeted["wigner_seitz"]
    assert integ.run_investigation(config, out)["statistics"] == report["statistics"]
    (tasks / targeted["defect_structures"]["final"]["path"]).write_text("changed")
    with pytest.raises(ValueError, match="missing or changed final defect structure"):
        integ.run_investigation(config, out)


def test_rate_first_coverage_skips_repeated_failed_bins(cfg, tmp_path, monkeypatch):
    isotope = RecoilSpecies(element="Cu", mass_number=63)
    spectrum = PKASpectrum(
        scenario=IrradiationScenario(
            scenario_id="synthetic",
            parent_alloy_id="synthetic",
            composition={"Cu": 1.0},
            neutron_spectrum_identity="synthetic",
            flux_normalization="synthetic",
        ),
        spectra=(
            SpeciesSpectrum(
                species=isotope,
                parent=isotope,
                bin_low_mev=(1e-6, 2e-6, 3e-6),
                bin_high_mev=(2e-6, 3e-6, 4e-6),
                rates=(0.6, 0.3, 0.1),
            ),
        ),
        rate_unit="per atom per second",
        rate_basis=RATE_BASIS_PER_ATOM_PER_S,
        provenance=PKASourceProvenance(source="synthetic", nuclear_data_identity="synthetic"),
    )
    path = tmp_path / "spectrum.json"
    path.write_text(
        integ.DisplacementSpectrum(channel="elastic", spectrum=spectrum).model_dump_json()
    )
    config = cfg.model_copy(
        update={
            "pka": integ.PKASpec(spectrum_file=path, temperature_K=100),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.1
            ),
            "spectrum_coverage": integ.SpectrumCoverageSpec(
                coverage_cascades=4,
                strategy="rate_first",
                max_failed_attempts_per_bin=2,
            ),
            "cascade_sources": integ.CascadeSourceSpec(
                observables=("vacancies",),
                minimum_bin_realizations=2,
                on_uncovered="exclude",
                spectrum_relative_sigma=0,
            ),
        }
    )
    targets = []

    def fake_task(task, calculators, out_dir, *, spectrum=None):
        target = task.get("target_spectrum_bin", [0, 2])
        if "target_spectrum_bin" in task:
            targets.append(target)
        return {
            "id": task["id"],
            "event_id": f"event-{task['id']}",
            "numerically_stable": target != [0, 0],
            "boundary_ok": True,
            "boundary_findings": [],
            "spectrum_bin": target,
            "n_vacancies": 1,
            "n_frenkel_pairs": 1,
        }

    monkeypatch.setattr(integ.cascade_study, "run_task", fake_task)
    report = integ.run_investigation(config, tmp_path / "run")
    assert targets == [[0, 0], [0, 0], [0, 1], [0, 1]]
    assert report["spectrum_coverage"]["failed_attempts"] == [{"spectrum_bin": [0, 0], "count": 2}]
    assert report["cascade_sources"]["observables"]["vacancies"]["source"][
        "excluded_rate_fraction"
    ] == pytest.approx(0.6)
    config_path = tmp_path / "rate-first.json"
    config_path.write_text(config.model_dump_json())
    _, outcome = runner.run(config_path, runs_dir=tmp_path / "generic-runs")
    assert outcome.state == "partial"
    assert outcome.summary["cascade_source_coverage"]["excluded_rate_fraction"] == pytest.approx(
        0.6
    )
    targets.clear()
    integ.run_investigation(config, tmp_path / "run")
    assert targets == [[0, 0], [0, 0], [0, 1], [0, 1]]

    def one_sample(task, calculators, out_dir, *, spectrum=None):
        record = fake_task(task, calculators, out_dir, spectrum=spectrum)
        record["numerically_stable"] = True
        return record

    monkeypatch.setattr(integ.cascade_study, "run_task", one_sample)
    one = config.model_copy(
        update={
            "spectrum_coverage": integ.SpectrumCoverageSpec(
                coverage_cascades=1, strategy="rate_first"
            )
        }
    )
    one_report = integ.run_investigation(one, tmp_path / "one")
    assert [0, 0] in one_report["spectrum_coverage"]["uncovered_bins"]

    def unstable(task, calculators, out_dir, *, spectrum=None):
        record = fake_task(task, calculators, out_dir, spectrum=spectrum)
        record["numerically_stable"] = False
        return record

    monkeypatch.setattr(integ.cascade_study, "run_task", unstable)
    unavailable = integ.run_investigation(one, tmp_path / "unavailable")
    assert unavailable["cascade_sources"]["status"] == "unavailable"
    assert "no yield bin" in unavailable["cascade_sources"]["reason"]


def test_explicit_step_controls_are_validated_and_propagated(cfg):
    values = {"max_displacement_A": 0.02, "dt_min_fs": 1e-6, "dt_max_fs": 0.1, "max_steps": 20}
    phase = integ.PhaseStepControl(**values)
    controls = integ.CascadeStepControls(ballistic=phase, thermal_spike=phase, cooling=phase)
    task = integ._plan(cfg.model_copy(update={"step_controls": controls}))[0]
    assert task["step_controls"]["ballistic"] == values
    with pytest.raises(ValueError, match="dt_min_fs"):
        integ.PhaseStepControl(**{**values, "dt_min_fs": 1.0})
