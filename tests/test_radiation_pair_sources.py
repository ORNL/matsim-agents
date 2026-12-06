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

"""Geometric pair sources, exclusive accounting and magnetic scenarios."""

import json
import shutil
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from ase import Atom
from ase.build import bulk
from ase.io.jsonio import encode

from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.defects.survival import summarize_surviving_defects
from matsim_agents.science.defects.wigner_seitz import wigner_seitz_analysis
from matsim_agents.science.irradiation.contracts import (
    RATE_BASIS_PER_ATOM_PER_S,
    IrradiationScenario,
    PKASourceProvenance,
    PKASpectrum,
    RecoilSpecies,
    SpeciesSpectrum,
)
from matsim_agents.science.irradiation.pka_sampling import sample_pka_events
from matsim_agents.science.kinetics.cluster_dynamics import (
    BimolecularReaction,
    ClusterState,
    Mobility,
)
from matsim_agents.workflows import runner
from matsim_agents.workflows.active_learning import loop
from matsim_agents.workflows.radiation import cascade_study, neb_execution
from matsim_agents.workflows.radiation import integrated as integ
from matsim_agents.workflows.radiation.cluster_kinetics import (
    ClusterKineticsSpec,
    NebClusterMapping,
    run_cluster_kinetics,
    validate_source_mappings,
)
from matsim_agents.workflows.radiation.source_terms import (
    CascadeSourceSpec,
    ClusterSourceSpec,
    PairClass,
    PairSourceSpec,
    UnsupportedProductSource,
    build_cascade_sources,
    classify_pair_record,
)
from tests.test_radiation_defect_discovery import _al_config, _runtime
from tests.test_radiation_defect_discovery import inputs as inputs  # noqa: F401
from tests.test_radiation_neb_execution import _mock_calculations
from tests.test_radiation_neb_execution import ready_paths as ready_paths  # noqa: F401


@pytest.fixture
def pair_data(tmp_path):
    tasks = tmp_path / "pair-tasks"
    tasks.mkdir()
    parent = bulk("Fe", "bcc", a=2.86, cubic=True).repeat((6, 6, 6))
    records = []
    for index in range(2):
        final = parent.copy()
        final.positions[0] = parent.positions[1] + [0.513, -1.055, 1.237]
        if index == 0:
            final.positions[200] = parent.positions[201] + [0.7, -0.5, 0.5]
        ws = wigner_seitz_analysis(parent, final)
        summary = summarize_surviving_defects(
            parent, final, ws, cluster_cutoff=1.05 * 2.86, cluster_justification="test"
        )
        artifacts = {}
        for role, atoms in (("reference", parent), ("final", final)):
            path = tasks / f"{index}-{role}.json"
            path.write_text(encode(atoms))
            artifacts[role] = {"path": path.name, "sha256": sha256_file(path)}
        records.append(
            {
                "id": index,
                "event_id": f"event-{index}",
                "numerically_stable": True,
                "boundary_ok": True,
                "spectrum_bin": [0, 0],
                "a": 2.86,
                "n_vacancies": ws.n_vacancies,
                "n_interstitials": ws.n_interstitials,
                "n_frenkel_pairs": ws.n_frenkel_pairs,
                "largest_vacancy_cluster": max(map(len, summary.vacancy_clusters), default=0),
                "largest_interstitial_cluster": max(
                    map(len, summary.interstitial_clusters), default=0
                ),
                "wigner_seitz": json.loads(json.dumps(asdict(ws))),
                "defect_structures": artifacts,
            }
        )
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
                bin_low_mev=(1e-6,),
                bin_high_mev=(2e-6,),
                rates=(2.0,),
            ),
        ),
        rate_unit="per atom per second",
        rate_basis=RATE_BASIS_PER_ATOM_PER_S,
        provenance=PKASourceProvenance(source="synthetic", nuclear_data_identity="synthetic"),
    )
    vacancy = ClusterState(n_vacancies=1, n_helium=0, n_hydrogen=0, environment="bulk")
    interstitial = ClusterState(
        n_vacancies=0, n_interstitials=1, n_helium=0, n_hydrogen=0, environment="bulk"
    )
    source_spec = CascadeSourceSpec(
        observables=("vacancies", "interstitials", "frenkel_pairs"),
        minimum_bin_realizations=2,
        on_uncovered="error",
        spectrum_relative_sigma=0,
        cluster_sources={
            "vacancies": ClusterSourceSpec(state=vacancy, n_target_atoms=10, reservoir="cascade"),
            "interstitials": ClusterSourceSpec(
                state=interstitial, n_target_atoms=10, reservoir="cascade"
            ),
        },
        pair_source=PairSourceSpec(
            classes=(
                PairClass(
                    name="near",
                    vacancy_element="Fe",
                    interstitial_element="Fe",
                    min_separation_A=3.2,
                    max_separation_A=3.5,
                ),
            ),
            n_target_atoms=10,
            reservoir="cascade",
            justification="synthetic geometric test",
        ),
    )
    return tasks, records, spectrum, source_spec, vacancy, interstitial


def test_reaction_sources_use_only_their_own_cascade_yields(pair_data):
    _, records, original, _, _, _ = pair_data
    entry = original.spectra[0]
    elastic = entry.model_copy(update={"reaction": "(n,elastic)", "product_kind": "displacement"})
    daughter = entry.model_copy(
        update={
            "species": RecoilSpecies(element="Fe", mass_number=55),
            "reaction": "(n,2n)",
            "product_kind": "transmutation_daughter",
            "rates": (3.0,),
        }
    )
    spectrum = original.model_copy(update={"spectra": (elastic, daughter)})
    samples = []
    for index in range(4):
        samples.append(
            {
                **records[index % 2],
                "id": index,
                "event_id": f"reaction-{index}",
                "spectrum_bin": [index // 2, 0],
                "n_vacancies": 1 if index < 2 else 5,
            }
        )
    spec = CascadeSourceSpec(
        observables=("vacancies",),
        minimum_bin_realizations=2,
        on_uncovered="error",
        spectrum_relative_sigma=0,
    )
    report = build_cascade_sources(
        spectrum, samples, spec, temperature_K=300, cascade_provenance="synthetic"
    )
    source = report["observables"]["vacancies"]
    assert source["source"]["rate_per_target_atom_per_s"] == pytest.approx(17.0)
    assert {item["spectrum_index"] for item in source["yield_bins"]} == {0, 1}


@pytest.mark.parametrize(
    ("element", "kind"), [("He", "emitted_light_ion"), ("Cr", "transmutation_daughter")]
)
def test_species_blind_interstitial_source_rejects_reaction_products(pair_data, element, kind):
    _, records, original, _, _, _ = pair_data
    entry = original.spectra[0].model_copy(
        update={
            "species": RecoilSpecies(element=element, mass_number=4 if element == "He" else 55),
            "reaction": "(n,x)",
            "product_kind": kind,
        }
    )
    spectrum = original.model_copy(update={"spectra": (entry,)})
    spec = CascadeSourceSpec(
        observables=("interstitials",),
        minimum_bin_realizations=2,
        on_uncovered="error",
        spectrum_relative_sigma=0,
        cluster_sources={
            "interstitials": ClusterSourceSpec(
                state=ClusterState(
                    n_vacancies=0, n_interstitials=1, n_helium=0, n_hydrogen=0, environment="bulk"
                ),
                n_target_atoms=100,
                reservoir="cascade",
            )
        },
    )
    with pytest.raises(UnsupportedProductSource, match="species-free"):
        build_cascade_sources(
            spectrum, records, spec, temperature_K=300, cascade_provenance="synthetic"
        )


def test_species_sources_feed_kinetics_without_counting_gas_as_host(
    tmp_path, pair_data, monkeypatch
):
    _, _, original, _, _, _ = pair_data
    parent = bulk("Fe", "bcc", a=2.86, cubic=True).repeat((4, 4, 4))
    tasks = tmp_path / "species"
    tasks.mkdir()
    helium = original.spectra[0].model_copy(
        update={
            "species": RecoilSpecies(element="He", mass_number=4),
            "reaction": "(n,a)",
            "product_kind": "emitted_light_ion",
            "rates": (2.0,),
        }
    )
    daughter = original.spectra[0].model_copy(
        update={
            "species": RecoilSpecies(element="Cr", mass_number=53),
            "reaction": "(n,x)",
            "product_kind": "transmutation_daughter",
            "rates": (3.0,),
        }
    )
    spectrum = original.model_copy(update={"spectra": (helium, daughter)})
    records = []
    for i in range(4):
        final = parent.copy()
        if i < 2:
            final.append(Atom("He", position=parent.positions[0] + [0.2, 0.1, 0.1]))
        else:
            final[0].symbol = "Cr"
        ws = wigner_seitz_analysis(parent, final)
        assert ws.n_ambiguous == 0
        summary = summarize_surviving_defects(
            parent, final, ws, cluster_cutoff=1.05 * 2.86, cluster_justification="test"
        )
        artifacts = {}
        for role, atoms in (("reference", parent), ("final", final)):
            path = tasks / f"{i}-{role}.json"
            path.write_text(encode(atoms))
            artifacts[role] = {"path": path.name, "sha256": sha256_file(path)}
        records.append(
            {
                "id": i,
                "event_id": f"event-{i}",
                "numerically_stable": True,
                "boundary_ok": True,
                "spectrum_bin": [i // 2, 0],
                "a": 2.86,
                "n_vacancies": ws.n_vacancies,
                "n_frenkel_pairs": ws.n_frenkel_pairs,
                "n_interstitials": ws.n_interstitials,
                "largest_interstitial_cluster": max(
                    map(len, summary.interstitial_clusters), default=0
                ),
                "wigner_seitz": json.loads(json.dumps(asdict(ws))),
                "defect_structures": artifacts,
            }
        )
    host = ClusterState(
        n_vacancies=0, n_interstitials=1, n_helium=0, n_hydrogen=0, environment="bulk"
    )
    he = ClusterState(n_vacancies=0, n_helium=1, n_hydrogen=0, environment="bulk")
    cr_i = ClusterState(
        n_vacancies=0,
        n_interstitials=1,
        n_helium=0,
        n_hydrogen=0,
        solutes=(("Cr", 1),),
        environment="bulk",
    )
    cr_s = ClusterState(
        n_vacancies=0,
        n_helium=0,
        n_hydrogen=0,
        solutes=(("Cr", 1),),
        environment="bulk",
    )

    def mapping(state):
        return ClusterSourceSpec(state=state, n_target_atoms=10, reservoir="cascade")

    spec = CascadeSourceSpec(
        observables=("interstitials",),
        minimum_bin_realizations=2,
        on_uncovered="error",
        spectrum_relative_sigma=0,
        cluster_sources={"interstitials": mapping(host)},
        species_interstitial_sources={"He": mapping(he), "Cr": mapping(cr_i)},
        species_substitutional_sources={"Cr": mapping(cr_s)},
    )
    source = build_cascade_sources(
        spectrum, records, spec, temperature_K=300, cascade_provenance="test", tasks_dir=tasks
    )
    assert source["observables"]["interstitials"]["cluster_source"]["rate_per_s"] == 0
    assert source["species_sources"]["interstitial:He"]["cluster_source"]["rate_per_s"] == 20
    assert source["species_sources"]["substitutional:Cr"]["cluster_source"]["rate_per_s"] == 30
    assert source["species_sources"]["interstitial:Cr"]["cluster_source"]["rate_per_s"] == 0
    kinetics = ClusterKineticsSpec(
        states=(host, he, cr_i, cr_s),
        source_round=0,
        source_observables=("interstitials",),
        species_source_classes=("interstitial:He", "interstitial:Cr", "substitutional:Cr"),
        initial_populations={},
        duration_s=2,
    )
    result = run_cluster_kinetics(
        kinetics, spec, source, temperature_K=300, neb_root=None, neb_report=None
    )
    assert result["final_populations"][host.key] == 0
    assert result["final_populations"][he.key] == pytest.approx(40)
    assert result["final_populations"][cr_s.key] == pytest.approx(60)
    assert result["model"] == "linear" and "model_form" not in result
    he_cr = ClusterState(
        n_vacancies=0, n_helium=1, n_hydrogen=0, solutes=(("Cr", 1),), environment="bulk"
    )
    pair = BimolecularReaction(
        mechanism="cluster_association",
        reactant_keys=(he.key, cr_s.key),
        product_key=he_cr.key,
        evidence_ref="synthetic",
        qualification="synthetic",
        capture_radius_m=3e-10,
    )
    he_mobility = Mobility(
        state_key=he.key,
        evidence_ref="synthetic",
        qualification="synthetic",
        diffusivity_m2_s=1e-9,
        table_temperature_K=300,
    )
    coupled_inputs = {
        **kinetics.model_dump(),
        "states": [s.model_dump() for s in (host, he, cr_i, cr_s, he_cr)],
        "mobilities": [he_mobility.model_dump()],
        "bimolecular_reactions": [pair.model_dump()],
    }
    with pytest.raises(ValueError, match="atomic_volume_m3"):
        ClusterKineticsSpec.model_validate(coupled_inputs)
    coupled = ClusterKineticsSpec.model_validate(
        {**coupled_inputs, "atomic_volume_m3": 1.6e-29, "atomic_volume_ref": "synthetic"}
    )
    mean_field = run_cluster_kinetics(
        coupled, spec, source, temperature_K=300, neb_root=None, neb_report=None
    )
    final = mean_field["final_populations"]
    assert mean_field["model"] == "mean_field"
    assert mean_field["volume_m3"] == pytest.approx(1.6e-29 * 10)
    assert final[he_cr.key] == pytest.approx(40, rel=1e-3)
    assert final[cr_s.key] == pytest.approx(20, rel=1e-3)
    assert final[he.key] + final[he_cr.key] == pytest.approx(40, rel=1e-9)
    form = mean_field["model_form"]
    assert form["linear_final_populations"][he.key] == pytest.approx(40)
    assert form["relative_deviation_of_linear"][he_cr.key] == pytest.approx(1.0)
    assert form["max_relative_deviation_of_linear"] > 1.0
    with pytest.raises(ValueError, match="every configured species"):
        validate_source_mappings(kinetics.model_copy(update={"species_source_classes": ()}), spec)
    incomplete = spec.model_copy(update={"species_substitutional_sources": {}})
    with pytest.raises(UnsupportedProductSource, match="requires both"):
        build_cascade_sources(
            spectrum,
            records,
            incomplete,
            temperature_K=300,
            cascade_provenance="test",
            tasks_dir=tasks,
        )
    corrupted = deepcopy(records)
    corrupted[0]["wigner_seitz"]["n_ambiguous"] = 1
    with pytest.raises(UnsupportedProductSource, match="inconsistent site assignments"):
        build_cascade_sources(
            spectrum,
            corrupted,
            spec,
            temperature_K=300,
            cascade_provenance="test",
            tasks_dir=tasks,
        )
    excluded = deepcopy(source)
    excluded["species_sources"]["interstitial:He"]["source"]["excluded_rate_fraction"] = 0.2
    partial = run_cluster_kinetics(
        kinetics, spec, excluded, temperature_K=300, neb_root=None, neb_report=None
    )
    assert partial["state"] == "partial"
    assert partial["excluded_rate_fraction"] == 0.2

    spectrum_path = tmp_path / "species-spectrum.json"
    spectrum_path.write_text(
        integ.DisplacementSpectrum(
            channel="reaction_products",
            spectrum=spectrum,
            emission_offset_A=1.5,
            emission_justification="synthetic test",
        ).model_dump_json()
    )
    config = integ.IntegratedCascadeConfig.from_yaml(
        "examples/radiation_damage/integrated_cascade_demo.yaml"
    ).model_copy(
        update={
            "material": integ.MaterialSpec(element="Fe", lattice_parameter_A=2.86, n_cells=4),
            "pka": integ.PKASpec(spectrum_file=spectrum_path, temperature_K=300),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.5
            ),
            "spectrum_coverage": integ.SpectrumCoverageSpec(
                coverage_cascades=2, strategy="rate_first"
            ),
            "cascade_sources": spec,
            "cluster_kinetics": kinetics,
        }
    )
    config_path = tmp_path / "species-config.json"
    config_path.write_text(config.model_dump_json())

    def fake_task(task, calculators, out_dir, *, spectrum=None):
        assert task["retain_defect_structures"]
        record = deepcopy(records[task["id"]])
        record["execution_fingerprint"] = task["execution_fingerprint"]
        for artifact in record["defect_structures"].values():
            shutil.copyfile(tasks / artifact["path"], out_dir / artifact["path"])
        (out_dir / f"task-{task['id']:05d}.json").write_text(json.dumps(record))
        return record

    monkeypatch.setattr(cascade_study, "run_task", fake_task)
    run_dir, outcome = runner.run(config_path, runs_dir=tmp_path / "runs")
    assert outcome.state == "complete", outcome.failure_reason
    report = json.loads((run_dir / "cascade" / "report.json").read_text())
    assert report["cluster_kinetics"]["final_populations"][he.key] == pytest.approx(40)
    assert report["cluster_kinetics"]["final_populations"][cr_s.key] == pytest.approx(60)
    _, resumed = runner.resume(run_dir)
    assert resumed.state == "complete", resumed.failure_reason


def _sources(pair_data):
    tasks, records, spectrum, spec, _, _ = pair_data
    return build_cascade_sources(
        spectrum,
        records,
        spec,
        temperature_K=10000,
        cascade_provenance="synthetic",
        tasks_dir=tasks,
    )


@pytest.mark.parametrize("target_bin", [None, (0, 0)], ids=["sampled", "targeted"])
def test_spectrum_recoil_uses_central_matching_site(pair_data, tmp_path, monkeypatch, target_bin):
    spectrum = pair_data[2]
    atoms = cascade_study.build_cell("Fe", 2.86, 3, None, 0)
    symbols = atoms.get_chemical_symbols()
    seed = next(
        seed
        for seed in range(100)
        if cascade_study.shell_mask(atoms)[
            sample_pka_events(
                spectrum, 1, seed=seed, lattice_elements=symbols, target_bin=target_bin
            )
            .events[0]
            .site_index
        ]
    )
    sampled = sample_pka_events(
        spectrum, 1, seed=seed, lattice_elements=symbols, target_bin=target_bin
    ).events[0]
    task = cascade_study.plan_cascades("test", "Fe", 2.86, [3], None, 1, "none", base_seed=1)[0]
    task.update(seed=seed, spectrum_channel="elastic", spectrum_sha256="synthetic")
    if target_bin is not None:
        task["target_spectrum_bin"] = target_bin
    monkeypatch.setattr(cascade_study, "relax_positions", lambda atoms: 0.0)
    monkeypatch.setattr(cascade_study, "thermalize", lambda *args: None)
    captured = []

    def capture(atoms, event, **kwargs):
        captured.append((atoms, event))
        raise RuntimeError("event captured")

    monkeypatch.setattr(cascade_study, "run_protocol", capture)
    with pytest.raises(RuntimeError, match="event captured"):
        cascade_study.run_task(task, {"none": None}, tmp_path, spectrum=spectrum)
    actual_atoms, event = captured[0]
    fractional = actual_atoms.get_scaled_positions(wrap=True)[event.site_index]
    assert all(abs(value - 0.5) < 0.2 for value in fractional)
    assert not cascade_study.shell_mask(actual_atoms)[event.site_index]
    assert actual_atoms[event.site_index].symbol == sampled.site_element
    assert event.recoil_species == sampled.species
    assert event.energy_eV == sampled.energy_mev * 1e6
    assert event.rate_or_probability == sampled.probability

    for atom, position in zip(atoms, atoms.get_scaled_positions(wrap=True), strict=True):
        if all(abs(value - 0.5) < 0.2 for value in position):
            atom.symbol = "Cr"
    monkeypatch.setattr(cascade_study, "build_cell", lambda *args: atoms.copy())
    with pytest.raises(ValueError, match="no Fe atom in the central region"):
        cascade_study.run_task(task, {"none": None}, tmp_path, spectrum=spectrum)


def test_multiple_pairs_are_classified_and_exclusively_accounted(pair_data):
    report = _sources(pair_data)
    assert [len(item["assignments"]) for item in report["pair_assignments"]] == [1, 1]
    pair = report["pair_sources"]["near"]["cluster_source_template"]["rate_per_s"]
    vacancy = report["observables"]["vacancies"]["cluster_source"]["rate_per_s"]
    interstitial = report["observables"]["interstitials"]["cluster_source"]["rate_per_s"]
    assert pair == pytest.approx(20)
    assert vacancy == pytest.approx(10)
    assert interstitial == pytest.approx(10)
    for observable, residual in (("vacancies", vacancy), ("interstitials", interstitial)):
        total = report["observables"][observable]["source"]["rate_per_target_atom_per_s"] * 10
        assert pair + residual == pytest.approx(total)

    tasks, records, _, _, _, _ = pair_data
    sites = records[0]["wigner_seitz"]["vacant_sites"]
    records[0]["wigner_seitz"]["vacant_sites"] = [1]
    with pytest.raises(ValueError, match="Wigner-Seitz evidence does not match"):
        _sources(pair_data)
    records[0]["wigner_seitz"]["vacant_sites"] = sites
    (tasks / records[0]["defect_structures"]["final"]["path"]).write_text("changed")
    with pytest.raises(ValueError, match="missing or changed"):
        _sources(pair_data)


def test_pair_classes_reject_overlapping_intervals(pair_data):
    _, _, _, spec, _, _ = pair_data
    original = spec.pair_source
    assert original is not None
    overlap = original.classes[0].model_copy(update={"name": "overlap"})
    with pytest.raises(ValueError, match="must not overlap"):
        PairSourceSpec.model_validate(
            {**original.model_dump(), "classes": [original.classes[0], overlap]}
        )


def test_cluster_kinetics_requires_a_nonnegative_explicit_source_round(pair_data):
    vacancy = pair_data[4]
    data = {
        "states": (vacancy,),
        "source_observables": ("vacancies",),
        "initial_populations": {},
        "duration_s": 1,
    }
    with pytest.raises(ValueError, match="source_round"):
        ClusterKineticsSpec.model_validate(data)
    for invalid in (-1, True):
        with pytest.raises(ValueError, match="source_round"):
            ClusterKineticsSpec.model_validate({**data, "source_round": invalid})


def test_multiple_pair_classes_partition_one_cascade(pair_data):
    tasks, records, spectrum, spec, _, _ = pair_data
    pair_source = spec.pair_source
    assert pair_source is not None
    short = PairClass(
        name="short",
        vacancy_element="Fe",
        interstitial_element="Fe",
        min_separation_A=2.9,
        max_separation_A=3.1,
    )
    updated = CascadeSourceSpec.model_validate(
        {
            **spec.model_dump(),
            "pair_source": {
                **pair_source.model_dump(),
                "classes": [*pair_source.classes, short],
            },
        }
    )
    report = build_cascade_sources(
        spectrum,
        records,
        updated,
        temperature_K=10000,
        cascade_provenance="synthetic",
        tasks_dir=tasks,
    )
    assert report["pair_assignments"][0]["counts"] == {"near": 1, "short": 1}
    assert report["pair_sources"]["near"]["cluster_source_template"]["rate_per_s"] == 20
    assert report["pair_sources"]["short"]["cluster_source_template"]["rate_per_s"] == 10
    assert report["observables"]["vacancies"]["cluster_source"]["rate_per_s"] == 0
    assert report["observables"]["interstitials"]["cluster_source"]["rate_per_s"] == 0


def test_unmatched_pairs_remain_in_unit_sources(pair_data):
    tasks, records, spectrum, spec, _, _ = pair_data
    pair_source = spec.pair_source
    assert pair_source is not None
    other_species = pair_source.classes[0].model_copy(update={"interstitial_element": "Cr"})
    updated = CascadeSourceSpec.model_validate(
        {
            **spec.model_dump(),
            "pair_source": {**pair_source.model_dump(), "classes": [other_species]},
        }
    )
    report = build_cascade_sources(
        spectrum, records, updated, temperature_K=10000, cascade_provenance="test", tasks_dir=tasks
    )
    assert report["pair_sources"]["near"]["cluster_source_template"]["rate_per_s"] == 0
    assert report["observables"]["vacancies"]["cluster_source"]["rate_per_s"] == 30
    assert report["observables"]["interstitials"]["cluster_source"]["rate_per_s"] == 30


def test_pair_class_uses_half_open_distance_boundaries(pair_data):
    tasks, records, spectrum, spec, _, _ = pair_data
    pair_source = spec.pair_source
    assert pair_source is not None
    boundary = records[0]["wigner_seitz"]["frenkel_pairs"][0]["separation"]
    below_boundary = pair_source.classes[0].model_copy(
        update={"min_separation_A": 0.0, "max_separation_A": boundary}
    )
    updated = CascadeSourceSpec.model_validate(
        {
            **spec.model_dump(),
            "pair_source": {**pair_source.model_dump(), "classes": [below_boundary]},
        }
    )
    report = build_cascade_sources(
        spectrum, records, updated, temperature_K=10000, cascade_provenance="test", tasks_dir=tasks
    )
    assert [item["counts"]["near"] for item in report["pair_assignments"]] == [1, 0]


def test_pairs_containing_clustered_defects_are_refused(pair_data):
    _, _, _, source_spec, _, _ = pair_data
    parent = bulk("Fe", "bcc", a=2.86, cubic=True).repeat((6, 6, 6))
    final = parent.copy()
    for vacancy, host in ((0, 1), (2, 3)):
        final.positions[vacancy] = parent.positions[host] + [0.513, -1.055, 1.237]
    ws = wigner_seitz_analysis(parent, final)
    record = {
        "id": 100,
        "a": 2.86,
        "n_vacancies": ws.n_vacancies,
        "n_interstitials": ws.n_interstitials,
        "n_frenkel_pairs": ws.n_frenkel_pairs,
        "largest_vacancy_cluster": 2,
        "largest_interstitial_cluster": 2,
        "wigner_seitz": json.loads(json.dumps(asdict(ws))),
    }
    assert source_spec.pair_source is not None
    with pytest.raises(ValueError, match="contains clustered defects"):
        classify_pair_record(parent, final, record, source_spec.pair_source)


def test_integrated_campaign_retains_structures_for_pair_sources(pair_data, tmp_path, monkeypatch):
    tasks, records, spectrum, source_spec, _, _ = pair_data
    spectrum_path = tmp_path / "spectrum.json"
    spectrum_path.write_text(
        integ.DisplacementSpectrum(channel="elastic", spectrum=spectrum).model_dump_json()
    )
    config_path = (
        Path(__file__).parents[1] / "examples/radiation_damage/integrated_cascade_demo.yaml"
    )
    config = integ.IntegratedCascadeConfig.from_yaml(config_path)
    config = integ.IntegratedCascadeConfig.model_validate(
        {
            **config.model_dump(),
            "material": integ.MaterialSpec(element="Fe", lattice_parameter_A=2.86, n_cells=6),
            "pka": integ.PKASpec(spectrum_file=spectrum_path, temperature_K=10000),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=2, max_realizations=2, relative_ci_half_width=0.1
            ),
            "cascade_sources": source_spec,
        }
    )

    def fake_task(task, calculators, out_dir, *, spectrum=None):
        assert task["retain_defect_structures"]
        record = json.loads(json.dumps(records[task["id"]]))
        record["boundary_findings"] = []
        for artifact in record["defect_structures"].values():
            shutil.copyfile(tasks / artifact["path"], out_dir / artifact["path"])
        return record

    monkeypatch.setattr(integ.cascade_study, "run_task", fake_task)
    report = integ.run_investigation(config, tmp_path / "campaign")
    assert report["cascade_sources"]["pair_sources"]["near"]["source"][
        "rate_per_target_atom_per_s"
    ] == pytest.approx(2)
    assert len(report["cascade_sources"]["pair_assignments"]) == 2
    feedback = integ._run_investigation(
        config,
        tmp_path / "feedback",
        dispatch=False,
        approved_by=None,
        feedback_round=True,
    )
    assert feedback["cascade_sources"]["pair_sources"]["near"]["source"][
        "rate_per_target_atom_per_s"
    ] == pytest.approx(2)


def test_checked_neb_drives_separate_pair_scenarios(pair_data, ready_paths, monkeypatch):
    root, config, neb_spec = ready_paths
    saved_path = root / "selected-records.json"
    saved = json.loads(saved_path.read_text())
    record = saved["records"][0]
    record.update(
        a=2.86,
        n_frenkel_pairs=1,
        largest_vacancy_cluster=1,
        largest_interstitial_cluster=1,
    )
    saved_path.write_text(json.dumps(saved))
    _mock_calculations(monkeypatch, fail_afm=True)
    neb_report = neb_execution.run_checked_neb(
        root, [{"iteration": 0}], config, neb_spec, approved_by="reviewer"
    )
    source_report = _sources(pair_data)
    _, _, _, source_spec, vacancy, interstitial = pair_data
    modes = ("nonmagnetic", "ferromagnetic", "antiferromagnetic")
    pairs = {
        mode: ClusterState(
            n_vacancies=1,
            n_interstitials=1,
            n_helium=0,
            n_hydrogen=0,
            environment=f"pair-{mode}",
        )
        for mode in modes
    }
    recombined = ClusterState(n_vacancies=0, n_helium=0, n_hydrogen=0, environment="recombined")
    mappings = tuple(
        NebClusterMapping(
            selection_index=0,
            magnetic_state=mode,
            initial_state_key=pairs[mode].key,
            final_state_key=recombined.key,
            attempt_frequency_hz=1,
            prefactor_note="synthetic",
            pair_class="near",
            representative_justification="synthetic geometry class",
        )
        for mode in modes
    )
    kinetics = ClusterKineticsSpec(
        states=(vacancy, interstitial, *pairs.values(), recombined),
        source_round=0,
        source_observables=("vacancies", "interstitials"),
        pair_source_classes=("near",),
        initial_populations={},
        duration_s=1,
        neb_mappings=mappings,
    )
    incomplete = kinetics.model_copy(update={"neb_mappings": mappings[:2]})
    with pytest.raises(ValueError, match="one NEB mapping per magnetic scenario"):
        run_cluster_kinetics(
            incomplete,
            source_spec,
            source_report,
            temperature_K=10000,
            neb_root=root / "neb_execution",
            neb_report=neb_report,
            discovery_rounds=[{"iteration": 0}],
        )
    result = run_cluster_kinetics(
        kinetics,
        source_spec,
        source_report,
        temperature_K=10000,
        neb_root=root / "neb_execution",
        neb_report=neb_report,
        discovery_rounds=[{"iteration": 0}],
    )
    assert result["state"] == "partial"
    for mode in modes:
        scenario = result["scenarios"][mode]
        assert len(scenario["sources"]) == 3
        assert scenario["sources"][2]["rate_per_s"] == pytest.approx(20)
        assert scenario["final_populations"][vacancy.key] == pytest.approx(10)
        assert all(
            pairs[other].key not in scenario["final_populations"]
            for other in modes
            if other != mode
        )
    assert result["scenarios"]["nonmagnetic"]["state"] == "complete"
    assert result["scenarios"]["ferromagnetic"]["state"] == "complete"
    assert result["scenarios"]["antiferromagnetic"]["state"] == "partial"
    assert result["scenarios"]["antiferromagnetic"]["final_populations"][
        pairs["antiferromagnetic"].key
    ] == pytest.approx(20)
    tasks, records, spectrum, _, _, _ = pair_data
    pair_source = source_spec.pair_source
    assert pair_source is not None
    bad_class = pair_source.classes[0].model_copy(
        update={"min_separation_A": 2.9, "max_separation_A": 3.1}
    )
    wrong_spec = CascadeSourceSpec.model_validate(
        {
            **source_spec.model_dump(),
            "pair_source": {**pair_source.model_dump(), "classes": [bad_class]},
        }
    )
    wrong_source = build_cascade_sources(
        spectrum,
        records,
        wrong_spec,
        temperature_K=10000,
        cascade_provenance="synthetic",
        tasks_dir=tasks,
    )
    mismatched = run_cluster_kinetics(
        kinetics,
        wrong_spec,
        wrong_source,
        temperature_K=10000,
        neb_root=root / "neb_execution",
        neb_report=neb_report,
        discovery_rounds=[{"iteration": 0}],
    )
    assert mismatched["state"] == "partial"
    assert (
        "does not match"
        in (mismatched["scenarios"]["nonmagnetic"]["unavailable_neb_paths"][0]["reason"])
    )
    assert not mismatched["scenarios"]["nonmagnetic"]["reactions"]


@pytest.mark.parametrize("extra", [{"n_helium": 1}, {"n_hydrogen": 1}, {"solutes": (("Cr", 1),)}])
@pytest.mark.parametrize("endpoint", ["initial", "final"])
def test_pair_source_rejects_extra_species(pair_data, extra, endpoint):
    source_spec = pair_data[3]
    modes = ("nonmagnetic", "ferromagnetic", "antiferromagnetic")
    pairs = [
        ClusterState(
            n_vacancies=1,
            n_interstitials=1,
            n_helium=0,
            n_hydrogen=0,
            environment=mode,
        )
        for mode in modes
    ]
    final = ClusterState(n_vacancies=0, n_helium=0, n_hydrogen=0, environment="recombined")
    if endpoint == "initial":
        pairs[0] = pairs[0].model_copy(update=extra)
    else:
        final = final.model_copy(update=extra)
    spec = ClusterKineticsSpec(
        states=(*pairs, final),
        source_round=0,
        source_observables=(),
        pair_source_classes=("near",),
        initial_populations={},
        duration_s=1,
        neb_mappings=tuple(
            NebClusterMapping(
                selection_index=0,
                magnetic_state=mode,
                initial_state_key=pair.key,
                final_state_key=final.key,
                attempt_frequency_hz=1,
                prefactor_note="synthetic",
                pair_class="near",
                representative_justification="synthetic",
            )
            for mode, pair in zip(modes, pairs, strict=True)
        ),
    )
    with pytest.raises(ValueError, match="must not contain additional species"):
        validate_source_mappings(spec, source_spec)


def test_spectrum_campaign_pair_kinetics_restart_after_failed_neb(
    pair_data, inputs, tmp_path, monkeypatch
):
    _, _, spectrum, source_spec, vacancy, interstitial = pair_data
    _, _, pseudo, neb, survey = inputs
    al = _al_config(tmp_path, pseudo)
    al.dft.qe.pw_bin.write_text("synthetic pw")
    al.dft.qe.pw_wrapper.write_text("synthetic wrapper")
    al_path = tmp_path / "al.yaml"
    al_data = al.model_dump(mode="json")
    al_data["resources"] = al.resources.model_dump(mode="json", exclude_unset=True)
    al_path.write_text(yaml.safe_dump(al_data))
    executable = tmp_path / "neb.x"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    neb = neb.model_copy(update={"neb_executable": str(executable)})
    spectrum_path = tmp_path / "spectrum.json"
    spectrum_path.write_text(
        integ.DisplacementSpectrum(channel="elastic", spectrum=spectrum).model_dump_json()
    )
    modes = ("nonmagnetic", "ferromagnetic", "antiferromagnetic")
    pairs = {
        mode: ClusterState(
            n_vacancies=1,
            n_interstitials=1,
            n_helium=0,
            n_hydrogen=0,
            environment=f"pair-{mode}",
        )
        for mode in modes
    }
    recombined = ClusterState(n_vacancies=0, n_helium=0, n_hydrogen=0, environment="recombined")
    kinetics = ClusterKineticsSpec(
        states=(vacancy, interstitial, *pairs.values(), recombined),
        source_round=0,
        source_observables=("vacancies", "interstitials"),
        pair_source_classes=("near",),
        initial_populations={},
        duration_s=1,
        neb_mappings=tuple(
            NebClusterMapping(
                selection_index=0,
                magnetic_state=mode,
                initial_state_key=pairs[mode].key,
                final_state_key=recombined.key,
                attempt_frequency_hz=1,
                prefactor_note="synthetic",
                pair_class="near",
                representative_justification="synthetic geometry",
            )
            for mode in modes
        ),
    )
    base = integ.IntegratedCascadeConfig.from_yaml(
        Path(__file__).parents[1] / "examples/radiation_damage/integrated_cascade_demo.yaml"
    )
    config = integ.IntegratedCascadeConfig.model_validate(
        {
            **base.model_dump(),
            "material": integ.MaterialSpec(element="Fe", lattice_parameter_A=2.86, n_cells=3),
            "pka": integ.PKASpec(spectrum_file=spectrum_path, temperature_K=10000),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=3, max_realizations=3, relative_ci_half_width=0.1
            ),
            "spectrum_coverage": integ.SpectrumCoverageSpec(coverage_cascades=1),
            "cascade_sources": source_spec,
            "defect_discovery": integ.DefectDiscoverySpec(
                active_learning_config_file=al_path,
                max_dft_candidates=3,
                rare_bin_quota=1,
                high_damage_quota=1,
                max_neb_preparations=9,
                neb=neb,
                magnetic_survey=survey,
                magnetic_nn_cutoff_A=2.65,
                neb_execution=neb_execution.NebExecutionSpec(
                    max_endpoint_checks=21,
                    max_neb_attempts=9,
                    mlip_fmax_eV_per_A=0.02,
                    mlip_max_steps=50,
                    qe_fmax_eV_per_A=0.05,
                    neb_timeout_sec=60,
                ),
            ),
            "cluster_kinetics": kinetics,
        }
    )
    config_path = tmp_path / "campaign.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    cascade_events = []

    def synthetic_protocol(atoms, event, **kwargs):
        cascade_events.append(event)
        final = atoms.copy()
        final.positions[0] = atoms.positions[1] + [
            0.513 + 0.001 * (len(cascade_events) - 1),
            -1.055,
            1.237,
        ]
        return SimpleNamespace(
            event=event,
            final_atoms=final,
            numerically_stable=True,
            qualification=None,
            max_force_eV_per_A=0.0,
            energy_thermostat_eV=0.0,
            runs=(
                SimpleNamespace(
                    energy_drift_eV=0.0, steps=1, dt_min_used_fs=1.0, steps_at_dt_min=0
                ),
            ),
        )

    monkeypatch.setattr(integ.cascade_study, "relax_positions", lambda atoms: 0.0)
    monkeypatch.setattr(integ.cascade_study, "run_protocol", synthetic_protocol)
    monkeypatch.setattr(
        integ.cascade_study,
        "assess_cascade_boundaries",
        lambda *args, **kwargs: SimpleNamespace(
            ok=True, findings=(), damaged_extent_A=0.0, min_cell_length_A=8.58
        ),
    )
    monkeypatch.setattr(runner, "backend_blockers", lambda names: [])
    dft_calls = _runtime(monkeypatch)
    real_dispatch = neb_execution.dispatch_neb_workflow
    endpoint_calls = _mock_calculations(monkeypatch, fail_afm=True)

    run_dir, preview = runner.run(config_path, runs_dir=tmp_path / "runs")
    assert preview.state == "partial", preview.failure_reason
    assert preview.summary["defect_discovery"]["state"] == "awaiting_approval"
    assert len(cascade_events) == 3 and not dft_calls and not endpoint_calls
    assert all(1.0 <= event.energy_eV <= 2.0 for event in cascade_events)

    _, awaiting_neb = runner.resume(
        run_dir, options=runner.RunOptions(dispatch=True, approved_by="reviewer")
    )
    assert awaiting_neb.state == "partial", awaiting_neb.failure_reason
    assert awaiting_neb.summary["defect_discovery"]["neb_execution"]["state"] == "awaiting_approval"
    assert len(cascade_events) == 3 and len(dft_calls) == 9 and not endpoint_calls

    _, failed = runner.resume(
        run_dir, options=runner.RunOptions(dispatch=True, neb_approved_by="reviewer")
    )
    assert failed.state == "partial", failed.failure_reason
    report = json.loads((run_dir / "cascade" / "report.json").read_text())
    source = report["cascade_sources"]
    assert source["pair_sources"]["near"]["cluster_source_template"]["rate_per_s"] == pytest.approx(
        20
    )
    assert [item["counts"]["near"] for item in source["pair_assignments"]] == [1, 1, 1]
    for observable in ("vacancies", "interstitials"):
        residual = source["observables"][observable]["cluster_source"]["rate_per_s"]
        total = source["observables"][observable]["source"]["rate_per_target_atom_per_s"] * 10
        assert residual + 20 == pytest.approx(total)
    scenarios = report["cluster_kinetics"]["scenarios"]
    assert scenarios["nonmagnetic"]["state"] == "complete"
    assert scenarios["ferromagnetic"]["state"] == "complete"
    assert scenarios["antiferromagnetic"]["state"] == "partial"
    assert (
        scenarios["antiferromagnetic"]["unavailable_neb_paths"][0]["reason"]
        == "endpoint_check_failed"
    )
    for mode in modes:
        assert scenarios[mode]["sources"][-1]["rate_per_s"] == pytest.approx(20)
        assert all(
            pairs[other].key not in scenarios[mode]["final_populations"]
            for other in modes
            if other != mode
        )
    for mode in modes[:2]:
        scenario = scenarios[mode]
        assert scenario["neb_evidence"][0]["forward_barrier_eV"] == pytest.approx(0.8)
        assert 0 < scenario["final_populations"][pairs[mode].key] < 20
        assert scenario["final_populations"][pairs[mode].key] + scenario["final_populations"][
            recombined.key
        ] == pytest.approx(20)
    assert scenarios["antiferromagnetic"]["final_populations"][pairs["antiferromagnetic"].key] == (
        pytest.approx(20)
    )
    assert len(cascade_events) == 3 and len(dft_calls) == 9 and len(endpoint_calls) == 15

    monkeypatch.setattr(neb_execution, "dispatch_neb_workflow", real_dispatch)
    retry_calls = _mock_calculations(monkeypatch, fail_afm=False)
    _, completed = runner.resume(
        run_dir, options=runner.RunOptions(dispatch=True, neb_approved_by="reviewer")
    )
    assert completed.state == "complete", completed.failure_reason
    resumed = json.loads((run_dir / "cascade" / "report.json").read_text())
    assert resumed["cascade_sources"] == source
    paths = resumed["defect_discovery"]["neb_execution"]["paths"]
    assert [path["status"] for path in paths] == ["converged_unqualified"] * 9
    assert all(path["reused"] for path in paths if path["magnetic_state"] != "antiferromagnetic")
    assert retry_calls == ["antiferromagnetic"] * 6
    assert len(cascade_events) == 3 and len(dft_calls) == 9
    assert all(
        scenario["state"] == "complete"
        for scenario in resumed["cluster_kinetics"]["scenarios"].values()
    )
    afm = resumed["cluster_kinetics"]["scenarios"]["antiferromagnetic"]
    assert afm["neb_evidence"][0]["forward_barrier_eV"] == pytest.approx(0.8)
    assert 0 < afm["final_populations"][pairs["antiferromagnetic"].key] < 20
    assert afm["final_populations"][pairs["antiferromagnetic"].key] + afm["final_populations"][
        recombined.key
    ] == pytest.approx(20)


@pytest.mark.parametrize(
    "source_round,insufficient,paired",
    [(0, False, False), (1, False, False), (1, True, False), (1, False, True)],
)
def test_feedback_sources_are_separate_and_selected_explicitly(
    pair_data, inputs, tmp_path, monkeypatch, source_round, insufficient, paired
):
    _, _, spectrum, original_sources, vacancy, interstitial = pair_data
    _, _, pseudo, neb, survey = inputs
    al = _al_config(tmp_path, pseudo)
    al.loop.n_iterations = 2
    al.loop.max_dft_calculations = 18
    al.dft.qe.pw_bin.write_text("synthetic pw")
    al.dft.qe.pw_wrapper.write_text("synthetic wrapper")
    promoted = tmp_path / "promoted.pt"
    promoted.write_text("synthetic promoted model")
    al_path = tmp_path / "al.yaml"
    al_data = al.model_dump(mode="json")
    al_data["resources"] = al.resources.model_dump(mode="json", exclude_unset=True)
    al_path.write_text(yaml.safe_dump(al_data))
    spectrum_path = tmp_path / "spectrum.json"
    spectrum_path.write_text(
        integ.DisplacementSpectrum(channel="elastic", spectrum=spectrum).model_dump_json()
    )
    sources = (
        original_sources
        if paired
        else CascadeSourceSpec(
            observables=("vacancies",),
            minimum_bin_realizations=5 if insufficient else 2,
            on_uncovered="error",
            spectrum_relative_sigma=0,
            cluster_sources={"vacancies": original_sources.cluster_sources["vacancies"]},
        )
    )
    modes = ("nonmagnetic", "ferromagnetic", "antiferromagnetic")
    pairs = {
        mode: ClusterState(
            n_vacancies=1, n_interstitials=1, n_helium=0, n_hydrogen=0, environment=mode
        )
        for mode in modes
    }
    recombined = ClusterState(n_vacancies=0, n_helium=0, n_hydrogen=0, environment="recombined")
    mappings = (
        tuple(
            NebClusterMapping(
                selection_index=0,
                magnetic_state=mode,
                initial_state_key=pairs[mode].key,
                final_state_key=recombined.key,
                attempt_frequency_hz=1,
                prefactor_note="synthetic",
                pair_class="near",
                representative_justification="synthetic geometry",
            )
            for mode in modes
        )
        if paired
        else ()
    )
    kinetics = ClusterKineticsSpec(
        states=(vacancy, interstitial, *pairs.values(), recombined) if paired else (vacancy,),
        source_round=source_round,
        source_observables=("vacancies", "interstitials") if paired else ("vacancies",),
        pair_source_classes=("near",) if paired else (),
        initial_populations={},
        duration_s=1,
        neb_mappings=mappings,
    )
    if paired:
        executable = tmp_path / "neb.x"
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
        neb = neb.model_copy(update={"neb_executable": str(executable)})
    base = integ.IntegratedCascadeConfig.from_yaml(
        Path(__file__).parents[1] / "examples/radiation_damage/integrated_cascade_demo.yaml"
    )
    config = integ.IntegratedCascadeConfig.model_validate(
        {
            **base.model_dump(),
            "material": integ.MaterialSpec(element="Fe", lattice_parameter_A=2.86, n_cells=3),
            "pka": integ.PKASpec(spectrum_file=spectrum_path, temperature_K=10000),
            "ensemble": integ.EnsembleSpec(
                initial_realizations=4, max_realizations=4, relative_ci_half_width=0.1
            ),
            "spectrum_coverage": integ.SpectrumCoverageSpec(coverage_cascades=1),
            "cascade_sources": sources,
            "cluster_kinetics": kinetics,
            "defect_discovery": integ.DefectDiscoverySpec(
                active_learning_config_file=al_path,
                max_dft_candidates=3,
                rare_bin_quota=1,
                high_damage_quota=1,
                max_neb_preparations=18 if paired else 1,
                neb=neb,
                magnetic_survey=survey,
                magnetic_nn_cutoff_A=2.65,
                promoted_cascade=integ.PromotedCascadeSpec(
                    native_short_range=False, short_range="none"
                ),
                neb_execution=(
                    neb_execution.NebExecutionSpec(
                        max_endpoint_checks=36,
                        max_neb_attempts=18,
                        mlip_fmax_eV_per_A=0.02,
                        mlip_max_steps=50,
                        qe_fmax_eV_per_A=0.05,
                        neb_timeout_sec=60,
                    )
                    if paired
                    else None
                ),
            ),
        }
    )
    config_path = tmp_path / "campaign.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    events = []

    def synthetic_protocol(atoms, event, **kwargs):
        events.append(event)
        index = len(events)
        final = atoms.copy()
        if insufficient or paired or index != 8:
            shift = -0.25 if paired and index == 8 else 0.0001 * index
            final.positions[0] = atoms.positions[1] + [0.513 + shift, -1.055, 1.237]
        return SimpleNamespace(
            event=event,
            final_atoms=final,
            numerically_stable=not (insufficient and index in (9, 10)),
            qualification=None,
            max_force_eV_per_A=0.0,
            energy_thermostat_eV=0.0,
            runs=(
                SimpleNamespace(
                    energy_drift_eV=0.0, steps=1, dt_min_used_fs=1.0, steps_at_dt_min=0
                ),
            ),
        )

    def promote(cfg, state, iteration, *args, **kwargs):
        if iteration == 0:
            cfg.mlip = cfg.mlip.with_checkpoint(promoted)
            state.model_promoted = True
            state.new_logdir = str(promoted)

    monkeypatch.setattr(loop, "_compare_and_promote", promote)
    monkeypatch.setattr(integ.cascade_study, "relax_positions", lambda atoms: 0.0)
    monkeypatch.setattr(integ.cascade_study, "run_protocol", synthetic_protocol)
    monkeypatch.setattr(
        integ.cascade_study,
        "assess_cascade_boundaries",
        lambda *args, **kwargs: SimpleNamespace(
            ok=True, findings=(), damaged_extent_A=0.0, min_cell_length_A=8.58
        ),
    )
    monkeypatch.setattr(runner, "backend_blockers", lambda names: [])
    dft_calls = _runtime(monkeypatch)
    endpoint_calls = _mock_calculations(monkeypatch, fail_afm=False) if paired else []
    run_dir, preview = runner.run(config_path, runs_dir=tmp_path / "runs")
    assert preview.state == "partial", preview.failure_reason
    if source_round == 1:
        assert preview.summary["cluster_kinetics"]["state"] == "partial"
        assert "has not completed" in preview.summary["cluster_kinetics"]["reason"]

    _, completed = runner.resume(
        run_dir,
        options=runner.RunOptions(
            dispatch=True,
            approved_by="reviewer",
            neb_approved_by="reviewer" if paired else None,
        ),
    )
    assert completed.state == ("partial" if insufficient else "complete"), completed.failure_reason
    report_path = run_dir / "cascade" / "report.json"
    report = json.loads(report_path.read_text())
    rounds = report["cascade_source_rounds"]
    assert [entry["round"] for entry in rounds] == [0, 1]
    assert rounds[0]["potential"]["backend"] == "emt"
    assert rounds[1]["potential"]["backend"] == "mlip"
    assert rounds[1]["potential"]["mlip_file_sha256"] == {str(promoted): sha256_file(promoted)}
    assert rounds[0]["source"]["observables"]["vacancies"]["source"][
        "rate_per_target_atom_per_s"
    ] == pytest.approx(2)
    if insufficient:
        assert rounds[1]["source"]["status"] == "unavailable"
        assert "usable cascades" in report["cluster_kinetics"]["reason"]
        assert report["cluster_kinetics"]["state"] == "partial"
    elif paired:
        initial_pair = rounds[0]["source"]["pair_sources"]["near"]["cluster_source_template"]
        feedback_pair = rounds[1]["source"]["pair_sources"]["near"]["cluster_source_template"]
        assert initial_pair["rate_per_s"] == pytest.approx(20)
        assert feedback_pair["rate_per_s"] == pytest.approx(15)
        for observable in ("vacancies", "interstitials"):
            assert rounds[1]["source"]["observables"][observable]["cluster_source"][
                "rate_per_s"
            ] == pytest.approx(5)
        for mode in modes:
            scenario = report["cluster_kinetics"]["scenarios"][mode]
            assert scenario["state"] == "complete"
            assert scenario["sources"][-1]["rate_per_s"] == pytest.approx(15)
            assert scenario["final_populations"][vacancy.key] == pytest.approx(5)
            assert scenario["final_populations"][interstitial.key] == pytest.approx(5)
            assert scenario["final_populations"][pairs[mode].key] + scenario["final_populations"][
                recombined.key
            ] == pytest.approx(15)
        assert report["cluster_kinetics"]["source_round"] == 1
        assert len(endpoint_calls) == 36
    else:
        assert rounds[1]["source"]["observables"]["vacancies"]["cluster_source"][
            "rate_per_s"
        ] == pytest.approx(15)
        assert report["cluster_kinetics"]["source_round"] == source_round
        assert (
            report["cluster_kinetics"]["source_execution_fingerprint"]
            == rounds[source_round]["execution_fingerprint"]
        )
        assert report["cluster_kinetics"]["final_populations"][vacancy.key] == pytest.approx(
            20 if source_round == 0 else 15
        )
    assert len(dft_calls) == 18
    event_count = len(events)
    _, resumed = runner.resume(
        run_dir,
        options=runner.RunOptions(dispatch=True, neb_approved_by="reviewer" if paired else None),
    )
    assert resumed.state == completed.state, resumed.failure_reason
    rebuilt = integ.run_investigation(
        config,
        run_dir / "cascade",
        dispatch=True,
        neb_approved_by="reviewer" if paired else None,
    )
    assert len(events) == event_count and len(dft_calls) == 18
    if paired:
        assert len(endpoint_calls) == 36
    assert json.loads(json.dumps(rebuilt["cascade_source_rounds"])) == rounds
    if source_round == 1 and not insufficient and not paired:
        round_path = run_dir / "cascade/defect_discovery/cascades/round-0001"
        for path, reason in (
            (round_path / "report.json", "cascade report is missing"),
            (round_path / "tasks/task-00000.json", "cascade task records are missing"),
        ):
            saved_path = path.with_suffix(".saved")
            path.rename(saved_path)
            try:
                unavailable = integ.run_investigation(config, run_dir / "cascade", dispatch=True)
                assert unavailable["cluster_kinetics"]["state"] == "partial"
                assert unavailable["cluster_kinetics"]["reason"] == reason
            finally:
                saved_path.rename(path)
        task_path = round_path / "tasks/task-00000.json"
        original = task_path.read_text()
        task = json.loads(original)
        task["execution_fingerprint"] = "changed"
        task_path.write_text(json.dumps(task))
        with pytest.raises(ValueError, match="task provenance does not match"):
            integ.run_investigation(config, run_dir / "cascade", dispatch=True)
        task = json.loads(original)
        task["numerically_stable"] = False
        task_path.write_text(json.dumps(task))
        with pytest.raises(ValueError, match="source report does not match"):
            integ.run_investigation(config, run_dir / "cascade", dispatch=True)
        task_path.write_text(original)
        promoted.write_text("changed promoted model")
        unavailable = integ.run_investigation(config, run_dir / "cascade", dispatch=True)
        assert (
            unavailable["cluster_kinetics"]["reason"]
            == "cascade model files are missing or changed"
        )
        assert unavailable["cluster_kinetics"]["state"] == "partial"
        assert len(events) == event_count and len(dft_calls) == 18


def _labelled_with_zero_rate_helium(original, helium_rate=0.0):
    displacement = original.spectra[0].model_copy(
        update={"reaction": "(n,elastic)", "product_kind": "displacement"}
    )
    helium = displacement.model_copy(
        update={
            "species": RecoilSpecies(element="He", mass_number=4),
            "reaction": "(n,a)",
            "product_kind": "emitted_light_ion",
            "rates": (helium_rate,),
        }
    )
    return original.model_copy(update={"spectra": (displacement, helium)})


def _interstitial_only_spec():
    return CascadeSourceSpec(
        observables=("vacancies", "interstitials"),
        minimum_bin_realizations=2,
        on_uncovered="error",
        spectrum_relative_sigma=0,
        cluster_sources={
            "interstitials": ClusterSourceSpec(
                state=ClusterState(
                    n_vacancies=0, n_interstitials=1, n_helium=0, n_hydrogen=0, environment="bulk"
                ),
                n_target_atoms=100,
                reservoir="cascade",
            )
        },
    )


def test_zero_rate_products_need_no_emission_offset_or_species_mapping(pair_data):
    _, records, original, _, _, _ = pair_data
    zeroed = _labelled_with_zero_rate_helium(original)
    # never sampled: no offset required, and a species-free interstitial mapping is fine
    integ.DisplacementSpectrum(channel="reaction_products", spectrum=zeroed)
    report = build_cascade_sources(
        zeroed, records, _interstitial_only_spec(), temperature_K=300, cascade_provenance="c"
    )
    assert {b["spectrum_index"] for b in report["observables"]["vacancies"]["yield_bins"]} == {0}
    live = _labelled_with_zero_rate_helium(original, helium_rate=1.0)
    with pytest.raises(ValueError, match="explicit offset"):
        integ.DisplacementSpectrum(channel="reaction_products", spectrum=live)
    with pytest.raises(UnsupportedProductSource, match="species-free"):
        build_cascade_sources(
            live, records, _interstitial_only_spec(), temperature_K=300, cascade_provenance="c"
        )


def test_write_yields_feeds_build_sources_and_checks_the_spectrum(tmp_path, pair_data):
    from matsim_agents.workflows.radiation.build_sources import (
        BuildSourcesError,
        SourceBuildConfig,
        run_build_sources,
        write_yield_tables,
    )

    _, records, original, _, vacancy, _ = pair_data
    zeroed = _labelled_with_zero_rate_helium(original)
    full = _labelled_with_zero_rate_helium(original, helium_rate=0.5)
    cascade_spectrum = tmp_path / "cascade-spectrum.json"
    cascade_spectrum.write_text(
        integ.DisplacementSpectrum(channel="reaction_products", spectrum=zeroed).model_dump_json()
    )
    sources = build_cascade_sources(
        zeroed, records, _interstitial_only_spec(), temperature_K=300, cascade_provenance="c"
    )
    report = {
        "execution_fingerprint": "f",
        "pka_source": {
            "type": "spectrum",
            "sha256": sha256_file(cascade_spectrum),
            "channel": "reaction_products",
        },
        "cascade_sources": sources,
    }
    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps(report))
    yields = write_yield_tables(report_file, cascade_spectrum, tmp_path / "y.json", ["vacancies"])
    doc = json.loads(yields.read_text())
    assert [t["defect_class"] for t in doc["tables"]] == ["vacancies"]
    assert doc["tables"][0]["temperature_K"] == 300

    spectrum_file = tmp_path / "full.json"
    spectrum_file.write_text(full.model_dump_json())
    helium = ClusterState(n_vacancies=0, n_helium=1, n_hydrogen=0, environment="bulk")
    config_file = tmp_path / "config.json"
    config_file.write_text(
        SourceBuildConfig(
            on_uncovered="error",
            host_daughters="error",
            spectrum_relative_sigma=0.0,
            defect_sources={
                "vacancies": ClusterSourceSpec(state=vacancy, n_target_atoms=10, reservoir="r")
            },
            species_interstitial_sources={
                "He": ClusterSourceSpec(state=helium, n_target_atoms=10, reservoir="r")
            },
        ).model_dump_json()
    )
    out = json.loads(
        run_build_sources(spectrum_file, yields, config_file, tmp_path / "o.json").read_text()
    )
    mean = sources["observables"]["vacancies"]["yield_bins"][0]["estimate"]["mean"]
    assert out["defect_sources"]["vacancies"]["rate_per_target_atom_per_s"] == pytest.approx(
        2.0 * mean
    )
    assert out["species_rates_per_target_atom_per_s"] == {"He": 0.5}

    other = tmp_path / "other.json"
    displaced = full.spectra[0].model_copy(update={"rates": (3.0,)})
    other.write_text(
        full.model_copy(update={"spectra": (displaced, full.spectra[1])}).model_dump_json()
    )
    with pytest.raises(BuildSourcesError, match="computed on spectrum"):
        run_build_sources(other, yields, config_file, tmp_path / "o2.json")
    with pytest.raises(BuildSourcesError, match="not the spectrum the cascades sampled"):
        write_yield_tables(report_file, spectrum_file, tmp_path / "y2.json")
    with pytest.raises(BuildSourcesError, match="cannot be mapped"):
        write_yield_tables(report_file, cascade_spectrum, tmp_path / "y3.json", ["clusters"])
    report["pka_source"]["channel"] = "elastic"
    report_file.write_text(json.dumps(report))
    with pytest.raises(BuildSourcesError, match="reaction_products"):
        write_yield_tables(report_file, cascade_spectrum, tmp_path / "y4.json")


def test_write_yields_keeps_only_mappable_observables_and_yield_entry_bins(tmp_path, pair_data):
    import copy

    from matsim_agents.workflows.radiation.build_sources import (
        BuildSourcesError,
        load_yields,
        write_yield_tables,
    )

    _, records, original, _, _, _ = pair_data
    zeroed = _labelled_with_zero_rate_helium(original)
    cascade_spectrum = tmp_path / "cascade-spectrum.json"
    cascade_spectrum.write_text(
        integ.DisplacementSpectrum(channel="reaction_products", spectrum=zeroed).model_dump_json()
    )
    sources = build_cascade_sources(
        zeroed, records, _interstitial_only_spec(), temperature_K=300, cascade_provenance="c"
    )
    # as if the cascades had sampled the emitted helium (entry 1) and counted Frenkel pairs
    vac = sources["observables"]["vacancies"]
    helium_bin = {**copy.deepcopy(vac["yield_bins"][0]), "spectrum_index": 1}
    vac["yield_bins"].append(helium_bin)
    sources["observables"]["frenkel_pairs"] = copy.deepcopy(vac)
    report = {
        "execution_fingerprint": "f",
        "pka_source": {
            "type": "spectrum",
            "sha256": sha256_file(cascade_spectrum),
            "channel": "reaction_products",
        },
        "cascade_sources": sources,
    }
    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps(report))

    out = write_yield_tables(report_file, cascade_spectrum, tmp_path / "y.json")
    doc = json.loads(out.read_text())
    assert "frenkel_pairs" not in {t["defect_class"] for t in doc["tables"]}
    assert doc["bins_not_routed_to_yields"]["vacancies"] == 1
    tables, _ = load_yields(out)
    vacancies = next(t for t in tables if t.defect_class == "vacancies")
    assert {b.spectrum_index for b in vacancies.bins} == {0}

    with pytest.raises(BuildSourcesError, match="cannot be mapped"):
        write_yield_tables(report_file, cascade_spectrum, tmp_path / "y2.json", ["frenkel_pairs"])
    vac["yield_bins"] = [helium_bin]
    report_file.write_text(json.dumps(report))
    with pytest.raises(BuildSourcesError, match="no yield bins"):
        write_yield_tables(report_file, cascade_spectrum, tmp_path / "y3.json", ["vacancies"])
