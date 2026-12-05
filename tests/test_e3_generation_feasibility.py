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

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.e3 import production, structure_generation
from benchmarks.e3.feasibility import (
    InvalidActionError,
    ScientificCapacityError,
    executable_catalog,
    validate_allocations,
)

FAILURES = json.loads((Path(__file__).parent / "fixtures/e3_generation_failures.json").read_text())


@pytest.mark.parametrize("material", list(FAILURES))
def test_original_failed_counts_are_rejected_before_gpu_dispatch(material):
    original = {**FAILURES[material], "material": material}
    action_space = production._action_space(material)
    available, unavailable = executable_catalog(action_space, [])
    if material == "nb_ta_o":
        assert any(
            row["action_id"] == original["action_id"]
            and "no installed AFLOW prototypes" in row["reason"]
            for row in unavailable
        )
    with pytest.raises((ScientificCapacityError, InvalidActionError)):
        validate_allocations(
            [{"action_id": original["action_id"], "count": original["count"]}],
            available,
            original["count"],
            {},
        )
    proposal = json.dumps(
        {
            "allocations": [{"action_id": original["action_id"], "count": original["count"]}],
            "cited_evidence_ids": ["campaign-design"],
            "rationale": "original failed allocation",
        }
    )
    with pytest.raises((ScientificCapacityError, InvalidActionError)):
        production._llm_allocation(
            SimpleNamespace(invoke=lambda _: SimpleNamespace(content=proposal)),
            material,
            action_space,
            [],
            original["count"],
            {},
        )


def test_lifepo4_aliases_share_joint_capacity_in_prompt_and_validator(tmp_path):
    actions = production._action_space("lifepo4")
    pristine = [
        action for action in actions if action["family"] == "olivine" and action["size_tier"] == 4
    ]
    proposal = {
        "allocations": [{"action_id": action["action_id"], "count": 1} for action in pristine],
        "cited_evidence_ids": ["campaign-design"],
        "rationale": "alias over-allocation",
    }

    def invoke(prompt):
        assert "sum counts across ALL action_ids" in prompt
        assert all(action["action_id"] in prompt for action in pristine)
        return SimpleNamespace(content=json.dumps(proposal))

    evidence_path = tmp_path / "proposal.json"
    with pytest.raises(ScientificCapacityError, match="shared group"):
        production._llm_allocation(
            SimpleNamespace(invoke=invoke),
            "lifepo4",
            actions,
            [],
            len(pristine),
            {},
            evidence_path=evidence_path,
            context={"round": 1, "seed": 20261113},
        )
    saved = json.loads(evidence_path.read_text())
    assert saved["raw_response"] == json.dumps(proposal)
    assert saved["parsed_allocations"] == proposal["allocations"]
    assert saved["capacity_validation"]["valid"] is False
    assert saved["accepted_final_allocation"] is None
    assert len(saved["rejected_actions"]) == len(pristine)
    assert saved["round"] == 1
    with pytest.raises(RuntimeError, match="refusing to repeat"):
        production._llm_allocation(
            SimpleNamespace(invoke=lambda _: pytest.fail("must not call again")),
            "lifepo4",
            actions,
            [],
            len(pristine),
            {},
            evidence_path=evidence_path,
        )


@pytest.mark.parametrize(
    "response",
    ["not JSON", '{"allocations":7}', '{"allocations":7,"rationale":"x","cited_evidence_ids":[]}'],
)
def test_unparseable_raw_llm_proposals_are_retained(tmp_path, response):
    path = tmp_path / "proposal.json"
    with pytest.raises((ValueError, TypeError)):
        production._llm_allocation(
            SimpleNamespace(invoke=lambda _: SimpleNamespace(content=response)),
            "lifepo4",
            production._action_space("lifepo4"),
            [],
            1,
            {},
            evidence_path=path,
        )
    saved = json.loads(path.read_text())
    assert saved["raw_response"] == response
    assert saved["status"] == "rejected"


@pytest.mark.parametrize("material,expected", [("zn_formate_mof", 1)])
def test_original_seeded_exhaustion_preserves_partial_structures_and_diagnostics(
    tmp_path,
    material,
    expected,
):
    action = {**FAILURES[material], "material": material}
    with pytest.raises(structure_generation.GenerationExhausted) as caught:
        structure_generation.generate_structures(material, action, tmp_path)
    error = caught.value
    assert len(error.records) == expected
    assert all(Path(row["structure_path"]).is_file() for row in error.records)
    assert error.diagnostics["requested"] == 3
    assert error.diagnostics["generation_attempts"] == 90
    assert error.diagnostics["accepted_unique"] == expected
    assert error.diagnostics["rejection_reasons"]["symmetry_equivalent"] == 90 - expected
    assert error.diagnostics["geometry_rejections"] == {}
    assert json.loads((tmp_path / "generation-diagnostics.json").read_text()) == error.diagnostics


def test_aflow_availability_retains_actual_low_and_high_symmetry_prototypes():
    available, unavailable = executable_catalog(production._action_space("nb_ta_o"), [])
    pentoxide = [
        row
        for row in available
        if row["formula"] == "Nb2O5"
        and row["size_tier"] == 2
        and row["generator"] == "aflow_prototype"
    ]
    groups = {
        prototype["space_group"]
        for row in pentoxide
        for prototype in row["feasibility"]["available_prototypes"]
    }
    assert groups == {12, 15, 166, 194}
    assert all(row["space_group_family"] != "orthorhombic-sg16-74" for row in pentoxide)
    assert unavailable


def test_preflight_refuses_missing_and_empty_gpu_workloads(tmp_path):
    with pytest.raises(RuntimeError, match="CPU generation preflight"):
        production._preflight_receipt(tmp_path, tmp_path / "manifest.json")


def test_insufficient_shared_capacity_fails_before_llm_acquisition():
    actions = [
        row
        for row in production._action_space("lifepo4")
        if row["family"] == "olivine" and row["size_tier"] == 4
    ]
    with pytest.raises(ScientificCapacityError, match="cannot satisfy the round target"):
        production._llm_allocation(
            SimpleNamespace(invoke=lambda _: pytest.fail("insufficient capacity before inference")),
            "lifepo4",
            actions,
            [],
            2,
            {},
        )


def test_generation_infrastructure_failure_is_not_capacity_exhaustion(tmp_path, monkeypatch):
    manifest = production.build_campaign_manifest()
    spec = next(row for row in manifest["rounds"] if row["material"] == "lifepo4")
    spec = {
        **spec,
        "main_target": 1,
        "minimum_main_count_by_tier": {"4": 1},
    }
    available, _ = executable_catalog(manifest["action_spaces"]["lifepo4"], [])
    action = next(row for row in available if row["size_tier"] == 4)
    proposal = {
        "allocations": [{"action_id": action["action_id"], "count": 1}],
        "cited_evidence_ids": ["campaign-design"],
        "rationale": "sample the required tier",
        "scientific_hypotheses": [
            {
                "id": "h1",
                "claim": "The olivine family is sampled",
                "prediction": "MACE relaxes the sampled structure",
                "status": "proposed",
                "reason": "Not yet evaluated",
                "evidence_ids": ["campaign-design"],
            }
        ],
    }
    chat = SimpleNamespace(invoke=lambda _: SimpleNamespace(content=json.dumps(proposal)))

    def fail(*args, **kwargs):
        raise OSError("test unavailable filesystem")

    monkeypatch.setattr(structure_generation, "generate_structures", fail)
    with pytest.raises(OSError, match="unavailable filesystem"):
        production._materialize_round(manifest, spec, tmp_path, [], chat)
    diagnostics = list(tmp_path.glob("**/acquisition/failure-*.json"))
    assert len(diagnostics) == 1
    assert json.loads(diagnostics[0].read_text())["category"] == "infrastructure_failure"
    assert not list(tmp_path.glob("**/acquisition/attempt-*"))


@pytest.mark.parametrize("tier,capacity", [(4, 2), (8, 4), (16, 8), (32, 16)])
def test_antisite_capacity_matches_parent_symmetry_orbits(tier, capacity):
    available, _ = executable_catalog(production._action_space("lifepo4"), [])
    antisites = [
        row["feasibility"]
        for row in available
        if row["family"] == "antisite_pair" and row["size_tier"] == tier
    ]
    assert {row["maximum_distinct_configurations"] for row in antisites} == {capacity}
    assert len({row["capacity_group"] for row in antisites}) == 1


def test_strained_olivine_nonaffine_variants_are_bounded_and_distinct(tmp_path):
    import numpy as np
    from ase.io import read

    action = next(
        row
        for row in production._action_space("lifepo4")
        if row["family"] == "olivine_strain" and row["size_tier"] == 4
    )
    records = structure_generation.generate_structures(
        "lifepo4",
        {**action, "random_seed": 20261113, "count": 3},
        tmp_path,
    )
    assert len(records) == 3
    base, _ = structure_generation._olivine(
        "LiFePO4",
        4,
        "olivine",
        None,
        None,
        np.random.default_rng(0),
    )
    for record in records:
        atoms = read(record["structure_path"])
        affine_parent = base.get_scaled_positions(wrap=False) @ atoms.cell.array
        displacements = np.linalg.norm(atoms.positions - affine_parent, axis=1)
        assert displacements.max() <= 0.040001
        assert atoms.get_chemical_symbols() == base.get_chemical_symbols()
        assert record["generation"]["operation"]["maximum_local_displacement_angstrom"] == 0.04
        assert record["generation"]["generator_version"] == "3"
        assert not structure_generation.structures_symmetry_equivalent(atoms, base)


@pytest.mark.parametrize(
    "action_id,seed,count",
    [("25c1bb34540489d1", 3180278999, 3), ("a039846d4a2a0b50", 2606930876, 4)],
)
def test_seeded_collective_reconstructions_are_distinct_and_bounded(
    tmp_path,
    action_id,
    seed,
    count,
):
    import numpy as np
    from ase.io import read

    action = next(
        row for row in production._action_space("phosphorene") if row["action_id"] == action_id
    )
    base, _ = structure_generation._phosphorene(
        "P",
        action["size_tier"],
        action["family"],
        None,
        None,
        np.random.default_rng(0),
    )
    records = structure_generation.generate_structures(
        "phosphorene",
        {**action, "random_seed": seed, "count": count},
        tmp_path,
    )
    assert len(records) == count
    for record in records:
        atoms = read(record["structure_path"])
        displacement = atoms.positions - base.positions
        assert np.linalg.norm(displacement, axis=1).max() <= 0.080001
        np.testing.assert_allclose(displacement[:, 2], 0, atol=1e-8)
        np.testing.assert_allclose(displacement.mean(axis=0), 0, atol=1e-8)
        np.testing.assert_allclose(atoms.cell.array[2], base.cell.array[2])
        assert atoms.get_chemical_symbols() == base.get_chemical_symbols()


def test_recovery_proton_variants_keep_connectivity_bond_lengths_and_rotation_bound(tmp_path):
    import numpy as np
    from ase.io import read

    action = next(
        row
        for row in production._action_space("zn_formate_mof")
        if row["action_id"] == "3b4091f2627b3b49"
    )
    base, _ = structure_generation._mof(
        action["formula"],
        24,
        "cod_parent",
        None,
        None,
        np.random.default_rng(0),
    )
    records = structure_generation.generate_structures(
        "zn_formate_mof",
        {**action, "random_seed": 2096500330, "count": 4},
        tmp_path,
    )
    assert len(records) == 4
    for record in records:
        atoms = read(record["structure_path"])
        operation = record["generation"]["operation"]
        assert len(operation["hydrogen_sites"]) == 48
        for hydrogen, carbon in zip(
            operation["hydrogen_sites"],
            operation["carbon_sites"],
            strict=True,
        ):
            before = base.get_distance(carbon, hydrogen, mic=True, vector=True)
            after = atoms.get_distance(carbon, hydrogen, mic=True, vector=True)
            np.testing.assert_allclose(np.linalg.norm(after), np.linalg.norm(before), atol=1e-7)
            angle = np.degrees(
                np.arccos(
                    np.clip(
                        np.dot(before, after) / np.linalg.norm(before) / np.linalg.norm(after),
                        -1,
                        1,
                    )
                )
            )
            assert angle <= 15.00001
        assert structure_generation._mof_connectivity_signature(
            atoms
        ) == structure_generation._mof_connectivity_signature(base)


def test_actual_seeded_pyxtal_recovery_action_accepts_modern_rng(tmp_path):
    pytest.importorskip("pyxtal")
    action = next(
        row for row in production._action_space("nb_ta_o") if row["action_id"] == "3a5dea2fa58a17de"
    )
    records = structure_generation.generate_structures(
        "nb_ta_o",
        {**action, "random_seed": 2867809719, "count": 3},
        tmp_path,
    )
    assert len(records) == 3
    assert all(16 <= record["generation"]["operation"]["space_group"] <= 74 for record in records)


def test_seeded_generation_rejects_prior_round_duplicates_inside_attempt_budget(tmp_path):
    from ase.io import read

    action = next(
        row
        for row in production._action_space("lifepo4")
        if row["family"] == "olivine_strain" and row["size_tier"] == 4
    )
    action = {**action, "random_seed": 20261113, "count": 1}
    original = structure_generation.generate_structures("lifepo4", action, tmp_path / "first")
    prior = read(original[0]["structure_path"])
    replacement = structure_generation.generate_structures(
        "lifepo4",
        action,
        tmp_path / "next",
        excluded_structures=[prior],
    )
    assert len(replacement) == 1
    assert not structure_generation.structures_symmetry_equivalent(
        read(replacement[0]["structure_path"]),
        prior,
    )
    diagnostics = json.loads((tmp_path / "next/generation-diagnostics.json").read_text())
    assert diagnostics["rejection_reasons"]["prior_symmetry_equivalent"] >= 1
    assert diagnostics["generation_attempts"] <= 40


@pytest.mark.parametrize("variant", ["identical", "translated", "reordered", "basis", "distorted"])
def test_uncached_niggli_matching_preserves_frozen_equivalence(variant, monkeypatch):
    import numpy as np
    from pymatgen.io.ase import AseAtomsAdaptor

    parent, _ = structure_generation._mof(
        "ZnC2H2O4",
        24,
        "cod_parent",
        None,
        None,
        np.random.default_rng(0),
    )
    other = parent.copy()
    if variant == "translated":
        other.positions += other.cell.array[0] * 0.317
        other.wrap()
    elif variant == "reordered":
        other = other[list(reversed(range(len(other))))]
    elif variant == "basis":
        other.set_cell(other.cell.array[[1, 0, 2]], scale_atoms=False)
    elif variant == "distorted":
        other, _ = structure_generation._mof(
            "ZnC2H2O4",
            24,
            "bounded_perturbation",
            0.005,
            None,
            np.random.default_rng(20261113),
            operation_label="proton_orientation",
        )
    matcher = structure_generation.make_structure_matcher()
    expected = matcher.fit(
        AseAtomsAdaptor.get_structure(parent),
        AseAtomsAdaptor.get_structure(other),
    )

    def reject_cached_preprocessing(*args, **kwargs):
        pytest.fail("composition-keyed reduction cache must not be used")

    monkeypatch.setattr(matcher, "_get_reduced_structure", reject_cached_preprocessing)
    assert structure_generation.structures_symmetry_equivalent(parent, other, matcher) == expected


@pytest.mark.parametrize("entrypoint", ["prepare", "replicate"])
def test_generation_exhaustion_records_llm_ingestible_outcome_without_dispatch(
    tmp_path,
    monkeypatch,
    entrypoint,
):
    manifest_path = tmp_path / "manifest.json"
    manifest = production.build_campaign_manifest()
    production._atomic_json(manifest_path, manifest)
    stream = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113"
    round_dir = stream / "round-03"
    for index in (1, 2):
        production._atomic_json(
            stream / f"round-{index:02d}/round-summary.json",
            {
                "status": "complete",
                "task_count": 64,
            },
        )
    action = next(
        row
        for row in production._action_space("phosphorene")
        if row["action_id"] == "2547ea956193a3e8"
    )
    available, _ = executable_catalog([action], [])
    action = available[0]
    partial = [{"action": action}, {"action": action}]
    diagnostic = {
        "action": action,
        "requested": 6,
        "accepted_unique": 2,
        "generation_attempts": 180,
        "rejection_reasons": {"prior_symmetry_equivalent": 143, "symmetry_equivalent": 35},
    }

    def exhaust(*args, **kwargs):
        production._atomic_json(round_dir / "round-manifest.json", {"main_target": 64})
        production._atomic_json(round_dir / "acquisition/catalog.json", {"available": available})
        production._atomic_json(round_dir / "acquisition/shortfall-action.json", diagnostic)
        production._write_jsonl(round_dir / "acquisition/partial-candidates.jsonl", partial)
        raise production.AcquisitionExhausted("seeded batch accepted 2/6")

    monkeypatch.setattr(production, "_materialize_round", exhaust)
    monkeypatch.setattr(production, "_chat_model", lambda: object())
    assessments = []
    monkeypatch.setattr(
        production,
        "_round_hypothesis_assessment",
        lambda stream, material, seed, index, chat, **kwargs: assessments.append(
            (index, kwargs.get("outcome", "completed"), kwargs.get("additional_history"))
        ),
    )
    monkeypatch.setattr(production, "_verified_checkpoint_sha256", lambda: "verified")
    monkeypatch.setattr(
        production,
        "_execute_round_tasks",
        lambda *args, **kwargs: pytest.fail("no GPU dispatch on generation exhaustion"),
    )
    if entrypoint == "prepare":
        outcome = production.prepare_round(manifest_path, tmp_path, "phosphorene", 3)
    else:
        production._atomic_json(
            stream / "execution-policy.json",
            {
                "campaign_id": manifest["campaign_id"],
                "manifest_sha256": production._sha256_file(manifest_path),
                "hard_optimization_seconds": 300,
                "round_seconds": 1800,
                "workers": 64,
            },
        )
        outcome = production.run_replicate(
            manifest_path,
            tmp_path,
            "phosphorene",
            "llm_guided_adaptation",
            20261113,
            hard_optimization_seconds=300,
            round_index=3,
        )
    assert outcome["status"] == "stopped_generation_exhausted"
    assert outcome["round_complete"] is False
    assert outcome["new_optimization_evidence"] is False
    assert all(row[1] == "completed" for row in assessments)
    production.assess_generation_stop(tmp_path, "phosphorene", 3)
    assert assessments[-1] == (3, "stopped_generation_exhausted", [outcome])
    assert outcome["optimizations_attempted"] == 0
    assert outcome["requested"] == 64 and outcome["accepted_unique"] == 2
    assert outcome["shortfalls"] == [diagnostic]
    assert set(outcome["remaining_capacity_by_group"].values()) == {0}
    compact = production._compact_history([outcome])[0]
    assert compact["shortfalls"] == [diagnostic]
    assert not (round_dir / "round-summary.json").exists()
    assert not (round_dir / "generation-preflight.json").exists()
    assert len(production._read_tasks(round_dir / "acquisition/partial-candidates.jsonl")) == 2


@pytest.mark.parametrize(
    "error", [OSError("filesystem failed"), InvalidActionError("invalid action")]
)
def test_preparation_does_not_disguise_infrastructure_or_invalid_requests(
    tmp_path,
    monkeypatch,
    error,
):
    manifest_path = tmp_path / "manifest.json"
    production._atomic_json(manifest_path, production.build_campaign_manifest())
    stream = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113"
    for index in (1, 2):
        production._atomic_json(
            stream / f"round-{index:02d}/round-summary.json",
            {
                "status": "complete",
                "task_count": 64,
            },
        )
    monkeypatch.setattr(production, "_chat_model", lambda: object())
    monkeypatch.setattr(production, "_round_hypothesis_assessment", lambda *args, **kwargs: None)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(production, "_materialize_round", fail)
    with pytest.raises(type(error), match=str(error)):
        production.prepare_round(manifest_path, tmp_path, "phosphorene", 3)
    assert not list(tmp_path.glob("**/outcome.json"))


def test_prepare_cli_exhaustion_blocks_submission_without_traceback(tmp_path, monkeypatch, capsys):
    outcome = {"status": "stopped_generation_exhausted", "round_complete": False}
    round_dir = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113/round-01"

    def supervise(*args, **kwargs):
        production._atomic_json(round_dir / "acquisition/outcome.json", outcome)

    monkeypatch.setattr(production, "_run_supervised_round", supervise)
    monkeypatch.setattr(production, "record_missing_assessments", lambda *args: None)
    stops = []
    monkeypatch.setattr(production, "assess_generation_stop", lambda *args: stops.append(args))
    monkeypatch.setattr(
        production,
        "_preflight_receipt",
        lambda *args: pytest.fail("no successful receipt"),
    )
    assert (
        production.main(
            [
                "prepare",
                "--manifest",
                str(tmp_path / "manifest.json"),
                "--output-root",
                str(tmp_path),
                "--material",
                "phosphorene",
            ]
        )
        == 3
    )
    assert json.loads(capsys.readouterr().out) == outcome
    assert stops == [(tmp_path, "phosphorene", 1)]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (subprocess.TimeoutExpired(["prepare-round"], 1), "round_time_limit"),
        (subprocess.CalledProcessError(1, ["prepare-round"]), "round_failed"),
    ],
)
def test_prepare_cli_supervisor_failure_records_stopped_round(tmp_path, monkeypatch, error, reason):
    manifest_path = tmp_path / "manifest.json"
    production._atomic_json(manifest_path, {"campaign_id": "campaign"})

    def supervise(*args, **kwargs):
        raise error

    stopped = []
    monkeypatch.setattr(production, "_run_supervised_round", supervise)
    monkeypatch.setattr(production, "record_missing_assessments", lambda *args: None)
    monkeypatch.setattr(
        production,
        "_record_stopped_round",
        lambda stream, material, seed, index, outcome, summary: stopped.append(
            (stream, index, outcome, summary["rounds_completed"])
        ),
    )
    with pytest.raises(type(error)):
        production.main(
            [
                "prepare",
                "--manifest",
                str(manifest_path),
                "--output-root",
                str(tmp_path),
                "--material",
                "phosphorene",
                "--round-index",
                "2",
            ]
        )
    stream = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113"
    assert stopped == [(stream, 2, reason, 1)]


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(production.LOCK_BUSY_EXIT, ["prepare-round"]),
        production.LockTimeoutError("execution-time.lock is held"),
    ],
)
def test_prepare_cli_lock_contention_publishes_no_stop(tmp_path, monkeypatch, error):
    production._atomic_json(tmp_path / "manifest.json", {"campaign_id": "campaign"})

    def supervise(*args, **kwargs):
        raise error

    monkeypatch.setattr(production, "_run_supervised_round", supervise)
    monkeypatch.setattr(production, "record_missing_assessments", lambda *args: None)
    monkeypatch.setattr(
        production,
        "_record_stopped_round",
        lambda *args: pytest.fail("lock contention is not a round failure"),
    )
    with pytest.raises(type(error)):
        production.main(
            [
                "prepare",
                "--manifest",
                str(tmp_path / "manifest.json"),
                "--output-root",
                str(tmp_path),
                "--material",
                "phosphorene",
            ]
        )
    assert not list(tmp_path.rglob("campaign-summary.json"))


def test_stop_artifacts_wait_for_stream_ownership(tmp_path, monkeypatch):
    stream = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113"
    monkeypatch.setattr(production, "_chat_model", lambda: pytest.fail("no LLM call"))
    with (
        production.exclusive_lock(stream / ".run.lock", timeout=0),
        pytest.raises(production.LockTimeoutError),
    ):
        production._record_stopped_round(
            stream, "phosphorene", 20261113, 1, "round_failed", {"status": "incomplete"}
        )
    assert not (stream / "campaign-summary.json").exists()


def test_assessed_stop_is_not_republished(tmp_path, monkeypatch):
    stream = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113"
    production._atomic_json(stream / "round-01/hypothesis-assessment-round_time_limit.json", {})
    production._atomic_json(stream / "campaign-summary.json", {"status": "time_limit"})
    monkeypatch.setattr(production, "_chat_model", lambda: pytest.fail("no LLM call"))
    production._record_stopped_round(
        stream, "phosphorene", 20261113, 1, "round_failed", {"status": "incomplete"}
    )
    assert json.loads((stream / "campaign-summary.json").read_text()) == {"status": "time_limit"}


def test_stop_summary_survives_assessment_failure(tmp_path, monkeypatch):
    stream = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113"

    def unavailable():
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(production, "_chat_model", unavailable)
    summary = {
        "material": "phosphorene",
        "status": "incomplete",
        "rounds_completed": 0,
        "rounds_requested": production.ROUNDS_PER_MATERIAL,
    }
    with pytest.raises(RuntimeError, match="model unavailable"):
        production._record_stopped_round(
            stream, "phosphorene", 20261113, 1, "round_failed", summary
        )
    assert json.loads((stream / "campaign-summary.json").read_text())["status"] == "incomplete"
    assert not (stream / ".run.lock").exists()


def test_dispatch_rechecks_assessed_stop_under_stream_lock(tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(production.build_campaign_manifest()))
    round_dir = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113/round-01"
    production._atomic_json(round_dir / "hypothesis-assessment-round_time_limit.json", {})
    monkeypatch.setattr(production, "_chat_model", lambda: pytest.fail("no LLM call"))
    with pytest.raises(RuntimeError, match="already assessed"):
        production.prepare_round(manifest_path, tmp_path, "phosphorene", 1)
    with pytest.raises(RuntimeError, match="already assessed"):
        production._run_replicate(
            manifest_path,
            tmp_path,
            "phosphorene",
            "llm_guided_adaptation",
            production.BOUNDED_SEED,
            round_index=1,
            round_deadline=time.monotonic() + 60,
            round_attempt_id=None,
        )


@pytest.mark.parametrize(
    "error",
    [
        production.LockTimeoutError("held"),
        subprocess.CalledProcessError(production.LOCK_BUSY_EXIT, ["child"]),
    ],
)
def test_cli_preserves_busy_exit(monkeypatch, error):
    def busy(argv):
        raise error

    monkeypatch.setattr(production, "main", busy)
    assert production._cli([]) == production.LOCK_BUSY_EXIT


def test_cli_reraises_other_child_failures(monkeypatch):
    def failed(argv):
        raise subprocess.CalledProcessError(1, ["child"])

    monkeypatch.setattr(production, "main", failed)
    with pytest.raises(subprocess.CalledProcessError):
        production._cli([])


def test_prepare_cli_refuses_round_with_assessed_stop(tmp_path, monkeypatch):
    round_dir = tmp_path / "phosphorene/llm_guided_adaptation/seed-20261113/round-01"
    production._atomic_json(round_dir / "hypothesis-assessment-round_failed.json", {})
    monkeypatch.setattr(
        production, "_run_supervised_round", lambda *args, **kwargs: pytest.fail("dispatched")
    )
    with pytest.raises(RuntimeError, match="already assessed"):
        production.main(
            [
                "prepare",
                "--manifest",
                str(tmp_path / "manifest.json"),
                "--output-root",
                str(tmp_path),
                "--material",
                "phosphorene",
            ]
        )


def test_internal_prepare_reports_scientific_stop_to_supervisor(tmp_path, monkeypatch, capsys):
    outcome = {"status": "stopped_generation_exhausted", "round_complete": False}
    monkeypatch.setattr(production, "prepare_round", lambda *args: outcome)
    assert (
        production.main(
            [
                "prepare-round",
                "--manifest",
                str(tmp_path / "manifest.json"),
                "--output-root",
                str(tmp_path),
                "--material",
                "phosphorene",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == outcome
