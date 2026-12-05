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

"""Characterization contracts, deterministic recipes, and stability-fidelity guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import write
from pydantic import ValidationError
from synthetic_upf import write_synthetic_upf

from matsim_agents.backends.dft.qe_relax import QESettings
from matsim_agents.core.contracts import (
    CharacterizationReport,
    CharacterizationStatus,
    EvidenceLevel,
    ObservableRequirement,
)
from matsim_agents.execution.ledger import EvidenceLedger, EvidenceOutcome, hashes_of
from matsim_agents.science.thermodynamics.stability import ReferenceEnergySet, ReferencePhaseEntry
from matsim_agents.workflows.characterization import (
    CharacterizationContract,
    outstanding_steps,
    plan_recipe,
    run_characterization,
)
from matsim_agents.workflows.relaxation import (
    RelaxationMode,
    RelaxationStageResult,
    ScientificRelaxationResult,
)

pytest.importorskip("pymatgen")
SIGNATURE = "qe-pbe-test"


def _structure(path: Path, symbols: str, shift: float = 0.0) -> Path:
    atoms = Atoms(symbols)
    atoms.positions = [[i * 2.0 + shift, 0, 0] for i in range(len(atoms))]
    atoms.cell = [8, 8, 8]
    atoms.pbc = True
    write(path, atoms)
    return path


class FakeRelax:
    """Stands in for run_relaxation: energies per structure, and optional failures."""

    def __init__(
        self,
        energies,
        *,
        unconverged=(),
        broken=(),
        silent=(),
        scf_failed=(),
        killed=None,
        level=None,
        step_limited=(),
    ):
        self.energies = energies
        self.level = level
        self.step_limited = set(step_limited)
        self.structures = []
        self.killed = killed or {}
        self.silent = set(silent)
        self.scf_failed = set(scf_failed)
        self.unconverged = set(unconverged)
        self.broken = set(broken)
        self.calls = []
        self.geometries = []

    def __call__(self, cfg):
        name = Path(cfg.structure_path).name
        self.calls.append((name, cfg.mode))
        self.structures.append(cfg.structure_path)
        self.geometries.append(cfg.geometry)
        if name in self.broken:
            raise FileNotFoundError("pw.x not found")
        out = Path(cfg.output_root)
        out.mkdir(parents=True, exist_ok=True)
        optimized = out / f"relaxed-{name}"
        optimized.write_text(Path(cfg.structure_path).read_text())
        dft = cfg.mode == RelaxationMode.DFT
        limited = name in self.step_limited
        converged = name not in self.unconverged and not limited
        level = (
            (EvidenceLevel.CONVERGED_DFT if converged else EvidenceLevel.LOW_FIDELITY_DFT)
            if dft
            else EvidenceLevel.MLIP_RELAXATION
        )
        level = self.level or level
        stage = RelaxationStageResult(
            stage="dft" if dft else "mlip",
            backend="qe" if dft else "uma",
            evidence_level=level,
            input_structure_path=cfg.structure_path,
            optimized_structure_path=str(optimized),
            energy_eV=None if name in self.silent else self.energies[name],
            max_force_eV_per_A=None if name in self.silent else (0.001 if converged else 0.5),
            steps=cfg.max_steps if limited else 10,
            converged=converged,
            scf_converged=False if name in self.scf_failed else None,
            return_code=self.killed.get(name, 0 if dft else None),
        )
        return ScientificRelaxationResult(
            run_id=f"run-{name}",
            run_directory=str(out),
            mode=cfg.mode,
            status="complete" if converged else "partial",
            stages=[stage],
        )


@pytest.fixture
def system(tmp_path):
    a = _structure(tmp_path / "NbO2-a.extxyz", "NbOO")
    b = _structure(tmp_path / "NbO2-b.extxyz", "NbOO", shift=0.3)
    references = ReferenceEnergySet(
        identifier="nb-o",
        method_signature=SIGNATURE,
        elemental_energies_eV_per_atom={"Nb": -10.0, "O": -5.0},
        phase_entries=[
            ReferencePhaseEntry(
                phase_id="NbO-reference",
                formula="NbO",
                formation_energy_eV_per_atom=-0.5,
                method_signature=SIGNATURE,
                backend="qe",
            )
        ],
    )
    path = tmp_path / "references.json"
    path.write_text(references.model_dump_json())
    return tmp_path, [a, b], path


MLIP = {"backend": "uma", "device": "cpu"}


def _contract(tmp_path, structures, recipe, **extra):
    methods = {"mlip": MLIP, **extra.pop("methods", {})}
    return CharacterizationContract.model_validate(
        {
            "contract_id": f"{recipe}-test",
            "objective": "Is NbO2 thermodynamically stable?",
            "formula": "NbO2",
            "structures": [str(p) for p in structures],
            "recipe": recipe,
            "output_root": str(tmp_path / "runs"),
            "methods": methods,
            **extra,
        }
    )


def _dft(references, **extra):
    return {
        "methods": {
            "dft": {
                "backend": "qe",
                "pseudo_dir": "/pseudo",
                "settings": {
                    "ecutwfc_ry": 60,
                    "ecutrho_ry": 480,
                    "occupations": "smearing",
                    "pseudopotentials": {"Nb": "Nb.UPF", "O": "O.UPF"},
                },
            },
            "dft_method_signature": SIGNATURE,
        },
        "reference_energies": str(references),
        "dft_approved": True,
        **extra,
    }


def test_complete_references_give_a_justified_stability_answer(system):
    tmp_path, structures, references = system
    # NbO2 at -20.3 eV (3 atoms): formation -0.433 eV/atom, above the NbO line? The
    # Nb-O hull through NbO (-0.5) puts NbO2 (x_O = 2/3) above it.
    relax = FakeRelax({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    report = run_characterization(contract, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    assert all(mode == RelaxationMode.DFT for _name, mode in relax.calls)
    hull = next(v for v in report.observables if v.name == "energy_above_hull")
    assert hull.unit == "eV/atom" and hull.evidence_level == EvidenceLevel.CONVERGED_DFT
    assert hull.structure == str(structures[0])
    assert hull.value == pytest.approx(0.0)
    assert "is on the convex hull of the declared reference phases" in report.conclusion
    assert {item.evidence_id for item in report.evidence} >= set(hull.evidence_ids)
    saved = CharacterizationReport.model_validate_json(
        (
            Path(contract.output_root)
            / "characterization-thermodynamic_stability-test"
            / "characterization-report.json"
        ).read_text()
    )
    assert saved == report


def test_a_phase_above_the_hull_reports_its_decomposition(system):
    tmp_path, structures, references = system
    # -20.5 eV: formation -0.167 eV/atom, above the NbO-O tie line (-0.333 at x_O = 2/3).
    relax = FakeRelax({"NbO2-a.extxyz": -20.5, "NbO2-b.extxyz": -20.4})
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    report = run_characterization(contract, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    hull = next(v for v in report.observables if v.name == "energy_above_hull")
    assert hull.value == pytest.approx(1 / 6, abs=1e-6)
    assert (
        "decomposes to NbO-reference, O2" in report.conclusion
        or "decomposes to O2, NbO-reference" in report.conclusion
    )


def test_missing_competing_phases_are_inconclusive_without_spending_dft(system):
    tmp_path, structures, _references = system
    sparse = tmp_path / "sparse.json"
    sparse.write_text(
        ReferenceEnergySet(
            identifier="nb-o-sparse",
            method_signature=SIGNATURE,
            elemental_energies_eV_per_atom={"Nb": -10.0, "O": -5.0},
        ).model_dump_json()
    )
    relax = FakeRelax({})
    report = run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **_dft(sparse)), relax=relax
    )
    assert report.status == CharacterizationStatus.INCONCLUSIVE
    assert report.conclusion is None
    assert report.missing == ["competing phase in the Nb-O subsystem"]
    assert relax.calls == []


def test_incompatible_references_and_wrong_units_are_rejected(system):
    tmp_path, structures, references = system
    relax = FakeRelax({})
    other = _dft(references)
    other["methods"]["dft_method_signature"] = "vasp-pbe-other"
    report = run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **other), relax=relax
    )
    assert report.status == CharacterizationStatus.INVALID_PROTOCOL and relax.calls == []
    with pytest.raises(ValidationError, match="reported in 'eV/atom', not 'meV/atom'"):
        ObservableRequirement(name="energy_above_hull", unit="meV/atom")
    wrong = _structure(tmp_path / "TaO2.extxyz", "TaOO")
    report = run_characterization(
        _contract(tmp_path, [wrong], "relaxation", contract_id="wrong"), relax=relax
    )
    assert report.status == CharacterizationStatus.INVALID_PROTOCOL
    assert "is not NbO2" in report.missing[0]


def test_mlip_evidence_can_never_establish_thermodynamic_stability(system):
    tmp_path, structures, references = system
    weak = [
        {
            "name": "energy_above_hull",
            "unit": "eV/atom",
            "minimum_evidence_level": "mlip_relaxation",
        }
    ]
    with pytest.raises(ValidationError, match="needs converged DFT"):
        _contract(
            tmp_path, structures, "thermodynamic_stability", observables=weak, **_dft(references)
        )
    # Unconverged DFT is numerical evidence of nothing: inconclusive, never "unstable".
    relax = FakeRelax(
        {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}, unconverged={"NbO2-a.extxyz"}
    )
    report = run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references)),
        relax=relax,
    )
    assert report.status == CharacterizationStatus.INCONCLUSIVE
    assert "not evidence against the material" in report.missing[0]


def test_dft_is_planned_only_when_an_observable_needs_it(system):
    tmp_path, structures, references = system
    ranking = _contract(tmp_path, structures, "energy_ranking")
    assert {step.fidelity for step in plan_recipe(ranking) if step.operator == "relax"} == {"mlip"}
    relax = FakeRelax({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})
    report = run_characterization(ranking, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    assert {mode for _name, mode in relax.calls} == {RelaxationMode.MLIP}
    assert "not a" not in report.conclusion and "NbO2-a" in report.conclusion
    assert any("does not establish formation energy" in item for item in report.limitations)
    stability = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    assert {step.fidelity for step in plan_recipe(stability) if step.operator == "relax"} == {"dft"}


def test_near_degenerate_ranking_is_inconclusive(system):
    tmp_path, structures, _references = system
    relax = FakeRelax({"NbO2-a.extxyz": -21.0, "NbO2-b.extxyz": -21.003})
    report = run_characterization(_contract(tmp_path, structures, "energy_ranking"), relax=relax)
    assert report.status == CharacterizationStatus.INCONCLUSIVE
    assert report.recommended_next_test.startswith("Rank the near-degenerate")


def test_resume_runs_only_the_outstanding_steps(system):
    tmp_path, structures, references = system
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    first = FakeRelax(energies, broken={"NbO2-b.extxyz"})
    report = run_characterization(contract, relax=first)
    assert report.status == CharacterizationStatus.FAILED_INFRASTRUCTURE
    assert "not evidence about the material" in report.limitations[0]
    assert [step.step_id for step in outstanding_steps(contract)] == ["relax-dft-001", "hull"]
    second = FakeRelax(energies)
    report = run_characterization(contract, relax=second)
    assert second.calls == [("NbO2-b.extxyz", RelaxationMode.DFT)]
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    changed = contract.model_copy(update={"objective": "something else"})
    with pytest.raises(ValueError, match="holds a different contract"):
        run_characterization(changed, relax=second)


def test_dft_waits_for_approval_and_budget(system):
    tmp_path, structures, references = system
    relax = FakeRelax({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})
    unapproved = _contract(
        tmp_path,
        structures,
        "thermodynamic_stability",
        **_dft(references, dft_approved=False, contract_id="unapproved"),
    )
    report = run_characterization(unapproved, relax=relax)
    assert report.status == CharacterizationStatus.INCONCLUSIVE and relax.calls == []
    assert report.recommended_next_test == "Approve the required DFT calculations"
    limited = _contract(
        tmp_path,
        structures,
        "thermodynamic_stability",
        **_dft(references, budget={"max_dft_calculations": 1}, contract_id="limited"),
    )
    report = run_characterization(limited, relax=relax)
    assert len(relax.calls) == 1 and report.status == CharacterizationStatus.INCONCLUSIVE
    assert "beyond the dft relaxation budget" in report.missing[0]


def test_a_material_can_be_characterized_without_an_optimization_objective(system):
    tmp_path, structures, _references = system
    contract = _contract(tmp_path, structures[:1], "relaxation")
    report = run_characterization(contract, relax=FakeRelax({"NbO2-a.extxyz": -21.0}))
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    names = {value.name for value in report.observables}
    assert names == {"relaxed_structure", "residual_max_force", "energy_per_atom"}


def test_reports_only_conclude_when_characterized_and_cite_known_evidence():
    with pytest.raises(ValidationError, match="draws no conclusion"):
        CharacterizationReport(
            contract_id="c",
            contract_sha256="x",
            recipe="relaxation",
            status=CharacterizationStatus.INCONCLUSIVE,
            conclusion="stable",
            missing=["x"],
        )
    with pytest.raises(ValidationError, match="cite unknown evidence"):
        CharacterizationReport(
            contract_id="c",
            contract_sha256="x",
            recipe="relaxation",
            status=CharacterizationStatus.INCONCLUSIVE,
            missing=["x"],
            observables=[
                {
                    "name": "energy_per_atom",
                    "value": -1.0,
                    "unit": "eV/atom",
                    "evidence_level": "mlip_relaxation",
                    "evidence_ids": ["nowhere"],
                }
            ],
        )


def test_cli_reports_an_invalid_contract_without_calculating(system, tmp_path):
    from typer.testing import CliRunner

    from matsim_agents.cli import app

    _tmp, structures, references = system
    contract = _dft(references)
    contract["methods"]["dft_method_signature"] = "other"
    path = tmp_path / "contract.json"
    path.write_text(
        json.dumps(
            {
                "contract_id": "cli",
                "objective": "Is NbO2 stable?",
                "formula": "NbO2",
                "structures": [str(p) for p in structures],
                "recipe": "thermodynamic_stability",
                "output_root": str(tmp_path / "runs"),
                **contract,
            }
        )
    )
    runs = tmp_path / "records"
    result = CliRunner().invoke(app, ["run", str(path), "--runs-dir", str(runs)])
    assert result.exit_code == 1
    assert "Run " in result.output and "failed" in result.output
    run_id = next(iter(runs.iterdir())).name
    shown = CliRunner().invoke(app, ["evidence", run_id, "--runs-dir", str(runs)])
    record = json.loads(shown.stdout)
    assert record["state"] == "failed"
    assert record["summary"]["status"] == "invalid_protocol"
    assert record["summary"]["missing"] or record["failure_reason"]


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "characterization"


def test_examples_are_valid_contracts(tmp_path):
    import shutil

    from matsim_agents.workflows.characterization import load_contract

    for name in ("relaxation", "energy_ranking"):
        contract = load_contract(EXAMPLES / f"{name}.yaml")
        assert contract.recipe == name and not contract.needs_dft()
        assert all(path.is_file() for path in contract.structures)
    # The stability example ships no reference energies: the user supplies them.
    with pytest.raises(ValidationError, match="needs a reference_energies file"):
        load_contract(EXAMPLES / "thermodynamic_stability.yaml")
    shutil.copytree(EXAMPLES, tmp_path / "example")
    (tmp_path / "example" / "references.json").write_text(
        ReferenceEnergySet(
            identifier="user-supplied",
            method_signature="qe-pbe-pslibrary-ecut60-smearing",
            elemental_energies_eV_per_atom={"Mg": -1.0, "O": -1.0},
        ).model_dump_json()
    )
    contract = load_contract(tmp_path / "example" / "thermodynamic_stability.yaml")
    assert contract.needs_dft() and not contract.dft_approved
    QESettings(pseudo_dir="/pseudo", **contract.methods.dft.settings)
    assert contract.reference_energies == tmp_path / "example" / "references.json"


def test_stability_needs_one_fully_relaxed_dft_method(system):
    tmp_path, structures, references = system
    unpinned = _dft(references)
    del unpinned["methods"]["dft"]["settings"]["ecutwfc_ry"]
    with pytest.raises(ValidationError, match=r"to fix \['ecutwfc_ry'\]"):
        _contract(tmp_path, structures, "thermodynamic_stability", **unpinned)
    typo = _dft(references)
    typo["methods"]["dft"]["settings"]["ecutwfc"] = 60
    with pytest.raises(ValidationError, match=r"\['ecutwfc'\] are not qe settings"):
        _contract(tmp_path, structures, "thermodynamic_stability", **typo)
    with pytest.raises(ValidationError, match="must relax atoms and cell"):
        _contract(
            tmp_path,
            structures,
            "thermodynamic_stability",
            geometry={"relax_atoms": True, "relax_cell": False},
            **_dft(references),
        )
    relax = FakeRelax({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})
    run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references)),
        relax=relax,
    )
    assert all(g.relax_atoms and g.relax_cell for g in relax.geometries)


def test_a_relaxation_without_an_energy_is_an_infrastructure_failure(system):
    tmp_path, structures, _references = system
    relax = FakeRelax(
        {"NbO2-a.extxyz": -21.0}, unconverged={"NbO2-a.extxyz"}, silent={"NbO2-a.extxyz"}
    )
    contract = _contract(tmp_path, structures[:1], "relaxation")
    report = run_characterization(contract, relax=relax)
    assert report.status == CharacterizationStatus.FAILED_INFRASTRUCTURE
    assert [step.step_id for step in outstanding_steps(contract)] == ["relax-mlip-000"]


def test_cell_only_relaxation_is_rejected(system):
    tmp_path, structures, _references = system
    with pytest.raises(ValidationError, match="cell-only relaxation"):
        _contract(
            tmp_path,
            structures,
            "relaxation",
            geometry={"relax_atoms": False, "relax_cell": True},
        )


def test_relaxation_under_pressure_is_rejected(system):
    tmp_path, structures, _references = system
    with pytest.raises(ValidationError, match="relaxation under pressure"):
        _contract(
            tmp_path,
            structures,
            "relaxation",
            geometry={"relax_atoms": True, "relax_cell": True, "pressure_GPa": 5.0},
        )
    _contract(
        tmp_path,
        structures,
        "relaxation",
        geometry={"relax_atoms": True, "relax_cell": True, "pressure_GPa": 0.0},
    )


def test_an_empty_ledger_passed_in_is_the_one_written(system):
    tmp_path, structures, _references = system
    ledger = EvidenceLedger(tmp_path / "elsewhere" / "ledger.jsonl")
    assert len(ledger) == 0
    contract = _contract(tmp_path, structures[:1], "relaxation")
    run_characterization(contract, relax=FakeRelax({"NbO2-a.extxyz": -21.0}), ledger=ledger)
    assert len(ledger) > 0
    assert len(EvidenceLedger(tmp_path / "elsewhere" / "ledger.jsonl")) == len(ledger)
    assert not list(tmp_path.rglob("evidence-ledger.jsonl"))


@pytest.mark.parametrize(
    ("energy", "force"),
    [(float("nan"), 0.001), (float("inf"), 0.001), (-21.0, float("nan")), (-21.0, float("inf"))],
)
def test_non_finite_relaxation_outputs_are_retryable_failures(system, energy, force):
    tmp_path, structures, _references = system
    fake = FakeRelax({"NbO2-a.extxyz": energy})

    def relax(cfg):
        result = fake(cfg)
        result.stages[-1].max_force_eV_per_A = force
        return result

    contract = _contract(tmp_path, structures[:1], "relaxation")
    report = run_characterization(contract, relax=relax)
    assert report.status == CharacterizationStatus.FAILED_INFRASTRUCTURE
    assert [step.step_id for step in outstanding_steps(contract)] == ["relax-mlip-000"]


def test_changed_input_files_invalidate_the_saved_run(system):
    tmp_path, structures, references = system
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    relax = FakeRelax({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})
    run_characterization(contract, relax=relax)
    _structure(structures[1], "NbOO", shift=0.7)
    with pytest.raises(ValueError, match="different input files"):
        run_characterization(contract, relax=relax)
    _structure(structures[1], "NbOO", shift=0.3)
    run_characterization(contract, relax=relax)
    edited = ReferenceEnergySet.model_validate_json(references.read_text())
    edited.phase_entries[0].formation_energy_eV_per_atom = -0.6
    references.write_text(edited.model_dump_json())
    with pytest.raises(ValueError, match="different input files"):
        run_characterization(contract, relax=relax)


def test_approval_and_budget_changes_resume_the_same_run(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    data = _dft(references, dft_approved=False, budget={"max_dft_calculations": 1})
    first = run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **data), relax=FakeRelax({})
    )
    assert first.status == CharacterizationStatus.INCONCLUSIVE
    broken = FakeRelax(energies, broken={"NbO2-a.extxyz"})
    approved = _contract(
        tmp_path, structures, "thermodynamic_stability", **{**data, "dft_approved": True}
    )
    report = run_characterization(approved, relax=broken)
    assert broken.calls == [("NbO2-a.extxyz", RelaxationMode.DFT)]
    assert report.status == CharacterizationStatus.FAILED_INFRASTRUCTURE
    # The failed attempt consumed the budget: a resume may not run it again.
    again = FakeRelax(energies)
    report = run_characterization(approved, relax=again)
    assert again.calls == [] and report.status == CharacterizationStatus.FAILED_INFRASTRUCTURE
    assert any("beyond the dft relaxation budget (1 attempted)" in m for m in report.missing)
    raised = _contract(
        tmp_path,
        structures,
        "thermodynamic_stability",
        **{**data, "dft_approved": True, "budget": {"max_dft_calculations": 3}},
    )
    report = run_characterization(raised, relax=again)
    assert len(again.calls) == 2
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED


def test_the_assessment_is_saved_and_not_repeated(system, monkeypatch):
    tmp_path, structures, references = system
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    report = run_characterization(
        contract, relax=FakeRelax({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})
    )
    assert outstanding_steps(contract) == []
    import matsim_agents.workflows.characterization.assessment as module

    def fail(*_args, **_kwargs):
        raise AssertionError("the hull was recomputed")

    monkeypatch.setattr(module, "score_stability", fail)
    assert run_characterization(contract, relax=FakeRelax({})) == report


def test_fidelity_requirements_are_enforced(system):
    tmp_path, structures, _references = system
    with pytest.raises(ValidationError, match="the highest fidelity a characterization"):
        _contract(
            tmp_path,
            structures[:1],
            "relaxation",
            observables=[
                {
                    "name": "energy_per_atom",
                    "unit": "eV/atom",
                    "minimum_evidence_level": "higher_accuracy_dft",
                }
            ],
            methods={"dft": {"backend": "qe", "pseudo_dir": "/pseudo"}},
        )
    contract = _contract(
        tmp_path,
        structures[:1],
        "relaxation",
        observables=[
            {
                "name": "energy_per_atom",
                "unit": "eV/atom",
                "minimum_evidence_level": "converged_dft",
            }
        ],
        methods={"dft": {"backend": "qe", "pseudo_dir": "/pseudo"}},
        dft_approved=True,
    )
    weak = FakeRelax({"NbO2-a.extxyz": -21.0}, level=EvidenceLevel.LOW_FIDELITY_DFT)
    report = run_characterization(contract, relax=weak)
    assert report.status == CharacterizationStatus.INCONCLUSIVE
    assert report.missing == ["energy_per_atom at converged_dft (the evidence is low_fidelity_dft)"]


@pytest.mark.parametrize(
    ("backend", "override", "conflict"),
    [
        ("qe", {"extra_control": {"calculation": "relax"}}, "extra_control.calculation"),
        ("qe", {"extra_cell": {"cell_dofree": "shape"}}, "extra_cell.cell_dofree"),
        ("vasp", {"extra_incar": {"ISIF": 2}}, "extra_incar.ISIF"),
        ("vasp", {"extra_incar": {"encut": 300}}, "extra_incar.encut"),
    ],
)
def test_raw_overrides_cannot_replace_recipe_controls(system, backend, override, conflict):
    tmp_path, structures, references = system
    data = _dft(references)
    if backend == "vasp":
        data["methods"]["dft"] = {
            "backend": "vasp",
            "potcar_dir": "/potcars",
            "settings": {"encut_ev": 520, "ismear": 0, "sigma": 0.05, "kspacing": 0.2},
        }
    data["methods"]["dft"]["settings"].update(override)
    with pytest.raises(ValidationError, match=rf"overrides \['{conflict}'\]"):
        _contract(tmp_path, structures, "thermodynamic_stability", **data)
    harmless = _dft(references)
    harmless["methods"]["dft"]["settings"]["extra_system"] = {"nspin": 1}
    _contract(tmp_path, structures, "thermodynamic_stability", **harmless)


@pytest.mark.parametrize("content", ["{not json", '{"identifier": "x"}'])
def test_an_invalid_reference_file_is_an_invalid_protocol(system, content):
    tmp_path, structures, references = system
    references.write_text(content)
    relax = FakeRelax({})
    report = run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references)),
        relax=relax,
    )
    assert report.status == CharacterizationStatus.INVALID_PROTOCOL and relax.calls == []
    assert "is not one" in report.missing[0]


def test_pseudopotential_directories_are_relative_to_the_contract(system):
    import yaml

    from matsim_agents.workflows.characterization import load_contract

    tmp_path, structures, references = system
    data = {
        "contract_id": "relative",
        "objective": "Relax NbO2 with DFT.",
        "formula": "NbO2",
        "recipe": "relaxation",
        "structures": [structures[0].name],
        "observables": [
            {
                "name": "energy_per_atom",
                "unit": "eV/atom",
                "minimum_evidence_level": "converged_dft",
            }
        ],
        "methods": {"dft": {"backend": "qe", "pseudo_dir": "pseudos"}},
    }
    path = tmp_path / "contract.yaml"
    path.write_text(yaml.safe_dump(data))
    contract = load_contract(path)
    assert contract.methods.dft.pseudo_dir == str(tmp_path / "pseudos")
    assert contract.structures == [structures[0]]


def test_a_second_execution_of_the_same_run_is_refused(system):
    from matsim_agents.execution.locking import exclusive_lock

    tmp_path, structures, _references = system
    contract = _contract(tmp_path, structures[:1], "relaxation")
    run_dir = Path(contract.output_root) / "characterization-relaxation-test"
    with exclusive_lock(run_dir / ".lock"):
        relax = FakeRelax({"NbO2-a.extxyz": -21.0})
        with pytest.raises(RuntimeError, match="in use by another execution"):
            run_characterization(contract, relax=relax)
        assert relax.calls == []
    report = run_characterization(contract, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED


def test_unreadable_structures_and_uncovered_phases_are_invalid_protocols(system):
    tmp_path, structures, references = system
    empty = tmp_path / "empty.vasp"
    empty.write_text("")
    relax = FakeRelax({})
    report = run_characterization(
        _contract(tmp_path, [empty], "relaxation", contract_id="empty"), relax=relax
    )
    assert report.status == CharacterizationStatus.INVALID_PROTOCOL
    assert "is not a readable structure" in report.missing[0] and relax.calls == []
    broken = ReferenceEnergySet.model_validate_json(references.read_text())
    broken.phase_entries.append(
        ReferencePhaseEntry(
            phase_id="TaO-reference",
            formula="TaO",
            formation_energy_eV_per_atom=-0.4,
            method_signature=SIGNATURE,
            backend="qe",
        )
    )
    references.write_text(broken.model_dump_json())
    report = run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references)),
        relax=relax,
    )
    assert report.status == CharacterizationStatus.INVALID_PROTOCOL and relax.calls == []
    assert report.missing == [
        "elemental energies for ['Ta'], needed by competing phase TaO-reference"
    ]


def test_relative_and_absolute_contract_paths_resume_the_same_run(system, monkeypatch):
    import yaml

    from matsim_agents.workflows.characterization import load_contract

    tmp_path, structures, _references = system
    path = tmp_path / "contract.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "contract_id": "paths",
                "objective": "Relax NbO2.",
                "formula": "NbO2",
                "recipe": "relaxation",
                "structures": [structures[0].name],
                "methods": {"mlip": MLIP},
                "output_root": "runs",
            }
        )
    )
    monkeypatch.chdir(tmp_path)
    relative = load_contract("contract.yaml")
    absolute = load_contract(path)
    assert relative.digest() == absolute.digest()
    run_characterization(relative, relax=FakeRelax({"NbO2-a.extxyz": -21.0}))
    again = FakeRelax({})
    run_characterization(absolute, relax=again)
    assert again.calls == []


def test_default_output_root_is_next_to_the_contract_file(system, monkeypatch):
    import yaml

    from matsim_agents.workflows.characterization import load_contract

    tmp_path, structures, _references = system
    path = tmp_path / "contract.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "contract_id": "default-root",
                "objective": "Relax NbO2.",
                "formula": "NbO2",
                "recipe": "relaxation",
                "structures": [structures[0].name],
                "methods": {"mlip": MLIP},
            }
        )
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    contract = load_contract(path)
    assert Path(contract.output_root) == tmp_path / "runs"
    run_characterization(contract, relax=FakeRelax({"NbO2-a.extxyz": -21.0}))
    monkeypatch.chdir(tmp_path)
    again = FakeRelax({})
    run_characterization(load_contract("contract.yaml"), relax=again)
    assert again.calls == []
    assert not (elsewhere / "runs").exists()


@pytest.mark.parametrize("where", ["set", "phase", "element"])
def test_references_from_another_dft_backend_are_invalid_protocols(system, where):
    from matsim_agents.science.thermodynamics.stability import (
        ElementalReferenceEntry,
        ReferencePhaseEntry,
    )

    tmp_path, structures, references = system
    foreign = ReferenceEnergySet.model_validate_json(references.read_text())
    if where == "set":
        foreign.backend = "vasp"
        foreign.phase_entries = [
            ReferencePhaseEntry(
                phase_id="NbO-vasp",
                formula="NbO",
                formation_energy_eV_per_atom=-0.5,
                method_signature=SIGNATURE,
                backend="vasp",
            )
        ]
    elif where == "phase":
        foreign.phase_entries = [
            ReferencePhaseEntry(
                phase_id="NbO-vasp",
                formula="NbO",
                formation_energy_eV_per_atom=-0.5,
                method_signature=SIGNATURE,
                backend="vasp",
            )
        ]
    else:
        foreign.elemental_entries = {
            "Nb": ElementalReferenceEntry(
                element="Nb",
                phase_id="Nb-bcc",
                reference_formula="Nb",
                energy_eV_per_atom=-10.0,
                method_signature=SIGNATURE,
                backend="vasp",
            )
        }
    references.write_text(foreign.model_dump_json())
    relax = FakeRelax({})
    report = run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references)),
        relax=relax,
    )
    assert report.status == CharacterizationStatus.INVALID_PROTOCOL and relax.calls == []
    assert "uses 'vasp', the relaxations 'qe'" in report.missing[0]


def test_fractional_and_grouped_reference_formulas_are_accepted(system):
    tmp_path, structures, references = system
    extended = ReferenceEnergySet.model_validate_json(references.read_text())
    extended.phase_entries.extend(
        [
            ReferencePhaseEntry(
                phase_id="Nb0.5O-reference",
                formula="Nb0.5O",
                formation_energy_eV_per_atom=-0.3,
                method_signature=SIGNATURE,
                backend="qe",
            ),
            ReferencePhaseEntry(
                phase_id="Nb3(O2)2-reference",
                formula="Nb3(O2)2",
                formation_energy_eV_per_atom=-0.2,
                method_signature=SIGNATURE,
                backend="qe",
            ),
        ]
    )
    references.write_text(extended.model_dump_json())
    relax = FakeRelax({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})
    report = run_characterization(
        _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references)),
        relax=relax,
    )
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED


def test_an_edited_relaxation_output_is_not_reused_on_resume(system):
    tmp_path, structures, references = system
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    run_characterization(contract, relax=FakeRelax(energies, broken={"NbO2-b.extxyz"}))
    state = json.loads(
        (
            Path(contract.output_root)
            / "characterization-thermodynamic_stability-test"
            / "characterization-state.json"
        ).read_text()
    )
    done = state["steps"]["relax-dft-000"]
    _structure(Path(done["optimized_structure_path"]), "NbOO", shift=0.7)
    retry = FakeRelax(energies)
    with pytest.raises(ValueError, match="differs from the relaxation's output"):
        run_characterization(contract, relax=retry)
    assert retry.calls == []


def test_every_attempt_and_the_answer_enter_the_evidence_ledger(system):
    from matsim_agents.execution.ledger import (
        EvidenceLedger,
        EvidenceOutcome,
        HypothesisRecord,
        LedgerValidationError,
    )

    tmp_path, structures, references = system
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    run_characterization(contract, relax=FakeRelax(energies, broken={"NbO2-b.extxyz"}))
    report = run_characterization(contract, relax=FakeRelax(energies))
    ledger = EvidenceLedger(
        Path(contract.output_root)
        / "characterization-thermodynamic_stability-test"
        / "evidence-ledger.jsonl"
    )
    relaxations = [e for e in ledger.evidence() if e.kind == "relaxation"]
    assert [(e.calculation_id, e.task_id, e.outcome) for e in relaxations] == [
        ("relax-dft-000", "attempt-1", EvidenceOutcome.MEASURED),
        ("relax-dft-001", "attempt-2", EvidenceOutcome.FAILED_TO_COMPUTE),
        ("relax-dft-001", "attempt-3", EvidenceOutcome.MEASURED),
    ]
    assert relaxations[0].method.method_signature == SIGNATURE
    assert relaxations[0].output_artifact_sha256 and relaxations[0].input_sha256
    [answer] = [e for e in ledger.evidence() if e.kind == "stability"]
    assert answer.parent_record_ids == [relaxations[0].evidence_id, relaxations[2].evidence_id]
    assert answer.reference_complete and answer.evidence_level == EvidenceLevel.CONVERGED_DFT
    assert {item.evidence_id for item in report.evidence} == {
        relaxations[0].evidence_id,
        relaxations[2].evidence_id,
    }
    claim = {
        "hypothesis_id": "hyp-nbo2",
        "claim_type": "thermodynamic_stability",
        "scientific_claim": "NbO2 is on the Nb-O hull",
        "status": "supported",
    }
    with pytest.raises(LedgerValidationError, match="needs evidence of kind"):
        ledger.append(HypothesisRecord(**claim, evidence_ids=[relaxations[0].evidence_id]))
    ledger.append(HypothesisRecord(**claim, evidence_ids=[answer.evidence_id]))


class FlakySCF(FakeRelax):
    """The first DFT attempt per structure fails to converge its SCF."""

    def __init__(self, energies, *, failures=1):
        super().__init__(energies)
        self.failures = failures
        self.settings = []

    def __call__(self, cfg):
        self.settings.append(dict(cfg.dft.settings))
        name = Path(cfg.structure_path).name
        if sum(1 for n, _ in self.calls if n == name) < self.failures:
            self.calls.append((name, cfg.mode))
            stage = RelaxationStageResult(
                stage="dft",
                backend="qe",
                evidence_level=EvidenceLevel.LOW_FIDELITY_DFT,
                input_structure_path=cfg.structure_path,
                failure_reason="QE did not converge (return code 2)",
                return_code=2,
                scf_converged=False,
                scf_iterations_per_step=[200],
            )
            return ScientificRelaxationResult(
                run_id=f"run-{name}",
                run_directory=cfg.output_root,
                mode=cfg.mode,
                status="partial",
                stages=[stage],
            )
        return super().__call__(cfg)


def _ledger(contract):
    run = Path(contract.output_root) / f"characterization-{contract.contract_id}"
    return EvidenceLedger(run / "evidence-ledger.jsonl")


def test_an_unconverged_scf_is_retried_with_softer_mixing(system):
    tmp_path, structures, references = system
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    relax = FlakySCF({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})
    report = run_characterization(contract, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    assert len(relax.calls) == 4
    assert "mixing_beta" not in relax.settings[0]
    assert relax.settings[1]["mixing_beta"] == 0.2
    assert relax.settings[1]["extra_electrons"]["electron_maxstep"] == 400
    ledger = _ledger(contract)
    [first, *_] = [d for d in ledger.decisions() if d.subject == "relax-dft-000"]
    assert first.action == "recover:scf_not_converged"
    assert first.policy_version == "recovery-v1" and first.actor == "recovery-policy:recovery-v1"
    failed = [e for e in ledger.evidence() if e.outcome == "failed_to_compute"]
    assert first.evidence_ids == [failed[0].evidence_id]
    assert failed[0].numerical_convergence["failure_class"] == "scf_not_converged"
    assert failed[0].numerical_convergence == {
        "failure_class": "scf_not_converged",
        "return_code": 2,
        "scf_converged": False,
        "scf_iterations_per_step": [200],
    }
    retried = [e for e in ledger.evidence() if e.calculation_id == "relax-dft-000"][-1]
    assert retried.method.settings["mixing_beta"] == 0.2
    cost = ledger.summary()["cost"]
    assert cost["failed_jobs"] == 2 and cost["dft_calculations"] == 2


def test_recorded_qe_failure_reaches_the_recovery_ledger(system):
    tmp_path, structures, references = system
    data = _dft(references, budget={"max_dft_calculations": 1})
    pseudo_dir = tmp_path / "pseudos"
    for element in ("Nb", "O"):
        write_synthetic_upf(pseudo_dir, f"{element}.UPF", element)
    data["methods"]["dft"]["pseudo_dir"] = str(pseudo_dir)
    fixtures = Path(__file__).parent / "data" / "dft_outputs"
    data["methods"]["dft"]["launcher"] = [
        sys.executable,
        str(fixtures / "replay_launcher.py"),
        str(fixtures / "qe" / "scf_not_converged"),
    ]
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **data)

    run_characterization(contract)

    ledger = _ledger(contract)
    [failed] = [e for e in ledger.evidence() if e.kind == "relaxation"]
    assert failed.numerical_convergence == {
        "failure_class": "scf_not_converged",
        "return_code": 0,
        "scf_converged": False,
        "scf_iterations_per_step": [2],
    }
    [decision] = ledger.decisions()
    assert decision.action == "defer:scf_not_converged"
    assert decision.evidence_ids == [failed.evidence_id]


def _replayed_recovery_contract_data(system, backend, mode):
    tmp_path, _, references = system
    data = _dft(references, budget={"max_dft_calculations": 1})
    data.pop("reference_energies")
    structure = _structure(tmp_path / "Si.extxyz", "Si2" if backend == "qe" else "Si4")
    data["methods"]["dft"]["settings"]["pseudopotentials"] = {"Si": "Si.UPF"}
    pseudo_dir = tmp_path / "pseudos"
    write_synthetic_upf(pseudo_dir, "Si.UPF", "Si")
    data["methods"]["dft"]["pseudo_dir"] = str(pseudo_dir)
    data["observables"] = [
        {
            "name": "energy_per_atom",
            "unit": "eV/atom",
            "minimum_evidence_level": "converged_dft",
        }
    ]
    fixtures = Path(__file__).parent / "data" / "dft_outputs"
    dft = data["methods"]["dft"]
    dft["launcher"] = [
        sys.executable,
        str(fixtures / "recovery_failure_launcher.py"),
        backend,
        str(fixtures),
        mode,
        str(tmp_path / "launcher-count"),
    ]
    if backend == "vasp":
        potcars = tmp_path / "potcars"
        (potcars / "Si").mkdir(parents=True)
        (potcars / "Si" / "POTCAR").write_text("ENMAX = 245.345 eV\n")
        dft.clear()
        dft.update(
            backend="vasp",
            potcar_dir=str(potcars),
            settings={"nelm": 4},
            launcher=[
                sys.executable,
                str(fixtures / "recovery_failure_launcher.py"),
                backend,
                str(fixtures),
                mode,
                str(tmp_path / "launcher-count"),
            ],
        )
    return data, structure


def _replayed_recovery_contract(tmp_path, structure, data):
    return CharacterizationContract.model_validate(
        {
            "contract_id": "replayed-recovery",
            "objective": "Relax silicon",
            "formula": "Si",
            "structures": [str(structure)],
            "recipe": "relaxation",
            "output_root": str(tmp_path / "runs"),
            **data,
        }
    )


@pytest.mark.parametrize("backend", ["qe", "vasp"])
def test_recorded_scf_failures_resume_and_exhaust_retries_with_written_inputs(system, backend):
    tmp_path, _, _ = system
    data, structure = _replayed_recovery_contract_data(system, backend, "always")

    for budget in (1, 2, 3):
        data["budget"] = {"max_dft_calculations": budget}
        contract = _replayed_recovery_contract(tmp_path, structure, data)
        run_characterization(contract)

    run_dir = Path(contract.output_root) / f"characterization-{contract.contract_id}"
    state = json.loads((run_dir / "characterization-state.json").read_text())
    assert state["attempts"]["dft"] == 3
    assert state["recovery"] == {}
    ledger = _ledger(contract)
    attempts = [e for e in ledger.evidence() if e.calculation_id == "relax-dft-000"]
    assert len(attempts) == 3
    assert all(e.numerical_convergence["failure_class"] == "scf_not_converged" for e in attempts)
    assert all(e.input_sha256 == hashes_of([structure]) for e in attempts)
    decisions = [d for d in ledger.decisions() if d.subject == "relax-dft-000"]
    assert [d.action for d in decisions] == [
        "defer:scf_not_converged",
        "recover:scf_not_converged",
        "defer:scf_not_converged",
        "recover:scf_not_converged",
        "give_up:scf_not_converged",
    ]
    assert decisions[0].evidence_ids == decisions[1].evidence_ids == [attempts[0].evidence_id]
    assert decisions[2].evidence_ids == decisions[3].evidence_ids == [attempts[1].evidence_id]
    assert decisions[4].evidence_ids == [attempts[2].evidence_id]

    name = "pw.in" if backend == "qe" else "INCAR"
    inputs = []
    for attempt in range(1, 4):
        root = run_dir / "relax-dft-000"
        if attempt > 1:
            root = root / f"attempt-{attempt}"
        [path] = root.glob(f"*/calculations/{backend}/{name}")
        inputs.append(path.read_text())
    if backend == "qe":
        assert [e.method.settings.get("mixing_beta", 0.4) for e in attempts] == [0.4, 0.2, 0.1]
        for text, beta, maxstep in zip(inputs, (0.4, 0.2, 0.1), (200, 400, 800), strict=True):
            entries = dict(
                (name.strip(), value.strip())
                for line in text.splitlines()
                if "=" in line
                for name, value in [line.split("=", 1)]
            )
            assert float(entries["mixing_beta"].replace("d", "e")) == pytest.approx(beta)
            assert int(entries["electron_maxstep"]) == maxstep
        assert [e.numerical_convergence["scf_iterations_per_step"] for e in attempts] == [[2]] * 3
    else:
        assert [e.method.settings["nelm"] for e in attempts] == [4, 8, 16]
        assert [e.method.settings.get("algo", "Normal") for e in attempts] == [
            "Normal",
            "All",
            "All",
        ]
        for text, nelm, algo in zip(inputs, (4, 8, 16), ("Normal", "All", "All"), strict=True):
            assert f"NELM   = {nelm}" in text
            assert f"ALGO   = {algo}" in text
        assert [e.numerical_convergence["scf_iterations_per_step"][-1] for e in attempts] == [
            4,
            8,
            16,
        ]


@pytest.mark.parametrize("backend", ["qe", "vasp"])
def test_recorded_scf_failure_recovers_successfully_after_resume(system, backend):
    tmp_path, _, _ = system
    data, structure = _replayed_recovery_contract_data(system, backend, "first")
    contract = _replayed_recovery_contract(tmp_path, structure, data)
    run_characterization(contract)
    data["budget"] = {"max_dft_calculations": 2}
    resumed = _replayed_recovery_contract(tmp_path, structure, data)
    report = run_characterization(resumed)

    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    attempts = [e for e in _ledger(resumed).evidence() if e.calculation_id == "relax-dft-000"]
    assert len(attempts) == 2
    assert attempts[0].numerical_convergence["failure_class"] == "scf_not_converged"
    assert attempts[1].outcome == EvidenceOutcome.MEASURED
    assert attempts[1].method.settings["mixing_beta" if backend == "qe" else "nelm"] == (
        0.2 if backend == "qe" else 8
    )
    decisions = [d for d in _ledger(resumed).decisions() if d.subject == "relax-dft-000"]
    assert [d.action for d in decisions] == [
        "defer:scf_not_converged",
        "recover:scf_not_converged",
    ]
    assert decisions[0].evidence_ids == decisions[1].evidence_ids == [attempts[0].evidence_id]
    assert (tmp_path / "launcher-count").read_text() == "2"
    assert outstanding_steps(resumed) == []


def test_recovery_stops_at_the_policy_limit_and_the_budget(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    relax = FlakySCF(energies, failures=5)
    report = run_characterization(contract, relax=relax)
    assert [n for n, _ in relax.calls] == ["NbO2-a.extxyz"] * 3 + ["NbO2-b.extxyz"] * 3
    assert report.status == CharacterizationStatus.FAILED_INFRASTRUCTURE
    actions = [d.action for d in _ledger(contract).decisions() if d.subject == "relax-dft-000"]
    assert actions == ["recover:scf_not_converged"] * 2 + ["give_up:scf_not_converged"]
    data = {**_dft(references, budget={"max_dft_calculations": 2}), "contract_id": "capped"}
    capped = _contract(tmp_path, structures, "thermodynamic_stability", **data)
    relax = FlakySCF(energies, failures=5)
    report = run_characterization(capped, relax=relax)
    assert [n for n, _ in relax.calls] == ["NbO2-a.extxyz"] * 2
    [*_, last] = _ledger(capped).decisions()
    assert last.action == "defer:scf_not_converged" and "budget" in last.rationale
    assert any("beyond the dft relaxation budget" in m for m in report.missing)
    # The last permitted retry also spends the budget: nothing is saved to resume.
    data = {**_dft(references, budget={"max_dft_calculations": 3}), "contract_id": "spent"}
    spent = _contract(tmp_path, structures, "thermodynamic_stability", **data)
    run_characterization(spent, relax=FlakySCF(energies, failures=5))
    [*_, last] = _ledger(spent).decisions()
    assert last.action == "give_up:scf_not_converged" and "exhausted" in last.rationale
    state = json.loads(
        (
            Path(spent.output_root) / "characterization-spent" / "characterization-state.json"
        ).read_text()
    )
    assert state["recovery"] == {}


def test_a_missing_launcher_is_not_retried(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    relax = FakeRelax(energies, broken={"NbO2-a.extxyz"})
    run_characterization(contract, relax=relax)
    assert [n for n, _ in relax.calls] == ["NbO2-a.extxyz", "NbO2-b.extxyz"]
    [decision] = _ledger(contract).decisions()
    assert decision.action == "give_up:launcher" and decision.subject == "relax-dft-000"


def test_an_explicit_scf_failure_is_not_converged_evidence(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    relax = FakeRelax(energies, scf_failed={"NbO2-a.extxyz"})
    run_characterization(contract, relax=relax)
    ledger = _ledger(contract)
    first = [e for e in ledger.evidence() if e.calculation_id == "relax-dft-000"][0]
    assert first.outcome == EvidenceOutcome.NOT_CONVERGED
    assert first.evidence_level == EvidenceLevel.LOW_FIDELITY_DFT
    assert first.numerical_convergence["failure_class"] == "scf_not_converged"
    assert ledger.decisions()[0].action == "recover:scf_not_converged"


def test_a_failed_placed_attempt_keeps_its_allocation_cost(system):
    tmp_path, structures, references = system
    data = _dft(references)
    data["methods"]["dft"]["launch"] = {
        "hosts": ["nid001"],
        "devices": [0, 1, 2, 3, 4, 5, 6, 7],
        "ranks_per_node": 8,
        "threads_per_rank": 7,
        "device_kind": "rocm-gcd",
        "devices_per_gpu": 2,
    }
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **data)
    relax = FakeRelax({"NbO2-b.extxyz": -21.0}, broken={"NbO2-a.extxyz"})
    run_characterization(contract, relax=relax)
    [failed] = [e for e in _ledger(contract).evidence() if e.calculation_id == "relax-dft-000"]
    assert failed.cost.failed_jobs == 1
    assert (failed.cost.nodes, failed.cost.devices, failed.cost.gpus) == (
        1,
        {"rocm-gcd": 8},
        4.0,
    )


def test_attempt_costs_record_the_nodes_and_gpus_of_their_placement(system):
    tmp_path, structures, references = system
    fake = FakeRelax({"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0})

    def relax(cfg):
        result = fake(cfg)
        stage = result.stages[-1]
        stage.nodes, stage.devices, stage.device_kind, stage.gpus = 2, 24, "xpu-tile", 12.0
        return result

    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    run_characterization(contract, relax=relax)
    attempts = [e for e in _ledger(contract).evidence() if e.kind == "relaxation"]
    assert [(e.cost.nodes, e.cost.devices, e.cost.gpus) for e in attempts] == [
        (2, {"xpu-tile": 24}, 12.0)
    ] * 2
    cost = _ledger(contract).summary()["cost"]
    assert cost["nodes"] == 4 and cost["devices"] == {"xpu-tile": 48} and cost["gpus"] == 24.0
    hours = cost["dft_seconds"] / 3600
    assert cost["node_hours"] == pytest.approx(2 * hours)
    assert cost["device_hours"]["xpu-tile"] == pytest.approx(24 * hours)
    assert cost["gpu_hours"] == pytest.approx(12 * hours)


def test_a_killed_dft_run_is_not_converged_evidence(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    relax = FakeRelax(energies, killed={"NbO2-a.extxyz": 124})
    run_characterization(contract, relax=relax)
    ledger = _ledger(contract)
    first = [e for e in ledger.evidence() if e.calculation_id == "relax-dft-000"][0]
    assert first.outcome == EvidenceOutcome.NOT_CONVERGED
    assert first.evidence_level == EvidenceLevel.LOW_FIDELITY_DFT
    assert first.numerical_convergence["failure_class"] == "walltime"
    assert first.cost.failed_jobs == 1 and first.cost.dft_calculations == 0


def test_a_retry_stopped_by_the_budget_resumes_with_its_recovery(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    data = _dft(references, budget={"max_dft_calculations": 2})
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **data)
    run_characterization(contract, relax=FakeRelax(energies, scf_failed={"NbO2-b.extxyz"}))
    assert [s.step_id for s in outstanding_steps(contract)] == ["relax-dft-001"]
    raised = _contract(
        tmp_path,
        structures,
        "thermodynamic_stability",
        **{**data, "budget": {"max_dft_calculations": 5}},
    )
    relax = FakeRelax(energies)
    report = run_characterization(raised, relax=relax)
    assert [n for n, _ in relax.calls] == ["NbO2-b.extxyz"]
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    ledger = _ledger(raised)
    retried = [e for e in ledger.evidence() if e.calculation_id == "relax-dft-001"][-1]
    assert retried.method.settings["mixing_beta"] == 0.2
    decisions = [d for d in ledger.decisions() if d.subject == "relax-dft-001"]
    assert [d.action for d in decisions] == ["defer:scf_not_converged", "recover:scf_not_converged"]
    assert decisions[1].evidence_ids == decisions[0].evidence_ids
    assert decisions[1].expected_cost.dft_calculations == 1
    assert decisions[1].thresholds["dft_budget"] == 5
    assert "budget" in decisions[1].rationale
    assert outstanding_steps(raised) == []


def test_an_ionic_step_limit_restarts_from_the_last_optimized_structure(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0, "relaxed-NbO2-a.extxyz": -21.4}
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    relax = FakeRelax(energies, step_limited={"NbO2-a.extxyz"})
    report = run_characterization(contract, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    first, restart = relax.structures[:2]
    assert first == str(structures[0])
    assert Path(restart).name == "relaxed-NbO2-a.extxyz" and restart != first
    ledger = _ledger(contract)
    [decision, *_] = [d for d in ledger.decisions() if d.subject == "relax-dft-000"]
    assert decision.action == "recover:ionic_step_limit"
    attempts = [e for e in ledger.evidence() if e.calculation_id == "relax-dft-000"]
    assert attempts[0].input_sha256 == hashes_of([first])
    assert attempts[-1].input_sha256 == hashes_of([restart])


def test_a_budget_stopped_ionic_restart_resumes_from_the_same_structure(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0, "relaxed-NbO2-b.extxyz": -21.1}
    data = _dft(references, budget={"max_dft_calculations": 2})
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **data)
    stopped = FakeRelax(energies, step_limited={"NbO2-b.extxyz"})
    run_characterization(contract, relax=stopped)
    assert [s.step_id for s in outstanding_steps(contract)] == ["relax-dft-001"]
    [limited] = [e for e in _ledger(contract).evidence() if e.calculation_id == "relax-dft-001"]
    raised = _contract(
        tmp_path,
        structures,
        "thermodynamic_stability",
        **{**data, "budget": {"max_dft_calculations": 5}},
    )
    relax = FakeRelax(energies)
    report = run_characterization(raised, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    [resumed] = relax.structures
    assert {resumed: hashes_of([resumed])[resumed]} == limited.output_artifact_sha256
    retried = [e for e in _ledger(raised).evidence() if e.calculation_id == "relax-dft-001"][-1]
    assert retried.input_sha256 == hashes_of([resumed])
    assert outstanding_steps(raised) == []


class Interrupted(FakeRelax):
    """Raises KeyboardInterrupt on the given call, as a killed run would stop."""

    def __init__(self, energies, *, at, **kwargs):
        super().__init__(energies, **kwargs)
        self.at = at
        self.settings = []

    def __call__(self, cfg):
        self.settings.append(dict(cfg.dft.settings))
        if len(self.calls) + 1 == self.at:
            self.calls.append((Path(cfg.structure_path).name, cfg.mode))
            raise KeyboardInterrupt
        return super().__call__(cfg)


@pytest.mark.parametrize(
    ("failure", "failure_class", "structure", "setting"),
    [
        ("scf_failed", "scf_not_converged", "NbO2-a.extxyz", ("mixing_beta", 0.2)),
        ("step_limited", "ionic_step_limit", "relaxed-NbO2-a.extxyz", None),
    ],
)
def test_an_interrupted_retry_runs_again_on_resume(
    system, failure, failure_class, structure, setting
):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0, "relaxed-NbO2-a.extxyz": -21.4}
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **_dft(references))
    first = Interrupted(energies, at=2, **{failure: {"NbO2-a.extxyz"}})
    with pytest.raises(KeyboardInterrupt):
        run_characterization(contract, relax=first)
    [interrupted] = [e for e in _ledger(contract).evidence() if e.task_id == "attempt-2"]
    assert interrupted.failure_reason == "interrupted by KeyboardInterrupt"
    assert interrupted.cost.failed_jobs == 1 and interrupted.cost.failed_seconds >= 0
    assert [s.step_id for s in outstanding_steps(contract)] == [
        "relax-dft-000",
        "relax-dft-001",
        "hull",
    ]
    relax = Interrupted(energies, at=0)
    report = run_characterization(contract, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    assert [Path(s).name for s in relax.structures] == [structure, "NbO2-b.extxyz"]
    if setting is not None:
        assert relax.settings[0][setting[0]] == setting[1]
    decisions = [d for d in _ledger(contract).decisions() if d.subject == "relax-dft-000"]
    assert [d.action for d in decisions] == [f"recover:{failure_class}"]
    assert outstanding_steps(contract) == []


def test_an_interrupted_budget_deferred_retry_runs_again_on_resume(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}
    data = _dft(references, budget={"max_dft_calculations": 2})
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **data)
    run_characterization(contract, relax=FakeRelax(energies, scf_failed={"NbO2-b.extxyz"}))
    raised = _contract(
        tmp_path,
        structures,
        "thermodynamic_stability",
        **{**data, "budget": {"max_dft_calculations": 5}},
    )
    with pytest.raises(KeyboardInterrupt):
        run_characterization(raised, relax=Interrupted(energies, at=1))
    assert [s.step_id for s in outstanding_steps(raised)] == ["relax-dft-001", "hull"]
    relax = Interrupted(energies, at=0)
    report = run_characterization(raised, relax=relax)
    assert report.status == CharacterizationStatus.SUFFICIENTLY_CHARACTERIZED
    assert [n for n, _ in relax.calls] == ["NbO2-b.extxyz"]
    assert relax.settings[0]["mixing_beta"] == 0.2
    actions = [d.action for d in _ledger(raised).decisions() if d.subject == "relax-dft-001"]
    assert actions == ["defer:scf_not_converged", "recover:scf_not_converged"]


def test_a_changed_restart_structure_is_not_resumed(system):
    tmp_path, structures, references = system
    energies = {"NbO2-a.extxyz": -21.3, "NbO2-b.extxyz": -21.0}

    class RestartFails(FakeRelax):
        def __call__(self, cfg):
            if Path(cfg.structure_path).name == "relaxed-NbO2-a.extxyz":
                self.scf_failed = self.silent = {"relaxed-NbO2-a.extxyz"}
            return super().__call__(cfg)

    data = _dft(references, budget={"max_dft_calculations": 2})
    contract = _contract(tmp_path, structures, "thermodynamic_stability", **data)
    run_characterization(contract, relax=RestartFails(energies, step_limited={"NbO2-a.extxyz"}))
    state = json.loads(
        (
            Path(contract.output_root)
            / "characterization-thermodynamic_stability-test"
            / "characterization-state.json"
        ).read_text()
    )
    assert state["steps"]["relax-dft-000"]["status"] == "failed"
    restart = Path(state["recovery"]["relax-dft-000"]["structure"])
    assert restart.name == "relaxed-NbO2-a.extxyz"
    _structure(restart, "NbOO", shift=0.7)
    raised = _contract(
        tmp_path,
        structures,
        "thermodynamic_stability",
        **{**data, "budget": {"max_dft_calculations": 5}},
    )
    relax = FakeRelax(energies)
    with pytest.raises(ValueError, match="retry structure .* has changed"):
        run_characterization(raised, relax=relax)
    assert relax.calls == []
