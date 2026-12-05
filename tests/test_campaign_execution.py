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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write
from pydantic import ValidationError

from matsim_agents.backends.mlip.config import (
    HydraGNNConfig,
    MACEConfig,
    UMAConfig,
    parse_mlip_config,
)
from matsim_agents.core.composition import parse_composition
from matsim_agents.core.contracts import EvidenceLevel, WorkflowStatus
from matsim_agents.core.relaxation import RelaxationResult
from matsim_agents.science.structures.formula import FormulaGenerationPolicy
from matsim_agents.science.structures.seed_structures import PhaseCandidate
from matsim_agents.science.thermodynamics.stability import ReferenceEnergySet, ReferencePhaseEntry
from matsim_agents.science.thermodynamics.surrogate_hull import (
    evaluate_surrogate_hull,
    reference_coverage,
    surrogate_hull_coverage,
)
from matsim_agents.science.thermodynamics.unary_references import (
    relax_unary_references,
    unary_cache_directory,
)
from matsim_agents.workflows.active_learning.config import ALConfig
from matsim_agents.workflows.exploration.composition import CompositionExplorationResult
from matsim_agents.workflows.exploration.phase import (
    PhaseExplorationPolicy,
    PhaseExplorationWorkflowResult,
)
from matsim_agents.workflows.multi_formula.formula_al import (
    _exploration_kwargs,
    _iteration_states,
    _model_identifier,
)
from matsim_agents.workflows.multi_formula.formula_config import (
    CampaignDFTRefinementConfig,
    CampaignFormulaExecutionConfig,
    CampaignRetrainingConfig,
    ReferenceStructureSpec,
)
from matsim_agents.workflows.multi_formula.formula_execution import (
    latest_promoted_model,
    make_formula_runner,
    run_formula_with_active_learning,
)
from matsim_agents.workflows.multi_formula.formula_ranking import _relaxation_energy_per_atom
from matsim_agents.workflows.multi_formula.formula_references import _generate_reference_energies
from matsim_agents.workflows.multi_formula.formula_validation import (
    _cross_model_scores,
    _perturbation_robustness,
    _score_relaxed_candidate_uncertainty,
)
from matsim_agents.workflows.multi_formula.state import CampaignState, FormulaRunRecord
from matsim_agents.workflows.relaxation import (
    RelaxationMode,
    RelaxationStageResult,
    ScientificRelaxationResult,
)


def test_formula_runner_wires_remaining_mlip_allowance_without_changing_seeds(
    tmp_path, monkeypatch
):
    config = CampaignFormulaExecutionConfig(
        active_learning_config=tmp_path / "unused.yaml",
        phase_policy=PhaseExplorationPolicy(),
        exploration_kwargs={"n_random": 50, "max_relaxations": 10},
    )
    captured = []

    def callback():
        pass

    def run(formula, output_dir, *, config, random_seed):
        captured.append(config)
        return PhaseExplorationWorkflowResult(
            composition=formula,
            initial=CompositionExplorationResult(
                composition=parse_composition(formula), phase_candidates=[]
            ),
        )

    monkeypatch.setattr(
        "matsim_agents.workflows.multi_formula.formula_execution.run_formula_with_active_learning",
        run,
    )
    make_formula_runner(config)(
        "NbO",
        str(tmp_path),
        random_seed=0,
        mlip_allowance=1,
        on_mlip_relaxation_attempt=callback,
    )
    assert captured[0].exploration_kwargs["max_relaxations"] == 1
    assert captured[0].exploration_kwargs["n_random"] == 50
    assert captured[0].exploration_kwargs["on_relaxation_attempt"] is callback
    assert config.exploration_kwargs == {"n_random": 50, "max_relaxations": 10}


def _config_yaml(tmp_path, pseudopotentials: str) -> str:
    pseudo_dir = tmp_path / "pseudo"
    pseudo_dir.mkdir()
    (pseudo_dir / "Nb.upf").write_text("Nb", encoding="utf-8")
    (pseudo_dir / "O.upf").write_text("O", encoding="utf-8")
    return f"""
random_seed: 0
mlip:
  backend: uma
  model_name: uma-s-1p1
  task_name: omat
  device: cuda
md:
  seed_source:
    kind: paths
    paths: [/unused/seed.vasp]
  n_steps: 4
  sample_every: 2
acquisition:
  strategy: random
  n_select: 1
dft:
  backend: qe
  qe:
    pw_bin: /unused/pw.x
    pw_wrapper: /unused/wrapper.sh
    pseudo_dir: {pseudo_dir}
    pseudopotentials: {pseudopotentials}
    kpts: [4, 4, 4]
trainer:
  enabled: false
loop:
  n_iterations: 1
  out_dir: /unused/output
resources:
  geometry: {{vendor: cpu, devices_per_node: 0, cores_per_node: 1}}
  pools:
    dft: {{nodes: all}}
"""


def test_surrogate_reference_coverage_requires_pure_element_endpoints():
    elemental_endpoints, subsystems = reference_coverage(["Nb", "NbO", "NbTa", "NbTaO4"])

    assert elemental_endpoints == {"Nb"}
    assert subsystems == {
        frozenset({"Nb", "O"}),
        frozenset({"Nb", "Ta"}),
        frozenset({"Nb", "Ta", "O"}),
    }

    report = surrogate_hull_coverage(["Nb", "NbO"], "NbO", "references.json")
    assert report["provisional"] is True
    assert report["missing_elemental_references"] == ["O"]
    assert report["missing_binary_subsystems"] == []


def test_unary_reference_search_relaxes_and_selects_each_model_endpoint(tmp_path):
    from ase.build import bulk
    from ase.calculators.calculator import Calculator, all_changes

    class VolumeCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {
                "energy": float(atoms.get_volume()),
                "forces": np.zeros((len(atoms), 3)),
            }

    phases = []
    for phase_id, crystal, correction in (
        ("Nb-bcc", "bcc", 0.0),
        ("Nb-bcc-copy", "bcc", -1.0),
        ("Nb-fcc", "fcc", -20.0),
    ):
        path = tmp_path / f"{phase_id}.extxyz"
        write(path, bulk("Nb", crystal, a=3.0))
        phases.append(
            {
                "phase_id": phase_id,
                "formula": "Nb",
                "path": str(path),
                "source": "test",
                "energy_correction_eV_per_atom": correction,
            }
        )

    result = relax_unary_references(
        phases,
        {"Nb", "O"},
        VolumeCalculator(),
        model_identifier="test:model",
        output_dir=tmp_path / "relaxed",
        relax_cell=False,
    )

    assert len(result.phases) == 3
    assert result.generated_counts == {"Nb": 3, "O": 0}
    assert result.converged_counts == {"Nb": 3, "O": 0}
    assert result.unique_converged_counts == {"Nb": 2, "O": 0}
    assert result.selected_endpoints == {"Nb": "Nb-fcc"}
    assert [phase.phase_id for phase in result.phases if phase.selected_endpoint] == ["Nb-fcc"]
    selected = next(phase for phase in result.phases if phase.selected_endpoint)
    assert selected.energy_above_endpoint_eV_per_atom == pytest.approx(0.0)
    assert all(
        phase.energy_above_endpoint_eV_per_atom is not None
        for phase in result.phases
        if phase.converged
    )
    duplicate = next(phase for phase in result.phases if phase.phase_id == "Nb-bcc")
    assert duplicate.duplicate_of == "Nb-bcc-copy"
    assert result.missing_elements == ["O"]
    assert result.provisional is True
    assert (tmp_path / "relaxed" / "unary_reference_search.json").is_file()

    cached = relax_unary_references(
        phases,
        {"Nb", "O"},
        object(),
        model_identifier="test:model",
        output_dir=tmp_path / "relaxed",
        relax_cell=False,
    )
    assert cached == result


def test_unary_cache_key_includes_structure_contents(tmp_path):
    structure = tmp_path / "Nb.extxyz"
    write(structure, Atoms("Nb", positions=[[0.0, 0.0, 0.0]]))
    manifest = tmp_path / "references.json"
    manifest.write_text(
        json.dumps({"phases": {"Nb": {"formula": "Nb", "path": str(structure)}}}),
        encoding="utf-8",
    )
    settings = {"max_steps": 10}

    original = unary_cache_directory(manifest, "test:model", settings)
    write(structure, Atoms("Nb", positions=[[0.1, 0.0, 0.0]]))

    assert unary_cache_directory(manifest, "test:model", settings) != original


def test_unary_reference_records_moments_and_refuses_another_model_cache(tmp_path):
    from ase.calculators.emt import EMT

    def phase(name, moments):
        atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=[2.5] * 3, pbc=True)
        if moments is not None:
            atoms.set_initial_magnetic_moments(moments)
        path = tmp_path / f"{name}.extxyz"
        write(path, atoms)
        return {"phase_id": name, "formula": "Cu", "path": str(path), "source": "test"}

    phases = [phase("plain", None), phase("moment", [2.0])]
    kwargs = dict(output_dir=tmp_path / "out", relax_cell=False, max_steps=1)
    result = relax_unary_references(phases, {"Cu"}, EMT(), model_identifier="model-a", **kwargs)
    records = {item.phase_id: item for item in result.phases}
    assert records["plain"].site_moments == "none"
    assert records["moment"].site_moments not in ("none", "")
    assert records["moment"].magnetic_state is None
    with pytest.raises(ValueError, match="model-a"):
        relax_unary_references(phases, {"Cu"}, EMT(), model_identifier="model-b", **kwargs)


def test_unary_cache_directory_differs_with_site_moments_of_the_model(tmp_path):
    from matsim_agents.backends.mlip.config import HydraGNNConfig

    logdir = tmp_path / "log"
    logdir.mkdir()
    manifest = tmp_path / "references.json"
    manifest.write_text("{}", encoding="utf-8")

    def identifier(moments):
        cfg = HydraGNNConfig(logdir=logdir, inference_head="OMat24", magnetic_moments=moments)
        return cfg.model_identifier()

    plain = identifier(None)
    magnetic = identifier({"Fe": 2.2})
    assert plain != magnetic
    assert unary_cache_directory(manifest, plain, {}) != unary_cache_directory(
        manifest, magnetic, {}
    )


def test_unary_phase_ids_with_colliding_safe_names_preserve_distinct_artifacts(tmp_path):
    from ase.build import bulk
    from ase.calculators.calculator import Calculator, all_changes

    class VolumeCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {
                "energy": float(atoms.get_volume()),
                "forces": np.zeros((len(atoms), 3)),
            }

    phases = []
    for index, (phase_id, crystal) in enumerate((("Nb/A", "bcc"), ("Nb-A", "fcc"))):
        path = tmp_path / f"input-{index}.extxyz"
        write(path, bulk("Nb", crystal, a=3.0))
        phases.append({"phase_id": phase_id, "formula": "Nb", "path": str(path)})
    output = tmp_path / "relaxed"
    result = relax_unary_references(
        phases,
        {"Nb"},
        VolumeCalculator(),
        model_identifier="test:model",
        output_dir=output,
        relax_cell=False,
    )
    paths = [Path(phase.optimized_structure_path) for phase in result.phases]
    assert len(set(paths)) == 2
    assert len(list(output.glob("*.log"))) == 2
    assert result.unique_converged_counts == {"Nb": 2}
    assert result.selected_endpoints == {"Nb": "Nb-A"}
    for phase, path in zip(result.phases, paths, strict=True):
        atoms = read(path)
        assert atoms.get_volume() == pytest.approx(phase.total_energy_eV)
        assert phase.duplicate_of is None
        assert path.with_suffix(".log").is_file()


def test_iteration_states_allows_zero_cap_noop(tmp_path):
    assert _iteration_states(tmp_path, allow_empty=True) == []
    with pytest.raises(RuntimeError, match="produced no iteration state"):
        _iteration_states(tmp_path)


def test_surrogate_hull_stops_when_target_element_is_absent_from_manifest(tmp_path):
    from ase.build import bulk
    from ase.calculators.calculator import Calculator, all_changes

    class ElementCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {
                "energy": -float(len(atoms)),
                "forces": np.zeros((len(atoms), 3)),
            }

    niobium = tmp_path / "Nb.extxyz"
    write(niobium, bulk("Nb", "bcc", a=3.0))
    manifest = tmp_path / "references.json"
    manifest.write_text(
        json.dumps(
            {
                "phases": {
                    "Nb-bcc": {
                        "formula": "Nb",
                        "path": str(niobium),
                        "relax_cell": False,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_surrogate_hull(
        manifest,
        "NbO",
        [{"structure_path": str(tmp_path / "must-not-be-read.extxyz"), "energy_eV": -2.0}],
        ElementCalculator(),
        model_identifier="test:missing-target-element",
        unary_max_steps=2,
    )

    assert report["missing_elemental_references"] == ["O"]


def test_surrogate_hull_uses_relaxed_model_specific_unary_endpoints(tmp_path):
    from ase.build import bulk
    from ase.calculators.calculator import Calculator, all_changes

    class ElementCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            energy = sum(-2.0 if symbol == "Nb" else -1.0 for symbol in atoms.symbols)
            self.results = {
                "energy": energy,
                "forces": np.zeros((len(atoms), 3)),
            }

    nb_bcc = tmp_path / "Nb-bcc.extxyz"
    nb_fcc = tmp_path / "Nb-fcc.extxyz"
    ta_bcc = tmp_path / "Ta-bcc.extxyz"
    oxygen = tmp_path / "O2.extxyz"
    target = tmp_path / "target.extxyz"
    write(nb_bcc, bulk("Nb", "bcc", a=3.0))
    write(nb_fcc, bulk("Nb", "fcc", a=3.0))
    write(ta_bcc, bulk("Ta", "bcc", a=3.0))
    write(
        oxygen,
        Atoms(
            "O4",
            positions=[[0, 0, 0], [1.2, 0, 0], [3.0, 0, 0], [4.2, 0, 0]],
            cell=[12.0] * 3,
            pbc=True,
        ),
    )
    write(
        target,
        Atoms(
            "Nb2O2",
            positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]],
            cell=[8.0] * 3,
            pbc=True,
        ),
    )
    manifest = tmp_path / "references.json"
    manifest.write_text(
        json.dumps(
            {
                "phases": {
                    "Nb-bcc": {
                        "formula": "Nb",
                        "path": str(nb_bcc),
                        "relax_cell": False,
                    },
                    "Nb-fcc": {
                        "formula": "Nb",
                        "path": str(nb_fcc),
                        "relax_cell": False,
                    },
                    "Ta-bcc": {
                        "formula": "Ta",
                        "path": str(ta_bcc),
                        "relax_cell": False,
                    },
                    "O2": {
                        "formula": "O2",
                        "path": str(oxygen),
                        "relax_cell": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    labels = [{"structure_path": str(target), "energy_eV": -6.0}]

    report = evaluate_surrogate_hull(
        manifest,
        "NbO",
        labels,
        ElementCalculator(),
        model_identifier="test:model",
        unary_max_steps=2,
    )

    assert report["missing_elemental_references"] == []
    assert report["unary_reference_search"]["generated_counts"] == {
        "Nb": 2,
        "O": 1,
        "Ta": 1,
    }
    assert report["unary_reference_search"]["converged_counts"] == {
        "Nb": 2,
        "O": 1,
        "Ta": 1,
    }
    assert set(report["unary_reference_search"]["selected_endpoints"]) == {
        "Nb",
        "O",
        "Ta",
    }
    assert report["undercovered_unary_elements"] == ["O"]
    assert report["provisional"] is True
    assert labels[0]["surrogate_formation_energy_eV_per_atom"] == pytest.approx(0.0)
    assert labels[0]["surrogate_energy_above_hull_eV_per_atom"] == pytest.approx(0.0)


def test_surrogate_hull_scales_compound_reference_from_loaded_structure(tmp_path):
    from ase.build import bulk
    from ase.calculators.calculator import Calculator, all_changes

    class ElementCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            energy = sum(-2.0 if symbol == "Nb" else -1.0 for symbol in atoms.symbols)
            self.results = {"energy": energy, "forces": np.zeros((len(atoms), 3))}

    nb = tmp_path / "Nb.extxyz"
    oxygen = tmp_path / "O2.extxyz"
    compound = tmp_path / "Nb2O2.extxyz"
    target = tmp_path / "NbO.extxyz"
    write(nb, bulk("Nb", "bcc", a=3.0))
    write(oxygen, Atoms("O2", positions=[[0, 0, 0], [1.2, 0, 0]], cell=[12.0] * 3, pbc=True))
    write(
        compound,
        Atoms(
            "Nb2O2",
            positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]],
            cell=[8.0] * 3,
            pbc=True,
        ),
    )
    write(target, Atoms("NbO", positions=[[0, 0, 0], [2, 0, 0]], cell=[8.0] * 3, pbc=True))
    manifest = tmp_path / "references.json"
    manifest.write_text(
        json.dumps(
            {
                "phases": {
                    "Nb": {"formula": "Nb", "path": str(nb), "relax_cell": False},
                    "O2": {"formula": "O2", "path": str(oxygen), "relax_cell": False},
                    "NbO-reference": {"formula": "NbO", "path": str(compound)},
                }
            }
        ),
        encoding="utf-8",
    )
    labels = [{"structure_path": str(target), "energy_eV": -3.0}]

    evaluate_surrogate_hull(
        manifest,
        "NbO",
        labels,
        ElementCalculator(),
        model_identifier="test:compound-scaling",
        unary_max_steps=2,
    )

    assert labels[0]["surrogate_energy_above_hull_eV_per_atom"] == pytest.approx(0.0)


def test_relaxed_candidate_uncertainty_uses_registry_candidate_ids(tmp_path, monkeypatch):
    import matsim_agents.workflows.multi_formula.formula_validation as execution
    from matsim_agents.workflows.active_learning.config import ALConfig

    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    cfg = ALConfig.from_yaml(config_path)
    cfg.acquisition.strategy = "mc_dropout"
    structure = tmp_path / "relaxed.extxyz"
    write(structure, Atoms(["Nb", "O"], positions=[[0, 0, 0], [1, 0, 0]]))
    composition = parse_composition("NbO")
    assert composition is not None
    exploration = CompositionExplorationResult(
        composition=composition,
        phase_candidates=[
            PhaseCandidate(
                formula="NbO",
                structure_path=str(structure),
                candidate_id="NbO-P0042",
            )
        ],
        relaxations=[
            RelaxationResult(
                structure_path=str(structure),
                optimized_structure_path=str(structure),
                trajectory_path="",
                log_csv_path="",
                final_energy_eV=-2.0,
                final_max_force_eV_per_A=0.01,
                num_steps=2,
                converged=True,
            )
        ],
    )
    monkeypatch.setattr(execution, "make_mlip_calculator", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        execution,
        "select_candidates",
        lambda candidates, *args, **kwargs: (candidates, np.asarray([0.73])),
    )

    scores = _score_relaxed_candidate_uncertainty(exploration, cfg)

    assert scores == {"NbO-P0042": 0.73}


def test_cross_model_scores_records_ranking_disagreement(tmp_path):
    from ase.calculators.calculator import Calculator, all_changes

    from matsim_agents.workflows.active_learning.config import ALConfig

    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    cfg = ALConfig.from_yaml(config_path)
    paths = []
    relaxations = []
    for index in range(2):
        path = tmp_path / f"candidate-{index}.extxyz"
        write(path, Atoms(["Nb", "O"], positions=[[0, 0, 0], [1 + index, 0, 0]]))
        paths.append(path)
        relaxations.append(
            RelaxationResult(
                structure_path=str(path),
                optimized_structure_path=str(path),
                trajectory_path="",
                log_csv_path="",
                final_energy_eV=-2.0,
                final_max_force_eV_per_A=0.01,
                num_steps=1,
                converged=True,
            )
        )
    composition = parse_composition("NbO")
    assert composition is not None
    exploration = CompositionExplorationResult(
        composition=composition,
        phase_candidates=[],
        relaxations=relaxations,
    )
    calls = 0

    def calculator_factory(_cfg):
        nonlocal calls
        order = [-2.0, -1.0] if calls == 0 else [-1.0, -2.0]
        calls += 1

        class PositionCalculator(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                index = int(round(atoms.positions[1, 0] - 1))
                self.results = {
                    "energy": order[index],
                    "forces": np.zeros((len(atoms), 3)),
                }

        return PositionCalculator()

    scores = _cross_model_scores(
        exploration,
        [cfg, cfg.model_copy(deep=True)],
        calculator_factory=calculator_factory,
    )

    assert scores["ranking_disagreement"] is True


def test_cross_model_scores_dispatches_validator_to_independent_python(tmp_path, monkeypatch):
    from ase.calculators.calculator import Calculator, all_changes

    import matsim_agents.workflows.multi_formula.formula_validation as execution
    from matsim_agents.workflows.active_learning.config import ALConfig

    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    cfg = ALConfig.from_yaml(config_path)
    structure = tmp_path / "candidate.extxyz"
    write(structure, Atoms(["Nb", "O"], positions=[[0, 0, 0], [1, 0, 0]]))
    composition = parse_composition("NbO")
    assert composition is not None
    exploration = CompositionExplorationResult(
        composition=composition,
        phase_candidates=[],
        relaxations=[
            RelaxationResult(
                structure_path=str(structure),
                optimized_structure_path=str(structure),
                trajectory_path="",
                log_csv_path="",
                final_energy_eV=-2.0,
                final_max_force_eV_per_A=0.01,
                num_steps=1,
                converged=True,
            )
        ],
    )

    class PrimaryCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": -2.0, "forces": np.zeros((len(atoms), 3))}

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, json.loads(kwargs["input"])))
        return SimpleNamespace(
            stdout=json.dumps(
                {
                    "labels": [{"structure_path": str(structure), "energy_per_atom_eV": -1.5}],
                    "ranking": [str(structure)],
                    "surrogate_hull": None,
                }
            )
        )

    monkeypatch.setattr(execution.subprocess, "run", fake_run)
    scores = _cross_model_scores(
        exploration,
        [cfg, cfg.model_copy(deep=True)],
        config_paths=[None, config_path],
        validation_python=Path("/independent/mace/python"),
        calculator_factory=lambda _cfg: PrimaryCalculator(),
    )

    assert calls[0][0][0] == "/independent/mace/python"
    assert calls[0][1]["config"] == str(config_path)
    assert len(scores["rankings"]) == 2


def test_cross_model_scores_uses_per_validator_python(tmp_path, monkeypatch):
    import matsim_agents.workflows.multi_formula.formula_validation as execution
    from matsim_agents.workflows.active_learning.config import ALConfig

    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    cfg = ALConfig.from_yaml(config_path)
    structure = tmp_path / "candidate.extxyz"
    write(structure, Atoms(["Nb", "O"], positions=[[0, 0, 0], [1, 0, 0]]))
    composition = parse_composition("NbO")
    assert composition is not None
    exploration = CompositionExplorationResult(
        composition=composition,
        phase_candidates=[],
        relaxations=[
            RelaxationResult(
                structure_path=str(structure),
                optimized_structure_path=str(structure),
                trajectory_path="",
                log_csv_path="",
                final_energy_eV=-2.0,
                final_max_force_eV_per_A=0.01,
                num_steps=1,
                converged=True,
            )
        ],
    )
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(
            stdout=json.dumps({"labels": [], "ranking": [], "surrogate_hull": None})
        )

    monkeypatch.setattr(execution.subprocess, "run", fake_run)
    _cross_model_scores(
        exploration,
        [cfg, cfg.model_copy(deep=True), cfg.model_copy(deep=True)],
        config_paths=[None, config_path, config_path],
        validation_pythons=[
            None,
            Path("/independent/mace/python"),
            Path("/independent/hydragnn/python"),
        ],
    )

    assert [call[0] for call in calls] == [
        "/independent/mace/python",
        "/independent/hydragnn/python",
    ]


def test_perturbation_robustness_records_each_seed(tmp_path):
    from matsim_agents.workflows.active_learning.config import ALConfig

    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    cfg = ALConfig.from_yaml(config_path)
    structure = tmp_path / "relaxed.extxyz"
    atoms = Atoms(["Nb", "O"], positions=[[0, 0, 0], [1, 0, 0]])
    write(structure, atoms)
    composition = parse_composition("NbO")
    assert composition is not None
    exploration = CompositionExplorationResult(
        composition=composition,
        phase_candidates=[],
        relaxations=[
            RelaxationResult(
                structure_path=str(structure),
                optimized_structure_path=str(structure),
                trajectory_path="",
                log_csv_path="",
                final_energy_eV=-2.0,
                final_max_force_eV_per_A=0.01,
                num_steps=1,
                converged=True,
            )
        ],
    )

    def runner(request):
        return RelaxationResult(
            structure_path=request.structure_path,
            optimized_structure_path=request.structure_path,
            trajectory_path="",
            log_csv_path="",
            final_energy_eV=-2.0,
            final_max_force_eV_per_A=0.01,
            num_steps=1,
            converged=True,
        )

    evidence = _perturbation_robustness(
        exploration,
        cfg,
        CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            phase_policy=PhaseExplorationPolicy(),
            perturbation_trials=3,
        ),
        tmp_path / "robustness",
        relaxation_runner=runner,
    )

    from matsim_agents.core.seeding import stream_seed

    assert [trial["seed"] for trial in evidence["trials"]] == [
        stream_seed(cfg.random_seed, "perturbation", index) for index in range(3)
    ]
    assert evidence["robust_fraction"] == 1.0


_MLIP_SELECTIONS = {
    "uma": {"backend": "uma", "model_name": "uma-m-1p1", "device": "cpu"},
    "mace": {
        "backend": "mace",
        "family": "mace_mp",
        "model": "mh-1",
        "head": "omat_pbe",
        "device": "cpu",
    },
    "hydragnn": {
        "backend": "hydragnn",
        "logdir": "/models/hydragnn-logdir",
        "device": "cpu",
    },
}

_MODEL_REFERENCES = {
    "uma": "uma-m-1p1",
    "mace": "mh-1:omat_pbe",
    "hydragnn": "/models/hydragnn-logdir",
}


@pytest.mark.parametrize("backend", ["uma", "mace", "hydragnn"])
def test_mlip_only_execution_labels_polymorphs_with_any_backend(tmp_path, backend):
    """One AL config drives an MLIP-only campaign with whichever backend ``mlip=`` selects."""
    from ase.calculators.emt import EMT

    scored_backends = []

    def calculator(mlip_cfg, **_kwargs):
        scored_backends.append(mlip_cfg.backend)
        return EMT()

    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    selected = parse_mlip_config(_MLIP_SELECTIONS[backend])
    structure = tmp_path / "NbO2.extxyz"
    write(
        structure,
        Atoms(["Nb", "O", "O"], positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
    )
    relaxation = RelaxationResult(
        structure_path=str(structure),
        optimized_structure_path=str(structure),
        trajectory_path="",
        log_csv_path="",
        final_energy_eV=-9.0,
        final_max_force_eV_per_A=0.02,
        num_steps=4,
        converged=True,
    )
    exploration_kwargs = []

    def phase_runner(formula, *, policy, **kwargs):
        assert policy.active_learning is False
        exploration_kwargs.append(kwargs["exploration_kwargs"])
        composition = parse_composition(formula)
        assert composition is not None
        return PhaseExplorationWorkflowResult(
            composition=formula,
            initial=CompositionExplorationResult(
                composition=composition,
                phase_candidates=[
                    PhaseCandidate(
                        formula=formula,
                        candidate_id="NbO2-P0001",
                        structure_path=str(structure),
                        num_atoms=3,
                    )
                ],
                relaxations=[relaxation],
            ),
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("MLIP-only execution invoked a forbidden DFT/AL path")

    result = run_formula_with_active_learning(
        "NbO2",
        str(tmp_path / "formula"),
        config=CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            mlip=_MLIP_SELECTIONS[backend],
            execution_mode="mlip_only",
            phase_policy=PhaseExplorationPolicy(active_learning=False),
        ),
        al_runner=forbidden,
        phase_runner=phase_runner,
        relaxation_runner=forbidden,
        calculator_factory=calculator,
        random_seed=0,
    )

    assert exploration_kwargs[0]["mlip"] == selected
    assert scored_backends == [backend]
    evidence = result.active_learning_result
    assert evidence is not None
    assert evidence["execution_mode"] == "mlip_only"
    assert evidence["backend"] == backend
    assert evidence["model_identifier"] == _MODEL_REFERENCES[backend]
    assert evidence["evidence_level"] == "mlip_prediction"
    assert evidence["n_dft_calculations"] == 0
    assert evidence["mlip_labels"] == [
        {
            "candidate_id": "NbO2-P0001",
            "structure_path": str(structure),
            "optimized_structure_path": str(structure),
            "converged": True,
            "final_energy_eV": -9.0,
            "energy_per_atom_eV": -3.0,
            "residual_force_eV_per_A": 0.02,
            "uncertainty": None,
        }
    ]


def test_mlip_only_execution_rejects_dft_or_active_learning_configuration(tmp_path):
    config_path = tmp_path / "al.yaml"
    config_path.touch()
    with pytest.raises(ValueError, match="disables active learning"):
        CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            execution_mode="mlip_only",
            phase_policy=PhaseExplorationPolicy(active_learning=True, dft_approved=True),
        )


def test_dft_ranking_after_promotion_requires_post_training_reexploration(tmp_path):
    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    validation_set = tmp_path / "validation.extxyz"
    validation_set.touch()

    with pytest.raises(ValueError, match="requires phase_policy.reevaluate_after_retraining"):
        run_formula_with_active_learning(
            "NbO2",
            str(tmp_path / "formula"),
            config=CampaignFormulaExecutionConfig(
                active_learning_config=config_path,
                phase_policy=PhaseExplorationPolicy(
                    active_learning=True,
                    retrain_mlip=True,
                    promote_model=True,
                    dft_approved=True,
                    retraining_approved=True,
                    promotion_approved=True,
                ),
                retraining=CampaignRetrainingConfig(
                    promote_model=True,
                    promotion_approved=True,
                    validation_set=validation_set,
                ),
                dft_refinement=CampaignDFTRefinementConfig(
                    method_signature="qe-test-v1",
                ),
            ),
            phase_runner=lambda *args, **kwargs: pytest.fail(
                "campaign ran without post-promotion reevaluation"
            ),
            random_seed=0,
        )


def _vasp_config_yaml(tmp_path) -> str:
    vasp_bin = tmp_path / "vasp_std"
    wrapper = tmp_path / "vasp-wrapper.sh"
    incar = tmp_path / "INCAR.template"
    potcar_dir = tmp_path / "potcars"
    vasp_bin.touch()
    wrapper.touch()
    incar.write_text(
        "ENCUT = 600\nISMEAR = 0\nSIGMA = 0.05\nIBRION = -1\nNSW = 0\n",
        encoding="utf-8",
    )
    potcar_dir.mkdir()
    return f"""
random_seed: 0
mlip:
    backend: uma
    model_name: uma-s-1p1
    task_name: omat
    device: cuda
md:
    seed_source:
        kind: paths
        paths: [/unused/seed.vasp]
    n_steps: 4
    sample_every: 2
acquisition:
    strategy: random
    n_select: 1
dft:
    backend: vasp
    vasp:
        vasp_bin: {vasp_bin}
        vasp_wrapper: {wrapper}
        incar_template: {incar}
        potcar_dir: {potcar_dir}
        extra_incar:
            LMAXMIX: '4'
trainer:
    enabled: false
loop:
    n_iterations: 1
    out_dir: /unused/output
resources:
    preset: perlmutter-gpu
    pools:
        dft: {{nodes: all, devices: all, threads_per_rank: 8}}
"""


def _empty_result(formula: str, al_result: dict) -> PhaseExplorationWorkflowResult:
    composition = parse_composition(formula)
    assert composition is not None
    return PhaseExplorationWorkflowResult(
        composition=formula,
        initial=CompositionExplorationResult(
            composition=composition,
            phase_candidates=[],
            relaxations=[],
        ),
        active_learning_result=al_result,
        model_promoted=bool(al_result.get("model_promoted")),
    )


def test_formula_execution_rewrites_al_template_and_reports_usage(tmp_path):
    config_path = tmp_path / "al.yaml"
    config_path.write_text(
        _config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"),
        encoding="utf-8",
    )
    observed = {}

    def al_runner(cfg):
        observed["seed_kind"] = cfg.md.seed_source.kind
        observed["compositions"] = cfg.md.seed_source.compositions
        observed["out_dir"] = cfg.loop.out_dir
        state_dir = cfg.loop.out_dir / "iteration_0000"
        state_dir.mkdir(parents=True)
        (state_dir / "state.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "n_dft_converged": 2,
                    "n_dft_failed": 1,
                    "model_promoted": False,
                    "timings_sec": {"total": 1800.0},
                }
            ),
            encoding="utf-8",
        )

    def phase_runner(
        formula,
        *,
        policy,
        output_dir,
        exploration_kwargs,
        active_learning_runner,
    ):
        assert policy.active_learning
        assert exploration_kwargs["mlip"] == UMAConfig(
            model_name="uma-s-1p1", task_name="omat", device="cuda"
        )
        al_result = active_learning_runner(
            formula, output_dir, False, policy.promote_model, policy.promotion_approved
        )
        return _empty_result(formula, al_result)

    result = run_formula_with_active_learning(
        "NbO2",
        str(tmp_path / "formula"),
        config=CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            phase_policy=PhaseExplorationPolicy(
                active_learning=True,
                dft_approved=True,
            ),
            compute_nodes=2,
        ),
        al_runner=al_runner,
        phase_runner=phase_runner,
        random_seed=0,
    )

    assert observed["seed_kind"] == "compositions"
    assert observed["compositions"] == ["NbO2"]
    assert observed["out_dir"] == tmp_path / "formula" / "active_learning"
    assert result.active_learning_result["n_dft_calculations"] == 3
    assert result.active_learning_result["n_active_learning_iterations"] == 1
    assert result.active_learning_result["node_hours"] == pytest.approx(1.0)
    assert result.active_learning_result["iteration_states"][0]["n_dft_converged"] == 2


@pytest.mark.parametrize("promoted", [True, False])
def test_formula_execution_refines_with_dft_and_builds_hull_references(tmp_path, promoted):
    pytest.importorskip("pymatgen")
    config_path = tmp_path / "al.yaml"
    config_path.write_text(
        _config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"),
        encoding="utf-8",
    )
    structures = {}
    for formula, symbols in {
        "Nb": ["Nb"],
        "Nb_alt": ["Nb"],
        "O2": ["O", "O"],
        "NbO2": ["Nb", "O", "O"],
        "Nb2O4": ["Nb", "Nb", "O", "O", "O", "O"],
    }.items():
        path = tmp_path / f"{formula}.extxyz"
        write(path, Atoms(symbols, positions=[[index, 0, 0] for index in range(len(symbols))]))
        structures[formula] = path

    mlip_relaxation = RelaxationResult(
        structure_path=str(structures["NbO2"]),
        optimized_structure_path=str(structures["NbO2"]),
        trajectory_path="",
        log_csv_path="",
        final_energy_eV=-5.0,
        final_max_force_eV_per_A=0.01,
        num_steps=2,
        converged=True,
    )

    def phase_runner(formula, **kwargs):
        composition = parse_composition(formula)
        assert composition is not None
        policy = kwargs["policy"]
        active_learning_result = {"n_dft_calculations": 1, "node_hours": 0.0}
        if policy.active_learning:
            active_learning_result = kwargs["active_learning_runner"](
                formula,
                kwargs["output_dir"],
                policy.retrain_mlip,
                policy.promote_model,
                policy.promotion_approved,
            )
        initial = CompositionExplorationResult(
            composition=composition,
            phase_candidates=[
                PhaseCandidate(formula="NbO2", structure_path=str(structures["NbO2"]))
            ],
            relaxations=[mlip_relaxation],
        )
        after_retraining = (
            initial
            if policy.reevaluate_after_retraining and active_learning_result["model_promoted"]
            else None
        )
        return PhaseExplorationWorkflowResult(
            composition=formula,
            initial=initial,
            after_retraining=after_retraining,
            active_learning_result=active_learning_result,
            model_promoted=bool(active_learning_result.get("model_promoted")),
        )

    def al_runner(cfg):
        dataset_path = cfg.loop.out_dir / "dataset.extxyz"
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        dataset_path.write_text("single-point DFT training labels\n", encoding="utf-8")
        dataset_path.with_suffix(".extxyz.manifest.json").write_text(
            json.dumps(
                {
                    "dataset_id": "training-dataset-v1",
                    "method_signature": "qe-training-v1",
                    "dft_backend": "qe",
                    "validation": {"accepted": 1},
                }
            ),
            encoding="utf-8",
        )
        iteration_dir = cfg.loop.out_dir / "iteration_0000"
        iteration_dir.mkdir()
        (iteration_dir / "state.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "n_dft_converged": 1,
                    "n_dft_failed": 0,
                    "timings_sec": {"total": 1.0},
                    "candidate_uncertainty": {},
                    "model_promoted": promoted,
                    "new_logdir": str(tmp_path / "promoted-uma") if promoted else None,
                }
            ),
            encoding="utf-8",
        )

    energies = {
        "Nb": -10.0,
        "Nb_alt": -9.0,
        "O2": -8.0,
        "NbO2": -20.0,
        "Nb2O4": -42.0,
    }
    observed_settings = []
    promotion_validation_set = tmp_path / "promotion-validation.extxyz"
    promotion_validation_set.touch()

    def relaxation_runner(cfg):
        assert cfg.mode == RelaxationMode.DFT
        assert cfg.dft is not None
        assert cfg.dft.launcher == [
            "bash",
            "/unused/wrapper.sh",
            "{work_dir}",
            "/unused/pw.x",
            "{input}",
            "{nodes}",
            "{ranks_per_node}",
            "{threads_per_rank}",
        ]
        assert cfg.dft.launch.wrapper_args() == ["1", "1", "1"]
        observed_settings.append(cfg.dft.settings)
        source = next(
            formula for formula, path in structures.items() if str(path) == cfg.structure_path
        )
        if source == "O2":
            assert cfg.geometry.relax_cell is False
            assert cfg.dft.settings["kpts"] == (1, 1, 1)
            assert cfg.dft.settings["extra_system"]["nspin"] == 2
        return ScientificRelaxationResult(
            run_id=f"relax-{source}",
            run_directory=str(tmp_path / f"run-{source}"),
            mode=RelaxationMode.DFT,
            status=WorkflowStatus.COMPLETE,
            final_structure_path=cfg.structure_path,
            stages=[
                RelaxationStageResult(
                    stage="dft_relaxation",
                    backend="qe",
                    evidence_level=EvidenceLevel.CONVERGED_DFT,
                    input_structure_path=cfg.structure_path,
                    optimized_structure_path=cfg.structure_path,
                    energy_eV=energies[source],
                    max_force_eV_per_A=0.005,
                    steps=3,
                    converged=True,
                )
            ],
        )

    refinement = CampaignDFTRefinementConfig(
        method_signature="qe-test-v1",
        reference_phases=[
            ReferenceStructureSpec(
                phase_id="Nb",
                formula="Nb",
                structure_path=structures["Nb"],
            ),
            ReferenceStructureSpec(
                phase_id="O2",
                formula="O2",
                structure_path=structures["O2"],
                relax_cell=False,
                settings={
                    "kpts": (1, 1, 1),
                    "extra_system": {"nspin": 2, "starting_magnetization(1)": 1.0},
                },
            ),
            ReferenceStructureSpec(
                phase_id="NbO2-reference",
                formula="NbO2",
                structure_path=structures["Nb2O4"],
            ),
            ReferenceStructureSpec(
                phase_id="Nb-polymorph-high-energy",
                formula="Nb",
                structure_path=structures["Nb_alt"],
            ),
        ],
    )
    with pytest.raises(PermissionError, match="requires explicit DFT approval"):
        run_formula_with_active_learning(
            "NbO2",
            str(tmp_path / "formula-unapproved"),
            config=CampaignFormulaExecutionConfig(
                active_learning_config=config_path,
                phase_policy=PhaseExplorationPolicy(active_learning=False),
                dft_refinement=refinement,
            ),
            phase_runner=phase_runner,
            relaxation_runner=relaxation_runner,
            random_seed=0,
        )
    assert observed_settings == []

    result = run_formula_with_active_learning(
        "NbO2",
        str(tmp_path / "formula"),
        config=CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            phase_policy=PhaseExplorationPolicy(
                active_learning=True,
                retrain_mlip=True,
                promote_model=True,
                reevaluate_after_retraining=True,
                continue_on_promotion_rejection=not promoted,
                dft_approved=True,
                retraining_approved=True,
                promotion_approved=True,
            ),
            retraining=CampaignRetrainingConfig(
                promote_model=True,
                promotion_approved=True,
                validation_set=promotion_validation_set,
            ),
            dft_refinement=refinement,
        ),
        al_runner=al_runner,
        phase_runner=phase_runner,
        relaxation_runner=relaxation_runner,
        random_seed=0,
    )

    report = result.initial.stability
    assert report is not None
    assert report.ranking_mode == "convex_hull_ranking"
    assert report.reference_set_id == refinement.reference_energies.identifier
    assert report.ground_state.formation_energy_eV_per_atom == pytest.approx(-2 / 3)
    assert refinement.reference_energies.phase_entries[0].formation_energy_eV_per_atom == -1.0
    assert result.active_learning_result["n_dft_calculations"] == 6
    assert result.active_learning_result["dft_refinement"]["reference_calculations"] == 4
    assert sum(settings["kpts"] == (4, 4, 4) for settings in observed_settings) == 4
    assert refinement.reference_energies.elemental_entries["Nb"].phase_id == "Nb"
    assert refinement.reference_energies.elemental_energies_eV_per_atom["Nb"] == -10.0
    assert {
        entry.phase_id for entry in refinement.reference_energies.elemental_reference_candidates
    } >= {"Nb", "Nb-polymorph-high-energy"}
    independent_ranking = result.active_learning_result["independent_dft_ranking"]
    assert independent_ranking["training_dataset_unchanged"] is True
    assert (
        independent_ranking["training_dataset_sha256_before"]
        == independent_ranking["training_dataset_sha256_after"]
    )
    assert independent_ranking["method_signature"] == "qe-test-v1"
    assert (str(tmp_path / "promoted-uma") in independent_ranking["model_identifier"]) == promoted
    stage_manifest = json.loads(
        Path(result.active_learning_result["campaign_stages_path"]).read_text(encoding="utf-8")
    )
    assert [stage["name"] for stage in stage_manifest["stages"]] == [
        "initial_mlip_exploration",
        "active_learning_labels_and_training",
        "post_training_mlip_exploration",
        "independent_dft_ranking",
    ]
    assert [stage["status"] for stage in stage_manifest["stages"]] == [
        "completed",
        "completed",
        "completed" if promoted else "skipped",
        "completed",
    ]
    if not promoted:
        assert "retaining incumbent" in stage_manifest["stages"][2]["reason"]

    resumed = run_formula_with_active_learning(
        "NbO2",
        str(tmp_path / "formula-resumed"),
        config=CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            phase_policy=PhaseExplorationPolicy(active_learning=False, dft_approved=True),
            dft_refinement=refinement,
        ),
        phase_runner=phase_runner,
        relaxation_runner=relaxation_runner,
        random_seed=0,
    )
    assert resumed.active_learning_result["dft_refinement"]["reference_calculations"] == 0
    assert len(observed_settings) == 6


@pytest.mark.parametrize(
    ("declared_formula", "relaxed_symbols", "matches"),
    [
        ("Nb", "Ta", False),
        ("Nb", "NbO", False),
        ("Nb", "Nb2", True),
        ("O2", "O4", True),
        ("NbO2", "NbO", False),
    ],
)
def test_dft_reference_composition_checked_before_hull_admission(
    tmp_path, declared_formula, relaxed_symbols, matches
):
    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"))
    path = tmp_path / "reference.extxyz"
    atoms = Atoms(relaxed_symbols)
    write(path, atoms)
    references = ReferenceEnergySet(
        identifier="test",
        method_signature="qe-test",
        backend="qe",
        elemental_energies_eV_per_atom={},
    )
    refinement = CampaignDFTRefinementConfig(
        method_signature="qe-test",
        reference_energies=references,
        reference_phases=[
            ReferenceStructureSpec(
                phase_id="test-phase", formula=declared_formula, structure_path=path
            )
        ],
    )

    def relax(_cfg):
        return ScientificRelaxationResult(
            run_id="test",
            run_directory=str(tmp_path),
            mode=RelaxationMode.DFT,
            status=WorkflowStatus.COMPLETE,
            stages=[
                RelaxationStageResult(
                    stage="dft_relaxation",
                    backend="qe",
                    evidence_level=EvidenceLevel.CONVERGED_DFT,
                    input_structure_path=str(path),
                    optimized_structure_path=str(path),
                    energy_eV=-2.0 * len(atoms),
                    max_force_eV_per_A=0.001,
                    converged=True,
                )
            ],
        )

    def generate():
        return _generate_reference_energies(
            ALConfig.from_yaml(config_path), refinement, tmp_path / "dft", relax
        )

    if matches:
        result, calculations, _ = generate()
        element = atoms.get_chemical_symbols()[0]
        assert result.elemental_energies_eV_per_atom == {element: -2.0}
        assert result.elemental_entries[element].reference_formula == declared_formula
        assert calculations == 1
    else:
        with pytest.raises(ValueError, match="does not match declared formula"):
            generate()
        assert references.elemental_energies_eV_per_atom == {}
        assert references.elemental_entries == {}
        assert references.elemental_reference_candidates == []
        assert references.phase_entries == []


def test_resumed_lower_unary_endpoint_rebases_persisted_compounds(tmp_path):
    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"))
    references = ReferenceEnergySet(
        identifier="test",
        method_signature="qe-test",
        backend="qe",
        elemental_energies_eV_per_atom={"Nb": -10.0, "O": -4.0},
        phase_entries=[
            ReferencePhaseEntry(
                phase_id="compound",
                formula="Nb2O4",
                formation_energy_eV_per_atom=-1.0,
                energy_per_atom_eV=-8.0,
                total_energy_eV=-48.0,
                method_signature="qe-test",
                backend="qe",
                corrections={"energy_correction_eV_per_atom": 1.0},
            ),
            ReferencePhaseEntry(
                phase_id="NbO2-reference",
                formula="NbO2",
                formation_energy_eV_per_atom=-2.0,
                energy_per_atom_eV=-8.0,
                total_energy_eV=-24.0,
                method_signature="qe-test",
                backend="qe",
            ),
        ],
    )
    unary_path = tmp_path / "Nb.extxyz"
    write(unary_path, Atoms("Nb2"))
    refinement = CampaignDFTRefinementConfig(
        method_signature="qe-test",
        reference_energies=references,
        reference_phases=[
            ReferenceStructureSpec(
                phase_id="new-low-Nb",
                formula="Nb",
                structure_path=unary_path,
                energy_correction_eV_per_atom=-1.0,
            ),
        ],
    )
    calls = []

    def relax(cfg):
        calls.append(cfg)
        return ScientificRelaxationResult(
            run_id="test",
            run_directory=str(tmp_path),
            mode=RelaxationMode.DFT,
            status=WorkflowStatus.COMPLETE,
            stages=[
                RelaxationStageResult(
                    stage="dft_relaxation",
                    backend="qe",
                    evidence_level=EvidenceLevel.CONVERGED_DFT,
                    input_structure_path=str(unary_path),
                    optimized_structure_path=str(unary_path),
                    energy_eV=-24.0,
                    max_force_eV_per_A=0.001,
                    converged=True,
                )
            ],
        )

    result, calculations, _ = _generate_reference_energies(
        ALConfig.from_yaml(config_path), refinement, tmp_path / "dft", relax
    )
    assert calculations == 1
    assert result.elemental_energies_eV_per_atom["Nb"] == -13.0
    assert result.phase_entries[0].formation_energy_eV_per_atom == pytest.approx(0.0)
    assert result.phase_entries[1].formation_energy_eV_per_atom == pytest.approx(-1.0)
    assert result.phase_entries[0].total_energy_eV == -48.0
    assert result.phase_entries[0].corrections == {"energy_correction_eV_per_atom": 1.0}
    persisted = ReferenceEnergySet.model_validate_json(result.model_dump_json())
    refinement.reference_energies = persisted
    again, calculations, _ = _generate_reference_energies(
        ALConfig.from_yaml(config_path), refinement, tmp_path / "again", relax
    )
    assert calculations == 0
    assert len(calls) == 1
    assert again.phase_entries == persisted.phase_entries


def test_formula_execution_rejects_missing_pseudopotential_mapping(tmp_path):
    config_path = tmp_path / "al.yaml"
    config_path.write_text(
        _config_yaml(tmp_path, "{Nb: Nb.upf}"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="lacks elements.*O"):
        run_formula_with_active_learning(
            "NbO2",
            str(tmp_path / "formula"),
            config=CampaignFormulaExecutionConfig(
                active_learning_config=config_path,
                phase_policy=PhaseExplorationPolicy(
                    active_learning=True,
                    dft_approved=True,
                ),
            ),
            al_runner=lambda _: None,
            random_seed=0,
        )


def test_formula_execution_supports_vasp_refinement(tmp_path):
    pytest.importorskip("pymatgen")
    config_path = tmp_path / "al-vasp.yaml"
    config_path.write_text(_vasp_config_yaml(tmp_path), encoding="utf-8")
    structure = tmp_path / "NbO2.extxyz"
    oxygen = tmp_path / "O2.extxyz"
    write(
        structure,
        Atoms(["Nb", "O", "O"], positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
    )
    write(oxygen, Atoms(["O", "O"], positions=[[0, 0, 0], [1.2, 0, 0]]))
    mlip_relaxation = RelaxationResult(
        structure_path=str(structure),
        optimized_structure_path=str(structure),
        trajectory_path="",
        log_csv_path="",
        final_energy_eV=-5.0,
        final_max_force_eV_per_A=0.01,
        num_steps=2,
        converged=True,
    )

    def phase_runner(formula, **kwargs):
        composition = parse_composition(formula)
        assert composition is not None
        return PhaseExplorationWorkflowResult(
            composition=formula,
            initial=CompositionExplorationResult(
                composition=composition,
                phase_candidates=[PhaseCandidate(formula=formula, structure_path=str(structure))],
                relaxations=[mlip_relaxation],
            ),
            active_learning_result={"n_dft_calculations": 1},
        )

    observed = []

    def relaxation_runner(cfg):
        assert cfg.dft is not None
        observed.append(cfg.dft)
        is_reference = cfg.structure_path == str(oxygen)
        optimized = oxygen if is_reference else structure
        return ScientificRelaxationResult(
            run_id="vasp-reference" if is_reference else "vasp-relax",
            run_directory=str(tmp_path / "vasp-run"),
            mode=RelaxationMode.DFT,
            status=WorkflowStatus.COMPLETE,
            final_structure_path=str(optimized),
            stages=[
                RelaxationStageResult(
                    stage="dft_relaxation",
                    backend="vasp",
                    evidence_level=EvidenceLevel.CONVERGED_DFT,
                    input_structure_path=str(optimized),
                    optimized_structure_path=str(optimized),
                    energy_eV=-8.0 if is_reference else -20.0,
                    max_force_eV_per_A=0.005,
                    steps=4,
                    converged=True,
                )
            ],
        )

    with pytest.raises(ValueError, match="reference energies use qe.*refinement uses vasp"):
        run_formula_with_active_learning(
            "NbO2",
            str(tmp_path / "formula-vasp-mismatched"),
            config=CampaignFormulaExecutionConfig(
                active_learning_config=config_path,
                phase_policy=PhaseExplorationPolicy(active_learning=False, dft_approved=True),
                dft_refinement=CampaignDFTRefinementConfig(
                    method_signature="incompatible-test",
                    reference_energies=ReferenceEnergySet(
                        identifier="qe-test",
                        method_signature="incompatible-test",
                        backend="qe",
                        elemental_energies_eV_per_atom={"Nb": -10.0, "O": -4.0},
                    ),
                ),
            ),
            phase_runner=phase_runner,
            relaxation_runner=relaxation_runner,
            random_seed=0,
        )
    with pytest.raises(ValueError, match="lack backend provenance"):
        run_formula_with_active_learning(
            "NbO2",
            str(tmp_path / "formula-vasp-legacy-references"),
            config=CampaignFormulaExecutionConfig(
                active_learning_config=config_path,
                phase_policy=PhaseExplorationPolicy(active_learning=False, dft_approved=True),
                dft_refinement=CampaignDFTRefinementConfig(
                    method_signature="legacy-test",
                    reference_energies=ReferenceEnergySet(
                        identifier="legacy-test",
                        method_signature="legacy-test",
                        elemental_energies_eV_per_atom={"Nb": -10.0, "O": -4.0},
                    ),
                ),
            ),
            phase_runner=phase_runner,
            relaxation_runner=relaxation_runner,
            random_seed=0,
        )

    result = run_formula_with_active_learning(
        "NbO2",
        str(tmp_path / "formula-vasp"),
        config=CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            phase_policy=PhaseExplorationPolicy(active_learning=False, dft_approved=True),
            exploration_kwargs={"degeneracy_tol_eV_per_atom": 0.025},
            dft_refinement=CampaignDFTRefinementConfig(
                method_signature="vasp-pbe-test-v1",
                reference_energies=ReferenceEnergySet(
                    identifier="vasp-test",
                    method_signature="vasp-pbe-test-v1",
                    backend="vasp",
                    elemental_energies_eV_per_atom={"Nb": -10.0},
                ),
                reference_phases=[
                    ReferenceStructureSpec(
                        phase_id="O2",
                        formula="O2",
                        structure_path=oxygen,
                        relax_cell=False,
                        settings={"ispin": 2, "extra_incar": {"MAGMOM": "2*1.0"}},
                    )
                ],
            ),
        ),
        phase_runner=phase_runner,
        relaxation_runner=relaxation_runner,
        random_seed=0,
    )

    assert len(observed) == 2
    reference_dft, dft = observed
    assert reference_dft.settings["ispin"] == 2
    assert reference_dft.settings["extra_incar"] == {"LMAXMIX": "4", "MAGMOM": "2*1.0"}
    assert dft.backend == "vasp"
    assert dft.launcher[0:3] == ["bash", str(tmp_path / "vasp-wrapper.sh"), "."]
    assert dft.launcher[3:] == [
        str(tmp_path / "vasp_std"),
        "{nodes}",
        "{ranks_per_node}",
        "{threads_per_rank}",
    ]
    assert dft.launcher_argv("vasp_std")[3:] == [str(tmp_path / "vasp_std"), "1", "4", "8"]
    assert dft.launch_environment("vasp_std")["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert dft.settings["encut_ev"] == 600
    assert dft.settings["ismear"] == 0
    assert dft.settings["extra_incar"]["LMAXMIX"] == "4"
    assert "IBRION" not in dft.settings["extra_incar"]
    assert result.initial.stability.ranking_mode == "convex_hull_ranking"
    assert result.initial.stability.degeneracy_tolerance_eV_per_atom == 0.025
    assert result.active_learning_result["dft_refinement"]["candidate_calculations"] == 1


@pytest.mark.parametrize("validation_fraction", [0.0, 0.2])
def test_formula_execution_applies_retraining_and_promotion(
    tmp_path, monkeypatch, validation_fraction
):
    import matsim_agents.workflows.multi_formula.formula_execution as execution

    config_path = tmp_path / "al.yaml"
    config_path.write_text(
        _config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"),
        encoding="utf-8",
    )
    validation_set = tmp_path / "held-out.extxyz"
    validation_set.touch()
    checkpoint = tmp_path / "promoted" / "inference_ckpt.pt"
    observed = {}

    def al_runner(cfg):
        observed["trainer"] = cfg.trainer.model_dump()
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        state_dir = cfg.loop.out_dir / "iteration_0000"
        state_dir.mkdir(parents=True)
        (state_dir / "state.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "n_dft_converged": 2,
                    "n_dft_failed": 0,
                    "model_promoted": True,
                    "new_logdir": str(checkpoint),
                    "candidate_uncertainty": {"md-001": 0.75},
                    "timings_sec": {"total": 60.0},
                }
            ),
            encoding="utf-8",
        )

    def phase_runner(
        formula,
        *,
        policy,
        output_dir,
        exploration_kwargs,
        active_learning_runner,
    ):
        al_result = active_learning_runner(
            formula, output_dir, True, policy.promote_model, policy.promotion_approved
        )
        return _empty_result(formula, al_result)

    def capture_cross_model(_exploration, configs, **_kwargs):
        observed["post_promotion_model"] = configs[0].mlip.model_name
        return {"models": {}, "ranking_disagreement": False, "rankings": {}}

    monkeypatch.setattr(execution, "_cross_model_scores", capture_cross_model)

    result = run_formula_with_active_learning(
        "NbO2",
        str(tmp_path / "formula"),
        config=CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            phase_policy=PhaseExplorationPolicy(
                active_learning=True,
                retrain_mlip=True,
                reevaluate_after_retraining=True,
                promote_model=True,
                promotion_approved=True,
                dft_approved=True,
                retraining_approved=True,
            ),
            retraining=CampaignRetrainingConfig(
                epochs=3,
                promotion_min_relative_improvement=0.1,
                promote_model=True,
                promotion_approved=True,
                validation_set=validation_set if validation_fraction == 0 else None,
                validation_fraction=validation_fraction,
            ),
        ),
        al_runner=al_runner,
        phase_runner=phase_runner,
        random_seed=0,
    )

    assert observed["trainer"]["enabled"] is True
    assert "train_script" not in observed["trainer"]
    assert observed["trainer"]["epochs_per_iter"] == 3
    assert "promotion_max_relative_regression" not in observed["trainer"]
    assert observed["trainer"]["promotion_min_relative_improvement"] == 0.1
    assert observed["trainer"]["promote_model"] is True
    assert observed["trainer"]["validation_set"] == (
        validation_set if validation_fraction == 0 else None
    )
    assert observed["trainer"]["validation_fraction"] == validation_fraction
    assert result.model_promoted is True
    assert result.active_learning_result["promoted_model_path"] == str(checkpoint)
    assert result.active_learning_result["exploration_kwargs"] == {
        "mlip": UMAConfig(model_name=str(checkpoint), task_name="omat", device="cuda").model_dump(
            mode="json"
        )
    }
    assert result.active_learning_result["md_candidate_uncertainty"] == {"md-001": 0.75}
    assert result.active_learning_result["candidate_uncertainty"] == {}
    assert observed["post_promotion_model"] == str(checkpoint)


def test_campaign_hydragnn_override_discovers_checkpoint_in_promoted_logdir(tmp_path):
    import matsim_agents.workflows.multi_formula.formula_al as execution

    promoted = tmp_path / "promoted-model"
    cfg = SimpleNamespace(
        mlip=HydraGNNConfig(logdir=tmp_path / "incumbent", checkpoint="incumbent.pk")
    )

    execution._apply_model_override(cfg, str(promoted))

    assert cfg.mlip.logdir == promoted
    assert cfg.mlip.checkpoint is None
    assert _exploration_kwargs(cfg, {}, generation_seed=0)["mlip"].checkpoint is None


def test_promoted_mace_checkpoint_disables_incompatible_dispersion(tmp_path):
    cfg = SimpleNamespace(mlip=MACEConfig(family="mace_mp", model="medium", dispersion=True))

    import matsim_agents.workflows.multi_formula.formula_al as execution

    execution._apply_model_override(cfg, str(tmp_path / "promoted.model"))

    assert cfg.mlip.family == "checkpoint"
    assert cfg.mlip.dispersion is False
    assert _exploration_kwargs(cfg, {}, generation_seed=0)["mlip"].dispersion is False


def test_mace_promotion_uses_checkpoint_for_post_retraining_exploration(tmp_path):
    config_path = tmp_path / "al.yaml"
    config_path.write_text(
        _config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}").replace(
            "backend: uma\n  model_name: uma-s-1p1\n  task_name: omat\n  device: cuda",
            "backend: mace\n  family: mace_mp\n  model: medium\n  device: cuda",
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "promoted.model"
    observed = {}

    def al_runner(cfg):
        state_dir = cfg.loop.out_dir / "iteration_0000"
        state_dir.mkdir(parents=True)
        (state_dir / "state.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "model_promoted": True,
                    "new_logdir": str(checkpoint),
                }
            ),
            encoding="utf-8",
        )

    def phase_runner(formula, *, policy, output_dir, exploration_kwargs, active_learning_runner):
        assert policy.promote_model is True
        assert policy.promotion_approved is True
        result = active_learning_runner(
            formula, output_dir, True, policy.promote_model, policy.promotion_approved
        )
        observed.update(result["exploration_kwargs"])
        return _empty_result(formula, result)

    validation_set = tmp_path / "validation.extxyz"
    validation_set.touch()
    run_formula_with_active_learning(
        "NbO2",
        str(tmp_path / "formula"),
        config=CampaignFormulaExecutionConfig(
            active_learning_config=config_path,
            phase_policy=PhaseExplorationPolicy(
                active_learning=True,
                retrain_mlip=True,
                dft_approved=True,
                retraining_approved=True,
            ),
            retraining=CampaignRetrainingConfig(
                promote_model=True,
                promotion_approved=True,
                validation_set=validation_set,
            ),
        ),
        al_runner=al_runner,
        phase_runner=phase_runner,
        random_seed=0,
    )

    promoted = observed["mlip"]
    assert promoted["backend"] == "mace"
    assert promoted["family"] == "checkpoint"
    assert promoted["model"] == str(checkpoint)
    assert promoted["dispersion"] is False


def test_retraining_rejects_unapproved_promotion(tmp_path):
    with pytest.raises(ValueError, match="promotion requires explicit approval"):
        CampaignRetrainingConfig(promote_model=True)


@pytest.mark.parametrize("controls", [(False, True), (True, False)])
def test_campaign_callback_rejects_promotion_control_mismatch_before_al(tmp_path, controls):
    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"))
    calls = []

    def phase_runner(formula, *, output_dir, active_learning_runner, **_kwargs):
        return active_learning_runner(formula, output_dir, True, *controls)

    with pytest.raises(ValueError, match="phase promotion policy"):
        run_formula_with_active_learning(
            "NbO2",
            str(tmp_path / "formula"),
            config=CampaignFormulaExecutionConfig(
                active_learning_config=config_path,
                phase_policy=PhaseExplorationPolicy(
                    active_learning=True,
                    retrain_mlip=True,
                    promote_model=True,
                    dft_approved=True,
                    retraining_approved=True,
                    promotion_approved=True,
                ),
                retraining=CampaignRetrainingConfig(
                    promote_model=True,
                    promotion_approved=True,
                    validation_fraction=0.2,
                ),
            ),
            al_runner=lambda cfg: calls.append(cfg),
            phase_runner=phase_runner,
            random_seed=0,
        )
    assert calls == []


def test_retraining_requires_held_out_promotion_data(tmp_path):
    with pytest.raises(ValueError, match="requires a held-out"):
        CampaignRetrainingConfig(promote_model=True, promotion_approved=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        CampaignRetrainingConfig(
            validation_set=tmp_path / "held-out.extxyz",
            validation_fraction=0.2,
        )


def test_dft_refinement_rejects_missing_reference_structure(tmp_path):
    with pytest.raises(ValueError, match="reference structures do not exist"):
        CampaignDFTRefinementConfig(
            method_signature="qe-test-v1",
            reference_phases=[
                ReferenceStructureSpec(
                    phase_id="Nb",
                    formula="Nb",
                    structure_path=tmp_path / "missing.extxyz",
                )
            ],
        )


def test_dft_refinement_rejects_legacy_reference_inputs():
    with pytest.raises(ValidationError, match="reference_structures"):
        CampaignDFTRefinementConfig(
            method_signature="qe-test-v1",
            reference_structures={},
        )
    with pytest.raises(ValidationError, match="reference_relax_cell"):
        CampaignDFTRefinementConfig(
            method_signature="qe-test-v1",
            reference_relax_cell={},
        )
    with pytest.raises(ValidationError, match="path"):
        ReferenceStructureSpec.model_validate(
            {"phase_id": "Nb", "formula": "Nb", "path": "/tmp/Nb.extxyz"}
        )


def test_hydragnn_model_identifier_includes_checkpoint(tmp_path):
    def config(checkpoint):
        return SimpleNamespace(
            mlip=HydraGNNConfig(logdir=tmp_path / "model", checkpoint=checkpoint)
        )

    assert _model_identifier(config("best.pt")) != _model_identifier(config("latest.pt"))
    assert "checkpoint=auto/latest" in _model_identifier(config(None))


def test_model_identifier_includes_calculator_settings(tmp_path):
    for base, change in [
        (UMAConfig(model_name="uma-s-1p1", task_name="omat"), {"precision": "fp64"}),
        (MACEConfig(family="mace_mp", model="medium"), {"dispersion": True}),
        (HydraGNNConfig(logdir=tmp_path / "hydragnn", checkpoint="best.pt"), {"radius": 6.0}),
    ]:
        changed = base.model_copy(update=change)
        assert _model_identifier(SimpleNamespace(mlip=base)) != _model_identifier(
            SimpleNamespace(mlip=changed)
        )


def test_relaxation_energy_ranking_normalizes_cell_size(tmp_path):
    small_path = tmp_path / "small.extxyz"
    large_path = tmp_path / "large.extxyz"
    write(small_path, Atoms("NbO", positions=[[0, 0, 0], [1, 0, 0]]))
    write(
        large_path,
        Atoms("Nb2O2", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
    )
    small = RelaxationResult(
        structure_path=str(small_path),
        optimized_structure_path=str(small_path),
        trajectory_path="",
        log_csv_path="",
        final_energy_eV=-6.0,
        final_max_force_eV_per_A=0.0,
        num_steps=1,
        converged=True,
    )
    large = small.model_copy(
        update={"optimized_structure_path": str(large_path), "final_energy_eV": -10.0}
    )

    assert sorted([large, small], key=_relaxation_energy_per_atom) == [small, large]


def test_latest_promoted_model_recovers_checkpoint_from_state(tmp_path):
    campaign = CampaignState(
        campaign_id="resume",
        element_set=["Nb", "O"],
        formula_policy=FormulaGenerationPolicy(
            elements=["Nb", "O"],
            require_charge_balance=False,
        ),
        formula_runs={
            "NbO2": FormulaRunRecord(
                formula="NbO2",
                status=WorkflowStatus.COMPLETE,
                iteration=2,
                model_promoted=False,
                promoted_checkpoint=str(tmp_path / "inference_ckpt.pt"),
                promotion_sequence=0,
            ),
            "NbO": FormulaRunRecord(
                formula="NbO",
                status=WorkflowStatus.COMPLETE,
                iteration=3,
                promoted_checkpoint=str(tmp_path / "older.pt"),
            ),
        },
    )

    assert latest_promoted_model(campaign) == str(tmp_path / "inference_ckpt.pt")


def test_formula_execution_releases_exploration_models_before_active_learning(
    tmp_path, monkeypatch
):
    from matsim_agents.workflows.multi_formula import formula_execution

    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    events = []

    class Pool:
        def close(self):
            events.append("close")

    monkeypatch.setattr(formula_execution, "_formula_mlip_pool", lambda cfg, root: (Pool(), None))
    monkeypatch.setattr(
        formula_execution, "release_device_memory", lambda: events.append("release")
    )

    def al_runner(cfg):
        events.append("active_learning")
        raise RuntimeError("stop after active learning starts")

    def phase_runner(formula, *, policy, output_dir, exploration_kwargs, active_learning_runner):
        assert isinstance(exploration_kwargs["mlip_pool"], Pool)
        events.append("explore")
        active_learning_runner(formula, output_dir, False, False, False)

    with pytest.raises(RuntimeError, match="stop after active learning starts"):
        run_formula_with_active_learning(
            "NbO2",
            str(tmp_path / "formula"),
            config=CampaignFormulaExecutionConfig(
                active_learning_config=config_path,
                phase_policy=PhaseExplorationPolicy(active_learning=True, dft_approved=True),
            ),
            al_runner=al_runner,
            phase_runner=phase_runner,
            random_seed=0,
        )
    assert events == ["explore", "close", "release", "active_learning", "close"]


def test_campaign_driver_mlip_work_runs_on_the_mlip_device(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from matsim_agents.workflows.multi_formula import formula_execution

    config_path = tmp_path / "al.yaml"
    config_path.write_text(_config_yaml(tmp_path, "{Nb: Nb.upf, O: O.upf}"), encoding="utf-8")
    events = []

    class Pool:
        def close(self):
            pass

    placement = object()
    monkeypatch.setattr(
        formula_execution, "_formula_mlip_pool", lambda cfg, root: (Pool(), placement)
    )

    @contextmanager
    def on_device(value):
        events.append(("enter", value is placement))
        try:
            yield 1
        finally:
            events.append(("exit",))

    def scoring(*args, **kwargs):
        events.append(("score",))
        raise RuntimeError("stop after scoring")

    monkeypatch.setattr(formula_execution, "driver_on_mlip_device", on_device)
    monkeypatch.setattr(formula_execution, "_score_relaxed_candidate_uncertainty", scoring)

    def phase_runner(formula, *, policy, output_dir, exploration_kwargs, active_learning_runner):
        return _empty_result(formula, {})

    with pytest.raises(RuntimeError, match="stop after scoring"):
        formula_execution.run_formula_with_active_learning(
            "NbO2",
            str(tmp_path / "formula"),
            config=CampaignFormulaExecutionConfig(
                active_learning_config=config_path,
                phase_policy=PhaseExplorationPolicy(active_learning=False, dft_approved=True),
            ),
            phase_runner=phase_runner,
            random_seed=0,
        )
    assert events == [("enter", True), ("score",), ("exit",)]


def test_generation_action_carries_the_attempt_generation_seed():
    from types import SimpleNamespace

    from matsim_agents.backends.mlip.config import MACEConfig
    from matsim_agents.science.structures.seed_structures import SeedGenerationAction

    action = SeedGenerationAction(
        action_id="a", formula="NbO", formula_units=1, pyxtal_count=1, random_seed=1
    )
    cfg = SimpleNamespace(mlip=MACEConfig(device="cpu"))

    values = _exploration_kwargs(cfg, {"generation_action": action}, generation_seed=77)

    assert values["random_seed"] is None
    assert values["generation_action"].random_seed == 77
    assert action.random_seed == 1


def test_formula_runner_adopts_a_promotion_committed_before_a_failure(tmp_path, monkeypatch):
    config = CampaignFormulaExecutionConfig(
        active_learning_config=tmp_path / "unused.yaml",
        phase_policy=PhaseExplorationPolicy(),
        model_override="foundation.ckpt",
    )
    promoted = str(tmp_path / "promoted.ckpt")

    def run(formula, output_dir, *, config, random_seed):
        iteration = Path(output_dir) / "active_learning" / "iteration_0000"
        iteration.mkdir(parents=True)
        (iteration / "state.json").write_text(
            json.dumps({"status": "complete", "model_promoted": True, "new_logdir": promoted})
        )
        raise RuntimeError("DFT refinement failed after promotion")

    monkeypatch.setattr(
        "matsim_agents.workflows.multi_formula.formula_execution.run_formula_with_active_learning",
        run,
    )
    with pytest.raises(RuntimeError, match="after promotion"):
        make_formula_runner(config)("NbO", str(tmp_path / "attempt"), random_seed=0)
    assert config.model_override == promoted
