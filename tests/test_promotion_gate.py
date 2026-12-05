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

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write

from matsim_agents.backends.mlip.config import UMAConfig
from matsim_agents.workflows.active_learning.config import TrainerConfig
from matsim_agents.workflows.active_learning.evaluate import (
    EvalMetrics,
    assess_promotion,
    evaluate_frames,
    evaluate_promotion_candidate,
)


def _metrics(
    *,
    energy_mae: float,
    force_mae: float,
    model_path: str,
    energy_frames: int = 10,
    force_frames: int = 10,
) -> EvalMetrics:
    return EvalMetrics(
        backend="uma",
        model_path=model_path,
        iteration=1,
        test_set="held-out.extxyz",
        n_frames_total=10,
        n_frames_evaluated=10,
        n_energy_frames_evaluated=energy_frames,
        n_force_frames_evaluated=force_frames,
        n_atoms_total=80,
        energy_mae_eV=0.5,
        energy_rmse_eV=0.6,
        energy_mae_eV_per_atom=energy_mae,
        energy_rmse_eV_per_atom=energy_mae,
        formation_energy_mae_eV_per_atom=energy_mae,
        formation_energy_rmse_eV_per_atom=energy_mae,
        energy_mean_offset_eV_per_atom=0.0,
        force_mae_eV_per_A=force_mae,
        force_rmse_eV_per_A=force_mae,
    )


def _trainer(tmp_path: Path) -> TrainerConfig:
    validation_set = tmp_path / "held-out.extxyz"
    validation_set.touch()
    references = tmp_path / "elemental-references.json"
    references.touch()
    return TrainerConfig(
        enabled=True,
        validation_reference_set=references,
        promote_model=True,
        promotion_approved=True,
        validation_set=validation_set,
        promotion_max_energy_mae_eV_per_atom=0.1,
        promotion_max_force_mae_eV_per_A=0.2,
        promotion_min_evaluated_frames=5,
    )


def test_cross_composition_comparison_requires_pure_element_references(
    monkeypatch: pytest.MonkeyPatch,
    elemental_manifest,
) -> None:
    class CompositionCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["energy"] = float(np.sum(atoms.numbers))
            self.results["forces"] = np.zeros((len(atoms), 3))

    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.make_mlip_calculator",
        lambda _cfg: CompositionCalculator(),
    )
    frames = [
        Atoms("NbTaO", positions=np.zeros((3, 3)), info={"energy": 0.0}),
        Atoms("Nb2O", positions=np.zeros((3, 3)), info={"energy": 0.0}),
    ]
    mlip = UMAConfig()

    with pytest.raises(ValueError, match="elemental reference manifest"):
        evaluate_frames(mlip, frames)

    metrics, _ = evaluate_frames(
        mlip,
        frames,
        elemental_reference_manifest=elemental_manifest({"Nb": 0.0, "Ta": 0.0, "O": 0.0}),
    )
    assert metrics.formation_energy_mae_eV_per_atom == pytest.approx(0.0)


def test_promotion_gate_accepts_accurate_non_regressing_candidate(tmp_path: Path) -> None:
    decision = assess_promotion(
        _metrics(energy_mae=0.04, force_mae=0.08, model_path="candidate"),
        _metrics(energy_mae=0.05, force_mae=0.1, model_path="incumbent"),
        _trainer(tmp_path),
    )

    assert decision.approved is True
    assert decision.reasons == []
    assert decision.candidate_metrics["model_path"] == "candidate"


def test_promotion_gate_rejects_inaccurate_or_regressing_candidate(tmp_path: Path) -> None:
    decision = assess_promotion(
        _metrics(energy_mae=0.11, force_mae=0.11, model_path="candidate"),
        _metrics(energy_mae=0.05, force_mae=0.1, model_path="incumbent"),
        _trainer(tmp_path),
    )

    assert decision.approved is False
    assert any("exceeds limit" in reason for reason in decision.reasons)
    assert any("incumbent regression limit" in reason for reason in decision.reasons)


@pytest.mark.parametrize(
    "energy,force,approved",
    [
        (0.052, 0.104, False),
        (0.05, 0.1, False),
        (0.049, 0.098, False),
        (0.0475, 0.1, True),
        (0.05, 0.095, True),
        (0.04, 0.1001, False),
        (0.0501, 0.08, False),
    ],
)
def test_promotion_requires_five_percent_improvement_without_tradeoffs(
    tmp_path, energy, force, approved
):
    decision = assess_promotion(
        _metrics(energy_mae=energy, force_mae=force, model_path="candidate"),
        _metrics(energy_mae=0.05, force_mae=0.1, model_path="incumbent"),
        _trainer(tmp_path),
    )
    assert decision.approved is approved
    if energy >= 0.049 and force >= 0.098:
        assert any("must improve" in reason for reason in decision.reasons)


@pytest.mark.parametrize("threshold,approved", [(0.01, True), (0.03, False), (0.0, True)])
def test_promotion_improvement_threshold_is_configurable(tmp_path, threshold, approved):
    trainer = _trainer(tmp_path)
    trainer.promotion_min_relative_improvement = threshold
    decision = assess_promotion(
        _metrics(energy_mae=0.049, force_mae=0.1, model_path="candidate"),
        _metrics(energy_mae=0.05, force_mae=0.1, model_path="incumbent"),
        trainer,
    )
    assert decision.approved is approved


@pytest.mark.parametrize("energy,force", [(0.0, 0.0), (0.05, 0.1), (0.05 - 5e-13, 0.1)])
def test_zero_threshold_still_requires_improvement_beyond_noise(tmp_path, energy, force):
    trainer = _trainer(tmp_path)
    trainer.promotion_min_relative_improvement = 0.0
    incumbent_energy, incumbent_force = (0.0, 0.0) if energy == 0 else (0.05, 0.1)
    decision = assess_promotion(
        _metrics(energy_mae=energy, force_mae=force, model_path="candidate"),
        _metrics(energy_mae=incumbent_energy, force_mae=incumbent_force, model_path="incumbent"),
        trainer,
    )
    assert not decision.approved


def test_perfect_energy_can_retain_zero_while_forces_improve(tmp_path):
    decision = assess_promotion(
        _metrics(energy_mae=0.0, force_mae=0.095, model_path="candidate"),
        _metrics(energy_mae=0.0, force_mae=0.1, model_path="incumbent"),
        _trainer(tmp_path),
    )
    assert decision.approved


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01])
@pytest.mark.parametrize("role", ["candidate", "incumbent"])
def test_invalid_mae_prevents_promotion(tmp_path, value, role):
    metrics = {
        "candidate": _metrics(energy_mae=0.04, force_mae=0.08, model_path="candidate"),
        "incumbent": _metrics(energy_mae=0.05, force_mae=0.1, model_path="incumbent"),
    }
    metrics[role].formation_energy_mae_eV_per_atom = value
    decision = assess_promotion(metrics["candidate"], metrics["incumbent"], _trainer(tmp_path))
    assert not decision.approved
    assert any(f"{role} formation_energy" in reason for reason in decision.reasons)


@pytest.mark.parametrize(
    "field,value",
    [
        ("promotion_min_relative_improvement", -0.01),
        ("promotion_min_relative_improvement", 1.01),
        ("promotion_min_relative_improvement", float("nan")),
        ("promotion_min_relative_improvement", float("inf")),
    ],
)
@pytest.mark.parametrize("config_kind", ["trainer", "campaign"])
def test_promotion_policy_rejects_invalid_thresholds(tmp_path, field, value, config_kind):
    from pydantic import ValidationError

    from matsim_agents.workflows.multi_formula.formula_execution import CampaignRetrainingConfig

    config_type = TrainerConfig if config_kind == "trainer" else CampaignRetrainingConfig
    with pytest.raises(ValidationError):
        config_type(**{field: value})


@pytest.mark.parametrize("label", ["energy", "force"])
def test_promotion_gate_requires_enough_frames_for_each_metric(tmp_path: Path, label: str) -> None:
    counts = {f"{label}_frames": 1}
    decision = assess_promotion(
        _metrics(
            energy_mae=0.04,
            force_mae=0.08,
            model_path="candidate",
            **counts,
        ),
        _metrics(energy_mae=0.05, force_mae=0.1, model_path="incumbent"),
        _trainer(tmp_path),
    )

    assert decision.approved is False
    assert any(f"1 {label}-labelled frames" in reason for reason in decision.reasons)


@pytest.mark.parametrize("reference_kind", [None, "training", "validation"])
def test_promotion_requires_distinct_held_out_paths(
    tmp_path: Path, reference_kind: str | None
) -> None:
    training_set = tmp_path / "training.extxyz"
    validation_set = training_set if reference_kind is None else tmp_path / "validation.extxyz"
    reference_set = {
        None: None,
        "training": training_set,
        "validation": validation_set,
    }[reference_kind]
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            validation_set=validation_set,
            validation_reference_set=reference_set,
        )
    )

    with pytest.raises(ValueError, match="held out|must differ"):
        evaluate_promotion_candidate(
            cfg,
            "candidate.pt",
            iteration=1,
            training_set=training_set,
        )


def test_promotion_rejects_training_geometry_copied_to_validation(tmp_path: Path) -> None:
    training_set = tmp_path / "training.extxyz"
    validation_set = tmp_path / "held-out.extxyz"
    training_frame = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.75]], cell=[5, 5, 5], pbc=True)
    validation_frame = training_frame[[1, 0]]
    validation_frame.translate([1.0, 1.0, 1.0])
    write(training_set, training_frame)
    write(validation_set, validation_frame)
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            validation_set=validation_set,
            validation_reference_set=None,
        )
    )

    with pytest.raises(ValueError, match="overlapping geometries"):
        evaluate_promotion_candidate(
            cfg,
            "candidate.pt",
            iteration=1,
            training_set=training_set,
        )


@pytest.mark.parametrize("with_cell", [False, True])
def test_promotion_rejects_rotated_reordered_translated_molecule(tmp_path, with_cell):
    training_set = tmp_path / "training.extxyz"
    validation_set = tmp_path / "validation.extxyz"
    molecule = Atoms(
        "OH2",
        positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.92, 0]],
        cell=[10, 11, 12] if with_cell else None,
        pbc=False,
    )
    duplicate = molecule[[2, 0, 1]]
    duplicate.rotate(37, [1, 2, 3])
    duplicate.translate([5, -2, 7])
    write(training_set, molecule)
    write(validation_set, duplicate)
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(validation_set=validation_set, validation_reference_set=None)
    )
    with pytest.raises(ValueError, match="overlapping geometries"):
        evaluate_promotion_candidate(cfg, "candidate", iteration=1, training_set=training_set)


def test_parity_subsample_keeps_cartesian_components_balanced() -> None:
    from matsim_agents.workflows.active_learning.evaluate import _subsample

    forces = np.tile([1.0, 2.0, 3.0], 19_999)
    kept = _subsample({"f_ref_eV_per_A": forces, "f_pred_eV_per_A": forces}, 20_000, seed=0)

    values = kept["f_ref_eV_per_A"]
    counts = [int((values == component).sum()) for component in (1.0, 2.0, 3.0)]
    assert values.size <= 20_000
    assert counts[0] == counts[1] == counts[2] > 0


def test_parity_subsample_does_not_alias_alternating_species() -> None:
    from matsim_agents.workflows.active_learning.evaluate import _subsample

    # 13,331 atoms alternating between two species; evenly spaced indices would
    # keep only the even (first-species) atoms.
    species = np.repeat(np.arange(13_331) % 2, 3).astype(float)
    kept = _subsample({"f_ref_eV_per_A": species, "f_pred_eV_per_A": species}, 20_000, seed=0)

    per_atom = kept["f_ref_eV_per_A"].reshape(-1, 3)
    assert (per_atom == per_atom[:, :1]).all()
    assert 0.4 < per_atom[:, 0].mean() < 0.6
    repeat = _subsample({"f_ref_eV_per_A": species, "f_pred_eV_per_A": species}, 20_000, seed=0)
    assert np.array_equal(repeat["f_ref_eV_per_A"], kept["f_ref_eV_per_A"])
