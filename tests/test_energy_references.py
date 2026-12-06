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

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write

from matsim_agents.backends.mlip.config import UMAConfig
from matsim_agents.core.energy_references import (
    load_elemental_reference_manifest,
    predict_elemental_references,
    validate_dataset_reference_method,
)
from matsim_agents.workflows.active_learning.config import TrainerConfig
from matsim_agents.workflows.active_learning.evaluate import (
    evaluate_frames,
    evaluate_promotion_candidate,
)


def _random_frame():
    from matsim_agents.workflows.active_learning.finetune_eval import EvaluationConfig

    return EvaluationConfig.model_validate(
        {
            "objective": "interpolation among random frames",
            "split": {"strategy": "random_frame", "train_fraction": 0.8, "test_fraction": 0.2},
        }
    )


class OffsetCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, *, compound_error=0.0, **kwargs):
        super().__init__(**kwargs)
        self.compound_error = compound_error
        self.calls = []

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        symbols = atoms.get_chemical_symbols()
        self.calls.append(set(symbols))
        baseline = sum({"Nb": 100.0, "O": -20.0}[symbol] for symbol in symbols)
        bonding = -3.0 if len(set(symbols)) > 1 else 0.0
        error = self.compound_error if bonding else 0.0
        self.results = {
            "energy": baseline + bonding + error,
            "forces": np.zeros((len(atoms), 3)),
        }


def test_formation_comparison_removes_only_elemental_offsets(elemental_manifest, monkeypatch):
    manifest = elemental_manifest({"Nb": -10.0, "O": -5.0})
    calculator = OffsetCalculator(compound_error=0.6)
    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.make_mlip_calculator",
        lambda _cfg: calculator,
    )
    frames = [
        Atoms("NbO2", info={"energy": -23.0}),
        Atoms("Nb2O", info={"energy": -28.0}),
    ]
    metrics, parity = evaluate_frames(
        UMAConfig(),
        frames,
        elemental_reference_manifest=manifest,
    )
    assert calculator.calls[:2] == [{"Nb"}, {"O"}]
    assert metrics.energy_mae_eV_per_atom > 20.0
    assert metrics.formation_energy_mae_eV_per_atom == pytest.approx(0.2)
    assert not hasattr(metrics, "energy_mae_eV_per_atom_shifted")
    assert parity["formation_ref_eV_per_atom"] == pytest.approx([-1.0, -1.0])
    assert parity["formation_pred_eV_per_atom"] == pytest.approx([-0.8, -0.8])
    assert metrics.elemental_reference_provenance["references"]["Nb"][
        "baseline_error_eV_per_atom"
    ] == pytest.approx(110.0)


def test_evaluation_only_probes_required_elements_from_superset_manifest(
    elemental_manifest, monkeypatch
):
    manifest = elemental_manifest({"Nb": -10.0, "O": -5.0, "Ti": -7.0})
    calculator = OffsetCalculator()
    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.make_mlip_calculator",
        lambda _cfg: calculator,
    )
    metrics, _ = evaluate_frames(
        UMAConfig(),
        [Atoms("NbO2", info={"energy": -23.0})],
        elemental_reference_manifest=manifest,
    )
    assert calculator.calls == [{"Nb"}, {"O"}, {"Nb", "O"}]
    assert set(metrics.elemental_reference_provenance["references"]) == {"Nb", "O"}


@pytest.mark.parametrize("defect", ["coverage", "hash", "mixed", "nonfinite", "backend"])
def test_invalid_elemental_references_fail_before_model_predictions(elemental_manifest, defect):
    manifest = elemental_manifest({"Nb": -10.0, "O": -5.0})
    payload = json.loads(manifest.read_text())
    if defect == "coverage":
        del payload["references"]["O"]
    elif defect == "hash":
        payload["references"]["Nb"]["structure_sha256"] = "incorrect"
    elif defect == "mixed":
        payload["references"]["Nb"]["structure_path"] = payload["references"]["O"]["structure_path"]
    elif defect == "nonfinite":
        payload["references"]["Nb"]["energy_eV"] = float("nan")
    else:
        payload["backend"] = "mlip"
    manifest.write_text(json.dumps(payload))
    calculator = OffsetCalculator()
    with pytest.raises(ValueError):
        predict_elemental_references(manifest, calculator, required_elements={"Nb", "O"})
    assert calculator.calls == []


def test_formation_reference_normalizes_molecular_atom_count(elemental_manifest):
    references = predict_elemental_references(
        elemental_manifest({"Nb": -10.0, "O": -5.0}),
        OffsetCalculator(),
        required_elements={"Nb", "O"},
    )
    assert references.dft_eV_per_atom["O"] == -5.0
    assert references.model_eV_per_atom["O"] == -20.0
    assert references.formation_energy(Atoms("NbO2"), 57.0, model=True) == -1.0
    assert references.formation_energy(Atoms("NbO2"), -23.0, model=False) == -1.0


def test_promotion_evaluates_each_models_elemental_baselines(
    tmp_path, elemental_manifest, dataset_method_sidecar, monkeypatch
):
    validation = tmp_path / "held-out.extxyz"
    frame = Atoms("NbO2", info={"energy": -23.0})
    frame.arrays["forces"] = np.zeros((3, 3))
    write(validation, frame)
    reference_manifest = elemental_manifest({"Nb": -10.0, "O": -5.0})
    dataset_method_sidecar(validation, reference_manifest)
    calculators = []

    def build(cfg):
        calculator = OffsetCalculator(compound_error=0.6 if cfg.model_name == "candidate" else 0)
        calculators.append(calculator)
        return calculator

    monkeypatch.setattr("matsim_agents.backends.mlip.calculator.make_mlip_calculator", build)
    cfg = SimpleNamespace(
        mlip=UMAConfig(),
        trainer=TrainerConfig(
            validation_set=validation,
            validation_reference_set=reference_manifest,
        ),
        model_copy=lambda **_kwargs: SimpleNamespace(),
    )
    decision = evaluate_promotion_candidate(
        cfg, "candidate", iteration=1, training_set=tmp_path / "training.extxyz"
    )
    assert len(calculators) == 2
    assert all(calc.calls[:2] == [{"Nb"}, {"O"}] for calc in calculators)
    assert decision.incumbent_metrics["formation_energy_mae_eV_per_atom"] == 0
    assert decision.candidate_metrics["formation_energy_mae_eV_per_atom"] == pytest.approx(0.2)
    assert not decision.approved


def test_missing_manifest_is_not_replaced_by_fitted_offset():
    with pytest.raises(ValueError, match="elemental reference manifest"):
        evaluate_frames(
            UMAConfig(),
            [Atoms("Nb", info={"energy": 0.0})],
        )


def test_force_only_evaluation_needs_neither_elemental_references_nor_model_energies(monkeypatch):
    class ForcesOnlyCalculator(Calculator):
        implemented_properties = ["forces"]

        def calculate(self, atoms=None, properties=("forces",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"forces": np.full((len(atoms), 3), 0.2)}

    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.make_mlip_calculator",
        lambda _cfg: ForcesOnlyCalculator(),
    )
    frame = Atoms("NbO2")
    frame.arrays["forces"] = np.zeros((3, 3))
    metrics, parity = evaluate_frames(UMAConfig(), [frame])
    assert metrics.force_mae_eV_per_A == pytest.approx(0.2)
    assert metrics.n_energy_frames_evaluated == 0
    assert np.isnan(metrics.formation_energy_mae_eV_per_atom)
    assert metrics.elemental_reference_provenance == {}
    assert parity["formation_pred_eV_per_atom"].size == 0


@pytest.mark.parametrize("defect", [None, "backend", "signature", "hash"])
def test_compound_sidecar_method_validation(tmp_path, defect):
    dataset = tmp_path / "compound.extxyz"
    write(dataset, Atoms("NbO2", info={"energy": -23.0}))
    metadata = {
        "dft_backend": "qe",
        "method_signature": "test-dft",
        "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
    }
    if defect == "backend":
        metadata["dft_backend"] = "vasp"
    elif defect == "signature":
        metadata["method_signature"] = "different-dft"
    elif defect == "hash":
        metadata["sha256"] = "wrong"
    dataset.with_suffix(".extxyz.manifest.json").write_text(json.dumps(metadata))
    if defect is None:
        validate_dataset_reference_method(
            dataset, reference_backend="qe", reference_method_signature="test-dft"
        )
    else:
        with pytest.raises(ValueError, match="different DFT methods|hash"):
            validate_dataset_reference_method(
                dataset, reference_backend="qe", reference_method_signature="test-dft"
            )


def test_component_method_validation_rejects_omitted_dataset_species(tmp_path):
    dataset = tmp_path / "compound.extxyz"
    write(dataset, Atoms("NbO2", info={"energy": -23.0}))
    metadata = {
        "dft_backend": "qe",
        "method_signature": "wrong-compound-signature",
        "method_signature_elements": ["Nb"],
        "base_method_signature": "base-dft",
        "element_method_signatures": {"Nb": "nb-dft"},
        "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
    }
    dataset.with_suffix(".extxyz.manifest.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different DFT methods"):
        validate_dataset_reference_method(
            dataset,
            reference_backend="qe",
            reference_method_signature="reference-compound-signature",
            reference_base_method_signature="base-dft",
            reference_element_method_signatures={"Nb": "nb-dft", "O": "o-dft"},
        )


@pytest.mark.parametrize("entrypoint", ["evaluation", "promotion", "finetune"])
@pytest.mark.parametrize("defect", ["missing", "backend", "signature", "hash"])
def test_energy_comparison_rejects_unverified_method_before_inference(
    tmp_path, elemental_manifest, dataset_method_sidecar, monkeypatch, entrypoint, defect
):
    from matsim_agents.workflows.active_learning import finetune_eval

    dataset = tmp_path / "held-out.extxyz"
    frames = [Atoms("NbO2", info={"energy": -23.0}) for _ in range(4)]
    write(dataset, frames)
    reference = elemental_manifest({"Nb": -10.0, "O": -5.0})
    if defect != "missing":
        sidecar = dataset_method_sidecar(dataset, reference)
        metadata = json.loads(sidecar.read_text())
        key = {"backend": "dft_backend", "signature": "method_signature", "hash": "sha256"}[defect]
        metadata[key] = "incorrect"
        sidecar.write_text(json.dumps(metadata))

    def unexpected_model(_cfg):
        pytest.fail("invalid DFT provenance must fail before model construction")

    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.make_mlip_calculator", unexpected_model
    )
    monkeypatch.setattr(finetune_eval, "_enforce_device_visibility", lambda _device: None)
    mlip = UMAConfig()
    with pytest.raises(ValueError, match="dataset sidecar|different DFT methods|hash"):
        if entrypoint == "evaluation":
            evaluate_frames(
                mlip, frames, test_set_label=str(dataset), elemental_reference_manifest=reference
            )
        elif entrypoint == "promotion":
            cfg = SimpleNamespace(
                mlip=mlip,
                trainer=TrainerConfig(validation_set=dataset, validation_reference_set=reference),
                model_copy=lambda **_kwargs: SimpleNamespace(),
            )
            evaluate_promotion_candidate(
                cfg, "candidate", iteration=1, training_set=tmp_path / "training.extxyz"
            )
        else:
            finetune_eval.run_finetune_endpoints(
                dataset,
                tmp_path / "campaign",
                mlip={"backend": "uma", "device": "cpu"},
                elemental_reference_manifest=reference,
                evaluation=_random_frame(),
                seed=0,
            )


@pytest.mark.parametrize("reuse_defect", [None, "missing", "hash"])
def test_finetune_split_preserves_verified_method(
    tmp_path, elemental_manifest, dataset_method_sidecar, monkeypatch, reuse_defect
):
    from matsim_agents.workflows.active_learning import finetune_eval

    dataset = tmp_path / "dataset.extxyz"
    # Distinct geometries: identical frames in train and test are rejected as leakage.
    write(
        dataset,
        [
            Atoms(
                "NbO2",
                positions=[[0, 0, 0], [1.8 + 0.1 * i, 0, 0], [0, 1.8, 0]],
                info={"energy": -23.0},
            )
            for i in range(4)
        ],
    )
    reference = elemental_manifest({"Nb": -10.0, "O": -5.0})
    dataset_method_sidecar(dataset, reference)
    output = tmp_path / "campaign"
    monkeypatch.setattr(finetune_eval, "_enforce_device_visibility", lambda _device: None)

    class StopBeforeTraining(Exception):
        pass

    def check_split(*_args, **_kwargs):
        for path in (output / "split/train.extxyz", output / "split/test.extxyz"):
            metadata = json.loads(path.with_suffix(".extxyz.manifest.json").read_text())
            assert metadata["split_role"] == (
                "training_pool" if path.name == "train.extxyz" else "test"
            )
            validate_dataset_reference_method(
                path,
                reference_backend="qe",
                reference_method_signature="synthetic-dft",
                require_sidecar=True,
            )
        raise StopBeforeTraining

    monkeypatch.setattr(finetune_eval.UMAFineTune, "endpoints", check_split)
    kwargs = dict(
        mlip={"backend": "uma", "device": "cpu"},
        elemental_reference_manifest=reference,
        evaluation=_random_frame(),
    )
    with pytest.raises(StopBeforeTraining):
        finetune_eval.run_finetune_endpoints(str(dataset), output, **kwargs, seed=0)
    if reuse_defect is not None:
        test_path = output / "split/test.extxyz"
        if reuse_defect == "missing":
            test_path.with_suffix(".extxyz.manifest.json").unlink()
        else:
            with test_path.open("a") as stream:
                stream.write("\n")
        with pytest.raises(ValueError, match="dataset sidecar|hash|changed"):
            finetune_eval.run_finetune_endpoints(dataset, output, eval_only=True, **kwargs, seed=0)
    else:
        with pytest.raises(StopBeforeTraining):
            finetune_eval.run_finetune_endpoints(dataset, output, eval_only=True, **kwargs, seed=0)


@pytest.mark.parametrize("backend", ["uma", "mace"])
def test_non_hydragnn_finetune_accepts_minimal_method_sidecar(
    tmp_path, elemental_manifest, monkeypatch, backend
):
    from matsim_agents.workflows.active_learning import finetune_eval

    dataset = tmp_path / "dataset.extxyz"
    # Distinct geometries: identical frames in train and test are rejected as leakage.
    write(
        dataset,
        [
            Atoms(
                "NbO2",
                positions=[[0, 0, 0], [1.8 + 0.1 * i, 0, 0], [0, 1.8, 0]],
                info={"energy": -23.0},
            )
            for i in range(4)
        ],
    )
    reference = elemental_manifest({"Nb": -10.0, "O": -5.0})
    dataset.with_suffix(".extxyz.manifest.json").write_text(
        json.dumps(
            {
                "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "dft_backend": "qe",
                "method_signature": "synthetic-dft",
                "energy_reference": "qe:native_total_energy",
            }
        )
    )
    output = tmp_path / "campaign"
    monkeypatch.setattr(finetune_eval, "_enforce_device_visibility", lambda _device: None)

    class StopBeforeTraining(Exception):
        pass

    def check_split(*_args, **_kwargs):
        for path in (output / "split/train.extxyz", output / "split/test.extxyz"):
            validate_dataset_reference_method(
                path,
                reference_backend="qe",
                reference_method_signature="synthetic-dft",
                require_sidecar=True,
            )
        raise StopBeforeTraining

    recipe = {"uma": finetune_eval.UMAFineTune, "mace": finetune_eval.MACEFineTune}[backend]
    monkeypatch.setattr(recipe, "endpoints", check_split)
    with pytest.raises(StopBeforeTraining):
        finetune_eval.run_finetune_endpoints(
            dataset,
            output,
            mlip={"backend": backend, "device": "cpu"},
            elemental_reference_manifest=reference,
            evaluation=_random_frame(),
            seed=0,
        )


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"backend": "qe", "method_signature": 1, "references": {}},
        {"backend": "qe", "method_signature": "dft", "references": {"Nb": None}},
        {
            "backend": "qe",
            "method_signature": "dft",
            "references": {"Nb": {"structure_path": "Nb.extxyz", "energy_eV": True}},
        },
    ],
)
def test_malformed_manifest_has_explicit_validation_error(tmp_path, payload):
    manifest = tmp_path / "malformed.json"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_elemental_reference_manifest(manifest, required_elements=set())


def test_multiple_reference_geometries_are_rejected(elemental_manifest):
    from ase.io import write

    manifest = elemental_manifest({"Nb": -10.0})
    geometry = (
        manifest.parent / json.loads(manifest.read_text())["references"]["Nb"]["structure_path"]
    )
    write(geometry, [Atoms("Nb"), Atoms("Nb")])
    with pytest.raises(ValueError, match="exactly one geometry"):
        load_elemental_reference_manifest(manifest, required_elements={"Nb"})


def test_finetune_campaign_checks_reference_coverage_before_training(
    tmp_path, elemental_manifest, monkeypatch
):
    from matsim_agents.workflows.active_learning import finetune_eval

    dataset = tmp_path / "dataset.extxyz"
    # Distinct geometries: identical frames in train and test are rejected as leakage.
    write(
        dataset,
        [
            Atoms(
                "NbO2",
                positions=[[0, 0, 0], [1.8 + 0.1 * i, 0, 0], [0, 1.8, 0]],
                info={"energy": -23.0},
            )
            for i in range(4)
        ],
    )
    monkeypatch.setattr(finetune_eval, "_enforce_device_visibility", lambda _device: None)
    with pytest.raises(ValueError, match="coverage"):
        finetune_eval.run_finetune_endpoints(
            dataset,
            tmp_path / "campaign",
            mlip={"backend": "uma", "device": "cpu"},
            elemental_reference_manifest=elemental_manifest({"Nb": -10.0}),
            evaluation=_random_frame(),
            seed=0,
        )
    assert not (tmp_path / "campaign/ft").exists()
    assert not (tmp_path / "campaign/split/train.extxyz").exists()
