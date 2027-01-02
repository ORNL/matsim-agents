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

"""Restore checkpoint-declared elemental baselines at the ASE calculator boundary.

Two declared conventions:

* ``FORMATION_ENERGY_REFERENCE`` -- trained on total-cell formation energies against a
  declared DFT elemental reference manifest (the fine-tunes on campaign data).
* ``HYDRAGNN_PRETRAINING_LABEL`` -- trained on a HydraGNN pretraining dataset's own label,
  ``E_DFT - sum_i c_{Z_i}``, with ``c`` that dataset's per-element linear fit.

In both cases the calculator adds the per-element baseline back and returns DFT total energies.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from pydantic import BaseModel, Field

from matsim_agents.core.energy_conventions import (
    FORMATION_ENERGY_REFERENCE,
    HYDRAGNN_PRETRAINING_LABEL,
)
from matsim_agents.core.energy_references import load_elemental_reference_manifest
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file


class HydraGNNEnergyConvention(BaseModel):
    schema_version: int
    energy_convention: str
    energy_units: str
    energy_normalization: str
    checkpoint: str
    checkpoint_sha256: str
    training_reference_manifest_sha256: str
    elemental_energies_eV_per_atom: dict[str, float] = Field(min_length=1)


def has_declared_hydragnn_checkpoint(logdir: str | Path) -> bool:
    """Recognize declared artifacts; calculator loading still verifies their contents."""
    return (Path(logdir) / "energy-convention.json").is_file()


_CONVENTIONS = (FORMATION_ENERGY_REFERENCE, HYDRAGNN_PRETRAINING_LABEL)
_SUBSET_MANIFEST = "subset-manifest.json"


def _verify_inference_artifacts(logdir: Path, metadata: dict) -> None:
    artifact_hashes = metadata.get("inference_artifact_sha256")
    if not isinstance(artifact_hashes, dict) or "config.json" not in artifact_hashes:
        raise ValueError("HydraGNN checkpoint requires a verified config.json")
    for name, digest in artifact_hashes.items():
        artifact_path = logdir / name
        if (
            Path(name).name != name
            or not artifact_path.is_file()
            or sha256_file(artifact_path) != digest
        ):
            raise ValueError(f"HydraGNN inference artifact hash mismatch: {name}")
    newhead_artifact = logdir / "newhead.json"
    if newhead_artifact.exists() and "newhead.json" not in artifact_hashes:
        raise ValueError("HydraGNN single-head checkpoint requires verified newhead.json")
    if (
        "routed_branches" in metadata
        or "branch_mlp_checkpoint" in metadata
        or "routing.json" in artifact_hashes
        or (logdir / "routing.json").exists()
    ):
        raise ValueError(
            "Routed BranchWeightMLP HydraGNN checkpoints are forbidden; "
            "matsim-agents uses only branch-7 (OMat24)"
        )


def _verify_formation_references(
    logdir: Path, convention: HydraGNNEnergyConvention, metadata: dict
) -> None:
    energies = convention.elemental_energies_eV_per_atom
    snapshot_dir = logdir / "training-reference"
    snapshot_metadata = json.loads((snapshot_dir / "energy-convention.json").read_text())
    reference_manifest_path = snapshot_dir / "elemental-references.json"
    if sha256_file(reference_manifest_path) != convention.training_reference_manifest_sha256:
        raise ValueError("HydraGNN training reference manifest hash mismatch")
    if any(metadata.get(key) != value for key, value in snapshot_metadata.items()):
        raise ValueError("HydraGNN checkpoint convention differs from training provenance")
    _, _, references = load_elemental_reference_manifest(
        reference_manifest_path, required_elements=set(energies)
    )
    if energies != {element: energy / len(atoms) for element, atoms, energy, _ in references}:
        raise ValueError("HydraGNN checkpoint baseline differs from training references")
    if sha256_file(snapshot_dir / "formation.extxyz") != metadata["formation_dataset_sha256"]:
        raise ValueError("HydraGNN formation training snapshot hash mismatch")


def _verify_pretraining_label_references(
    logdir: Path, convention: HydraGNNEnergyConvention
) -> None:
    """The baseline of a pretraining-label model is the dataset's own per-element linear fit."""
    manifest_path = logdir / "training-reference" / _SUBSET_MANIFEST
    if sha256_file(manifest_path) != convention.training_reference_manifest_sha256:
        raise ValueError("HydraGNN training subset manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("energy_label") != HYDRAGNN_PRETRAINING_LABEL:
        raise ValueError(f"{manifest_path} does not declare {HYDRAGNN_PRETRAINING_LABEL}")
    if convention.elemental_energies_eV_per_atom != manifest.get("linear_fit_eV_per_atom"):
        raise ValueError("HydraGNN checkpoint baseline differs from the dataset linear fit")


def save_pretraining_label_convention(
    output_dir: Path,
    checkpoint: Path,
    subset_manifest: Path,
    *,
    inference_metadata: dict | None = None,
) -> Path:
    """Bind a model trained on a dataset's own labels to its checkpoint and subset manifest.

    The calculator adds back ``sum_i c_{Z_i}``, the dataset's linear fit, so it returns the
    dataset's DFT total energies, only for the elements the subset contains.
    """
    snapshot_dir = output_dir / "training-reference"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot = snapshot_dir / _SUBSET_MANIFEST
    atomic_write_text(snapshot, Path(subset_manifest).read_text())
    manifest = json.loads(snapshot.read_text())
    if manifest.get("energy_label") != HYDRAGNN_PRETRAINING_LABEL:
        raise ValueError(f"{subset_manifest} does not declare {HYDRAGNN_PRETRAINING_LABEL}")
    metadata = {
        "schema_version": 1,
        "energy_convention": HYDRAGNN_PRETRAINING_LABEL,
        "energy_units": "eV",
        "energy_normalization": "total_cell",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256_file(checkpoint),
        "training_reference_manifest_sha256": sha256_file(snapshot),
        "elemental_energies_eV_per_atom": manifest["linear_fit_eV_per_atom"],
        "label_source_dataset": manifest["source_dataset"],
        "inference_artifact_sha256": {
            name: sha256_file(output_dir / name)
            for name in ("config.json", "newhead.json")
            if (output_dir / name).exists()
        },
    }
    if inference_metadata is not None:
        metadata.update(inference_metadata)
    path = output_dir / "energy-convention.json"
    atomic_write_text(path, json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return path


def restore_hydragnn_total_energy(calculator, logdir: Path, checkpoint: str | None = None):
    """Leave unmarked foundation models unchanged; verify and restore marked ones."""
    path = logdir / "energy-convention.json"
    if not path.exists():
        if (logdir / "routing.json").exists():
            raise ValueError(
                "Routed BranchWeightMLP HydraGNN checkpoints are forbidden; "
                "matsim-agents uses only branch-7 (OMat24)"
            )
        for metadata_name in ("newhead.json",):
            metadata_path = logdir / metadata_name
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                if "reference_energies" in metadata or "energy_convention" in metadata:
                    raise ValueError(
                        "HydraGNN fine-tuned checkpoint lacks verified energy convention; "
                        "retrain with declared elemental references"
                    )
        return calculator
    convention = HydraGNNEnergyConvention.model_validate_json(path.read_text())
    if (
        convention.schema_version != 1
        or convention.energy_convention not in _CONVENTIONS
        or convention.energy_units != "eV"
        or convention.energy_normalization != "total_cell"
    ):
        raise ValueError("Unsupported HydraGNN checkpoint energy convention")
    checkpoint_path = Path(checkpoint) if checkpoint is not None else Path(convention.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = logdir / checkpoint_path
    if (
        checkpoint_path.name != convention.checkpoint
        or sha256_file(checkpoint_path) != convention.checkpoint_sha256
    ):
        raise ValueError("HydraGNN energy metadata does not match selected checkpoint")
    energies = convention.elemental_energies_eV_per_atom
    if not all(np.isfinite(value) for value in energies.values()):
        raise ValueError("HydraGNN elemental baseline is not finite")
    metadata = json.loads(path.read_text())
    _verify_inference_artifacts(logdir, metadata)
    if convention.energy_convention == FORMATION_ENERGY_REFERENCE:
        _verify_formation_references(logdir, convention, metadata)
    else:
        _verify_pretraining_label_references(logdir, convention)
    if getattr(calculator, "energy_convention", None) == "dft:native_total_energy":
        raise ValueError("HydraGNN elemental baseline has already been restored")

    class TotalEnergyHydraGNNCalculator(Calculator):
        implemented_properties = calculator.implemented_properties
        energy_convention = "dft:native_total_energy"
        elemental_baseline_eV = dict(energies)

        @property
        def directory(self) -> str:
            return calculator.directory

        @directory.setter
        def directory(self, value) -> None:
            self._directory = str(Path(value))
            calculator.directory = value

        def __getattr__(self, name):
            return getattr(calculator, name)

        def reset(self):
            super().reset()
            calculator.reset()

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            symbols = atoms.get_chemical_symbols()
            missing = set(symbols) - energies.keys()
            if missing:
                raise ValueError(
                    f"HydraGNN training references lack coverage for {sorted(missing)}"
                )
            baseline = sum(energies[symbol] for symbol in symbols)
            calculator.calculate(atoms, properties, system_changes)
            self.results = deepcopy(calculator.results)
            for prop in ("energy", "free_energy"):
                if prop not in self.results:
                    continue
                value = self.results[prop]
                value = float(value) + baseline
                if not np.isfinite(value):
                    raise ValueError("HydraGNN reconstructed total energy is not finite")
                self.results[prop] = value

    return TotalEnergyHydraGNNCalculator()
