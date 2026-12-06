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

"""Validation and immutable manifests for DFT-labelled active-learning data."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from matsim_agents.core.energy_conventions import FORMATION_ENERGY_REFERENCE, native_total_energy
from matsim_agents.core.hashing import sha256_file
from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY, validated_moments


class DatasetValidationSummary(BaseModel):
    accepted: int = 0
    rejected: int = 0
    duplicate: int = 0
    rejection_reasons: list[str] = Field(default_factory=list)


class DatasetManifest(BaseModel):
    dataset_id: str
    created_at_utc: str
    path: str
    sha256: str
    dft_backend: str
    method_signature: str | None = None
    method_signature_elements: list[str] | None = None
    base_method_signature: str | None = None
    element_method_signatures: dict[str, str] | None = None
    energy_reference: str
    parent_dataset_id: str | None = None
    split_role: str = "training_pool"
    validation: DatasetValidationSummary


def structure_identity(atoms: Any) -> str:
    """Hash geometry independent of ordering/translation and molecular rotations."""
    return _canonical_sites_hash(atoms, None)


def _canonical_sites_hash(atoms: Any, site_labels: list[tuple[float, ...]] | None) -> str:
    """Canonical hash of the sites, each optionally carrying a label (its moment).

    A label travels with its site through the same canonicalization (sorting, choice of
    origin, molecular environments), so it is part of the arrangement rather than a
    separate multiset. Without labels this is the geometry hash.
    """
    import numpy as np

    numbers = np.asarray(atoms.numbers, dtype=int)
    species = [
        (int(number),) if site_labels is None else (int(number), *site_labels[index])
        for index, number in enumerate(numbers)
    ]
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if not pbc.any():
        positions = np.asarray(atoms.positions, dtype=float)
        distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
        environments = sorted(
            (
                site[0] if site_labels is None else list(site),
                sorted(
                    (*other, round(float(distance), 6))
                    for other, distance in zip(species, row, strict=True)
                ),
            )
            for site, row in zip(species, distances, strict=True)
        )
        payload = {"environments": environments, "pbc": pbc.tolist()}
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    scaled = np.asarray(atoms.get_scaled_positions(wrap=False))
    scaled[:, pbc] = np.mod(scaled[:, pbc], 1.0)
    metric = np.asarray(atoms.cell) @ np.asarray(atoms.cell).T
    origins = scaled if len(scaled) else np.zeros((1, 3))
    representations: list[str] = []
    for origin in origins:
        shifted = scaled - origin
        shifted[:, pbc] = np.mod(shifted[:, pbc], 1.0)
        sites = sorted(
            (*site, *(round(float(value), 8) for value in position))
            for site, position in zip(species, shifted, strict=True)
        )
        payload = {
            "sites": sites,
            "metric": np.round(metric, decimals=8).tolist(),
            "pbc": pbc.tolist(),
        }
        representations.append(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return hashlib.sha256(min(representations).encode("utf-8")).hexdigest()


def _label_moments(frame: Any, atoms: Any):
    moments = getattr(frame, "magmoms_muB", None)
    if moments is None:
        moments = atoms.arrays.get("magmoms")
    if moments is None:
        results = getattr(getattr(atoms, "calc", None), "results", None) or {}
        moments = results.get("magmoms")
    return moments


# Moments that agree to this many decimals (muB) are the same label; all-zero is nonmagnetic.
LABEL_MOMENT_DECIMALS = 3


def label_identity(frame: Any, *, start_pattern: bool = False) -> str:
    """Duplicate key of a DFT label: the geometry, plus its magnetic state when it has one.

    Labels of one geometry in different magnetic states (nonmagnetic, ferromagnetic,
    antiferromagnetic) are distinct labels. Each site's moment (rounded to
    ``LABEL_MOMENT_DECIMALS``) is canonicalized together with its element and position, so
    two spin arrangements on one geometry share a key only when a translation and atom
    reordering maps one onto the other. All-zero or unrecorded moments add nothing, so a
    nonmagnetic label keys by geometry alone.

    ``start_pattern`` adds each site's starting direction (``STARTING_MOMENTS_ARRAY``): for a
    moment-size head the start is a model input, so an FM or AFM start that converged to zero
    moments is a different input from the NM label of the same geometry.
    """
    import numpy as np

    atoms = getattr(frame, "atoms", frame)
    n = len(atoms)
    columns = {}
    moments = _label_moments(frame, atoms)
    if moments is not None:
        # Malformed or nonfinite moments raise, so validate_labelled_frames rejects the label.
        rounded = np.round(validated_moments(moments, n).reshape(n, -1), LABEL_MOMENT_DECIMALS)
        if rounded.any():
            columns["magnetic"] = rounded + 0.0
    start = atoms.arrays.get(STARTING_MOMENTS_ARRAY) if start_pattern else None
    if start is not None:
        start = validated_moments(start, n).reshape(n, -1)
        norm = np.linalg.norm(start, axis=1, keepdims=True)
        directions = np.divide(start, norm, out=np.zeros_like(start), where=norm > 0)
        if directions.any():
            columns["start"] = np.round(directions, LABEL_MOMENT_DECIMALS) + 0.0
    if not columns:
        return structure_identity(atoms)
    labels = [tuple(map(float, row)) for row in np.hstack(list(columns.values()))]
    return hashlib.sha256(
        json.dumps(["+".join(columns), _canonical_sites_hash(atoms, labels)]).encode("utf-8")
    ).hexdigest()


def validate_labelled_frames(
    frames: Iterable[Any],
    *,
    existing_frames: Iterable[Any] = (),
    expected_atomic_numbers: set[int] | None = None,
    start_pattern: bool = False,
) -> tuple[list[Any], DatasetValidationSummary]:
    """Reject malformed/non-finite labels and exact duplicates (``label_identity``).

    A frame duplicating one of ``existing_frames`` is dropped too. ``start_pattern`` is passed
    to ``label_identity`` (moment-size-head datasets).
    """

    import numpy as np

    accepted: list[Any] = []
    summary = DatasetValidationSummary()
    seen = {label_identity(e, start_pattern=start_pattern) for e in existing_frames}
    for index, frame in enumerate(frames):
        try:
            atoms = getattr(frame, "atoms", frame)
            energy = float(getattr(frame, "energy_eV", atoms.info.get("energy")))
            raw_forces = getattr(frame, "forces_eV_per_A", atoms.arrays.get("forces"))
            forces = np.asarray(raw_forces, dtype=float)
            positions = np.asarray(atoms.positions, dtype=float)
            numbers = np.asarray(atoms.numbers, dtype=int)
            if np.any(numbers <= 0):
                raise ValueError("atomic numbers must be positive")
            if expected_atomic_numbers is not None and not set(numbers).issubset(
                expected_atomic_numbers
            ):
                raise ValueError("frame contains an atomic number outside the campaign element set")
            if forces.shape != positions.shape:
                raise ValueError(
                    f"forces shape {forces.shape} != positions shape {positions.shape}"
                )
            if (
                not np.isfinite(energy)
                or not np.isfinite(forces).all()
                or not np.isfinite(positions).all()
            ):
                raise ValueError("energy, forces, and positions must be finite")
            key = label_identity(frame, start_pattern=start_pattern)
            if key in seen:
                summary.duplicate += 1
                continue
            seen.add(key)
            accepted.append(frame)
        except Exception as exc:  # noqa: BLE001 - record malformed external labels
            summary.rejected += 1
            summary.rejection_reasons.append(f"frame {index}: {exc}")
    summary.accepted = len(accepted)
    return accepted, summary


def load_training_manifest(dataset_path: str | Path) -> DatasetManifest:
    """The sidecar of a dataset of native DFT total energies, checked against its bytes.

    Training and reference preparation start from raw totals; a dataset of
    formation energies (or any other convention) is refused.
    """
    path = Path(dataset_path)
    sidecar = path.with_suffix(path.suffix + ".manifest.json")
    if not sidecar.is_file():
        raise ValueError(f"{path} needs its dataset manifest (DFT provenance): {sidecar}")
    metadata = json.loads(sidecar.read_text())
    if not metadata.get("dft_backend"):
        raise ValueError(f"{sidecar} does not name the DFT backend")
    expected = native_total_energy(metadata["dft_backend"])
    if metadata.get("energy_reference") != expected:
        raise ValueError(
            f"{path.name} declares {metadata.get('energy_reference')!r} labels; this step "
            f"requires native DFT total-energy labels ({expected!r})"
        )
    digest = sha256_file(path)
    if metadata.get("sha256") != digest:
        raise ValueError("DFT dataset manifest hash does not match the training data")
    # Minimal sidecars omit bookkeeping fields; fill them as source_provenance() does.
    metadata.setdefault("dataset_id", digest[:16])
    metadata.setdefault("created_at_utc", "")
    metadata.setdefault("path", str(path))
    metadata.setdefault("validation", {})
    return DatasetManifest.model_validate(metadata)


def reject_formation_frames(frames: Iterable[Any]) -> None:
    """Refuse frames already marked as formation-energy labels."""
    for index, atoms in enumerate(frames):
        if atoms.info.get("energy_convention") == FORMATION_ENERGY_REFERENCE:
            raise ValueError(
                f"Training frame {index} is already marked as a formation-energy label"
            )


def write_dataset_manifest(
    dataset_path: str | Path,
    *,
    dft_backend: str,
    energy_reference: str,
    validation: DatasetValidationSummary,
    parent_dataset_id: str | None = None,
    method_signature: str | None = None,
    method_signature_elements: set[str] | None = None,
    base_method_signature: str | None = None,
    element_method_signatures: dict[str, str] | None = None,
    split_role: str = "training_pool",
) -> Path:
    path = Path(dataset_path)
    digest = sha256_file(path)
    manifest = DatasetManifest(
        dataset_id=digest[:16],
        created_at_utc=datetime.now(UTC).isoformat(),
        path=str(path.resolve()),
        sha256=digest,
        dft_backend=dft_backend,
        method_signature=method_signature,
        method_signature_elements=(
            sorted(method_signature_elements) if method_signature_elements is not None else None
        ),
        base_method_signature=base_method_signature,
        element_method_signatures=element_method_signatures,
        energy_reference=energy_reference,
        parent_dataset_id=parent_dataset_id,
        split_role=split_role,
        validation=validation,
    )
    destination = path.with_suffix(path.suffix + ".manifest.json")
    destination.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return destination


__all__ = [
    "DatasetManifest",
    "DatasetValidationSummary",
    "LABEL_MOMENT_DECIMALS",
    "label_identity",
    "load_training_manifest",
    "reject_formation_frames",
    "structure_identity",
    "validate_labelled_frames",
    "write_dataset_manifest",
]
