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

"""Fit and persist neutral-defect finite-size evidence from converged DFT samples."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.defects.finite_size import FiniteSizeExtrapolation

INPUT_SCHEMA = "matsim_agents.defect_finite_size_samples.v1"


def produce_finite_size_evidence(
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit the ``E_inf + A/L`` correction from same-method, neutral DFT samples.

    The input records must already be converged formation energies from distinct
    supercells. The function refuses charged samples and mixed/missing method IDs.
    """
    source = Path(input_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or data.get("schema") != INPUT_SCHEMA:
        raise ValueError(f"input schema must be {INPUT_SCHEMA!r}")
    if data.get("charge", 0) != 0:
        raise ValueError("linear neutral finite-size fitting does not accept charged samples")
    samples = data.get("samples")
    if not isinstance(samples, list) or len(samples) < 2:
        raise ValueError("at least two converged finite-size samples are required")
    methods = {sample.get("method_signature") for sample in samples if isinstance(sample, Mapping)}
    if len(methods) != 1 or None in methods or "" in methods:
        raise ValueError("all finite-size samples need the same nonempty method_signature")
    if any(not isinstance(sample, Mapping) for sample in samples):
        raise ValueError("each finite-size sample must be an object")
    series_ids = {sample.get("series_id") for sample in samples}
    reference_ids = {sample.get("reference_id") for sample in samples}
    if len(series_ids) != 1 or None in series_ids or "" in series_ids:
        raise ValueError("all finite-size samples need the same nonempty defect series_id")
    if len(reference_ids) != 1 or None in reference_ids or "" in reference_ids:
        raise ValueError("all finite-size samples need the same nonempty reference_id")
    if any(sample.get("converged") is not True for sample in samples):
        raise ValueError("all finite-size samples must be explicitly converged")
    structure_hashes = [sample.get("structure_sha256") for sample in samples]
    if any(not isinstance(value, str) or not value for value in structure_hashes):
        raise ValueError("every finite-size sample needs a structure_sha256")
    if len(set(structure_hashes)) != len(structure_hashes):
        raise ValueError("finite-size samples must reference distinct structures")

    corrected_energies = []
    correction_values = []
    for sample in samples:
        correction = sample.get("anisotropic_correction_eV", 0.0)
        formation = sample.get("formation_energy_eV")
        if isinstance(correction, bool) or not isinstance(correction, (int, float)):
            raise ValueError("anisotropic_correction_eV must be numeric when supplied")
        if not isinstance(formation, (int, float)) or isinstance(formation, bool):
            raise ValueError("formation_energy_eV must be numeric")
        correction = float(correction)
        formation = float(formation)
        if not (math.isfinite(correction) and math.isfinite(formation)):
            raise ValueError("finite-size energies and corrections must be finite")
        corrected_energies.append(formation + correction)
        correction_values.append(correction)

    fit = FiniteSizeExtrapolation.fit(
        [sample["supercell_length_A"] for sample in samples],
        corrected_energies,
    )
    report: dict[str, Any] = {
        "schema": "matsim_agents.defect_finite_size_evidence.v1",
        "input_sha256": sha256_file(source),
        "method_signature": next(iter(methods)),
        "series_id": next(iter(series_ids)),
        "reference_id": next(iter(reference_ids)),
        "charge": 0,
        "finite_size_extrapolation": fit.model_dump(mode="json"),
        "anisotropic_corrections_eV": correction_values,
        "corrected_samples_eV": corrected_energies,
        "limitations": [
            "Linear E(infinity)+A/L model over caller-supplied converged DFT samples.",
            (
                "Explicit anisotropic corrections were supplied and included; "
                "no correction was inferred."
                if any(correction_values)
                else "No anisotropic correction or elastic-tensor image correction "
                "was supplied or inferred."
            ),
        ],
    }
    destination = (
        Path(output_path)
        if output_path is not None
        else source.with_name(f"{source.stem}.finite-size-evidence.json")
    )
    if destination.resolve() == source.resolve():
        raise ValueError("finite-size evidence report must not overwrite its sample input")
    atomic_write_text(destination, json.dumps(report, indent=2, sort_keys=True))
    report["output_path"] = str(destination)
    return report


__all__ = ["INPUT_SCHEMA", "produce_finite_size_evidence"]
