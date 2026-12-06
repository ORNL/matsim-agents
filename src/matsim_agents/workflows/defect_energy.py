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

"""Evaluate defect-formation-energy bundles with explicit structural and magnetic evidence."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from ase import Atoms
from ase.io import read as ase_read

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.defects.energies import classified_defect_formation_energy
from matsim_agents.science.defects.point_defects import DefectConfiguration, DefectOutcome
from matsim_agents.science.magnetism.config import MagneticConfiguration
from matsim_agents.science.magnetism.consistency import MagneticEvidence
from matsim_agents.science.magnetism.results import MagneticResult, validate_magnetic_result


def _magnetic_evidence(data: dict[str, Any] | None, atoms) -> MagneticEvidence | None:
    if data is None:
        return None
    result_data = data.get("result")
    config_data = data.get("config")
    result = None
    if result_data is not None:
        result_data = dict(result_data)
        for key in ("local_moments_muB", "atom_ids", "notes"):
            result_data[key] = tuple(result_data.get(key, ()))
        result = validate_magnetic_result(MagneticResult(**result_data))
        if result.local_moments_muB:
            atom_ids = {int(value) for value in atoms.get_array("atom_id")}
            if set(result.atom_ids) != atom_ids or len(result.atom_ids) != len(atoms):
                raise ValueError("magnetic result moments do not cover the corresponding structure")
        elif result.atom_ids:
            raise ValueError("magnetic result has atom IDs without local moments")
    config = MagneticConfiguration.model_validate(config_data) if config_data is not None else None
    if config is not None:
        config.validate_against(atoms)
        if result is not None and result.spin_polarized != config.spin_polarized:
            raise ValueError("magnetic result spin treatment differs from its configuration")
    return MagneticEvidence(
        label=data["label"],
        method_hash=data["method_hash"],
        config=config,
        result=result,
        qualification=data.get("qualification", "unqualified"),
    )


def evaluate_defect_energy_bundle(
    evidence_path: str | Path, output_path: str | Path | None = None
) -> dict[str, Any]:
    """Validate a JSON evidence bundle, calculate its defect energy, and persist the report.

    Structure paths in the bundle are resolved relative to the bundle file. This function
    evaluates supplied energies; it does not run or qualify a relaxation or electronic-structure
    calculation.
    """
    evidence_path = Path(evidence_path)
    data = json.loads(evidence_path.read_text())
    parent_path = evidence_path.parent / data["parent_structure"]
    relaxed_path = evidence_path.parent / data["relaxed_structure"]
    parent = cast(Atoms, ase_read(parent_path, index=-1))
    relaxed = cast(Atoms, ase_read(relaxed_path, index=-1))
    config = DefectConfiguration.model_validate(data["defect_configuration"])
    outcome = DefectOutcome.model_validate(data["defect_outcome"])
    finite_size_extrapolation = data.get("finite_size_extrapolation")
    finite_size_source = data.get("finite_size_evidence")
    charged_evidence = data.get("charged_defect")
    if finite_size_source is not None:
        from matsim_agents.core.methods import require_matching_method_signature

        if finite_size_extrapolation is not None:
            raise ValueError("supply finite_size_evidence or finite_size_extrapolation, not both")
        if isinstance(finite_size_source, str):
            finite_size_source = json.loads(
                (evidence_path.parent / finite_size_source).read_text(encoding="utf-8")
            )
        if finite_size_source.get("schema") != "matsim_agents.defect_finite_size_evidence.v1":
            raise ValueError("finite_size_evidence has an unsupported schema")
        require_matching_method_signature(
            data["host_method"],
            finite_size_source.get("method_signature"),
            scope="finite-size evidence",
        )
        if finite_size_source.get("charge") != 0:
            raise ValueError("neutral finite-size evidence cannot qualify a charged defect")
        finite_size_extrapolation = finite_size_source.get("finite_size_extrapolation")
    if isinstance(charged_evidence, str):
        charged_report = json.loads(
            (evidence_path.parent / charged_evidence).read_text(encoding="utf-8")
        )
        if charged_report.get("schema") != "matsim_agents.charged_defect_evidence.v1":
            raise ValueError("charged_defect report has an unsupported schema")
        charged_evidence = charged_report.get("evidence")
    thermal_inputs: dict[str, Any] = {}
    thermal_source = data.get("thermal_evidence")
    if thermal_source is not None:
        from matsim_agents.core.methods import require_matching_method_signature
        from matsim_agents.workflows.defect_thermal import (
            DefectThermalEvidence,
            thermal_structure_sha256,
        )

        if isinstance(thermal_source, str):
            thermal_path = evidence_path.parent / thermal_source
            thermal_source = json.loads(thermal_path.read_text(encoding="utf-8"))
        thermal_evidence = DefectThermalEvidence.model_validate(thermal_source)
        require_matching_method_signature(
            data["host_method"],
            thermal_evidence.method_signature,
            scope="defect thermal evidence",
        )
        if thermal_evidence.host.structure_sha256 != thermal_structure_sha256(parent):
            raise ValueError("thermal host evidence does not match the host structure")
        if thermal_evidence.defect.structure_sha256 != thermal_structure_sha256(relaxed):
            raise ValueError("thermal defect evidence does not match the relaxed structure")
        thermal_inputs = thermal_evidence.defect_energy_inputs()
        conflicting = set(thermal_inputs) & set(data)
        if conflicting:
            raise ValueError(
                f"thermal_evidence conflicts with top-level bundle fields: {sorted(conflicting)}"
            )
    result = classified_defect_formation_energy(
        parent,
        relaxed,
        config,
        outcome,
        host_energy_eV=data["host_energy_eV"],
        defect_energy_eV=data["defect_energy_eV"],
        host_method=data["host_method"],
        defect_method=data["defect_method"],
        chemical_potentials=data["chemical_potentials"],
        chemical_potential_references=data["chemical_potential_references"],
        host_magnetic=_magnetic_evidence(data.get("host_magnetic"), parent),
        defect_magnetic=_magnetic_evidence(data.get("defect_magnetic"), relaxed),
        charge=data.get("charge", 0),
        finite_size_correction_eV=data.get("finite_size_correction_eV", 0.0),
        finite_size_extrapolation=finite_size_extrapolation,
        electronic_smearing_correction_eV=data.get("electronic_smearing_correction_eV", 0.0),
        temperature_K=thermal_inputs.get("temperature_K", data.get("temperature_K")),
        host_vibrational_frequencies_hz=thermal_inputs.get(
            "host_vibrational_frequencies_hz", data.get("host_vibrational_frequencies_hz")
        ),
        defect_vibrational_frequencies_hz=thermal_inputs.get(
            "defect_vibrational_frequencies_hz", data.get("defect_vibrational_frequencies_hz")
        ),
        host_vibrational_free_energy_eV=data.get("host_vibrational_free_energy_eV"),
        defect_vibrational_free_energy_eV=data.get("defect_vibrational_free_energy_eV"),
        reservoir_vibrational_free_energy_eV_by_species=thermal_inputs.get(
            "reservoir_vibrational_free_energy_eV_by_species",
            data.get("reservoir_vibrational_free_energy_eV_by_species"),
        ),
        host_vibrational_entropy_eV_K=data.get("host_vibrational_entropy_eV_K"),
        defect_vibrational_entropy_eV_K=data.get("defect_vibrational_entropy_eV_K"),
        reservoir_vibrational_entropy_eV_K_by_species=thermal_inputs.get(
            "reservoir_vibrational_entropy_eV_K_by_species",
            data.get("reservoir_vibrational_entropy_eV_K_by_species"),
        ),
        charged_evidence=charged_evidence,
    )
    report = {
        "schema": "matsim_agents.defect_formation_energy.v1",
        "input_sha256": sha256_file(evidence_path),
        "parent_structure_sha256": sha256_file(parent_path),
        "relaxed_structure_sha256": sha256_file(relaxed_path),
        "result": asdict(result),
    }
    if result.finite_size_extrapolation is not None:
        report["result"]["finite_size_extrapolation"] = result.finite_size_extrapolation.model_dump(
            mode="json"
        )
    destination = (
        Path(output_path)
        if output_path is not None
        else evidence_path.with_name(f"{evidence_path.stem}.formation-energy.json")
    )
    protected_inputs = {evidence_path.resolve(), parent_path.resolve(), relaxed_path.resolve()}
    if destination.resolve() in protected_inputs:
        raise ValueError(
            "formation-energy report must not overwrite an evidence or structure input"
        )
    atomic_write_text(destination, json.dumps(report, indent=2, sort_keys=True))
    return report


__all__ = ["evaluate_defect_energy_bundle"]
