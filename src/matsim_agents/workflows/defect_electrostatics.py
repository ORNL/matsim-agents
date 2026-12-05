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

"""Build charged-defect correction evidence from QE and potential-grid artifacts.

This adapter does not infer a dielectric response or charge-state transition level. The
caller supplies the dielectric constant, Fermi level, method identity, bulk grid region and
cube-data unit conversion explicitly; the host QE output supplies VBM/CBM values.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from ase.io.cube import read_cube_data

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.defects.charged import ChargedDefectEvidence

SCHEMA = "matsim_agents.charged_defect_evidence_input.v1"
_BAND_EDGE = re.compile(
    r"highest occupied, lowest unoccupied level\s*\(ev\)\s*:\s*"
    r"([-+0-9.eEdD]+)\s+([-+0-9.eEdD]+)",
    re.IGNORECASE,
)


def parse_qe_band_edges(path: str | Path) -> tuple[float, float]:
    """Return the final insulating VBM/CBM pair from a completed QE SCF output."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if "convergence has been achieved" not in text or "JOB DONE." not in text:
        raise ValueError("QE band edges require a converged output ending with JOB DONE.")
    pairs = [
        (
            float(match.group(1).replace("D", "E").replace("d", "e")),
            float(match.group(2).replace("D", "E").replace("d", "e")),
        )
        for match in _BAND_EDGE.finditer(text)
    ]
    if not pairs:
        raise ValueError(
            "QE host output has no insulating 'highest occupied, lowest unoccupied level' record"
        )
    vbm, cbm = pairs[-1]
    if not math.isfinite(vbm) or not math.isfinite(cbm) or cbm <= vbm:
        raise ValueError("QE host output does not provide a finite positive band gap")
    return vbm, cbm


def _planar_profile(path: Path, axis: int, scale_to_eV: float) -> tuple[np.ndarray, Any]:
    data, atoms = read_cube_data(str(path))
    grid = np.asarray(data, dtype=float)
    if grid.ndim != 3 or any(size < 1 for size in grid.shape):
        raise ValueError(f"potential cube {path} must contain a nonempty 3D grid")
    transverse = tuple(index for index in range(3) if index != axis)
    profile = grid.mean(axis=transverse) * scale_to_eV
    if not np.all(np.isfinite(profile)):
        raise ValueError(f"potential cube {path} contains non-finite grid values")
    return profile, atoms


def produce_charged_defect_evidence(
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read an explicit QE/potential artifact manifest and write validated correction evidence."""
    source = Path(input_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"input schema must be {SCHEMA!r}")
    base = source.parent

    def input_file(key: str) -> Path:
        value = data.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key} must name an input file")
        path = (base / value).resolve()
        if not path.is_file():
            raise ValueError(f"{key} is missing: {path}")
        return path

    host_output = input_file("host_pw_output")
    host_cube = input_file("host_potential_cube")
    defect_cube = input_file("defect_potential_cube")
    axis = data.get("planar_axis")
    if isinstance(axis, bool) or not isinstance(axis, int) or axis not in (0, 1, 2):
        raise ValueError("planar_axis must be 0, 1 or 2")
    scale_to_eV = data.get("potential_scale_to_eV")
    if isinstance(scale_to_eV, bool) or not isinstance(scale_to_eV, (int, float)):
        raise ValueError("potential_scale_to_eV must be an explicit numeric unit conversion")
    if not math.isfinite(scale_to_eV) or scale_to_eV <= 0:
        raise ValueError("potential_scale_to_eV must be finite and positive")

    host_profile, host_atoms = _planar_profile(host_cube, axis, float(scale_to_eV))
    defect_profile, defect_atoms = _planar_profile(defect_cube, axis, float(scale_to_eV))
    if host_profile.shape != defect_profile.shape:
        raise ValueError("host and defect potential grids must have matching dimensions")
    if not np.allclose(host_atoms.cell.array, defect_atoms.cell.array, rtol=0.0, atol=1e-5):
        raise ValueError("host and defect potential cubes must have matching cell vectors")
    indices = data.get("bulk_grid_indices")
    if not isinstance(indices, list) or not indices:
        raise ValueError("bulk_grid_indices must explicitly select bulk-like grid points")
    charge = data.get("charge")
    if isinstance(charge, bool) or not isinstance(charge, int):
        raise ValueError("charge must be an integer")
    method_id = data.get("method_id")
    if not isinstance(method_id, str) or not method_id.strip():
        raise ValueError("method_id must be nonempty")
    fermi_level = data.get("fermi_level_from_vbm_eV")
    dielectric = data.get("dielectric_constant")
    if isinstance(fermi_level, bool) or not isinstance(fermi_level, (int, float)):
        raise ValueError("fermi_level_from_vbm_eV must be numeric")
    if isinstance(dielectric, bool) or not isinstance(dielectric, (int, float)):
        raise ValueError("dielectric_constant must be numeric")
    if not math.isfinite(fermi_level) or not math.isfinite(dielectric):
        raise ValueError("Fermi level and dielectric constant must be finite")
    vbm, cbm = parse_qe_band_edges(host_output)
    evidence = ChargedDefectEvidence.from_potential_profiles(
        charge=charge,
        method_id=method_id,
        valence_band_max_eV=vbm,
        conduction_band_min_eV=cbm,
        fermi_level_from_vbm_eV=float(fermi_level),
        dielectric_constant=float(dielectric),
        host_potential_profile_eV=host_profile.tolist(),
        defect_potential_profile_eV=defect_profile.tolist(),
        bulk_grid_indices=indices,
        supercell_volume_A3=float(host_atoms.get_volume()),
        madelung_constant=data.get("madelung_constant", 2.837297),
        quadrupole_correction_eV=data.get("quadrupole_correction_eV", 0.0),
    )
    report = {
        "schema": "matsim_agents.charged_defect_evidence.v1",
        "input_sha256": sha256_file(source),
        "host_pw_output_sha256": sha256_file(host_output),
        "host_potential_cube_sha256": sha256_file(host_cube),
        "defect_potential_cube_sha256": sha256_file(defect_cube),
        "planar_axis": axis,
        "bulk_grid_indices": indices,
        "potential_scale_to_eV": float(scale_to_eV),
        "evidence": evidence.model_dump(mode="json"),
        "formation_correction_eV": evidence.formation_correction_eV(),
        "limitations": [
            "Dielectric response and Fermi-level location are caller-supplied.",
            "Isotropic Makov-Payne and planar mean alignment only; no anisotropic correction.",
        ],
    }
    destination = (
        Path(output_path)
        if output_path is not None
        else source.with_name(f"{source.stem}.charged-evidence.json")
    )
    if destination.resolve() == source.resolve():
        raise ValueError("charged evidence report must not overwrite its input manifest")
    atomic_write_text(destination, json.dumps(report, indent=2, sort_keys=True))
    report["output_path"] = str(destination)
    return report


__all__ = ["SCHEMA", "parse_qe_band_edges", "produce_charged_defect_evidence"]
