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

"""Produce audited harmonic thermal evidence for host, defect and atom reservoirs."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.backends.dft.base import DFTBackend, DFTJobSpec
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_json
from matsim_agents.execution.placement import ProcessLaunch
from matsim_agents.science.phonons.force_constants import (
    GAMMA_ONLY_LIMITATION,
    DisplacementSettings,
    ForcesFn,
    compute_force_constants,
    displacement_count,
)
from matsim_agents.science.phonons.modes import ModeSettings, analyze_modes
from matsim_agents.science.phonons.thermo import harmonic_thermo


class ThermalStructureEvidence(BaseModel):
    """Harmonic thermal data for one fully relaxed, dynamically stable structure."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    composition: dict[str, int]
    n_atoms: int = Field(gt=0)
    real_mode_count: int = Field(ge=0)
    frequencies_hz: tuple[float, ...]
    free_energy_eV: float
    entropy_eV_K: float
    force_calculations: int = Field(ge=1)
    force_constant_converged: bool
    dynamically_stable: bool


class DefectThermalEvidence(BaseModel):
    """Serializable thermal evidence ready to pass into defect-energy evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method_signature: str = Field(min_length=1)
    temperature_K: float = Field(ge=0, allow_inf_nan=False)
    host: ThermalStructureEvidence
    defect: ThermalStructureEvidence
    reservoirs: dict[str, ThermalStructureEvidence]
    limitations: tuple[str, ...] = (GAMMA_ONLY_LIMITATION,)

    def defect_energy_inputs(self) -> dict[str, Any]:
        """Return evaluator keyword fields, with unary reservoir F/S normalized per atom."""
        return {
            "temperature_K": self.temperature_K,
            "host_vibrational_frequencies_hz": self.host.frequencies_hz,
            "defect_vibrational_frequencies_hz": self.defect.frequencies_hz,
            "reservoir_vibrational_free_energy_eV_by_species": {
                species: evidence.free_energy_eV / evidence.n_atoms
                for species, evidence in self.reservoirs.items()
            },
            "reservoir_vibrational_entropy_eV_K_by_species": {
                species: evidence.entropy_eV_K / evidence.n_atoms
                for species, evidence in self.reservoirs.items()
            },
        }


def thermal_structure_sha256(atoms: Atoms) -> str:
    return sha256_json(
        {
            "symbols": atoms.get_chemical_symbols(),
            "positions_A": atoms.get_positions().tolist(),
            "cell_A": atoms.cell.array.tolist(),
            "pbc": atoms.pbc.tolist(),
        }
    )


def _thermal_structure(
    atoms: Atoms,
    forces_fn: ForcesFn,
    temperature_K: float,
    displacement_settings: DisplacementSettings,
    mode_settings: ModeSettings,
) -> ThermalStructureEvidence:
    force_constants = compute_force_constants(atoms, forces_fn, displacement_settings)
    modes = analyze_modes(force_constants, mode_settings)
    expected_modes = 3 * len(atoms) - 3 if atoms.pbc.all() else 3 * len(atoms)
    frequencies = tuple(float(value) for value in modes.real_frequencies_hz)
    if not force_constants.converged:
        raise ValueError("thermal evidence requires converged force constants")
    if not modes.dynamically_stable or modes.problems:
        raise ValueError("thermal evidence requires a dynamically stable complete spectrum")
    if len(frequencies) != expected_modes:
        raise ValueError(
            f"thermal spectrum has {len(frequencies)} real modes; expected {expected_modes}"
        )
    thermo = harmonic_thermo(frequencies, temperature_K)
    composition: dict[str, int] = {}
    for symbol in atoms.get_chemical_symbols():
        composition[symbol] = composition.get(symbol, 0) + 1
    return ThermalStructureEvidence(
        structure_sha256=thermal_structure_sha256(atoms),
        composition=composition,
        n_atoms=len(atoms),
        real_mode_count=len(frequencies),
        frequencies_hz=frequencies,
        free_energy_eV=thermo.free_energy_eV,
        entropy_eV_K=thermo.entropy_eV_K,
        force_calculations=force_constants.calculations,
        force_constant_converged=force_constants.converged,
        dynamically_stable=modes.dynamically_stable,
    )


def produce_defect_thermal_evidence(
    host: Atoms,
    defect: Atoms,
    reservoir_structures: Mapping[str, Atoms],
    forces_fn: ForcesFn,
    *,
    method_signature: str,
    temperature_K: float,
    displacement_settings: DisplacementSettings | None = None,
    mode_settings: ModeSettings | None = None,
    max_force_calculations: int | None = None,
) -> DefectThermalEvidence:
    """Calculate host/defect and unary-reservoir harmonic evidence from one force method.

    ``forces_fn`` must run the same qualified force method for every displaced structure.
    Reservoir structures must contain only their key species. Cell geometry is required to
    match between host and defect. No implicit relaxation, unstable-mode dropping or
    composition-specific reference selection is performed.
    """
    if not method_signature.strip():
        raise ValueError("method_signature must be nonempty")
    if not math.isfinite(temperature_K) or temperature_K < 0:
        raise ValueError("temperature_K must be finite and nonnegative")
    if not host.pbc.all() or not defect.pbc.all():
        raise ValueError("host and defect thermal evidence requires periodic 3D cells")
    if not np.allclose(host.cell.array, defect.cell.array, atol=1e-6):
        raise ValueError("host and defect thermal evidence requires matching cell vectors")
    if not reservoir_structures:
        raise ValueError("at least one species-resolved reservoir structure is required")

    displacement = displacement_settings or DisplacementSettings.model_validate({})
    modes = mode_settings or ModeSettings.model_validate({})
    plan = plan_defect_thermal_calculations(
        host,
        defect,
        reservoir_structures,
        displacement,
    )
    if max_force_calculations is not None:
        if max_force_calculations < 1:
            raise ValueError("max_force_calculations must be positive")
        if plan["total_force_calculations"] > max_force_calculations:
            raise ValueError(
                f"thermal evidence needs {plan['total_force_calculations']} force calculations, "
                f"above max_force_calculations={max_force_calculations}"
            )
    host_evidence = _thermal_structure(host, forces_fn, temperature_K, displacement, modes)
    defect_evidence = _thermal_structure(defect, forces_fn, temperature_K, displacement, modes)
    reservoir_evidence: dict[str, ThermalStructureEvidence] = {}
    for species, structure in reservoir_structures.items():
        if not structure.pbc.all():
            raise ValueError(f"reservoir structure for {species} must be periodic in 3D")
        if set(structure.get_chemical_symbols()) != {species}:
            raise ValueError(f"reservoir structure for {species} must contain only that species")
        reservoir_evidence[species] = _thermal_structure(
            structure, forces_fn, temperature_K, displacement, modes
        )
    return DefectThermalEvidence(
        method_signature=method_signature,
        temperature_K=temperature_K,
        host=host_evidence,
        defect=defect_evidence,
        reservoirs=reservoir_evidence,
    )


def plan_defect_thermal_calculations(
    host: Atoms,
    defect: Atoms,
    reservoir_structures: Mapping[str, Atoms],
    displacement_settings: DisplacementSettings | None = None,
) -> dict[str, Any]:
    """Count reference plus displaced force calculations before launching DFT jobs."""
    settings = displacement_settings or DisplacementSettings.model_validate({})

    def count(atoms: Atoms) -> int:
        active = len(settings.active_atoms) if settings.active_atoms is not None else len(atoms)
        return displacement_count(active, settings)

    counts = {
        "host": count(host),
        "defect": count(defect),
        **{
            f"reservoir_{species}": count(structure)
            for species, structure in reservoir_structures.items()
        },
    }
    return {
        "force_calculations_by_structure": counts,
        "total_force_calculations": sum(counts.values()),
    }


def dft_backend_forces_fn(
    backend: DFTBackend,
    launch: ProcessLaunch,
    work_root: str | Path,
    *,
    magnetic_config_for: Callable[[Atoms], Any | None] | None = None,
) -> ForcesFn:
    """Adapt converged DFT SCF jobs to the force callback used by phonon calculations.

    Every displacement gets an isolated work directory and job ID. Failed or unconverged DFT
    steps are surfaced to ``compute_force_constants`` rather than treated as valid forces.
    """
    root = Path(work_root)
    root.mkdir(parents=True, exist_ok=True)
    counter = itertools.count()

    def evaluate(atoms: Atoms) -> tuple[np.ndarray, bool]:
        index = next(counter)
        spec = DFTJobSpec(
            job_id=f"thermal-force-{index:06d}",
            atoms=atoms.copy(),
            work_dir=str(root / f"force-{index:06d}"),
            launch=launch,
            magnetic_config=None if magnetic_config_for is None else magnetic_config_for(atoms),
        )
        result = backend.run_one(spec)
        if result.forces_eV_per_A is None:
            return np.full((len(atoms), 3), np.nan), False
        return np.asarray(result.forces_eV_per_A, dtype=float), result.converged

    return evaluate


def write_defect_thermal_evidence(evidence: DefectThermalEvidence, output_path: str | Path) -> Path:
    """Persist evidence atomically for merge into a defect-energy input bundle."""
    path = Path(output_path)
    atomic_write_text(path, evidence.model_dump_json(indent=2))
    return path


__all__ = [
    "DefectThermalEvidence",
    "ThermalStructureEvidence",
    "dft_backend_forces_fn",
    "plan_defect_thermal_calculations",
    "produce_defect_thermal_evidence",
    "thermal_structure_sha256",
    "write_defect_thermal_evidence",
]
