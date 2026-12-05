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

"""Approved, cached DFT references for declared elemental phases."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import subprocess
import uuid
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import yaml
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import read, write
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.backends.dft.base import DFTJobSpec, make_backend
from matsim_agents.backends.dft.config import DFTConfig
from matsim_agents.backends.dft.vasp import vasp_effective_incar, vasp_job_incar
from matsim_agents.core.energy_references import load_elemental_reference_manifest
from matsim_agents.core.hashing import sha256_file
from matsim_agents.execution.locking import exclusive_lock
from matsim_agents.execution.placement import ProcessLaunch, ResourcePlan
from matsim_agents.science.magnetism.results import (
    KEPT_STATE,
    compare_with_request,
    result_from_moments,
)
from matsim_agents.workflows.active_learning.dft_protocol import (
    dft_execution_signature,
    dft_method_signature,
)

log = logging.getLogger(__name__)


class ElementalPhaseSpec(BaseModel):
    """An approved elemental geometry policy and explicit magnetic settings."""

    model_config = ConfigDict(extra="forbid")
    phase_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    element: str
    structure_path: Path
    kind: Literal["bulk", "molecule"]
    geometry_status: Literal["verified_converged", "requires_relaxation"]
    magnetic_state: str = Field(min_length=1)
    relax_cell: bool | None = None
    relaxation_force_tolerance_eV_per_A: float = Field(default=0.02, gt=0)
    relaxation_stress_tolerance_eV_per_A3: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    relaxation_max_steps: int = Field(default=200, gt=0)
    qe_magnetic_settings: dict[str, int | float] = Field(default_factory=dict)
    # One QE starting_magnetization per site, in structure order (e.g. [0.5, -0.5]
    # for two-site antiferromagnetic bcc Cr). Sites with different values become
    # separate QE species.
    qe_site_starting_magnetization: tuple[float, ...] | None = None
    vasp_magnetic_settings: dict[str, str] = Field(default_factory=dict)
    kpts: tuple[int, int, int] | None = None

    @model_validator(mode="after")
    def _validate_inputs(self) -> ElementalPhaseSpec:
        if self.element not in atomic_numbers or self.element == "X":
            raise ValueError(f"Invalid elemental reference species: {self.element}")
        qe_keys = {"nspin", "tot_magnetization", "starting_magnetization(1)"}
        vasp_keys = {"ISPIN", "MAGMOM", "NUPDOWN"}
        if set(self.qe_magnetic_settings) - qe_keys:
            raise ValueError("Only declared QE spin/magnetization overrides are allowed")
        if set(self.vasp_magnetic_settings) - vasp_keys:
            raise ValueError("Only declared VASP spin/magnetization overrides are allowed")
        if not all(np.isfinite(value) for value in self.qe_magnetic_settings.values()):
            raise ValueError("QE magnetic settings must be finite")
        sites = self.qe_site_starting_magnetization
        if sites is not None:
            if self.qe_magnetic_settings:
                raise ValueError(
                    "qe_site_starting_magnetization replaces qe_magnetic_settings; give one"
                )
            if not sites or not all(np.isfinite(v) and abs(v) <= 1 for v in sites):
                raise ValueError("QE site starting magnetizations must be finite, in [-1, 1]")
        if self.kpts is not None and any(value < 1 for value in self.kpts):
            raise ValueError("Reference k-point dimensions must be positive")
        if self.relax_cell and self.kind == "molecule":
            raise ValueError("Molecular reference relaxation must preserve its vacuum cell")
        if not np.isfinite(self.relaxation_force_tolerance_eV_per_A):
            raise ValueError("Reference relaxation force tolerance must be finite")
        if (
            self.kind == "bulk"
            and self.geometry_status == "requires_relaxation"
            and self.relax_cell is not False
            and self.relaxation_stress_tolerance_eV_per_A3 is None
        ):
            raise ValueError(
                "Bulk cell relaxation requires an explicit relaxation_stress_tolerance_eV_per_A3"
            )
        if not self.magnetic_state.strip():
            raise ValueError("An explicit magnetic state is required")
        return self


class ElementalReferencePlan(BaseModel):
    """Candidate phases for a declared-phase, zero-pressure energy comparison."""

    model_config = ConfigDict(extra="forbid")
    phases: list[ElementalPhaseSpec] = Field(min_length=1)
    protocol: Literal["declared_phases_zero_pressure_v3"] = "declared_phases_zero_pressure_v3"

    @model_validator(mode="after")
    def _unique_phase_ids(self) -> ElementalReferencePlan:
        ids = [phase.phase_id for phase in self.phases]
        if len(ids) != len(set(ids)):
            raise ValueError("Elemental reference phase IDs must be unique")
        return self

    @classmethod
    def from_yaml(cls, path: Path) -> ElementalReferencePlan:
        plan = cls.model_validate(yaml.safe_load(path.read_text()))
        for phase in plan.phases:
            if not phase.structure_path.is_absolute():
                phase.structure_path = (path.resolve().parent / phase.structure_path).resolve()
        return plan


class CachedElementalCalculation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cache_key: str
    geometry_sha256: str
    method_signature: str
    execution_signature: str
    n_atoms: int = Field(gt=0)
    energy_eV: float = Field(allow_inf_nan=False)
    # Site moments (Bohr magnetons) of the static run; None when the backend printed none it
    # can read. A magnetic MLIP is evaluated at these moments on the reference structure.
    magmoms_muB: list[float] | None
    work_dir: str


def _read_cached_calculation(path: Path, phase_id: str) -> CachedElementalCalculation:
    text = path.read_text()
    if "magmoms_muB" not in json.loads(text):
        raise ValueError(
            f"{phase_id}: cached elemental calculation {path} predates recorded site moments; "
            "delete that cache entry and recompute it"
        )
    return CachedElementalCalculation.model_validate_json(text)


class CachedElementalRelaxation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cache_key: str
    input_geometry_sha256: str
    relaxed_geometry_sha256: str
    method_signature: str
    execution_signature: str
    n_atoms: int = Field(gt=0)
    converged: bool
    final_max_force_eV_per_A: float = Field(ge=0, allow_inf_nan=False)
    final_stress_eV_per_A3: list[float] | None = None
    ionic_steps: int = Field(gt=0)
    work_dir: str


def _validate_cached_relaxation(
    phase: ElementalPhaseSpec,
    input_atoms: Atoms,
    relaxation: CachedElementalRelaxation,
    *,
    relax_key: str,
    input_digest: str,
    method_signature: str,
    execution_signature: str,
    geometry_path: Path,
) -> Atoms:
    stress_max = _max_abs_stress(relaxation.final_stress_eV_per_A3)
    stress_tolerance = phase.relaxation_stress_tolerance_eV_per_A3
    if (
        relaxation.cache_key != relax_key
        or relaxation.input_geometry_sha256 != input_digest
        or relaxation.method_signature != method_signature
        or relaxation.execution_signature != execution_signature
        or relaxation.n_atoms != len(input_atoms)
        or not relaxation.converged
        or relaxation.final_max_force_eV_per_A > phase.relaxation_force_tolerance_eV_per_A
        or (
            _relaxes_cell(phase)
            and (stress_tolerance is None or stress_max is None or stress_max > stress_tolerance)
        )
        or sha256_file(geometry_path) != relaxation.relaxed_geometry_sha256
    ):
        raise ValueError(f"{phase.phase_id}: invalid cached elemental relaxation")
    relaxed_atoms = read(geometry_path)
    if (
        relaxed_atoms.get_chemical_symbols() != input_atoms.get_chemical_symbols()
        or not np.isfinite(relaxed_atoms.positions).all()
        or not np.isfinite(relaxed_atoms.cell.array).all()
        or (phase.kind == "bulk" and not relaxed_atoms.pbc.all())
        or (
            phase.kind == "molecule"
            and not np.allclose(relaxed_atoms.cell.array, input_atoms.cell.array, atol=1e-8, rtol=0)
        )
    ):
        raise ValueError(f"{phase.phase_id}: invalid cached relaxed geometry")
    return relaxed_atoms


def _false_spin_flag(value: object) -> bool:
    return str(value).strip().lower() in {"0", "false", ".false.", "f", ".f."}


def _phase_config(dft: DFTConfig, phase: ElementalPhaseSpec) -> DFTConfig:
    cfg = dft.model_copy(deep=True)
    if cfg.backend == "qe":
        assert cfg.qe is not None
        if phase.vasp_magnetic_settings:
            raise ValueError(f"{phase.phase_id}: VASP overrides supplied for QE")
        forbidden_always = {"calculation", "prefix", "outdir", "pseudo_dir"}
        conflicting_always = forbidden_always.intersection(
            key.lower() for key in cfg.qe.extra_control
        )
        if conflicting_always:
            raise ValueError(
                f"{phase.phase_id}: QE control overrides conflict with {sorted(conflicting_always)}"
            )
        if phase.geometry_status == "requires_relaxation":
            if cfg.qe.pw_template is not None:
                raise ValueError(
                    f"{phase.phase_id}: QE template-based inputs cannot be safely converted "
                    "to a relaxation; use generated QE inputs or attest the geometry as verified"
                )
            relaxation_only = {"forc_conv_thr", "nstep"}
            conflicting_relax = relaxation_only.intersection(
                key.lower() for key in cfg.qe.extra_control
            )
            if conflicting_relax:
                raise ValueError(
                    f"{phase.phase_id}: QE relaxation control overrides conflict with "
                    f"{sorted(conflicting_relax)}"
                )
            if _relaxes_cell(phase):
                pressure = next(
                    (
                        value
                        for key, value in cfg.qe.extra_control.items()
                        if key.lower() == "press"
                    ),
                    0,
                )
                if not _is_zero_pressure(pressure):
                    raise ValueError(
                        f"{phase.phase_id}: elemental cell relaxation requires "
                        "zero external pressure"
                    )
        if cfg.qe.pw_template is not None and (
            phase.qe_magnetic_settings or phase.qe_site_starting_magnetization
        ):
            raise ValueError("QE template ignores magnetic overrides; use generated inputs")
        overridden = {key.lower() for key in phase.qe_magnetic_settings}
        nonmagnetic = phase.qe_magnetic_settings.get("nspin") == 1
        if nonmagnetic and any(
            key.lower() in {"noncolin", "lspinorb"} and not _false_spin_flag(value)
            for key, value in cfg.qe.extra_system.items()
        ):
            raise ValueError(
                f"{phase.phase_id}: nonmagnetic QE phase conflicts with spinor settings"
            )
        cfg.qe.extra_system = {
            key: value
            for key, value in cfg.qe.extra_system.items()
            if key.lower() not in overridden
            and not (
                nonmagnetic
                and (
                    key.lower().startswith("starting_magnetization")
                    or key.lower() == "tot_magnetization"
                )
            )
        }
        cfg.qe.extra_system.update(phase.qe_magnetic_settings)
        if phase.kpts is not None:
            cfg.qe.kpts = phase.kpts
        if cfg.qe.pw_template is None and any(
            value is None
            for value in (cfg.qe.ecutwfc_ry, cfg.qe.ecutrho_ry, cfg.qe.kpts, cfg.qe.occupations)
        ):
            raise ValueError("Reference QE protocol must pin cutoffs, k-points, and occupations")
    else:
        assert cfg.vasp is not None
        if phase.qe_magnetic_settings or phase.qe_site_starting_magnetization:
            raise ValueError(f"{phase.phase_id}: QE overrides supplied for VASP")
        if phase.kpts is not None:
            raise ValueError("VASP k-points must be declared in its shared DFT configuration")
        if phase.vasp_magnetic_settings.get("ISPIN") == "1":
            settings = vasp_effective_incar(
                cfg.vasp.incar_template,
                {**cfg.vasp.extra_incar, **phase.vasp_magnetic_settings},
            )
            if any(
                (key in {"LNONCOLLINEAR", "LSORBIT"} and not _false_spin_flag(value))
                or key == "NUPDOWN"
                for key, value in settings.items()
            ):
                raise ValueError(
                    f"{phase.phase_id}: nonmagnetic VASP phase conflicts with spinor "
                    "or fixed-magnetization settings"
                )
        overridden = {key.upper() for key in phase.vasp_magnetic_settings}
        cfg.vasp.extra_incar = {
            key: value
            for key, value in cfg.vasp.extra_incar.items()
            if key.upper() not in overridden
        }
        cfg.vasp.extra_incar.update(phase.vasp_magnetic_settings)
        if phase.geometry_status == "requires_relaxation" and _relaxes_cell(phase):
            extra_pressure = next(
                (value for key, value in cfg.vasp.extra_incar.items() if key.lower() == "pstress"),
                0,
            )
            if not _is_zero_pressure(extra_pressure):
                raise ValueError(
                    f"{phase.phase_id}: elemental cell relaxation requires zero external pressure"
                )
            template_pressure = vasp_effective_incar(cfg.vasp.incar_template, {}).get("PSTRESS")
            if template_pressure is not None and not _is_zero_pressure(template_pressure):
                raise ValueError(f"{phase.phase_id}: VASP INCAR template sets nonzero PSTRESS")
    return cfg


def _no_site_moments(phase: ElementalPhaseSpec) -> bool:
    # Omitted from cache keys when unset so existing reference caches stay valid.
    return phase.qe_site_starting_magnetization is None


def _site_magnetism(phase: ElementalPhaseSpec, atoms: Atoms):
    """Return ``(atoms with atom_id, MagneticConfiguration)`` for per-site QE moments."""
    sites = phase.qe_site_starting_magnetization
    if sites is None:
        return atoms, None
    from matsim_agents.science.magnetism.config import MAGNETIC_MODES, MagneticConfiguration

    if len(sites) != len(atoms):
        raise ValueError(
            f"{phase.phase_id}: {len(sites)} site magnetizations for {len(atoms)} atoms"
        )
    atoms = atoms.copy()
    atoms.set_array("atom_id", np.arange(len(atoms), dtype=int))
    labels = {0.0: "zero"}
    config = MagneticConfiguration(
        structure_id=phase.phase_id,
        config_id=phase.phase_id,
        mode=phase.magnetic_state if phase.magnetic_state in MAGNETIC_MODES else "custom_collinear",
        atom_ids=tuple(range(len(atoms))),
        species=tuple(atoms.get_chemical_symbols()),
        group_labels=tuple(
            labels.get(v, "up" if v > 0 else "down") + f"_{abs(v):g}".replace(".", "p")
            for v in sites
        ),
        spin_polarized=True,
        qe_starting_magnetization=tuple(sites),
        generation_method="elemental_phase_plan",
    )
    return atoms, config


def _relaxes_cell(phase: ElementalPhaseSpec) -> bool:
    return phase.kind == "bulk" and (phase.relax_cell if phase.relax_cell is not None else True)


def _is_zero_pressure(value: object) -> bool:
    try:
        pressure = float(str(value).strip().strip("'\"").replace("D", "E").replace("d", "e"))
    except (TypeError, ValueError):
        return False
    return np.isfinite(pressure) and abs(pressure) <= 1e-12


def _relaxation_key(
    phase: ElementalPhaseSpec,
    input_digest: str,
    method_signature: str,
    execution_signature: str,
) -> str:
    identity = {
        "schema_version": 3,
        "input_geometry_sha256": input_digest,
        "method_signature": method_signature,
        "execution_signature": execution_signature,
        "phase": phase.model_dump(
            mode="json",
            exclude={"structure_path", "phase_id", "geometry_status"}
            | ({"qe_site_starting_magnetization"} if _no_site_moments(phase) else set()),
        ),
        "backend": "qe-or-vasp-relaxation",
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _run_reference_relaxation(
    phase: ElementalPhaseSpec, cfg: DFTConfig, launch: ProcessLaunch, atoms, work_dir: Path
) -> tuple[object, float, int, np.ndarray | None]:
    """Relax positions (and optionally a bulk cell) using the reference DFT method."""
    work_dir.mkdir(parents=True)
    if cfg.backend == "qe":
        from ase import units as ase_units

        from matsim_agents.backends.dft.pseudo_validation import load_manifest
        from matsim_agents.backends.dft.qe_relax import (
            parse_pw_stdout,
            recommend_settings,
            write_pw_input,
        )

        assert cfg.qe is not None
        qe = cfg.qe
        do_cell = _relaxes_cell(phase)
        structure_species = set(atoms.get_chemical_symbols())
        settings = recommend_settings(
            atoms,
            str(qe.pseudo_dir),
            calculation="vc-relax" if do_cell else "relax",
            ecutwfc_ry=qe.ecutwfc_ry,
            ecutrho_ry=qe.ecutrho_ry,
            occupations=qe.occupations,
            smearing=qe.smearing,
            degauss_ry=qe.degauss_ry,
            kpts=qe.kpts,
            koffset=qe.koffset or (0, 0, 0),
            nstep=phase.relaxation_max_steps,
            forc_conv_thr_ry_au=(
                phase.relaxation_force_tolerance_eV_per_A
                / ((ase_units.Ry / ase_units.Bohr) * np.sqrt(3))
            ),
            pseudopotentials=qe.pseudopotentials,
            pseudo_manifest=load_manifest(qe.pseudo_manifest) if qe.pseudo_manifest else None,
            functional=qe.functional,
            cutoff_override_reason=qe.cutoff_override_reason,
            extra_control=dict(qe.extra_control),
            extra_system=dict(qe.extra_system),
            extra_electrons=dict(qe.extra_electrons),
            hubbard_u_eV={
                symbol: value
                for symbol, value in qe.hubbard_u_eV.items()
                if symbol in structure_species
            },
            hubbard_manifold={
                symbol: value
                for symbol, value in qe.hubbard_manifold.items()
                if symbol in structure_species
            },
            hubbard_projector=qe.hubbard_projector,
            extra_cell={} if not do_cell else {"cell_dofree": "all"},
        )
        input_path = work_dir / "pw.in"
        id_atoms, magnetic_config = _site_magnetism(phase, atoms)
        write_pw_input(
            id_atoms,
            settings,
            str(input_path),
            outdir=str(work_dir / "tmp"),
            magnetic_config=magnetic_config,
        )
        log_path = work_dir / "pw.out"
        argv = [
            "bash",
            str(qe.pw_wrapper),
            str(work_dir),
            str(qe.pw_bin),
            str(input_path),
            *launch.wrapper_args(),
        ]
        try:
            with log_path.open("w") as log_file:
                proc = subprocess.run(
                    argv,
                    cwd=work_dir,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    timeout=qe.timeout_sec,
                    check=False,
                    env=launch.environment(),
                )
            result = parse_pw_stdout(str(log_path), return_code=proc.returncode)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{phase.phase_id}: QE relaxation timed out in {work_dir}") from exc
        if not result.converged or result.return_code != 0:
            raise RuntimeError(f"{phase.phase_id}: QE relaxation did not converge; see {work_dir}")
        try:
            relaxed = read(log_path, index=-1, format="espresso-out")
        except (OSError, ValueError, IndexError) as exc:
            raise RuntimeError(
                f"{phase.phase_id}: QE relaxation has no readable final geometry; see {work_dir}"
            ) from exc
        try:
            final_forces = np.asarray(relaxed.get_forces(apply_constraint=False), dtype=float)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(
                f"{phase.phase_id}: QE relaxation has no readable final forces; see {work_dir}"
            ) from exc
        if final_forces.shape != (len(relaxed), 3) or not np.isfinite(final_forces).all():
            raise RuntimeError(
                f"{phase.phase_id}: QE relaxation has invalid final forces; see {work_dir}"
            )
        final_max_force = float(np.linalg.norm(final_forces, axis=1).max())
        if not np.isfinite(result.final_energy_ev):
            raise RuntimeError(f"{phase.phase_id}: QE relaxation energy is nonfinite")
        if final_max_force > phase.relaxation_force_tolerance_eV_per_A:
            raise RuntimeError(
                f"{phase.phase_id}: QE relaxation did not meet its force threshold; see {work_dir}"
            )
        stress = _relaxation_stress(relaxed) if do_cell else None
        _validate_relaxation_stress(phase, stress)
        return (
            relaxed,
            final_max_force,
            result.bfgs_steps,
            stress,
        )

    from matsim_agents.backends.dft.vasp_io import prepare_vasp_workdir
    from matsim_agents.backends.dft.vasp_relax import parse_relax_outputs

    assert cfg.vasp is not None
    vasp = cfg.vasp
    do_cell = _relaxes_cell(phase)
    relax_incar = vasp_job_incar(
        vasp.extra_incar,
        phase.vasp_magnetic_settings,
        {
            "IBRION": 2,
            "ISIF": 3 if do_cell else 2,
            "NSW": phase.relaxation_max_steps,
            "EDIFFG": -phase.relaxation_force_tolerance_eV_per_A,
        },
    )
    prepare_vasp_workdir(
        atoms,
        str(work_dir),
        incar_template=vasp.incar_template,
        potcar_dir=vasp.potcar_dir,
        kpoints_template=vasp.kpoints_template,
        extra_incar=relax_incar,
    )
    argv = [
        "bash",
        str(vasp.vasp_wrapper),
        str(work_dir),
        str(vasp.vasp_bin),
        *launch.wrapper_args(),
    ]
    log_path = work_dir / "vasp.out"
    try:
        with log_path.open("w") as log_file:
            proc = subprocess.run(
                argv,
                cwd=work_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=vasp.timeout_sec,
                check=False,
                env={**launch.environment(), **vasp.runtime_environment()},
            )
        result = parse_relax_outputs(work_dir, return_code=proc.returncode)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{phase.phase_id}: VASP relaxation timed out in {work_dir}") from exc
    if (
        not result.converged
        or result.return_code != 0
        or result.final_atoms is None
        or result.final_energy_eV is None
        or not np.isfinite(result.final_energy_eV)
        or result.final_max_force_eV_per_A is None
        or not np.isfinite(result.final_max_force_eV_per_A)
        or result.final_max_force_eV_per_A > phase.relaxation_force_tolerance_eV_per_A
    ):
        raise RuntimeError(
            f"{phase.phase_id}: VASP relaxation did not converge to its force threshold; "
            f"see {work_dir}"
        )
    stress = result.final_stress_eV_per_A3 if do_cell else None
    _validate_relaxation_stress(phase, stress)
    return result.final_atoms, result.final_max_force_eV_per_A, result.n_ionic_steps, stress


def _relaxation_stress(atoms: Atoms) -> np.ndarray | None:
    """Return ASE stress in eV/Å³ from a parsed final relaxation frame."""
    if atoms.calc is None or "stress" not in atoms.calc.results:
        return None
    return np.asarray(atoms.calc.results["stress"], dtype=np.float64)


def _max_abs_stress(stress: list[float] | np.ndarray | None) -> float | None:
    if stress is None:
        return None
    values = np.asarray(stress, dtype=np.float64)
    if values.size not in {6, 9} or not np.isfinite(values).all():
        return None
    return float(np.max(np.abs(values)))


def _validate_relaxation_stress(phase: ElementalPhaseSpec, stress: np.ndarray | None) -> None:
    if not _relaxes_cell(phase):
        return
    tolerance = phase.relaxation_stress_tolerance_eV_per_A3
    maximum = _max_abs_stress(stress)
    if tolerance is None or maximum is None or maximum > tolerance:
        raise RuntimeError(
            f"{phase.phase_id}: cell relaxation did not meet its stress threshold "
            f"({maximum} eV/Å³; tolerance {tolerance} eV/Å³)"
        )


class _PreparedPhase(NamedTuple):
    phase: ElementalPhaseSpec
    atoms: Atoms
    geometry_bytes: bytes
    cfg: DFTConfig
    signature: str
    execution_signature: str
    input_digest: str
    relax_key: str | None
    cached_relaxation: CachedElementalRelaxation | None
    relaxed_bytes: bytes
    atoms_for_static: Atoms
    static_digest: str
    static_key: str
    launch: ProcessLaunch


class _ReferenceRecord(NamedTuple):
    phase: ElementalPhaseSpec
    relaxed_bytes: bytes
    record: CachedElementalCalculation
    relaxation: CachedElementalRelaxation | None
    input_digest: str


class _DFTAttemptBudget:
    """Count launched reference DFT calculations against an optional cap."""

    def __init__(self, cap: int | None):
        self.cap = cap
        self.attempts = 0

    def reserve(self) -> None:
        if self.cap is not None and self.attempts >= self.cap:
            raise ValueError("Reference DFT calculation cap reached before launch")
        self.attempts += 1


def _static_cache_key(
    phase: ElementalPhaseSpec,
    protocol: Any,
    static_digest: str,
    signature: str,
    execution_signature: str,
) -> str:
    """Content key for a single-point reference calculation in the shared cache."""
    static_identity = {
        "schema_version": 4,
        "geometry_sha256": static_digest,
        "method_signature": signature,
        "execution_signature": execution_signature,
        "phase": {
            "element": phase.element,
            "kind": phase.kind,
            "magnetic_state": phase.magnetic_state,
            "qe_magnetic_settings": phase.qe_magnetic_settings,
            "vasp_magnetic_settings": phase.vasp_magnetic_settings,
            "kpts": phase.kpts,
        },
        "protocol": protocol,
    }
    if not _no_site_moments(phase):
        static_identity["phase"]["qe_site_starting_magnetization"] = list(
            phase.qe_site_starting_magnetization
        )
    return hashlib.sha256(json.dumps(static_identity, sort_keys=True).encode()).hexdigest()


def _prepare_reference_phase(
    phase: ElementalPhaseSpec,
    dft: DFTConfig,
    launch: ProcessLaunch,
    plan: ElementalReferencePlan,
    cache_dir: Path,
) -> _PreparedPhase:
    """Validate one declared phase and resolve any cached relaxation/static results."""
    geometry_bytes = phase.structure_path.read_bytes()
    frames = list(read(phase.structure_path, index=":"))
    if len(frames) != 1 or not len(frames[0]):
        raise ValueError(f"{phase.phase_id}: reference must contain exactly one nonempty frame")
    atoms = frames[0]
    if sha256_file(phase.structure_path) != hashlib.sha256(geometry_bytes).hexdigest():
        raise ValueError(f"{phase.phase_id}: reference geometry changed during preflight")
    if set(atoms.get_chemical_symbols()) != {phase.element}:
        raise ValueError(f"{phase.phase_id}: reference must be pure {phase.element}")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError(f"{phase.phase_id}: invalid reference geometry")
    if phase.kind == "bulk" and not atoms.pbc.all():
        raise ValueError(f"{phase.phase_id}: bulk reference must be periodic")
    cfg = _phase_config(dft, phase)
    signature = dft_method_signature(cfg, {phase.element})
    execution_signature = dft_execution_signature(cfg, launch)
    input_digest = hashlib.sha256(geometry_bytes).hexdigest()
    relax_key = (
        _relaxation_key(phase, input_digest, signature, execution_signature)
        if phase.geometry_status == "requires_relaxation"
        else None
    )
    serialized = io.StringIO()
    snapshot_atoms = atoms.copy()
    snapshot_atoms.calc = None
    write(serialized, snapshot_atoms, format="extxyz")
    relaxed_bytes = serialized.getvalue().encode()
    relaxation = None
    if relax_key is not None:
        relax_entry = cache_dir / "relaxations" / relax_key
        if relax_entry.exists():
            with exclusive_lock(relax_entry / "calculation.lock"):
                result_path = relax_entry / "result.json"
                geometry_path = relax_entry / "geometry.extxyz"
                if result_path.exists() or geometry_path.exists():
                    if not result_path.is_file() or not geometry_path.is_file():
                        raise ValueError(
                            f"{phase.phase_id}: incomplete cached elemental relaxation"
                        )
                    relaxation = CachedElementalRelaxation.model_validate_json(
                        result_path.read_text()
                    )
                    relaxed_bytes = geometry_path.read_bytes()
                    atoms_for_static = _validate_cached_relaxation(
                        phase,
                        atoms,
                        relaxation,
                        relax_key=relax_key,
                        input_digest=input_digest,
                        method_signature=signature,
                        execution_signature=execution_signature,
                        geometry_path=geometry_path,
                    )
        if relaxation is None:
            atoms_for_static = atoms
    else:
        atoms_for_static = atoms
    atoms_for_static = read(io.StringIO(relaxed_bytes.decode("utf-8")), format="extxyz")
    static_digest = hashlib.sha256(relaxed_bytes).hexdigest()
    static_key = _static_cache_key(
        phase, plan.protocol, static_digest, signature, execution_signature
    )
    if relax_key is None or relaxation is not None:
        static_entry = cache_dir / "calculations" / static_key
        if static_entry.exists():
            with exclusive_lock(static_entry / "calculation.lock"):
                static_result_path = static_entry / "result.json"
                static_geometry_path = static_entry / "geometry.extxyz"
                if static_result_path.exists() or static_geometry_path.exists():
                    if not static_result_path.is_file() or not static_geometry_path.is_file():
                        raise ValueError(
                            f"{phase.phase_id}: incomplete cached elemental calculation"
                        )
                    cached = _read_cached_calculation(static_result_path, phase.phase_id)
                    if (
                        cached.cache_key != static_key
                        or cached.geometry_sha256 != static_digest
                        or cached.method_signature != signature
                        or cached.execution_signature != execution_signature
                        or cached.n_atoms != len(atoms_for_static)
                        or sha256_file(static_geometry_path) != static_digest
                    ):
                        raise ValueError(f"{phase.phase_id}: invalid cached elemental calculation")
    return _PreparedPhase(
        phase,
        atoms,
        geometry_bytes,
        cfg,
        signature,
        execution_signature,
        input_digest,
        relax_key,
        relaxation,
        relaxed_bytes,
        atoms_for_static,
        static_digest,
        static_key,
        launch,
    )


def _preflight_reference_calculations(
    prepared: list[_PreparedPhase],
    cache_dir: Path,
    dft_approved: bool,
    max_dft_calculations: int | None,
) -> None:
    """Check approval and the DFT cap for every missing calculation before launching any."""
    # Preflight every phase before any DFT work, including the full approval gate.
    missing_relaxations = {
        record.relax_key: record.phase.phase_id
        for record in prepared
        if record.relax_key is not None and record.cached_relaxation is None
    }
    missing_static_keys = {
        record.static_key: record.phase.phase_id
        for record in prepared
        if (record.relax_key is None or record.cached_relaxation is not None)
        and not (cache_dir / "calculations" / record.static_key / "result.json").is_file()
    }
    calculation_count = len(missing_static_keys) + 2 * len(missing_relaxations)
    if not dft_approved and calculation_count:
        raise ValueError(
            "Missing reference DFT calculations require approval: "
            f"{sorted(set(missing_static_keys.values()) | set(missing_relaxations.values()))}"
        )
    if max_dft_calculations is not None and calculation_count > max_dft_calculations:
        raise ValueError(
            f"Reference plan needs {calculation_count} DFT calculations; "
            f"cap is {max_dft_calculations}"
        )


def _compute_reference(
    item: _PreparedPhase,
    plan: ElementalReferencePlan,
    cache_dir: Path,
    dft_approved: bool,
    budget: _DFTAttemptBudget,
) -> _ReferenceRecord:
    """Reuse or run the relaxation (if required) and the static single point for one phase."""
    (
        phase,
        atoms,
        _geometry_bytes,
        cfg,
        signature,
        execution_signature,
        input_digest,
        relax_key,
        cached_relaxation,
        relaxed_bytes,
        atoms_for_static,
        static_digest,
        static_key,
        launch,
    ) = item
    relaxation = cached_relaxation
    if relax_key is not None:
        relax_entry = cache_dir / "relaxations" / relax_key
        relax_entry.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(relax_entry / "calculation.lock"):
            relax_result_path = relax_entry / "result.json"
            relax_geometry_path = relax_entry / "geometry.extxyz"
            if relax_result_path.exists():
                relaxation = CachedElementalRelaxation.model_validate_json(
                    relax_result_path.read_text()
                )
                relaxed_bytes = relax_geometry_path.read_bytes()
                atoms_for_static = _validate_cached_relaxation(
                    phase,
                    atoms,
                    relaxation,
                    relax_key=relax_key,
                    input_digest=input_digest,
                    method_signature=signature,
                    execution_signature=execution_signature,
                    geometry_path=relax_geometry_path,
                )
                log.info("Reusing relaxed elemental geometry %s (%s)", phase.phase_id, relax_key)
            else:
                if not dft_approved:
                    raise ValueError(f"{phase.phase_id}: missing relaxation requires DFT approval")
                budget.reserve()
                work_dir = relax_entry / f"relax-{uuid.uuid4().hex}"
                log.info("Relaxing elemental reference %s (%s)", phase.phase_id, relax_key)
                (
                    relaxed_atoms,
                    final_force,
                    ionic_steps,
                    final_stress,
                ) = _run_reference_relaxation(phase, cfg, launch, atoms, work_dir)
                if (
                    relaxed_atoms.get_chemical_symbols() != atoms.get_chemical_symbols()
                    or not np.isfinite(relaxed_atoms.positions).all()
                    or not np.isfinite(relaxed_atoms.cell.array).all()
                    or (phase.kind == "bulk" and not relaxed_atoms.pbc.all())
                ):
                    raise RuntimeError(
                        f"{phase.phase_id}: relaxation returned invalid final geometry"
                    )
                if phase.kind == "molecule" and not np.allclose(
                    relaxed_atoms.cell.array, atoms.cell.array, atol=1e-8, rtol=0
                ):
                    raise RuntimeError(
                        f"{phase.phase_id}: molecular relaxation changed its vacuum cell"
                    )
                relaxed_atoms.calc = None
                geometry_tmp = relax_entry / "geometry.tmp.extxyz"
                write(geometry_tmp, relaxed_atoms, format="extxyz")
                relaxed_bytes = geometry_tmp.read_bytes()
                relaxed_digest = hashlib.sha256(relaxed_bytes).hexdigest()
                geometry_tmp.replace(relax_geometry_path)
                relaxation = CachedElementalRelaxation(
                    cache_key=relax_key,
                    input_geometry_sha256=input_digest,
                    relaxed_geometry_sha256=relaxed_digest,
                    method_signature=signature,
                    execution_signature=execution_signature,
                    n_atoms=len(atoms),
                    converged=True,
                    final_max_force_eV_per_A=final_force,
                    final_stress_eV_per_A3=(
                        None if final_stress is None else final_stress.reshape(-1).tolist()
                    ),
                    ionic_steps=ionic_steps,
                    work_dir=str(work_dir),
                )
                temporary = relax_entry / "result.tmp"
                temporary.write_text(relaxation.model_dump_json(indent=2) + "\n")
                temporary.replace(relax_result_path)
                atoms_for_static = relaxed_atoms
        static_digest = hashlib.sha256(relaxed_bytes).hexdigest()
        static_key = _static_cache_key(
            phase, plan.protocol, static_digest, signature, execution_signature
        )

    entry = cache_dir / "calculations" / static_key
    entry.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(entry / "calculation.lock"):
        result_path = entry / "result.json"
        if result_path.exists():
            record = _read_cached_calculation(result_path, phase.phase_id)
            if (
                record.cache_key != static_key
                or record.geometry_sha256 != static_digest
                or record.method_signature != signature
                or record.execution_signature != execution_signature
                or record.n_atoms != len(atoms_for_static)
                or sha256_file(entry / "geometry.extxyz") != static_digest
            ):
                raise ValueError(f"{phase.phase_id}: invalid cached elemental calculation")
            log.info("Reusing elemental DFT reference %s (%s)", phase.phase_id, static_key)
        else:
            if not dft_approved:
                raise ValueError(f"{phase.phase_id}: missing DFT calculation requires approval")
            budget.reserve()
            work_dir = entry / f"dft-{uuid.uuid4().hex}"
            log.info("Calculating elemental DFT reference %s (%s)", phase.phase_id, static_key)
            id_atoms, magnetic_config = _site_magnetism(phase, atoms_for_static)
            result = make_backend(cfg).run_one(
                DFTJobSpec(
                    phase.phase_id,
                    id_atoms,
                    str(work_dir),
                    launch=launch,
                    magnetic_config=magnetic_config,
                )
            )
            if (
                not result.converged
                or result.return_code != 0
                or result.backend != cfg.backend
                or result.energy_eV is None
                or not np.isfinite(result.energy_eV)
                or result.n_atoms != len(atoms_for_static)
            ):
                raise RuntimeError(
                    f"{phase.phase_id}: elemental DFT failed: {result.notes}; see {work_dir}"
                )
            if dft_method_signature(cfg, {phase.element}) != signature:
                raise ValueError("DFT protocol changed during elemental calculation")
            if result.final_atoms is not None and (
                result.final_atoms.get_chemical_symbols() != atoms_for_static.get_chemical_symbols()
                or not np.allclose(
                    result.final_atoms.positions,
                    atoms_for_static.positions,
                    atol=1e-6,
                    rtol=0,
                )
                or not np.allclose(
                    result.final_atoms.cell.array,
                    atoms_for_static.cell.array,
                    atol=1e-6,
                    rtol=0,
                )
            ):
                raise ValueError(f"{phase.phase_id}: single-point changed reference geometry")
            record = CachedElementalCalculation(
                cache_key=static_key,
                geometry_sha256=static_digest,
                method_signature=signature,
                execution_signature=execution_signature,
                n_atoms=len(atoms_for_static),
                energy_eV=result.energy_eV,
                magmoms_muB=_site_moments(
                    phase.phase_id, result.magmoms_muB, len(atoms_for_static)
                ),
                work_dir=str(work_dir),
            )
            (entry / "geometry.extxyz").write_bytes(relaxed_bytes)
            temporary = entry / "result.tmp"
            temporary.write_text(record.model_dump_json(indent=2) + "\n")
            temporary.replace(result_path)
    return _ReferenceRecord(phase, relaxed_bytes, record, relaxation, input_digest)


def _site_moments(phase_id: str, moments: object | None, n_atoms: int) -> list[float] | None:
    if moments is None:
        return None
    values = np.asarray(moments, dtype=float)
    if values.shape != (n_atoms,) or not np.isfinite(values).all():
        raise RuntimeError(f"{phase_id}: DFT returned invalid site moments {values.shape}")
    return values.tolist()


def _magnetic_outcome(
    phase: ElementalPhaseSpec, record: CachedElementalCalculation
) -> dict[str, str] | None:
    """Whether DFT kept the phase's per-site magnetic pattern; None when it declares none."""
    if phase.qe_site_starting_magnetization is None:
        return None
    n = len(phase.qe_site_starting_magnetization)
    if record.magmoms_muB is None or len(record.magmoms_muB) != n:
        return {"relation": "indeterminate", "classification": "insufficient_evidence"}
    atoms = Atoms(f"{phase.element}{n}")
    _, config = _site_magnetism(phase, atoms)
    comparison = compare_with_request(config, result_from_moments(record.magmoms_muB, range(n)))
    return {"relation": comparison.relation, "classification": comparison.classification}


def _reference_structure_bytes(geometry_bytes: bytes, record: CachedElementalCalculation) -> bytes:
    """The calculated geometry, with its DFT ``magmoms`` column when the run recorded them."""
    if record.magmoms_muB is None:
        return geometry_bytes
    atoms = read(io.StringIO(geometry_bytes.decode("utf-8")), format="extxyz")
    if len(atoms) != len(record.magmoms_muB):
        raise ValueError("cached site moments do not match the reference geometry")
    atoms.calc = None
    atoms.arrays["magmoms"] = np.asarray(record.magmoms_muB, dtype=float)
    serialized = io.StringIO()
    write(serialized, atoms, format="extxyz")
    return serialized.getvalue().encode()


def _write_reference_manifest(
    records: list[_ReferenceRecord],
    *,
    plan: ElementalReferencePlan,
    dft: DFTConfig,
    required_elements: set[str],
    output_dir: Path,
    compound_signature: str,
    phases_approved: bool,
    dft_approved: bool,
    budget: _DFTAttemptBudget,
) -> Path:
    """Select the lowest energy/atom phase per element and write the audited manifest."""
    output_dir.mkdir(parents=True)
    selected = {}
    audit = []
    for element in sorted(required_elements):
        candidates = [item for item in records if item[0].element == element]
        winner = min(
            candidates, key=lambda item: (item[2].energy_eV / item[2].n_atoms, item[0].phase_id)
        )
        phase, geometry_bytes, record, relaxation, input_digest = winner
        geometry = output_dir / f"{element}.extxyz"
        geometry.write_bytes(_reference_structure_bytes(geometry_bytes, record))
        selected[element] = {
            "structure_path": geometry.name,
            "structure_sha256": sha256_file(geometry),
            "input_geometry_sha256": input_digest,
            "geometry_status": phase.geometry_status,
            "energy_eV": record.energy_eV,
        }
        for candidate, _, result, phase_relaxation, phase_input_digest in candidates:
            outcome = _magnetic_outcome(candidate, result)
            if outcome is not None and outcome["relation"] not in KEPT_STATE:
                log.warning(
                    "%s: declared %s, DFT converged to %s (%s)%s",
                    candidate.phase_id,
                    candidate.magnetic_state,
                    outcome["classification"],
                    outcome["relation"],
                    "; it is the selected reference" if candidate is phase else "",
                )
            audit.append(
                {
                    **({} if outcome is None else {"magnetic_outcome": outcome}),
                    "phase": candidate.model_dump(mode="json"),
                    "calculation": result.model_dump(mode="json"),
                    "energy_eV_per_atom": result.energy_eV / result.n_atoms,
                    "input_geometry_sha256": phase_input_digest,
                    "geometry_status": candidate.geometry_status,
                    "relaxation": (
                        phase_relaxation.model_dump(mode="json")
                        if phase_relaxation is not None
                        else None
                    ),
                    "selected": candidate.phase_id == phase.phase_id,
                }
            )
    manifest_path = output_dir / "elemental-references.json"
    manifest_path.write_text(
        json.dumps(
            {
                "backend": dft.backend,
                "method_signature": compound_signature,
                "base_method_signature": dft_method_signature(dft, set()),
                "element_method_signatures": {
                    element: dft_method_signature(dft, {element})
                    for element in sorted(required_elements)
                },
                "references": selected,
                "selection": {
                    "protocol": plan.protocol,
                    "phases_approved": phases_approved,
                    "dft_approved": dft_approved,
                    "dft_attempts": budget.attempts,
                    "scope": "lowest_among_declared_phases_after_required_relaxations",
                    "phases": audit,
                },
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return manifest_path


def prepare_elemental_references(
    plan: ElementalReferencePlan,
    dft: DFTConfig,
    *,
    launch: ProcessLaunch,
    required_elements: set[str],
    cache_dir: Path,
    output_dir: Path,
    phases_approved: bool = False,
    dft_approved: bool = False,
    max_dft_calculations: int | None = None,
) -> Path:
    """Select lowest energy/atom among declared phases, never an implicit search.

    A phase explicitly attested as ``verified_converged`` gets a fixed-geometry
    single point. Other phases are relaxed first, must meet the requested force
    threshold, and then receive a production-protocol single point. This only
    compares declared phases; it is not an implicit structure or magnetic-state
    search.
    """
    if not phases_approved:
        raise ValueError("Elemental reference phase selection requires explicit approval")
    if not required_elements:
        raise ValueError("Elemental references require a nonempty element set")
    missing = required_elements - {phase.element for phase in plan.phases}
    if missing:
        raise ValueError(f"Approved reference plan lacks coverage for {sorted(missing)}")
    if output_dir.exists():
        raise ValueError(f"Elemental reference snapshot already exists: {output_dir}")
    if max_dft_calculations is not None and max_dft_calculations < 0:
        raise ValueError("Reference DFT calculation cap must be nonnegative")
    cache_dir = Path(cache_dir).expanduser().resolve()
    compound_signature = dft_method_signature(dft, required_elements)

    prepared = []
    for phase in sorted(plan.phases, key=lambda item: item.phase_id):
        if phase.element not in required_elements:
            continue
        prepared.append(_prepare_reference_phase(phase, dft, launch, plan, cache_dir))

    _preflight_reference_calculations(prepared, cache_dir, dft_approved, max_dft_calculations)
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = []
    budget = _DFTAttemptBudget(max_dft_calculations)
    for item in prepared:
        records.append(_compute_reference(item, plan, cache_dir, dft_approved, budget))

    if dft_method_signature(dft, required_elements) != compound_signature:
        raise ValueError("Compound DFT protocol changed during reference preparation")
    for phase, _, geometry_bytes, cfg, signature, *_ in prepared:
        if (
            phase.structure_path.read_bytes() != geometry_bytes
            or dft_method_signature(cfg, {phase.element}) != signature
        ):
            raise ValueError(f"{phase.phase_id}: reference inputs changed during preparation")
    manifest_path = _write_reference_manifest(
        records,
        plan=plan,
        dft=dft,
        required_elements=required_elements,
        output_dir=output_dir,
        compound_signature=compound_signature,
        phases_approved=phases_approved,
        dft_approved=dft_approved,
        budget=budget,
    )
    load_elemental_reference_manifest(manifest_path, required_elements=required_elements)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-plan", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML with a top-level dft: block and a resources: plan that has a dft pool",
    )
    parser.add_argument("--elements", nargs="+", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--approve-reference-phases", action="store_true")
    parser.add_argument("--approve-dft", action="store_true")
    parser.add_argument("--max-dft-calculations", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    document = yaml.safe_load(args.config.read_text())
    if not isinstance(document, dict) or "dft" not in document:
        raise SystemExit(f"{args.config}: expected a top-level dft: block")
    dft = DFTConfig.model_validate(document["dft"])
    placement = ResourcePlan.from_mapping(document, source=args.config).place()
    if "dft" not in placement.pools:
        raise SystemExit(f"{args.config}: resources.pools.dft is required")
    manifest = prepare_elemental_references(
        ElementalReferencePlan.from_yaml(args.phase_plan),
        dft,
        launch=placement.pool("dft").launches[0],
        required_elements=set(args.elements),
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        phases_approved=args.approve_reference_phases,
        dft_approved=args.approve_dft,
        max_dft_calculations=args.max_dft_calculations,
    )
    print(manifest)


if __name__ == "__main__":
    main()
