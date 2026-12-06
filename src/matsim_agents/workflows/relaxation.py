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

"""Unified MLIP, DFT, and MLIP-to-DFT relaxation workflow.

This module composes existing backend implementations.  It owns scientific
policy, run storage, validation, and failure records; numerical kernels remain
in :mod:`matsim_agents.backends` and can still be used independently.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from matsim_agents.backends.dft.qe_checkpoint import QECheckpointConfig
from matsim_agents.backends.mlip.config import MLIPConfig
from matsim_agents.backends.mlip.relaxation import RelaxStructureInput, relax_with_mlip
from matsim_agents.core.contracts import (
    ApprovalPolicy,
    EvidenceLevel,
    ProvenanceRecord,
    ValidationRecord,
    WorkflowStatus,
)
from matsim_agents.core.relaxation import RelaxationResult
from matsim_agents.execution.allocation import short_host
from matsim_agents.execution.placement import ProcessLaunch, ResourcePlan
from matsim_agents.execution.recovery import is_input_diagnostic
from matsim_agents.execution.run_directory import ScientificRunDirectory
from matsim_agents.science.magnetism.config import MagneticConfiguration


class RelaxationMode(StrEnum):
    MLIP = "mlip"
    DFT = "dft"
    MLIP_DFT = "mlip-dft"


class GeometryControls(BaseModel):
    relax_atoms: bool = True
    relax_cell: bool = False
    fixed_atom_indices: list[int] = Field(default_factory=list)
    charge: float | None = None  # unset: the selected MLIP's configured charge
    spin: float | None = None  # unset: the selected MLIP's configured spin
    pressure_GPa: float | None = None
    preserve_symmetry: bool = False

    @model_validator(mode="after")
    def _has_degrees_of_freedom(self) -> GeometryControls:
        if not self.relax_atoms and not self.relax_cell:
            raise ValueError("a relaxation must enable relax_atoms and/or relax_cell")
        return self


PLACEMENT_PLACEHOLDERS = ("{nodes}", "{ranks_per_node}", "{threads_per_rank}")


class DFTBackendConfig(BaseModel):
    backend: str = "qe"
    launcher: str | list[str] | None = Field(
        None,
        description=(
            "Command that runs the DFT code. A list may use {work_dir} and {input}, and "
            "{nodes}, {ranks_per_node}, {threads_per_rank} filled from the placement."
        ),
    )
    pseudo_dir: str | None = None
    potcar_dir: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    magnetic_configuration: MagneticConfiguration | None = Field(
        None,
        description=(
            "Magnetic state of the input structure, keyed by atom_id. A structure file with "
            "no atom_id array is numbered 0..N-1 in file order. VASP runs collinear, "
            "noncollinear and spin-orbit states (the last two need a launcher for the spinor "
            "binary); QE runs collinear states."
        ),
    )
    environment: dict[str, str] = Field(default_factory=dict)
    timeout_sec: int | None = Field(None, gt=0)
    checkpoint: QECheckpointConfig = Field(
        default_factory=QECheckpointConfig,
        description=(
            "Must stay disabled: each relaxation writes a new run directory, so a pw.x run "
            "stopped at its checkpoint could not be resumed."
        ),
    )

    @field_validator("checkpoint")
    @classmethod
    def _checkpoint_not_resumable(cls, value: QECheckpointConfig) -> QECheckpointConfig:
        if value.enabled:
            raise ValueError(
                "QE checkpointing is not supported in the relaxation workflow: every run "
                "creates a new run directory, so a stopped pw.x segment cannot be resumed"
            )
        return value

    launch: ProcessLaunch | None = Field(
        None,
        description=(
            "Resolved placement for this calculation; set from the config's resources: "
            "plan or by the calling workflow."
        ),
    )

    def launcher_argv(self, default: str, *, work_dir: str | Path | None = None) -> list[str]:
        argv = (
            [self.launcher] if isinstance(self.launcher, str) else list(self.launcher or [default])
        )
        if any(token in PLACEMENT_PLACEHOLDERS for token in argv):
            if self.launch is None:
                raise ValueError(
                    "DFT launcher uses placement placeholders; add a resources: plan with a "
                    "dft pool"
                )
            values = dict(zip(PLACEMENT_PLACEHOLDERS, self.launch.wrapper_args(), strict=True))
            argv = [values.get(token, token) for token in argv]
        if work_dir is not None:
            argv = [str(Path(work_dir).resolve()) if t == "{work_dir}" else t for t in argv]
        return argv

    def launch_environment(self, default: str) -> dict[str, str] | None:
        """Placement variables for the DFT process.

        A launcher that takes ``{nodes}``/``{ranks_per_node}``/``{threads_per_rank}``
        is a step wrapper (``srun``/``mpiexec``) and gets node-wide device indices.
        Any other launcher is one process on this node: its placement must be one
        rank on this node, and its device mask is translated through this
        process's mask.
        """

        if self.launch is None:
            return {**os.environ, **self.environment} if self.environment else None
        argv = (
            [self.launcher] if isinstance(self.launcher, str) else list(self.launcher or [default])
        )
        if any(token in PLACEMENT_PLACEHOLDERS for token in argv):
            return {**self.launch.environment({}), **self.environment}
        if self.launch.total_ranks != 1:
            raise ValueError(
                f"DFT launcher {argv[0]!r} starts one process, but the dft pool resolved to "
                f"{self.launch.node_count} node(s) x {self.launch.ranks_per_node} rank(s); use a "
                "step wrapper with {nodes}, {ranks_per_node}, and {threads_per_rank}"
            )
        local = short_host(socket.gethostname())
        hosts = [short_host(host) for host in self.launch.hosts]
        if hosts != [local]:
            raise ValueError(
                f"DFT launcher {argv[0]!r} runs directly on this node ({local}), but the dft "
                f"pool places it on {self.launch.hosts}; use a step wrapper with {{nodes}}, "
                "{ranks_per_node}, and {threads_per_rank}, or place the dft pool here"
            )
        return {**self.launch.environment({}, local=True), **self.environment}

    @model_validator(mode="after")
    def _valid_backend(self) -> DFTBackendConfig:
        if self.backend not in {"qe", "vasp"}:
            raise ValueError("DFT relaxation backend must be 'qe' or 'vasp'")
        if self.backend == "qe" and not self.pseudo_dir:
            raise ValueError("QE relaxation requires pseudo_dir")
        if self.backend == "vasp" and not self.potcar_dir:
            raise ValueError("VASP relaxation requires potcar_dir")
        magnetic = self.magnetic_configuration
        if magnetic is not None and magnetic.magnetism_model != "collinear":
            if self.backend != "vasp":
                raise ValueError("QE relaxation runs collinear magnetic configurations only")
            if self.launcher is None:
                raise ValueError(
                    f"a {magnetic.magnetism_model} VASP relaxation requires an explicit "
                    "launcher for the spinor binary"
                )
        return self


class ScientificRelaxationConfig(BaseModel):
    mode: RelaxationMode
    structure_path: str
    output_root: str = "./runs"
    geometry: GeometryControls = Field(default_factory=GeometryControls)
    mlip: MLIPConfig | None = Field(
        None, description="MLIP backend and its settings; required for mlip modes."
    )
    dft: DFTBackendConfig | None = None
    approvals: ApprovalPolicy = Field(default_factory=ApprovalPolicy)
    dft_approved: bool = False
    max_steps: int = Field(200, ge=1)
    force_tolerance_eV_per_A: float = Field(0.02, gt=0)
    parent_run_id: str | None = None
    resources: ResourcePlan | None = Field(
        None,
        description="Placement for the DFT stage; its dft pool's first job group runs it.",
    )

    @model_validator(mode="after")
    def _mode_requirements(self) -> ScientificRelaxationConfig:
        if self.mode in {RelaxationMode.DFT, RelaxationMode.MLIP_DFT} and self.dft is None:
            raise ValueError(f"mode={self.mode.value!r} requires dft configuration")
        if self.mode in {RelaxationMode.MLIP, RelaxationMode.MLIP_DFT} and self.mlip is None:
            raise ValueError(f"mode={self.mode.value!r} requires an mlip configuration")
        if self.resources is not None and "dft" not in self.resources.pools:
            raise ValueError("resources: for a relaxation requires a dft pool")
        return self


class RelaxationStageResult(BaseModel):
    stage: str
    backend: str
    evidence_level: EvidenceLevel
    input_structure_path: str
    optimized_structure_path: str | None = None
    energy_eV: float | None = None
    max_force_eV_per_A: float | None = None
    steps: int = 0
    converged: bool = False
    failure_reason: str | None = None
    return_code: int | None = None
    scf_converged: bool | None = None
    scf_iterations_per_step: list[int] | None = None
    wall_time_sec: float | None = None
    site_moments_muB: list[float] | list[list[float]] | None = Field(
        None,
        description=(
            "Final per-atom moments in the atom order of the input structure: one value per "
            "atom for a collinear run, a Cartesian vector per atom for a spinor run."
        ),
    )
    nodes: int | None = Field(None, description="Nodes the placement gave the calculation.")
    devices: int | None = Field(None, description="Accelerator devices it was given.")
    device_kind: str | None = Field(None, description="What a device is, e.g. 'rocm-gcd'.")
    gpus: float | None = Field(None, description="Physical GPU packages it was given.")
    artifacts: dict[str, str] = Field(default_factory=dict)


class ScientificRelaxationResult(BaseModel):
    run_id: str
    run_directory: str
    mode: RelaxationMode
    status: WorkflowStatus
    stages: list[RelaxationStageResult]
    final_structure_path: str | None = None
    validations: list[ValidationRecord] = Field(default_factory=list)
    failure_reason: str | None = None
    failure_type: str | None = None


def _apply_constraints(path: str, destination: Path, controls: GeometryControls) -> str:
    from ase.constraints import FixAtoms
    from ase.io import read, write

    atoms = read(path)
    invalid = [i for i in controls.fixed_atom_indices if i < 0 or i >= len(atoms)]
    if invalid:
        raise ValueError(f"fixed atom indices out of range: {invalid}")
    if controls.fixed_atom_indices:
        atoms.set_constraint(FixAtoms(indices=controls.fixed_atom_indices))
    destination.parent.mkdir(parents=True, exist_ok=True)
    write(destination, atoms)
    return str(destination)


def _mlip_stage(
    input_path: str,
    run: ScientificRunDirectory,
    cfg: ScientificRelaxationConfig,
    runner: Callable[[RelaxStructureInput], RelaxationResult],
) -> RelaxationStageResult:
    args = RelaxStructureInput(
        structure_path=input_path,
        mlip=cfg.mlip,
        output_dir=str(run.path / "calculations" / "mlip"),
        maxiter=cfg.max_steps,
        fmax=cfg.force_tolerance_eV_per_A,
        relax_cell=cfg.geometry.relax_cell,
        charge=cfg.geometry.charge,
        spin=cfg.geometry.spin,
    )
    result = runner(args)
    return RelaxationStageResult(
        stage="mlip_relaxation",
        backend=cfg.mlip.backend,
        evidence_level=EvidenceLevel.MLIP_RELAXATION,
        input_structure_path=input_path,
        optimized_structure_path=result.optimized_structure_path,
        energy_eV=result.final_energy_eV,
        max_force_eV_per_A=result.final_max_force_eV_per_A,
        steps=result.num_steps,
        converged=result.converged,
        failure_reason=None
        if result.converged
        else "MLIP relaxation did not meet convergence criteria",
        artifacts={"trajectory": result.trajectory_path, "log": result.log_csv_path},
    )


def _read_text(path: str | Path) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def _not_converged(code: str, return_code: int, output: str, started: bool) -> str:
    reason = f"{code} did not converge (return code {return_code})"
    if return_code == 0:
        return reason
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for index, line in enumerate(lines):
        if line.startswith("Error in routine"):
            diagnostic = " ".join(lines[index : index + 2])[:300]
            if not started or is_input_diagnostic(diagnostic):
                return f"{reason}: {diagnostic}"
        if "Error reading item" in line:  # VASP's INCAR parser, possibly inside a box
            return f"{reason}: {line.strip('| ')[:300]}"
    if started:
        return reason
    return f"{reason}: {lines[-1][:300]}" if lines else reason


def _qe_scf_converged(output: str) -> bool:
    """Whether the last SCF cycle converged; an earlier one may fail (scf_must_converge off)."""
    failed = output.rfind("convergence NOT achieved")
    return failed < 0 or output.rfind("convergence has been achieved") > failed


def _dft_stage(
    input_path: str, run: ScientificRunDirectory, cfg: ScientificRelaxationConfig
) -> RelaxationStageResult:
    from ase.io import read, write

    dft = cfg.dft
    assert dft is not None
    if dft.launch is None and cfg.resources is not None:
        placement = cfg.resources.place(run.path)
        dft = dft.model_copy(update={"launch": placement.pool("dft").launches[0]})
    work_dir = run.path / "calculations" / dft.backend
    allocation = dft.launch.allocation() if dft.launch is not None else {}
    atoms = read(input_path)
    magnetic = dft.magnetic_configuration
    if magnetic is not None and "atom_id" not in atoms.arrays:
        atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
    calculation = "vc-relax" if cfg.geometry.relax_cell else "relax"
    if dft.backend == "vasp":
        from matsim_agents.backends.dft.vasp import vasp_outcar_site_moments
        from matsim_agents.backends.dft.vasp_relax import (
            prepare_relax_workdir,
            recommend_settings,
            run_vasp,
        )

        settings = recommend_settings(
            atoms,
            dft.potcar_dir,
            calculation=calculation,
            nsw=cfg.max_steps,
            ediffg_eV_per_A=-cfg.force_tolerance_eV_per_A,
            **dft.settings,
        )
        prepare_relax_workdir(atoms, work_dir, settings, dft.potcar_dir or "", magnetic)
        result = run_vasp(
            work_dir,
            dft.launcher_argv("vasp_std", work_dir=work_dir),
            timeout_sec=dft.timeout_sec,
            env=dft.launch_environment("vasp_std"),
        )
        optimized = None
        if result.final_atoms is not None:
            optimized = str(run.path / "structures" / "dft_optimized.vasp")
            write(optimized, result.final_atoms)
        site_moments = None
        if magnetic is not None and magnetic.spin_polarized:
            moments = vasp_outcar_site_moments(
                work_dir, atoms, spinor=magnetic.magnetism_model != "collinear"
            )
            site_moments = None if moments is None else moments.tolist()
        return RelaxationStageResult(
            stage="dft_relaxation",
            backend="vasp",
            evidence_level=(
                EvidenceLevel.CONVERGED_DFT if result.converged else EvidenceLevel.LOW_FIDELITY_DFT
            ),
            input_structure_path=input_path,
            optimized_structure_path=optimized,
            energy_eV=result.final_energy_eV,
            max_force_eV_per_A=result.final_max_force_eV_per_A,
            steps=result.n_ionic_steps,
            converged=result.converged,
            failure_reason=None
            if result.converged
            else _not_converged(
                "VASP",
                result.return_code,
                _read_text(work_dir / "vasp.out"),
                bool(result.energies_eV) or any(result.scf_iterations_per_step),
            ),
            return_code=result.return_code,
            scf_converged=not result.scf_iterations_per_step
            or result.scf_iterations_per_step[-1] < settings.nelm,
            scf_iterations_per_step=(
                result.scf_iterations_per_step if any(result.scf_iterations_per_step) else None
            ),
            wall_time_sec=result.wall_time_sec,
            site_moments_muB=site_moments,
            artifacts={"work_dir": str(work_dir)},
            **allocation,
        )

    from matsim_agents.backends.dft.qe_relax import QESettings, run_pw, write_pw_input

    settings = QESettings(
        calculation=calculation,
        pseudo_dir=dft.pseudo_dir or "",
        nstep=cfg.max_steps,
        # Recorded known-answer pw.in files depend on this exact factor.
        forc_conv_thr_ry_au=cfg.force_tolerance_eV_per_A / 25.71104309541616,
        **dft.settings,
    )
    input_file = write_pw_input(atoms, settings, str(work_dir / "pw.in"), magnetic_config=magnetic)
    result = run_pw(
        input_file,
        str(work_dir),
        dft.launcher_argv("pw.x"),
        timeout_sec=dft.timeout_sec,
        env=dft.launch_environment("pw.x"),
        checkpoint=dft.checkpoint,
    )
    optimized = None
    try:
        final_atoms = read(result.stdout_path, index=-1, format="espresso-out")
        optimized = str(run.path / "structures" / "dft_optimized.extxyz")
        write(optimized, final_atoms)
    except Exception:  # output remains available for diagnosis
        pass
    force = result.final_max_force_eV_per_A
    stdout = _read_text(result.stdout_path)
    return RelaxationStageResult(
        stage="dft_relaxation",
        backend="qe",
        evidence_level=(
            EvidenceLevel.CONVERGED_DFT if result.converged else EvidenceLevel.LOW_FIDELITY_DFT
        ),
        input_structure_path=input_path,
        optimized_structure_path=optimized,
        energy_eV=result.final_energy_ev,
        max_force_eV_per_A=force,
        steps=result.bfgs_steps,
        converged=result.converged,
        failure_reason=None
        if result.converged
        else _not_converged("QE", result.return_code, stdout, result.scf_iterations_total > 0),
        return_code=result.return_code,
        scf_converged=_qe_scf_converged(stdout),
        scf_iterations_per_step=result.scf_iterations_per_step or None,
        wall_time_sec=result.wall_time_sec,
        artifacts={"input": input_file, "stdout": result.stdout_path},
        **allocation,
    )


def run_relaxation(
    cfg: ScientificRelaxationConfig,
    *,
    mlip_runner: Callable[[RelaxStructureInput], RelaxationResult] = relax_with_mlip,
) -> ScientificRelaxationResult:
    """Execute a composable relaxation and always persist a terminal result."""

    evidence = (
        EvidenceLevel.MLIP_RELAXATION
        if cfg.mode == RelaxationMode.MLIP
        else EvidenceLevel.CONVERGED_DFT
    )
    provenance = ProvenanceRecord(
        workflow="structure_relaxation",
        evidence_level=evidence,
        parent_run_id=cfg.parent_run_id,
        numerical_settings=cfg.model_dump(mode="json", exclude={"approvals"}),
        units={"energy": "eV", "force": "eV/angstrom", "pressure": "GPa"},
    )
    run = ScientificRunDirectory.create(
        cfg.output_root,
        workflow="structure_relaxation",
        request={"structure_path": cfg.structure_path, "mode": cfg.mode.value},
        resolved_config=cfg.model_dump(mode="json"),
        provenance=provenance,
    )
    stages: list[RelaxationStageResult] = []
    validations: list[ValidationRecord] = []
    constrained = run.path / "structures" / f"input{Path(cfg.structure_path).suffix or '.extxyz'}"
    try:
        current = _apply_constraints(cfg.structure_path, constrained, cfg.geometry)
        if cfg.mode in {RelaxationMode.MLIP, RelaxationMode.MLIP_DFT}:
            stage = _mlip_stage(current, run, cfg, mlip_runner)
            stages.append(stage)
            run.append_event("stage_complete", stage.model_dump(mode="json"))
            if stage.optimized_structure_path:
                current = stage.optimized_structure_path
        if cfg.mode in {RelaxationMode.DFT, RelaxationMode.MLIP_DFT}:
            if cfg.approvals.before_dft and not cfg.dft_approved:
                raise PermissionError("DFT execution requires explicit dft_approved=true")
            stage = _dft_stage(current, run, cfg)
            stages.append(stage)
            run.append_event("stage_complete", stage.model_dump(mode="json"))
            if stage.optimized_structure_path:
                current = stage.optimized_structure_path
        final_stage = stages[-1]
        validations.append(
            ValidationRecord(
                stage="numerical",
                name="geometry_convergence",
                passed=final_stage.converged,
                message=(
                    "converged"
                    if final_stage.converged
                    else final_stage.failure_reason or "not converged"
                ),
                metrics={
                    "max_force_eV_per_A": final_stage.max_force_eV_per_A,
                    "steps": final_stage.steps,
                },
            )
        )
        status = WorkflowStatus.COMPLETE if final_stage.converged else WorkflowStatus.PARTIAL
        result = ScientificRelaxationResult(
            run_id=run.run_id,
            run_directory=str(run.path),
            mode=cfg.mode,
            status=status,
            stages=stages,
            final_structure_path=current,
            validations=validations,
            failure_reason=final_stage.failure_reason,
        )
    except Exception as exc:  # noqa: BLE001 - failures are first-class artifacts
        result = ScientificRelaxationResult(
            run_id=run.run_id,
            run_directory=str(run.path),
            mode=cfg.mode,
            status=WorkflowStatus.FAILED,
            stages=stages,
            validations=validations,
            failure_reason=str(exc),
            failure_type=type(exc).__name__,
        )
    run.write_json("results.json", result)
    run.append_event(
        "run_finished", {"status": result.status, "failure_reason": result.failure_reason}
    )
    return result


__all__ = [
    "DFTBackendConfig",
    "GeometryControls",
    "RelaxationMode",
    "RelaxationStageResult",
    "ScientificRelaxationConfig",
    "ScientificRelaxationResult",
    "run_relaxation",
]
