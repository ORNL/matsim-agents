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

"""Configuration models for DFT single-point labelling backends."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from matsim_agents.backends.dft.qe_checkpoint import QECheckpointConfig
from matsim_agents.backends.dft.qe_fm_collapse import FMCollapseConfig
from matsim_agents.backends.dft.qe_scf_fallback import SCFFallbackConfig
from matsim_agents.backends.dft.qe_warm_start import QEWarmStartConfig

# Placement settings that moved to the ``resources:`` plan (docs/resource-dispatch.md).
_MOVED_TO_RESOURCES = {
    "nodes_per_job": "resources.pools.dft.nodes_per_job",
    "ranks_per_node": "resources.pools.dft (devices per node x ranks_per_device)",
    "threads_per_rank": "resources.pools.dft.threads_per_rank",
    "max_concurrent_jobs": "resources.pools.dft.max_concurrent",
}


def reject_moved_placement_fields(data: Any, block: str) -> Any:
    """Fail with a pointer to the ``resources:`` plan when a config sets a moved field."""

    if isinstance(data, dict) and (moved := [key for key in _MOVED_TO_RESOURCES if key in data]):
        targets = "; ".join(f"{block}.{key} -> {_MOVED_TO_RESOURCES[key]}" for key in moved)
        raise ValueError(f"placement settings moved to the resources: plan: {targets}")
    return data


class VASPConfig(BaseModel):
    """How to run VASP single-point calculations."""

    vasp_bin: Path = Field(..., description="Facility-provided or custom VASP executable path.")
    vasp_env_setup: Path | None = Field(
        None, description="Trusted Bash runtime setup script; overrides wrapper module defaults."
    )
    vasp_expected_sha256: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    vasp_ncl_bin: Path | None = Field(
        None,
        description=(
            "Noncollinear (spinor) VASP executable. Required to run a noncollinear, "
            "spin-orbit or spin-spiral magnetic configuration."
        ),
    )
    vasp_ncl_expected_sha256: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    vasp_wrapper: Path = Field(
        ...,
        description=(
            "Facility placement wrapper with arguments: work_dir, vasp_bin, nodes, "
            "ranks_per_node, threads_per_rank. Independent of installation source."
        ),
    )
    incar_template: Path = Field(..., description="INCAR template with Python str.format() slots.")
    kpoints_template: Path | None = Field(
        None, description="Optional KPOINTS template; otherwise auto KSPACING in INCAR."
    )
    potcar_dir: Path = Field(..., description="Directory containing per-element POTCAR files.")
    timeout_sec: int = 7200
    extra_incar: dict[str, str] = Field(default_factory=dict)

    def executable(self, *, spinor: bool = False, required: bool = True) -> Path:
        """The binary for a run: ``vasp_ncl_bin`` for spinor runs, else ``vasp_bin``.

        A spinor run with no ``vasp_ncl_bin`` is refused when ``required``; otherwise it falls
        back to ``vasp_bin`` (an INCAR the user wrote for a binary the user chose).
        """
        if not spinor:
            return self.vasp_bin
        if self.vasp_ncl_bin is not None:
            return self.vasp_ncl_bin
        if required:
            raise ValueError(
                "a noncollinear, spin-orbit or spin-spiral VASP run requires dft.vasp.vasp_ncl_bin"
            )
        return self.vasp_bin

    def runtime_environment(self, *, spinor: bool = False) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.vasp_env_setup is not None:
            env["VASP_ENV_SETUP"] = str(self.vasp_env_setup.resolve())
        ncl = spinor and self.vasp_ncl_bin is not None
        expected = self.vasp_ncl_expected_sha256 if ncl else self.vasp_expected_sha256
        if expected is not None:
            env["VASP_EXPECTED_SHA256"] = expected
        return env

    @model_validator(mode="before")
    @classmethod
    def _reject_placement(cls, data: Any) -> Any:
        return reject_moved_placement_fields(data, "dft.vasp")


_SCI_FLOAT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")
# Real-valued pw.x keys, with an optional "(i)" index; character keys keep their strings.
_REAL_KEY = re.compile(
    r"(.*_thr(_init)?|mixing_beta|degauss|ecutwfc|ecutrho|ecfixed|qcutz|q2sigma|ecutfock|"
    r"tot_charge|tot_magnetization|starting_magnetization|press|upscale|wmass|dt|"
    r"emaxpos|eopreg|eamp)(\(\d+\))?",
    re.IGNORECASE,
)


class QEBackendConfig(BaseModel):
    """How to run Quantum ESPRESSO ``pw.x`` single-point SCF calculations.

    The Python side fills in element-aware defaults (plane-wave cutoffs,
    smearing, k-mesh) via :func:`matsim_agents.backends.dft.qe_relax.recommend_settings`
    so most fields are optional. Pin them explicitly for production runs.
    """

    pw_bin: Path = Field(..., description="Path to pw.x on Frontier (e.g. install-gpu/bin/pw.x).")
    pw_wrapper: Path = Field(
        ...,
        description=(
            "Bash wrapper that does `module reset && module load PrgEnv-cray ...` "
            "and execs `srun pw.x -in <input>`. Provided at "
            "deployments/frontier/launchers/_qe-step-frontier.sh."
        ),
    )
    pseudo_dir: Path = Field(
        ...,
        description=(
            "Directory containing per-element UPF pseudopotentials. The QE "
            "backend auto-detects ``<symbol>.*.UPF`` per element."
        ),
    )
    pw_template: Path | None = Field(
        None,
        description=(
            "Optional pw.in namelist template (analogue of VASP's INCAR "
            "template). When set, the backend reads this file, runs "
            "``str.format(nat=, ntyp=, pseudo_dir=, prefix=, outdir=)`` on "
            "it, and APPENDS the auto-generated structure cards "
            "(ATOMIC_SPECIES, CELL_PARAMETERS, ATOMIC_POSITIONS, K_POINTS). "
            "When None, the backend generates the full pw.in programmatically "
            "via recommend_settings(). The two paths are mutually exclusive: "
            "the namelist-level pins below (ecutwfc_ry, occupations, "
            "extra_control, ...) are IGNORED when pw_template is set — put "
            "those values in the template directly."
        ),
    )
    # Optional explicit overrides (None ⇒ auto from element table).
    ecutwfc_ry: float | None = None
    ecutrho_ry: float | None = None
    kpts: tuple[int, int, int] | None = None
    koffset: tuple[int, int, int] | None = None
    occupations: Literal["smearing", "fixed", "tetrahedra"] | None = None
    smearing: str = "gaussian"
    degauss_ry: float = 0.01
    pseudopotentials: dict[str, str] | None = Field(
        None,
        description="Optional explicit {symbol: filename} mapping (else auto-detected).",
    )
    pseudo_manifest: Path | None = None
    functional: str = "PBE"
    cutoff_override_reason: str | None = None
    extra_control: dict[str, Any] = Field(default_factory=dict)
    extra_system: dict[str, Any] = Field(default_factory=dict)
    extra_electrons: dict[str, Any] = Field(default_factory=dict)
    hubbard_u_eV: dict[str, float] = Field(default_factory=dict)
    hubbard_manifold: dict[str, str] = Field(default_factory=dict)
    hubbard_projector: str = "ortho-atomic"
    timeout_sec: int = 7200
    # Stop pw.x cleanly before the timeout / job end and resume it on rerun (qe_checkpoint).
    checkpoint: QECheckpointConfig = Field(default_factory=QECheckpointConfig)
    # Detect a ferromagnetic start whose total moment collapsed and stop it cleanly
    # (qe_fm_collapse); it continues with the SCF mixing fallback.
    fm_collapse: FMCollapseConfig = Field(default_factory=FMCollapseConfig)
    # Rerun a spin-polarized SCF that collapsed or did not converge with a more stable mixing,
    # from its saved density, to the same conv_thr (qe_scf_fallback).
    scf_fallback: SCFFallbackConfig = Field(default_factory=SCFFallbackConfig)
    # Start from the converged state of a neighbouring structure (qe_warm_start).
    warm_start: QEWarmStartConfig = Field(default_factory=QEWarmStartConfig)

    @field_validator("extra_control", "extra_system", "extra_electrons")
    @classmethod
    def _float_strings(cls, value: dict[str, Any]) -> dict[str, Any]:
        # YAML 1.1 reads 1e-9 (no decimal point) as a string; pw.x rejects a quoted number.
        return {k: float(v) if isinstance(v, str) and _REAL_KEY.fullmatch(k)
                and _SCI_FLOAT.fullmatch(v) else v for k, v in value.items()}  # fmt: skip

    @model_validator(mode="after")
    def _check_hubbard(self) -> QEBackendConfig:
        from matsim_agents.backends.dft.qe_hubbard import reject_legacy_keys, validate_hubbard

        reject_legacy_keys(self.extra_system, "dft.qe.extra_system")
        validate_hubbard(
            self.hubbard_u_eV, self.hubbard_manifold, self.hubbard_projector, self.hubbard_u_eV
        )
        if self.pw_template is not None and self.hubbard_u_eV:
            raise ValueError("dft.qe Hubbard settings cannot be used with pw_template")
        return self

    @model_validator(mode="before")
    @classmethod
    def _reject_placement(cls, data: Any) -> Any:
        return reject_moved_placement_fields(data, "dft.qe")


class DFTConfig(BaseModel):
    """Selects which DFT backend labels candidate structures.

    Exactly one of ``vasp`` / ``qe`` must be populated, matching ``backend``.
    """

    backend: Literal["vasp", "qe"] = "vasp"
    vasp: VASPConfig | None = None
    qe: QEBackendConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_placement(cls, data: Any) -> Any:
        return reject_moved_placement_fields(data, "dft")

    @model_validator(mode="after")
    def _check_backend_block(self) -> DFTConfig:
        if self.backend == "vasp" and self.vasp is None:
            raise ValueError("dft.backend='vasp' requires a dft.vasp block.")
        if self.backend == "qe" and self.qe is None:
            raise ValueError("dft.backend='qe' requires a dft.qe block.")
        return self
