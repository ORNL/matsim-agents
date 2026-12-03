"""VASP backend: thin adapter around :mod:`backends.dft.vasp_io`.

The job orchestration logic (concurrency, ThreadPoolExecutor, timeouts) lives
in :mod:`backends.dft.runner`. This module only knows how to run *one*
VASP single-point: prepare INCAR/KPOINTS/POTCAR/POSCAR, exec the wrapper
script, parse vasprun.xml/OUTCAR.
"""

from __future__ import annotations

import os
import subprocess
import time
from typing import TYPE_CHECKING, Any

from matsim_agents.backends.dft.base import DFTJobSpec, DFTResult
from matsim_agents.backends.dft.vasp_io import (
    parse_vasp_workdir,
    prepare_vasp_workdir,
)

if TYPE_CHECKING:
    from matsim_agents.backends.dft.config import VASPConfig


def vasp_magnetic_incar(config: Any | None) -> dict[str, object]:
    """Map a validated collinear magnetic configuration to VASP INCAR overrides."""
    if config is None:
        return {}
    if getattr(config, "magnetism_model", "collinear") != "collinear":
        raise NotImplementedError(
            f"VASP backend does not execute {config.magnetism_model}; use QE or explicit INCAR"
        )
    if getattr(config, "initial_moment_vectors_muB", None) is not None:
        raise NotImplementedError("VASP dispatch rejects vector magnetic moments")

    atom_count = len(getattr(config, "atom_ids", ()))
    if not getattr(config, "spin_polarized", False):
        return {"ISPIN": 1, "MAGMOM": " ".join("0" for _ in range(atom_count))}

    moments = getattr(config, "initial_moments_muB", None)
    if moments is None:
        moments = getattr(config, "qe_starting_magnetization", None)
    if moments is None or len(moments) != atom_count:
        raise ValueError("collinear VASP magnetic config needs one initial moment per atom")
    return {"ISPIN": 2, "MAGMOM": " ".join(f"{float(value):.12g}" for value in moments)}


def vasp_magmoms(atoms: Any) -> Any | None:
    """Read collinear moments from ASE calculator results or atom arrays."""
    import numpy as np

    results = getattr(getattr(atoms, "calc", None), "results", {}) or {}
    raw = results.get("magmoms")
    if raw is None:
        arrays = getattr(atoms, "arrays", {})
        raw = arrays.get("magmoms")
    if raw is None:
        return None
    moments = np.asarray(raw, dtype=float)
    if moments.shape != (len(atoms),):
        return None
    return moments


class VASPBackend:
    """DFTBackend implementation for VASP 6.x using a facility placement wrapper."""

    name = "vasp"

    def __init__(self, cfg: VASPConfig) -> None:
        self.cfg = cfg
        self.timeout_sec = cfg.timeout_sec

    def run_one(self, spec: DFTJobSpec) -> DFTResult:
        cfg = self.cfg
        launch = spec.require_launch()
        magnetic_incar = vasp_magnetic_incar(spec.magnetic_config)
        extra_incar = {
            **(cfg.extra_incar or {}),
            **(spec.extra or {}),
            **magnetic_incar,
        }

        prepare_vasp_workdir(
            spec.atoms,
            spec.work_dir,
            incar_template=cfg.incar_template,
            potcar_dir=cfg.potcar_dir,
            kpoints_template=cfg.kpoints_template,
            extra_incar=extra_incar,
        )

        # Wrapper contract: <work_dir> <vasp_bin> <nodes> <ranks_per_node> <threads_per_rank>
        argv = [
            "bash",
            str(cfg.vasp_wrapper),
            spec.work_dir,
            str(cfg.vasp_bin),
            *launch.wrapper_args(),
        ]

        log_path = os.path.join(spec.work_dir, "vasp.out")
        t0 = time.time()
        with open(log_path, "w") as logf:
            try:
                proc = subprocess.run(
                    argv,
                    cwd=spec.work_dir,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    timeout=cfg.timeout_sec,
                    check=False,
                    env={**launch.environment(), **cfg.runtime_environment()},
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = 124
        elapsed = time.time() - t0

        parsed = parse_vasp_workdir(spec.work_dir, return_code=rc)
        magmoms = None
        if parsed.final_atoms is not None:
            magmoms = vasp_magmoms(parsed.final_atoms)
        return DFTResult(
            backend=self.name,
            work_dir=parsed.work_dir,
            return_code=parsed.return_code,
            converged=parsed.converged,
            energy_eV=parsed.energy_eV,
            forces_eV_per_A=parsed.forces_eV_per_A,
            stress_eV_per_A3=parsed.stress_eV_per_A3,
            n_atoms=parsed.n_atoms,
            wall_time_sec=parsed.wall_time_sec if parsed.wall_time_sec is not None else elapsed,
            final_atoms=parsed.final_atoms,
            magmoms_muB=magmoms,
            notes=parsed.notes,
        )
