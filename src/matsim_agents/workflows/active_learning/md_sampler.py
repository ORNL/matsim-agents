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

"""HydraGNN-driven ASE MD sampler that produces candidate structures for AL.

We run short MD trajectories from each user-provided seed structure using the
current HydraGNN MLFF as the force engine, then sub-sample frames at
``sample_every`` steps. Frames where the model predicts unphysically large
forces or atoms drift implausibly far from their starting positions are
filtered out — these usually indicate the model is exploring well outside its
training distribution and would crash VASP too.

This module is intentionally agnostic to the calculator implementation: it
calls ``calculator.calculate(atoms)`` via ASE and reads ``calc.results``.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write

from matsim_agents.backends.mlip.config import MLIPConfig
from matsim_agents.backends.mlip.pool import MLIPWorkerPool
from matsim_agents.core.seeding import numpy_rng
from matsim_agents.science.defects.point_defects import geometry_fingerprint
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.config import MDConfig

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Sampler                                                                     #
# --------------------------------------------------------------------------- #


def _read_structure(path: str | Path) -> Atoms:
    """Best-effort read of POSCAR/CIF/XYZ etc."""
    return ase_read(str(path))


def _max_displacement(start: np.ndarray, current: np.ndarray) -> float:
    """Max per-atom displacement between two configurations (Å, no MIC)."""
    return float(np.max(np.linalg.norm(current - start, axis=1)))


def _dlm_sizes(calculator, atoms: Atoms) -> np.ndarray:
    """Per-site moment sizes (muB) the DLM sign re-draws act on: those the calculator would
    start ``atoms`` at. Sites at zero (non-magnetic elements) stay at zero."""
    getter = getattr(calculator, "starting_moments", None)
    moments = None if getter is None else getter(atoms)
    if moments is None:
        raise ValueError(
            "md.dlm_spin_flip_fs needs a magnetic HydraGNN calculator (a model that takes "
            "per-site moments)"
        )
    m = np.asarray(moments, dtype=float)
    if not np.allclose(m[:, :2], 0.0):
        raise ValueError("DLM spin flips are collinear; the starting moments are non-collinear")
    return np.abs(m[:, 2])


def _dlm_moments(sizes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random collinear signs on the moment-carrying sites, half up, as the DLM labels
    (``seeded_collinear_alternatives``): zero net moment for equal sizes."""
    magnetic = np.flatnonzero(sizes > 0)
    n_up = min(max(1, round(0.5 * len(magnetic))), len(magnetic) - 1)
    signs = np.zeros_like(sizes)
    signs[magnetic] = -1.0
    signs[rng.choice(magnetic, size=n_up, replace=False)] = 1.0
    return sizes * signs


def _sample_seed(
    md_cfg: MDConfig,
    calculator,
    seed_path: str,
    out_dir: Path,
    rng: np.random.Generator,
    model_id: str | None = None,
) -> list[Candidate]:
    """Run MD from one seed and return its accepted snapshots in step order."""
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.nptberendsen import NPTBerendsen
    from ase.md.nvtberendsen import NVTBerendsen
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet

    atoms = _read_structure(seed_path)
    atoms.calc = calculator

    flip_every = md_cfg.spin_flip_steps
    dlm_sizes = None
    if flip_every is not None:
        dlm_sizes = _dlm_sizes(calculator, atoms)
        if np.count_nonzero(dlm_sizes) < 2:
            log.info(
                "MD seed=%s: fewer than two moment-carrying sites; no DLM spin flips",
                Path(seed_path).stem,
            )
            dlm_sizes = None
    # Own stream (spawn does not advance rng), so the thermostat noise is unchanged.
    spin_rng = rng.spawn(1)[0] if dlm_sizes is not None else None
    if dlm_sizes is not None:
        atoms.arrays.pop("initial_magmoms", None)  # e.g. (N, 3) seed moments
        atoms.set_initial_magnetic_moments(_dlm_moments(dlm_sizes, spin_rng))

    MaxwellBoltzmannDistribution(atoms, temperature_K=md_cfg.temperature_K, rng=rng)

    timestep = md_cfg.timestep_fs * units.fs
    if md_cfg.thermostat == "langevin":
        dyn = Langevin(
            atoms,
            timestep=timestep,
            temperature_K=md_cfg.temperature_K,
            friction=md_cfg.friction_inv_ps / units.fs * 1e-3,  # ps^-1 -> ASE units
            rng=rng,
        )
    elif md_cfg.thermostat == "nvt-berendsen":
        dyn = NVTBerendsen(
            atoms, timestep=timestep, temperature_K=md_cfg.temperature_K, taut=100 * units.fs
        )
    elif md_cfg.thermostat == "npt-berendsen":
        # Checked here: inside the MD loop a missing stress would only end the trajectory.
        try:
            atoms.get_stress()
        except NotImplementedError as exc:
            raise ValueError("md.thermostat npt-berendsen needs a model with stress") from exc
        dyn = NPTBerendsen(
            atoms,
            timestep=timestep,
            temperature_K=md_cfg.temperature_K,
            taut=100 * units.fs,
            pressure_au=md_cfg.pressure_GPa * units.GPa,
            taup=md_cfg.pressure_coupling_fs * units.fs,
            compressibility_au=1.0 / (md_cfg.bulk_modulus_GPa * units.GPa),
        )
    else:
        dyn = VelocityVerlet(atoms, timestep=timestep)

    seed_stem = Path(seed_path).stem
    traj_path = out_dir / f"traj_{seed_stem}.extxyz"
    # Truncate the trajectory file so resumed iterations don't accumulate.
    if traj_path.exists():
        traj_path.unlink()

    candidates: list[Candidate] = []
    npt = md_cfg.thermostat == "npt-berendsen"
    start_pos = atoms.get_positions().copy()
    start_scaled = atoms.get_scaled_positions(wrap=False)
    start_volume = atoms.get_volume() if npt else None
    skipped_force = 0
    skipped_drift = 0

    for step in range(md_cfg.n_steps):
        if dlm_sizes is not None and step > 0 and step % flip_every == 0:
            # Steneteg et al. (2012): new random moment state, positions and velocities kept.
            atoms.arrays.pop("initial_magmoms", None)  # e.g. (N, 3) seed moments
            atoms.set_initial_magnetic_moments(_dlm_moments(dlm_sizes, spin_rng))
        try:
            dyn.run(1)
        except Exception as exc:  # noqa: BLE001 — calculator may diverge
            log.warning(
                "MD step %d for seed %s crashed (%s); ending trajectory.",
                step,
                seed_stem,
                exc,
            )
            break

        if npt:
            change = atoms.get_volume() / start_volume - 1
            if not abs(change) <= md_cfg.max_volume_change:
                log.warning(
                    "MD step %d for seed %s: volume changed by %.1f%%; ending trajectory.",
                    step,
                    seed_stem,
                    100 * change,
                )
                break

        if (step + 1) % md_cfg.sample_every != 0:
            continue

        forces = atoms.get_forces()
        fmax = float(np.max(np.linalg.norm(forces, axis=1)))
        if fmax > md_cfg.max_force_threshold_eV_per_A:
            skipped_force += 1
            continue
        if npt:  # drift relative to the expanded lattice
            start_pos = start_scaled @ atoms.cell.array
        if _max_displacement(start_pos, atoms.get_positions()) > md_cfg.max_displacement_A:
            skipped_drift += 1
            continue

        energy = None
        with contextlib.suppress(Exception):
            energy = float(atoms.get_potential_energy())

        cand_atoms = atoms.copy()
        cand_atoms.calc = None  # detach calculator before serialising
        cand_atoms.info.update(
            sampling_method="md",
            md_step=step + 1,
            temperature_K=float(md_cfg.temperature_K),
            thermostat=md_cfg.thermostat,
        )
        candidates.append(
            Candidate(
                candidate_id=f"{seed_stem}_step{step + 1:06d}",
                atoms=cand_atoms,
                seed_path=seed_path,
                md_step=step + 1,
                predicted_energy_eV=energy,
                predicted_max_force_eV_per_A=fmax,
                predicted_forces_eV_per_A=forces.tolist(),
                predicted_stress_eV_per_A3=(
                    np.asarray(atoms.calc.results["stress"]).tolist()
                    if "stress" in atoms.calc.results
                    else None
                ),
                predicted_magmoms_muB=(
                    np.asarray(atoms.calc.results["magmoms"]).tolist()
                    if "magmoms" in atoms.calc.results
                    else None
                ),
                sampling_method="md",
                parent_id=seed_stem,
                sampling_run_id=seed_stem,
                geometry_fingerprint=geometry_fingerprint(cand_atoms),
                model_id=model_id,
                metadata={
                    "temperature_K": float(md_cfg.temperature_K),
                    "thermostat": md_cfg.thermostat,
                    **(
                        {
                            "pressure_GPa": float(md_cfg.pressure_GPa),
                            "volume_change": float(change),
                        }
                        if npt
                        else {}
                    ),
                    **(
                        {"dlm_spin_flip_fs": float(md_cfg.dlm_spin_flip_fs)}
                        if dlm_sizes is not None
                        else {}
                    ),
                },
            )
        )
        from ase.calculators.singlepoint import SinglePointCalculator

        saved_atoms = cand_atoms.copy()
        saved_atoms.info["candidate_id"] = candidates[-1].candidate_id
        if model_id is not None:
            saved_atoms.info["model_id"] = model_id
        saved_atoms.info["label_source"] = "mlip_prediction"
        results = {"forces": forces.copy()}
        if candidates[-1].predicted_stress_eV_per_A3 is not None:
            results["stress"] = candidates[-1].predicted_stress_eV_per_A3
        if candidates[-1].predicted_magmoms_muB is not None:
            results["magmoms"] = candidates[-1].predicted_magmoms_muB
        if energy is not None:
            results["energy"] = energy
        saved_atoms.calc = SinglePointCalculator(saved_atoms, **results)
        ase_write(str(traj_path), saved_atoms, append=True, format="extxyz")

    log.info(
        "MD seed=%s: accepted=%d, skipped_force=%d, skipped_drift=%d",
        seed_stem,
        len(candidates),
        skipped_force,
        skipped_drift,
    )
    return candidates


# Calculators loaded by an MD worker process, reused across its seeds; across AL
# iterations too while the worker pool stays up (when no other pool uses the mlip
# devices). A different model (a promotion) replaces the loaded one.
_WORKER_CALCULATORS: dict[tuple, object] = {}


def _worker_mlip_calculators(
    mlip_json: str,
    enable_mc_dropout: bool,
    *,
    include_ensemble: bool = False,
) -> tuple[object, list]:
    """Reuse one primary and optional ensemble set per worker/model configuration."""
    from matsim_agents.backends.mlip.calculator import build_ensemble, make_mlip_calculator
    from matsim_agents.backends.mlip.config import parse_mlip_config
    from matsim_agents.backends.mlip.pool import release_device_memory

    key = (mlip_json, enable_mc_dropout)
    calculator = _WORKER_CALCULATORS.get(key)
    if calculator is None:
        if _WORKER_CALCULATORS:
            _WORKER_CALCULATORS.clear()
            release_device_memory()
        calculator = make_mlip_calculator(
            json.loads(mlip_json),
            enable_mc_dropout=enable_mc_dropout,
        )
        _WORKER_CALCULATORS[key] = calculator

    ensemble: list = []
    if include_ensemble:
        ensemble_key = (*key, "ensemble")
        cached_ensemble = _WORKER_CALCULATORS.get(ensemble_key)
        if cached_ensemble is None:
            cached_ensemble = build_ensemble(
                parse_mlip_config(json.loads(mlip_json)),
                enable_mc_dropout=enable_mc_dropout,
            )
            _WORKER_CALCULATORS[ensemble_key] = cached_ensemble
        ensemble = cached_ensemble
    return calculator, ensemble


@dataclass(frozen=True)
class _SeedTask:
    md_json: str
    mlip_json: str
    enable_mc_dropout: bool
    seed_path: str
    out_dir: str
    rng: np.random.Generator
    model_id: str | None = None


def _sample_seed_task(task: _SeedTask) -> list[Candidate]:
    """MLIP worker entry point: MD from one seed with the worker's own calculator."""
    from matsim_agents.backends.mlip.pool import prepare_worker_device

    prepare_worker_device()
    calculator, _ = _worker_mlip_calculators(task.mlip_json, task.enable_mc_dropout)
    md_cfg = MDConfig.model_validate_json(task.md_json)
    return _sample_seed(
        md_cfg, calculator, task.seed_path, Path(task.out_dir), task.rng, task.model_id
    )


def sample_md_candidates(
    md_cfg: MDConfig,
    calculator,
    out_dir: str | Path,
    seed_paths: list | None = None,
    *,
    random_seed: int,
    mlip_pool: MLIPWorkerPool | None = None,
    mlip_cfg: MLIPConfig | None = None,
    enable_mc_dropout: bool = False,
) -> list[Candidate]:
    """Run MD from each seed structure and collect filtered snapshots.

    The MD driver uses ASE's ``Langevin`` (or ``NVTBerendsen``/``NPTBerendsen``/``VelocityVerlet``).
    Trajectories are written to ``out_dir/traj_<seed_stem>.extxyz`` for
    inspection. Seed structure ``k`` draws from stream ``k`` of *random_seed*,
    so the candidate pool is the same whether seeds run one after another or
    concurrently.

    Parameters
    ----------
    md_cfg
        MD configuration.
    calculator
        ASE calculator used when seeds run in this process.
    out_dir
        Where to write per-seed trajectory files.
    seed_paths
        Resolved list of seed structure files (the AL loop computes this
        from ``md_cfg.seed_source`` once per iteration and passes it in).
    random_seed
        Seed of this sampling (the AL loop passes its ``"md"`` stream for the
        iteration).
    mlip_pool, mlip_cfg, enable_mc_dropout
        With a pool that has worker processes, seeds run concurrently, one per
        device; each worker builds its own calculator from *mlip_cfg*.
        Candidates are returned in seed order either way.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if seed_paths is None:
        raise ValueError(
            "sample_md_candidates requires a resolved seed_paths list. "
            "The AL loop computes this from md_cfg.seed_source."
        )
    seeds = [str(path) for path in seed_paths]
    rngs = [numpy_rng(random_seed, index) for index in range(len(seeds))]

    if mlip_pool is None or not mlip_pool.uses_workers or len(seeds) < 2:
        candidates: list[Candidate] = []
        for seed_path, rng in zip(seeds, rngs, strict=True):
            candidates.extend(
                _sample_seed(
                    md_cfg,
                    calculator,
                    seed_path,
                    out_dir,
                    rng,
                    None if mlip_cfg is None else mlip_cfg.model_reference,
                )
            )
        return candidates

    if mlip_cfg is None:
        raise ValueError("concurrent MD needs mlip_cfg so each worker can build its calculator")
    tasks = [
        _SeedTask(
            md_json=md_cfg.model_dump_json(),
            mlip_json=mlip_cfg.model_dump_json(),
            enable_mc_dropout=enable_mc_dropout,
            seed_path=seed_path,
            out_dir=str(out_dir),
            rng=rng,
            model_id=mlip_cfg.model_reference,
        )
        for seed_path, rng in zip(seeds, rngs, strict=True)
    ]
    candidates = []
    for seed_path, outcome in zip(seeds, mlip_pool.map(_sample_seed_task, tasks), strict=True):
        if outcome.error is not None:
            raise RuntimeError(
                f"MD from seed {seed_path} failed: {outcome.error}"
            ) from outcome.error
        candidates.extend(outcome.value)
    return candidates


def iter_candidates_from_extxyz(path: str | Path, seed_path: str = "") -> Iterator[Candidate]:
    """Helper: re-load a previously written candidate trajectory."""
    for i, atoms in enumerate(ase_read(str(path), index=":")):
        results = {} if atoms.calc is None else atoms.calc.results
        yield Candidate(
            candidate_id=atoms.info.get("candidate_id", f"{Path(path).stem}_frame{i:06d}"),
            atoms=atoms,
            seed_path=seed_path or str(path),
            md_step=atoms.info.get("md_step", i),
            sampling_method=atoms.info.get("sampling_method", "md"),
            model_id=atoms.info.get("model_id"),
            predicted_energy_eV=results.get("energy"),
            predicted_stress_eV_per_A3=(
                results["stress"].tolist() if "stress" in results else None
            ),
            predicted_magmoms_muB=(results["magmoms"].tolist() if "magmoms" in results else None),
            predicted_forces_eV_per_A=(results["forces"].tolist() if "forces" in results else None),
        )
