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

"""ASE structure relaxation tool with selectable surrogate backend.

This module wraps the workflow implemented in
``HydraGNN/examples/multidataset_hpo_sc26/structure_optimization_ASE.py``
as a LangGraph-compatible tool. The HydraGNN-specific code (model loading,
branch-7 inference, ASE calculator) is imported lazily so that the rest of the
agent framework can be developed and tested without a HydraGNN install.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Literal, NamedTuple

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from matsim_agents.backends.mlip.config import MLIPBackendConfig, MLIPConfig
from matsim_agents.core.relaxation import RelaxationResult
from matsim_agents.core.seeding import numpy_rng
from matsim_agents.core.stress import NumericalStressCalculator


class RelaxationSettings(BaseModel):
    """Optimizer and cell controls of an MLIP relaxation, independent of the backend."""

    optimizer: Literal["FIRE", "BFGS", "BFGSLineSearch"] = "FIRE"
    maxiter: int = 200
    max_optimization_seconds: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Soft wall-clock limit checked after completed optimizer steps. Excludes "
            "model loading and initialization; an in-progress step is not interrupted."
        ),
    )
    maxstep: float = 1e-2
    fmax: float = Field(0.02, description="Stop when max force drops below this value (eV/Å).")
    relative_increase_threshold: float | None = Field(
        0.2,
        ge=0,
        allow_inf_nan=False,
        description="Abort on fractional optimizer-force growth between steps; None disables.",
    )
    relax_cell: bool = Field(
        False,
        description=(
            "If True, relax the unit cell (volume + shape) in addition to atomic positions "
            "using ASE ExpCellFilter. Requires the calculator to predict stress. "
            "Use for vc-relax benchmarks."
        ),
    )
    cell_mask: tuple[bool, bool, bool, bool, bool, bool] | None = None
    stress_tolerance_eV_per_A3: float | None = Field(None, gt=0, allow_inf_nan=False)
    max_cell_step_strain: float | None = Field(None, gt=0, allow_inf_nan=False)
    max_cell_total_strain: float | None = Field(None, gt=0, lt=1, allow_inf_nan=False)
    require_native_stress: bool = False

    @model_validator(mode="after")
    def _validate_cell_options(self):
        if not self.relax_cell and (
            self.cell_mask is not None
            or self.stress_tolerance_eV_per_A3 is not None
            or self.max_cell_step_strain is not None
            or self.max_cell_total_strain is not None
            or self.require_native_stress
        ):
            raise ValueError("Cell-relaxation options require relax_cell=True.")
        if self.cell_mask is not None and not any(self.cell_mask):
            raise ValueError("cell_mask must enable at least one strain component.")
        return self


class RelaxStructureInput(RelaxationSettings):
    """Inputs for :func:`relax_structure`."""

    structure_path: str = Field(
        ..., description="Path to the input structure file (e.g. .vasp, .cif, .xyz)."
    )
    mlip: MLIPConfig = Field(
        ...,
        description="MLIP backend and its model settings (backend plus its own config block).",
    )
    charge: float | None = Field(
        None, description="System charge; unset uses the mlip block's configured charge."
    )
    spin: float | None = Field(
        None, description="System spin; unset uses the mlip block's configured spin."
    )
    random_displacement: bool = False
    random_displacement_scale: float = 0.1
    displacement_seed: int | None = Field(
        None, description="Seed of the random displacement; required with random_displacement."
    )
    output_dir: str | None = Field(
        None,
        description="Where to write the optimized structure, trajectory, and CSV log. "
        "Defaults to the structure's parent directory.",
    )

    @model_validator(mode="after")
    def _validate_model_inputs(self):
        if self.random_displacement and self.displacement_seed is None:
            raise ValueError("random_displacement requires displacement_seed")
        self.mlip.check_loadable()
        self.conditioned_mlip()
        return self

    def conditioned_mlip(self) -> MLIPBackendConfig:
        """The model to relax with: the mlip block with this request's charge and spin."""
        charge, spin = self.mlip.conditioning()
        return self.mlip.with_conditioning(
            charge if self.charge is None else self.charge,
            spin if self.spin is None else self.spin,
        )


def atoms_to_graph(atoms, graph_attr, radius: float, max_neighbours: int, *, magmom=None):
    """Mirror of the helper in the upstream ASE optimization script.

    ``magmom`` (``(N, 3)`` moments) is attached as ``data.magmom`` for magnetic models.
    """
    import torch
    from hydragnn.preprocess.graph_samples_checks_and_updates import get_radius_graph_pbc
    from torch_geometric.data import Data

    atomic_numbers = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    positions = np.asarray(atoms.get_positions(), dtype=np.float64)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)

    hist, _ = np.histogram(atomic_numbers, bins=range(1, 118 + 2))
    data = Data(
        x=torch.tensor(atomic_numbers, dtype=torch.get_default_dtype()).unsqueeze(1),
        atomic_numbers=torch.tensor(atomic_numbers, dtype=torch.long),
        pos=torch.tensor(positions, dtype=torch.get_default_dtype()),
        chemical_composition=torch.tensor(hist, dtype=torch.float32).unsqueeze(1),
        graph_attr=graph_attr.clone(),
        natoms=torch.tensor([len(atomic_numbers)], dtype=torch.long),
        cell=torch.tensor(cell, dtype=torch.get_default_dtype()),
        pbc=torch.tensor(pbc, dtype=torch.bool),
    )
    if magmom is not None:
        data.magmom = torch.tensor(magmom, dtype=torch.get_default_dtype())
    add_edges_pbc = get_radius_graph_pbc(radius=radius, max_neighbours=max_neighbours)
    return add_edges_pbc(data)


class CachedGraphBuilder:
    """:func:`atoms_to_graph` on ``device`` with a reused (skin) neighbour list.

    Same edges as :func:`atoms_to_graph` (pairs within ``radius``, ordered by receiver then
    length) for fully periodic 3D cells; anything else (open or mixed periodicity, more than
    ``max_neighbours`` per atom, an atom without neighbours) uses :func:`atoms_to_graph` itself.
    ``skin <= 0`` always does.
    """

    def __init__(self, radius: float, max_neighbours: int, device, skin: float) -> None:
        from matsim_agents.core.neighbours import SkinNeighbourList

        self.radius = float(radius)
        self.max_neighbours = int(max_neighbours)
        self.device = device
        self.neighbours = SkinNeighbourList(self.radius, skin) if skin > 0 else None
        self.fallbacks = 0
        self._static_key = None
        self._static = None
        self._version = None
        self._candidates = None

    def _static_tensors(self, atoms, dtype):
        import torch

        key = (len(atoms), atoms.numbers.tobytes(), atoms.cell.array.tobytes(), dtype)
        if key != self._static_key:
            z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
            hist, _ = np.histogram(z, bins=range(1, 118 + 2))
            dev = self.device
            self._static = {
                "x": torch.tensor(z, dtype=dtype, device=dev).unsqueeze(1),
                "atomic_numbers": torch.tensor(z, dtype=torch.long, device=dev),
                "chemical_composition": torch.tensor(
                    hist, dtype=torch.float32, device=dev
                ).unsqueeze(1),
                "natoms": torch.tensor([len(z)], dtype=torch.long, device=dev),
                "cell": torch.tensor(
                    np.asarray(atoms.cell.array, dtype=np.float64), dtype=dtype, device=dev
                ),
                "pbc": torch.tensor(
                    np.asarray(atoms.pbc, dtype=bool), dtype=torch.bool, device=dev
                ),
            }
            self._static_key = key
        return self._static

    def __call__(self, atoms, graph_attr, *, magmom=None):
        import torch
        from torch_geometric.data import Data

        def full():
            return atoms_to_graph(
                atoms, graph_attr, self.radius, self.max_neighbours, magmom=magmom
            ).to(self.device)

        if self.neighbours is None or not all(atoms.pbc) or atoms.cell.rank != 3:
            return full()
        dtype = torch.get_default_dtype()
        dev = self.device
        i, j, s = self.neighbours.candidates(atoms)
        if self._version != (self.neighbours.rebuilds, dtype):
            shifts = s.astype(np.float64) @ np.asarray(atoms.cell.array, dtype=np.float64)
            self._candidates = (
                torch.as_tensor(np.asarray(i, dtype=np.int64), device=dev),
                torch.as_tensor(np.asarray(j, dtype=np.int64), device=dev),
                torch.as_tensor(shifts, dtype=dtype, device=dev),
            )
            self._version = (self.neighbours.rebuilds, dtype)
        src, dst, shifts = self._candidates
        pos = torch.as_tensor(
            np.asarray(atoms.positions, dtype=np.float64), dtype=dtype, device=dev
        )
        with torch.no_grad():
            length = torch.linalg.norm(pos[dst] - pos[src] + shifts, dim=1)
            keep = torch.nonzero(length < self.radius).squeeze(1)
            dst_k, length_k = dst[keep], length[keep]
            counts = torch.bincount(dst_k, minlength=len(atoms))
            if int(counts.max()) > self.max_neighbours or int(counts.min()) == 0:
                self.fallbacks += 1
                return full()
            # Same order as HydraGNN's RadiusGraphPBC: by receiver, then by length.
            by_length = torch.argsort(length_k, stable=True)
            order = keep[by_length[torch.argsort(dst_k[by_length], stable=True)]]
        static = self._static_tensors(atoms, dtype)
        data = Data(
            pos=pos,
            graph_attr=graph_attr.clone().to(dev),
            edge_index=torch.stack([src[order], dst[order]]),
            edge_shifts=shifts[order],
            **static,
        )
        if magmom is not None:
            data.magmom = torch.as_tensor(np.asarray(magmom), dtype=dtype, device=dev)
        return data


def _build_optimizer(name: str, atoms, maxstep: float):
    from ase.optimize import BFGS, FIRE
    from ase.optimize.bfgslinesearch import BFGSLineSearch

    if name == "FIRE":
        return FIRE(atoms, maxstep=maxstep)
    if name == "BFGS":
        return BFGS(atoms, maxstep=maxstep)
    return BFGSLineSearch(atoms, maxstep=maxstep)


class _RelaxPaths(NamedTuple):
    structure: str
    trajectory: str
    log_csv: str
    optimized: str


def _relaxation_paths(args: RelaxStructureInput) -> _RelaxPaths:
    structure_path = os.path.abspath(args.structure_path)
    out_dir = (
        os.path.abspath(args.output_dir) if args.output_dir else os.path.dirname(structure_path)
    )
    os.makedirs(out_dir, exist_ok=True)

    stem, ext = os.path.splitext(os.path.basename(structure_path))
    return _RelaxPaths(
        structure=structure_path,
        trajectory=os.path.join(out_dir, f"{stem}_optimization.traj"),
        log_csv=os.path.join(out_dir, f"{stem}_optimization.csv"),
        optimized=os.path.join(
            out_dir,
            f"{stem}_optimized_structure"
            f"{'_from_initial_randomly_perturbed_structure' if args.random_displacement else ''}"
            f"{ext}",
        ),
    )


class CalculatorCache:
    """Loaded MLIP calculators reused across relaxations with identical model settings.

    Keeps the ``capacity`` most recently used calculators so alternating
    between, for example, an incumbent and a candidate model does not reload
    either; older entries are dropped to bound device memory.
    """

    def __init__(self, capacity: int = 2) -> None:
        if capacity < 1:
            raise ValueError("calculator cache capacity must be positive")
        self.capacity = capacity
        self._entries: dict[tuple, Any] = {}
        self.loads = 0

    @staticmethod
    def key(args: RelaxStructureInput) -> tuple:
        return args.conditioned_mlip().model_dump_json()

    def get(self, args: RelaxStructureInput) -> Any:
        key = self.key(args)
        entry = self._entries.pop(key, None)
        if entry is None:
            if len(self._entries) >= self.capacity:
                from matsim_agents.backends.mlip.pool import release_device_memory

                while len(self._entries) >= self.capacity:
                    self._entries.pop(next(iter(self._entries)))
                # Free the evicted model before loading its replacement.
                release_device_memory()
            entry = _relaxation_calculator(args)
            self.loads += 1
        elif hasattr(entry, "reset"):
            entry.reset()
        self._entries[key] = entry
        return entry


def _relaxation_calculator(args: RelaxStructureInput) -> Any:
    """Build the selected MLIP's calculator."""
    return args.conditioned_mlip().build_calculator()


class _OptimizationOutcome(NamedTuple):
    energy: float
    max_force: float
    converged: bool
    steps_taken: int
    termination_reason: str


def _optimize_with_log(
    args: RelaxStructureInput,
    atoms,
    optimizable,
    optimizer,
    traj_writer,
    *,
    log_csv_path: str,
    cell_relax_active: bool,
    step_guard: Callable[[Any], str | None] | None = None,
) -> _OptimizationOutcome:
    """Step the optimizer, logging per-step energy and force to CSV.

    Stops at convergence, after ``maxiter`` steps, or when the maximum force grows
    by more than ``relative_increase_threshold`` in one step (positions are then
    rolled back unless the cell is relaxing). An optional wall-clock limit stops
    after a completed step without discarding the calculator or its model.
    """
    csv_header = ["step", "energy_eV", "max_force_eV_per_A"]
    if cell_relax_active:
        csv_header += ["max_atomic_force_eV_per_A", "max_active_stress_eV_per_A3", "cell_volume_A3"]
    prev_max_force: float | None = None
    prev_positions = None
    energy = float("nan")
    max_force = float("nan")
    converged = False
    steps_taken = 0
    termination_reason = "max_steps"
    initial_cell = atoms.cell.array.copy()
    previous_cell = initial_cell.copy()
    initial_determinant = np.linalg.det(initial_cell)
    if cell_relax_active and (
        not np.isfinite(initial_determinant) or abs(initial_determinant) < 1e-12
    ):
        raise ValueError("Cell relaxation requires a finite nonsingular initial cell.")

    with open(log_csv_path, "w") as csv_file:
        csv_file.write(",".join(csv_header) + "\n")
        try:
            started = time.monotonic() if args.max_optimization_seconds is not None else None
            for step in range(args.maxiter):
                previous_positions = atoms.get_positions().copy()
                optimizer.step()
                steps_taken = step + 1
                if cell_relax_active:
                    current_cell = atoms.cell.array.copy()
                    if (
                        not np.isfinite(current_cell).all()
                        or np.linalg.det(current_cell) * initial_determinant <= 0
                    ):
                        reason = "invalid_cell"
                    else:
                        step_strain = np.max(
                            np.abs(
                                np.linalg.svd(
                                    np.linalg.solve(previous_cell, current_cell), compute_uv=False
                                )
                                - 1
                            )
                        )
                        total_strain = np.max(
                            np.abs(
                                np.linalg.svd(
                                    np.linalg.solve(initial_cell, current_cell), compute_uv=False
                                )
                                - 1
                            )
                        )
                        reason = None
                        if (
                            args.max_cell_step_strain is not None
                            and step_strain > args.max_cell_step_strain
                        ):
                            reason = "cell_step_strain_limit"
                        elif (
                            args.max_cell_total_strain is not None
                            and total_strain > args.max_cell_total_strain
                        ):
                            reason = "cell_total_strain_limit"
                        elif step_guard is not None:
                            reason = step_guard(atoms)
                    if reason is not None:
                        atoms.set_cell(previous_cell, scale_atoms=False)
                        atoms.set_positions(previous_positions)
                        energy = float(atoms.get_potential_energy())
                        max_force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
                        termination_reason = reason
                        traj_writer.write()
                        break
                    previous_cell = current_cell

                energy = atoms.get_potential_energy()
                atomic_forces = atoms.get_forces()
                # For convergence we check the optimizable's forces (which
                # includes stress pseudo-forces when relax_cell=True).
                opt_forces = optimizable.get_forces()
                max_force = float(np.sqrt((opt_forces**2).sum(axis=1).max()))
                atomic_max_force = float(np.linalg.norm(atomic_forces, axis=1).max())
                if not np.isfinite(energy) or not np.isfinite(opt_forces).all():
                    raise ValueError("Non-finite energy or forces during relaxation.")
                active_stress = None
                if cell_relax_active:
                    stress = np.asarray(atoms.get_stress(), dtype=float)
                    if not np.isfinite(stress).all():
                        raise ValueError("Non-finite stress during relaxation.")
                    active = np.asarray(args.cell_mask or (True,) * 6, dtype=bool)
                    active_stress = float(np.max(np.abs(stress[active])))
                traj_writer.write()

                row = [str(steps_taken), f"{energy:.8e}", f"{max_force:.8e}"]
                if cell_relax_active:
                    row += [
                        f"{atomic_max_force:.8e}",
                        f"{active_stress:.8e}",
                        f"{atoms.get_volume():.8e}",
                    ]
                csv_file.write(",".join(row) + "\n")
                csv_file.flush()

                stress_ok = True
                if args.stress_tolerance_eV_per_A3 is not None:
                    assert active_stress is not None
                    stress_ok = active_stress <= args.stress_tolerance_eV_per_A3
                if max_force < args.fmax and atomic_max_force < args.fmax and stress_ok:
                    converged = True
                    termination_reason = "force_threshold"
                    break

                if (
                    args.relative_increase_threshold is not None
                    and prev_max_force is not None
                    and prev_max_force > 0.0
                ):
                    relative_increase = (max_force - prev_max_force) / prev_max_force
                    if relative_increase > args.relative_increase_threshold:
                        if not cell_relax_active:
                            atoms.set_positions(prev_positions)
                            energy = float(atoms.get_potential_energy())
                            max_force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
                        termination_reason = "force_growth"
                        break

                prev_max_force = max_force
                prev_positions = deepcopy(atoms.get_positions())
                if (
                    started is not None
                    and time.monotonic() - started >= args.max_optimization_seconds
                ):
                    termination_reason = "optimization_time_limit"
                    break
            else:
                converged = False
        finally:
            traj_writer.close()

    return _OptimizationOutcome(
        energy,
        max_force,
        converged,
        steps_taken,
        termination_reason,
    )


def relax_with_mlip(
    args: RelaxStructureInput,
    *,
    calculators: CalculatorCache | None = None,
    step_guard: Callable[[Any], str | None] | None = None,
) -> RelaxationResult:
    """Relax one structure with the selected MLIP backend and ASE optimizer.

    With *calculators*, a model already loaded for the same settings is reused
    instead of being read from disk again.
    """
    from ase.io import read, write
    from ase.io.trajectory import Trajectory

    paths = _relaxation_paths(args)
    calculator = calculators.get(args) if calculators is not None else _relaxation_calculator(args)

    atoms = read(paths.structure)
    atoms.calc = calculator

    if args.random_displacement:
        assert args.displacement_seed is not None
        rng = numpy_rng(args.displacement_seed)
        atoms.set_positions(
            atoms.get_positions()
            + rng.uniform(
                -args.random_displacement_scale,
                args.random_displacement_scale,
                size=atoms.get_positions().shape,
            )
        )

    atoms.get_potential_energy()
    atoms.get_forces()
    traj_writer = Trajectory(paths.trajectory, mode="w", atoms=atoms)
    traj_writer.write()

    cell_relax_active = False
    if args.relax_cell:
        from ase.filters import ExpCellFilter

        if args.require_native_stress and "stress" not in getattr(
            calculator, "implemented_properties", ()
        ):
            raise ValueError("Cell relaxation requires native calculator stress.")
        if args.cell_mask == (True, True, False, False, False, True):
            cell = atoms.cell.array
            if not np.allclose(cell[:2, 2], 0, atol=1e-8) or not np.allclose(
                cell[2, :2], 0, atol=1e-8
            ):
                raise ValueError("The in-plane cell mask requires the vacuum vector along z.")
        # Wrap with numerical stress unconditionally when relax_cell=True;
        # NumericalStressCalculator.calculate() will try the inner calc first
        # and only use FD for stress (which the inner calc won't provide).
        # This also patches implemented_properties on the inner calc so ASE's
        # property cache doesn't raise before reaching our wrapper.
        calculator = NumericalStressCalculator(
            calculator, require_native=args.require_native_stress
        )
        atoms.calc = calculator
        optimizable = ExpCellFilter(atoms, mask=args.cell_mask)
        cell_relax_active = True
    else:
        optimizable = atoms

    optimizer = _build_optimizer(args.optimizer, optimizable, args.maxstep)
    outcome = _optimize_with_log(
        args,
        atoms,
        optimizable,
        optimizer,
        traj_writer,
        log_csv_path=paths.log_csv,
        cell_relax_active=cell_relax_active,
        step_guard=step_guard,
    )

    write(paths.optimized, atoms)

    return RelaxationResult(
        structure_path=paths.structure,
        optimized_structure_path=paths.optimized,
        trajectory_path=paths.trajectory,
        log_csv_path=paths.log_csv,
        final_energy_eV=float(outcome.energy),
        final_max_force_eV_per_A=(
            float(np.linalg.norm(atoms.get_forces(), axis=1).max())
            if cell_relax_active
            else float(outcome.max_force)
        ),
        num_steps=outcome.steps_taken,
        converged=outcome.converged,
        termination_reason=outcome.termination_reason,
    )


@tool("relax_structure", args_schema=RelaxStructureInput)
def relax_structure(**kwargs) -> dict:
    """Relax an atomistic structure with a selected MLP backend + ASE optimizer.

    Returns the path of the optimized structure, trajectory, per-step CSV log,
    and the final energy and maximum force.
    """
    result = relax_with_mlip(RelaxStructureInput(**kwargs))
    return result.model_dump()
