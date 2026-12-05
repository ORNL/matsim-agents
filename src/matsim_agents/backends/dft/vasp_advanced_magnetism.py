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

"""VASP execution of spin-spiral and disordered-local-moment (DLM) requests.

The request objects live in ``science.magnetism.advanced``; this backend reads them by
attribute, so it implements ``execute_spin_spiral`` and ``execute_dlm`` without importing them.

Spin spiral: one generalized-Bloch run (``LSPIRAL``, ``QSPIRAL`` in reciprocal-lattice units)
of the magnetic unit cell with the spinor binary. VASP rotates the in-plane (x, y) spin
components about spin z, and without spin-orbit coupling spin space is decoupled from the
lattice, so the requested rotation axis fixes only the frame in which the moments are
reported: spin z is the rotation axis. ``MAGMOM`` holds the moment at each atom of the cell,
so atom ``i`` at fractional position ``tau_i`` starts in-plane at ``2*pi*q.tau_i +
phase_origin``. VASP prints site moments in the frame that rotates with the spiral (the
cell-periodic part of the magnetization); the evidence reports them as printed and turned
back by ``2*pi*q.tau_i`` to the moment at the atom. Checked against VASP 6.6.1: this start
converges to the energy of the explicit supercell, a start without the phase does not.

DLM: an ensemble of collinear runs with seeded random up/down moment patterns that are
balanced per species (an odd group's majority sign is drawn too). ``MAGMOM`` only starts the
spins, so a configuration whose converged moments no longer carry the sampled signs (up to a
global flip) is refused. The returned free energy is the ensemble mean energy minus ``T`` times
the ideal mixing entropy ``k_B ln 2`` per moment; it is an Ising-like estimate from a finite
sample, not a coherent-potential DLM calculation.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase.units import kB

from matsim_agents.backends.dft.base import DFTJobSpec, DFTResult
from matsim_agents.backends.dft.config import VASPConfig
from matsim_agents.backends.dft.vasp import VASPBackend, vasp_magnetic_incar
from matsim_agents.core.hashing import sha256_json
from matsim_agents.core.seeding import numpy_rng
from matsim_agents.execution.placement import ProcessLaunch


@dataclass(frozen=True)
class _SiteMoments:
    """The fields ``vasp_magnetic_incar`` reads from a magnetic configuration."""

    atom_ids: tuple[int, ...]
    species: tuple[str, ...]
    magnetism_model: str
    spin_polarized: bool = True
    initial_moments_muB: tuple[float, ...] | None = None
    initial_moment_vectors_muB: tuple[tuple[float, float, float], ...] | None = None


def _request_atoms(structures: Mapping[str, Any], request: Any) -> tuple[Any, tuple[str, ...]]:
    """The request's structure and its species ordered like ``request.atom_ids``."""
    try:
        atoms = structures[request.structure_id]
    except KeyError:
        raise ValueError(f"no structure registered for {request.structure_id!r}") from None
    if "atom_id" not in atoms.arrays:
        raise ValueError("structure has no atom_id array; stable identities are required")
    symbol_of = dict(
        zip((int(i) for i in atoms.arrays["atom_id"]), atoms.get_chemical_symbols(), strict=True)
    )
    if sorted(symbol_of) != sorted(request.atom_ids) or len(symbol_of) != len(atoms):
        raise ValueError("request atom_ids do not match the structure")
    return atoms, tuple(symbol_of[atom_id] for atom_id in request.atom_ids)


def _require_finished(result: DFTResult, what: str) -> None:
    if result.return_code != 0 or result.energy_eV is None or not result.converged:
        raise RuntimeError(
            f"{what} did not converge (return code {result.return_code}); see {result.work_dir}"
        )


def _request_directory(
    kind: str,
    request: Any,
    fields: tuple[str, ...],
    atoms: Any | None = None,
) -> str:
    """Directory name of one request: kind plus the complete structural/request identity."""
    identity = {name: getattr(request, name) for name in ("structure_id", "method_signature")}
    identity.update({name: getattr(request, name) for name in fields})
    if atoms is not None:
        identity["structure"] = {
            "symbols": atoms.get_chemical_symbols(),
            "positions_A": atoms.get_positions().tolist(),
            "cell_A": atoms.cell.array.tolist(),
            "pbc": atoms.pbc.tolist(),
            "atom_ids": (
                [int(value) for value in atoms.arrays["atom_id"]]
                if "atom_id" in getattr(atoms, "arrays", {})
                else None
            ),
        }
    return f"{kind}-{sha256_json(identity)[:16]}"


def _spiral_angles(atoms: Any, request: Any) -> list[float]:
    """The spiral's turn ``2*pi*q.tau`` at each atom, ordered like ``request.atom_ids``."""
    scaled = dict(
        zip(
            (int(i) for i in atoms.arrays["atom_id"]),
            atoms.get_scaled_positions(wrap=False),
            strict=True,
        )
    )
    q = np.asarray(request.q_vector_reciprocal_lattice, dtype=float)
    return [2.0 * math.pi * float(q @ scaled[atom_id]) for atom_id in request.atom_ids]


def _turned(vector: Any, angle: float) -> tuple[float, float, float]:
    """``vector`` rotated by ``angle`` about spin z."""
    x, y, z = (float(value) for value in vector)
    cos, sin = math.cos(angle), math.sin(angle)
    return (cos * x - sin * y, sin * x + cos * y, z)


def spiral_initial_vectors(atoms: Any, request: Any) -> tuple[tuple[float, float, float], ...]:
    """Starting moments at the atoms of the cell, ordered like ``request.atom_ids``.

    Spin frame of the spiral: in-plane at the angle ``2*pi*q.tau + phase_origin``.
    """
    return tuple(
        _turned((magnitude, 0.0, 0.0), angle + request.phase_origin_rad)
        for magnitude, angle in zip(
            request.moment_magnitudes_muB, _spiral_angles(atoms, request), strict=True
        )
    )


def dlm_sign_patterns(request: Any) -> list[tuple[int, ...]]:
    """Distinct seeded up/down patterns, balanced per species, ordered like ``request.atom_ids``.

    A pattern and its global spin flip are the same collinear state and count once.
    """
    rng = numpy_rng(request.seed, "dlm_sign_patterns")
    sites: dict[str, list[int]] = {}
    for index, symbol in enumerate(request.species):
        sites.setdefault(symbol, []).append(index)
    patterns: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(patterns) < request.n_configurations:
        attempts += 1
        if attempts > 200 * request.n_configurations:
            raise ValueError(
                f"only {len(patterns)} distinct balanced DLM patterns exist for this cell; "
                f"{request.n_configurations} were requested"
            )
        signs = np.empty(len(request.atom_ids), dtype=int)
        for indices in sites.values():
            n = len(indices)
            if n % 2:
                majority_sign = int(rng.choice((1, -1)))
                minority_sign = -majority_sign
                n_majority = n // 2 + 1
                n_minority = n // 2
                group = np.array(
                    [majority_sign] * n_majority + [minority_sign] * n_minority,
                    dtype=int,
                )
            else:
                n_half = n // 2
                group = np.array([1] * n_half + [-1] * n_half, dtype=int)
            signs[indices] = rng.permutation(group)
        pattern = tuple(int(sign) for sign in signs)
        if pattern in seen:
            continue
        seen.update((pattern, tuple(-sign for sign in pattern)))
        patterns.append(pattern)
    return patterns


class VASPAdvancedMagnetismBackend:
    """Runs spin-spiral and DLM requests with VASP; satisfies both qualified-backend protocols."""

    name = "vasp"

    def __init__(
        self,
        cfg: VASPConfig,
        *,
        structures: Mapping[str, Any],
        work_root: str | os.PathLike[str],
        launch: ProcessLaunch,
        run_job: Callable[[DFTJobSpec, dict[str, object]], DFTResult] | None = None,
    ) -> None:
        self.structures = structures
        self.work_root = os.fspath(work_root)
        self.launch = launch
        self._run_job = run_job or VASPBackend(cfg).run_magnetic

    def _spec(self, directory: str, name: str, atoms: Any, config: _SiteMoments) -> DFTJobSpec:
        return DFTJobSpec(
            job_id=name,
            atoms=atoms,
            work_dir=os.path.join(self.work_root, directory, name),
            launch=self.launch,
            magnetic_config=config,
        )

    def execute_spin_spiral(self, request: Any) -> dict:
        atoms, species = _request_atoms(self.structures, request)
        vectors = spiral_initial_vectors(atoms, request)
        config = _SiteMoments(
            atom_ids=tuple(request.atom_ids),
            species=species,
            magnetism_model="noncollinear",
            initial_moment_vectors_muB=vectors,
        )
        q = tuple(float(value) for value in request.q_vector_reciprocal_lattice)
        incar = {
            **vasp_magnetic_incar(config, atoms),
            "LSPIRAL": ".TRUE.",
            "QSPIRAL": " ".join(f"{value:.12g}" for value in q),
            "LZEROZ": ".TRUE.",
            "ISYM": -1,
        }
        directory = _request_directory(
            "spin_spiral",
            request,
            (
                "atom_ids",
                "moment_magnitudes_muB",
                "q_vector_reciprocal_lattice",
                "rotation_axis",
                "phase_origin_rad",
            ),
            atoms,
        )
        result = self._run_job(self._spec(directory, "run", atoms, config), incar)
        _require_finished(result, "VASP spin-spiral run")
        if result.energy_eV is None:
            raise RuntimeError(f"VASP spin-spiral run has no energy: {result.work_dir}")
        if result.magmom_vectors_muB is None:
            raise RuntimeError(f"VASP spin-spiral run printed no site moments: {result.work_dir}")
        by_id = dict(
            zip(
                (int(i) for i in atoms.arrays["atom_id"]),
                np.asarray(result.magmom_vectors_muB, dtype=float).tolist(),
                strict=True,
            )
        )
        axis = np.asarray(request.rotation_axis, dtype=float)
        rotating = [by_id[atom_id] for atom_id in request.atom_ids]
        return {
            "backend": self.name,
            "kind": "spin_spiral",
            "structure_id": request.structure_id,
            "method_signature": request.method_signature,
            "work_dir": result.work_dir,
            "converged": True,
            "n_atoms": len(atoms),
            "energy_eV": float(result.energy_eV),
            "q_vector_reciprocal_lattice": list(q),
            "atom_ids": list(request.atom_ids),
            "spin_frame": {
                "z_axis": (axis / np.linalg.norm(axis)).tolist(),
                "note": "moments are in the spiral's spin frame; z is the rotation axis",
            },
            "initial_moment_vectors_muB": [list(vector) for vector in vectors],
            "site_moment_vectors_rotating_frame_muB": rotating,
            "site_moment_vectors_muB": [
                list(_turned(vector, angle))
                for vector, angle in zip(rotating, _spiral_angles(atoms, request), strict=True)
            ],
        }

    def execute_dlm(self, request: Any) -> dict:
        atoms, species = _request_atoms(self.structures, request)
        if species != tuple(request.species):
            raise ValueError("DLM request species do not match the structure")
        magnitudes = np.asarray(request.moment_magnitudes_muB, dtype=float)
        input_ids = [int(i) for i in atoms.arrays["atom_id"]]
        directory = _request_directory(
            "dlm",
            request,
            (
                "atom_ids",
                "species",
                "moment_magnitudes_muB",
                "temperature_K",
                "n_configurations",
                "seed",
            ),
            atoms,
        )
        configurations = []
        for index, pattern in enumerate(dlm_sign_patterns(request)):
            config = _SiteMoments(
                atom_ids=tuple(request.atom_ids),
                species=species,
                magnetism_model="collinear",
                initial_moments_muB=tuple(float(v) for v in magnitudes * np.asarray(pattern)),
            )
            name = f"dlm_{index:04d}"
            result = self._run_job(
                self._spec(directory, name, atoms, config), vasp_magnetic_incar(config, atoms)
            )
            _require_finished(result, f"VASP DLM configuration {name}")
            if result.energy_eV is None:
                raise RuntimeError(
                    f"VASP DLM configuration {name} has no energy: {result.work_dir}"
                )
            if result.magmoms_muB is None:
                raise RuntimeError(f"VASP DLM run printed no site moments: {result.work_dir}")
            by_id = dict(
                zip(input_ids, np.asarray(result.magmoms_muB, dtype=float).tolist(), strict=True)
            )
            moments = [by_id[atom_id] for atom_id in request.atom_ids]
            signs = tuple(int(np.sign(moment)) for moment in moments)
            if signs not in (pattern, tuple(-sign for sign in pattern)):
                raise RuntimeError(
                    f"VASP DLM configuration {name} left its sampled moment pattern "
                    f"(sampled signs {list(pattern)}, converged moments {moments}); "
                    f"see {result.work_dir}"
                )
            configurations.append(
                {
                    "work_dir": result.work_dir,
                    "initial_signs": list(pattern),
                    "energy_eV": float(result.energy_eV),
                    "site_moments_muB": moments,
                }
            )
        energies = np.asarray([entry["energy_eV"] for entry in configurations])
        mean = float(energies.mean())
        entropy = len(request.atom_ids) * kB * math.log(2.0)
        return {
            "backend": self.name,
            "kind": "dlm_ensemble",
            "structure_id": request.structure_id,
            "method_signature": request.method_signature,
            "atom_ids": list(request.atom_ids),
            "n_atoms": len(atoms),
            "seed": request.seed,
            "temperature_K": float(request.temperature_K),
            "configurations": configurations,
            "mean_energy_eV": mean,
            "energy_std_eV": float(energies.std(ddof=1)),
            "entropy_model": "ideal mixing of up/down moments: k_B ln 2 per moment",
            "magnetic_entropy_eV_per_K": entropy,
            "free_energy_eV": mean - float(request.temperature_K) * entropy,
        }


__all__ = [
    "VASPAdvancedMagnetismBackend",
    "dlm_sign_patterns",
    "spiral_initial_vectors",
]
