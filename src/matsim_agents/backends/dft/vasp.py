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
    parse_incar_assignments,
    parse_outcar_site_magnetization,
    parse_vasp_workdir,
    prepare_vasp_workdir,
)

if TYPE_CHECKING:
    from matsim_agents.backends.dft.config import VASPConfig

# Magnetism models run with spinor wavefunctions, and the INCAR flag that selects each.
SPINOR_MODEL_FLAGS = {"noncollinear": "LNONCOLLINEAR", "spin_orbit": "LSORBIT"}
SPINOR_FLAGS = ("LSORBIT", "LNONCOLLINEAR")


def _vasp_poscar_indices(atoms: Any) -> Any:
    """POSCAR indices used by ASE write_vasp(..., sort=True)."""
    import numpy as np

    symbols = np.asarray(atoms.get_chemical_symbols())
    return np.argsort(symbols)


def _validate_magnetic_config_against_atoms(config: Any, atoms: Any) -> None:
    validate = getattr(config, "validate_against", None)
    if callable(validate):
        validate(atoms)
        return
    atom_ids = tuple(getattr(config, "atom_ids", ()))
    if "atom_id" not in getattr(atoms, "arrays", {}):
        raise ValueError("VASP magnetic config requires atom_id arrays in the input atoms")
    input_ids = tuple(int(value) for value in atoms.arrays["atom_id"])
    if set(input_ids) != set(atom_ids) or len(input_ids) != len(atom_ids):
        raise ValueError("VASP magnetic atom_ids do not match the input atoms")
    if hasattr(config, "species"):
        position = {atom_id: index for index, atom_id in enumerate(atom_ids)}
        symbols = atoms.get_chemical_symbols()
        for index, atom_id in enumerate(input_ids):
            if config.species[position[atom_id]] != symbols[index]:
                raise ValueError(f"species mismatch for atom_id {atom_id}")


def _poscar_ordered(config: Any, atoms: Any | None, values: Any) -> tuple[Any, ...]:
    """Per-atom ``values`` (aligned with ``config.atom_ids``) in the order of the POSCAR."""
    atom_ids = tuple(getattr(config, "atom_ids", ()))
    if len(values) != len(atom_ids):
        raise ValueError("VASP magnetic config needs one initial moment per atom")
    by_id = dict(zip(atom_ids, values, strict=True))
    if atoms is None:
        return tuple(by_id[atom_id] for atom_id in atom_ids)
    if "atom_id" not in getattr(atoms, "arrays", {}):
        raise ValueError("VASP magnetic config requires atom_id arrays in the input atoms")
    input_ids = tuple(int(value) for value in atoms.arrays["atom_id"])
    if set(input_ids) != set(atom_ids) or len(input_ids) != len(atom_ids):
        raise ValueError("VASP magnetic atom_ids do not match the input atoms")
    return tuple(by_id[input_ids[index]] for index in _vasp_poscar_indices(atoms))


def vasp_magnetism_model(config: Any | None) -> str:
    return "collinear" if config is None else getattr(config, "magnetism_model", "collinear")


def vasp_magnetic_incar(config: Any | None, atoms: Any | None = None) -> dict[str, object]:
    """Map a validated magnetic configuration to VASP INCAR overrides.

    Collinear: ``ISPIN`` and one ``MAGMOM`` value per atom. Noncollinear and spin-orbit: the
    spinor flags and three Cartesian ``MAGMOM`` components per atom, with ``SAXIS`` pinned to
    ``0 0 1`` so that the spinor basis of ``MAGMOM`` and of the printed moments is Cartesian,
    and ``ISPIN = 1`` because VASP 6.5 and later refuse an inherited ``ISPIN = 2`` there.
    Values follow the atom order of the POSCAR.
    """
    if config is None:
        return {}
    model = vasp_magnetism_model(config)
    if model not in ("collinear", *SPINOR_MODEL_FLAGS):
        raise NotImplementedError(f"VASP backend does not execute {model} magnetism")
    if atoms is not None:
        _validate_magnetic_config_against_atoms(config, atoms)

    if model in SPINOR_MODEL_FLAGS:
        vectors = getattr(config, "initial_moment_vectors_muB", None)
        if vectors is None:
            raise ValueError(f"{model} VASP magnetic config requires initial_moment_vectors_muB")
        ordered_vectors = _poscar_ordered(config, atoms, vectors)
        if any(len(vector) != 3 for vector in ordered_vectors):
            raise ValueError("VASP moment vectors need three Cartesian components per atom")
        return {
            "ISPIN": 1,
            "LNONCOLLINEAR": ".TRUE.",
            "LSORBIT": ".TRUE." if model == "spin_orbit" else ".FALSE.",
            "LSPIRAL": ".FALSE.",
            "SAXIS": "0 0 1",
            "MAGMOM": "  ".join(
                " ".join(f"{float(value):.12g}" for value in vector) for vector in ordered_vectors
            ),
        }

    if getattr(config, "initial_moment_vectors_muB", None) is not None:
        raise NotImplementedError("collinear VASP dispatch rejects vector magnetic moments")
    atom_count = len(getattr(config, "atom_ids", ()))
    if not getattr(config, "spin_polarized", False):
        return {"ISPIN": 1, "MAGMOM": " ".join("0" for _ in range(atom_count))}

    moments = getattr(config, "initial_moments_muB", None)
    if moments is None:
        raise ValueError(
            "collinear VASP magnetic config requires explicit initial_moments_muB; "
            "qe_starting_magnetization is a QE polarization fraction"
        )
    ordered_moments = _poscar_ordered(config, atoms, moments)
    return {"ISPIN": 2, "MAGMOM": " ".join(f"{float(value):.12g}" for value in ordered_moments)}


def _restore_vasp_input_order(
    parsed_atoms: Any,
    input_atoms: Any,
    parsed_forces: Any,
    parsed_magmoms: Any,
    parsed_stress: Any = None,
) -> tuple[Any, Any, Any, Any]:
    """Restore ASE POSCAR-sorted per-atom outputs to the original input order."""
    import numpy as np

    poscar_indices = _vasp_poscar_indices(input_atoms)
    inverse = np.empty(len(poscar_indices), dtype=int)
    inverse[poscar_indices] = np.arange(len(poscar_indices))

    restored_atoms = parsed_atoms.copy() if parsed_atoms is not None else None
    if restored_atoms is not None:
        restored_atoms = restored_atoms[inverse]
        if "atom_id" in getattr(input_atoms, "arrays", {}):
            restored_atoms.arrays["atom_id"] = np.asarray(
                input_atoms.arrays["atom_id"], dtype=int
            ).copy()

    restored_forces = None
    if parsed_forces is not None:
        forces = np.asarray(parsed_forces, dtype=float)
        if forces.shape == (len(input_atoms), 3):
            restored_forces = forces[inverse]

    restored_magmoms = None
    if parsed_magmoms is not None:
        moments = np.asarray(parsed_magmoms, dtype=float)
        if moments.shape in ((len(input_atoms),), (len(input_atoms), 3)):
            restored_magmoms = moments[inverse]

    restored_stress = parsed_stress
    return restored_atoms, restored_forces, restored_magmoms, restored_stress


def vasp_effective_incar(template: Any, extra: Any) -> dict[str, str]:
    """Tags of the INCAR that ``write_incar`` renders: overrides replace template assignments."""
    try:
        with open(os.fspath(template), encoding="utf-8") as handle:
            values = parse_incar_assignments(handle.read())
    except (OSError, TypeError):
        values = {}
    for key, value in (extra or {}).items():
        values.update(parse_incar_assignments(f"{key}={value}"))
    return values


def vasp_job_incar(
    config_extra: Any, job_extra: Any, magnetic_incar: dict[str, object]
) -> dict[str, object]:
    """Merge INCAR overrides for one job: config, then job, then the magnetic state.

    Tags are compared case-insensitively and returned upper-cased, so a later layer always
    replaces an earlier one whatever its spelling.

    A spin-polarized magnetic state needs per-site moments in the output, so ``LORBIT = 11`` is
    requested unless the configuration or the job sets ``LORBIT`` itself (a value below 10 is
    then refused by the INCAR guard rather than replaced). A spin-orbit state gets ``ISYM = -1``
    unless ``ISYM`` is set, and a spin spiral always runs with ``ISYM = -1``.
    """
    magnetic = {str(key).strip().upper(): value for key, value in magnetic_incar.items()}
    layers: list[dict[str, object]] = [config_extra or {}, job_extra or {}]
    merged: dict[str, object] = {}
    for layer in layers:
        for key, value in layer.items():
            merged[str(key).strip().upper()] = value
    spinor = _vasp_flag_is_true(str(magnetic.get("LNONCOLLINEAR", "")))
    if magnetic.get("ISPIN") == 2 or spinor:
        merged.setdefault("LORBIT", 11)
    if _vasp_flag_is_true(str(magnetic.get("LSORBIT", ""))):
        merged.setdefault("ISYM", -1)
    merged.update(magnetic)
    return merged


def _vasp_flag_is_true(raw: str | None) -> bool:
    words = (raw or "").split()
    return bool(words) and words[0].upper() in {".TRUE.", "T", "TRUE", "1"}


def _incar_int(values: dict[str, str], key: str, default: int) -> int:
    try:
        return int(values[key].split()[0].strip())
    except (KeyError, IndexError, ValueError):
        return default


def _saxis_is_cartesian(values: dict[str, str]) -> bool:
    """True when SAXIS is ``0 0 1``, the only frame in which printed moments are Cartesian."""
    try:
        axis = [float(word) for word in values.get("SAXIS", "0 0 1").split()[:3]]
    except ValueError:
        return False
    return axis == [0.0, 0.0, 1.0]


def vasp_incar_is_spinor(values: dict[str, str]) -> bool:
    return any(_vasp_flag_is_true(values.get(key)) for key in SPINOR_FLAGS)


def _validate_effective_vasp_incar(template: Any, extra: Any, model: str = "collinear") -> None:
    """Refuse a rendered INCAR that does not run the requested magnetism model."""
    values = vasp_effective_incar(template, extra)
    if model == "collinear":
        for key in SPINOR_FLAGS:
            if _vasp_flag_is_true(values.get(key)):
                raise NotImplementedError(
                    f"VASP collinear dispatch rejects {key}=.TRUE. noncollinear spin settings"
                )
        if _incar_int(values, "ISPIN", 1) == 2 and _incar_int(values, "LORBIT", 0) < 10:
            raise NotImplementedError(
                "VASP spin-polarized dispatch requires LORBIT >= 10 for per-site moments"
            )
        return

    if not _vasp_flag_is_true(values.get("LNONCOLLINEAR")):
        raise ValueError(f"VASP {model} dispatch requires LNONCOLLINEAR=.TRUE.")
    if _vasp_flag_is_true(values.get("LSORBIT")) != (model == "spin_orbit"):
        raise ValueError(f"VASP {model} dispatch got a contradicting LSORBIT setting")
    if _incar_int(values, "LORBIT", 0) < 10:
        raise NotImplementedError("VASP spinor dispatch requires LORBIT >= 10 for site moments")
    if not _saxis_is_cartesian(values):
        raise ValueError("VASP spinor dispatch requires SAXIS = 0 0 1 (Cartesian moments)")
    if _vasp_flag_is_true(values.get("LSPIRAL")):
        if model == "spin_orbit":
            raise ValueError("a VASP spin spiral cannot be combined with spin-orbit coupling")
        if _incar_int(values, "ISYM", 1) != -1:
            raise ValueError("a VASP spin spiral requires ISYM = -1")
        if "ENINI" not in values:
            raise ValueError(
                "a VASP spin spiral requires ENINI in the INCAR (with ENMAX/ENCUT above it)"
            )


def vasp_result_magmoms(
    template: Any,
    extra_incar: Any,
    n_atoms: int | None,
    parsed_magmoms: Any,
) -> Any:
    """Zero moments for collinear ISPIN=1, ``None`` for spinor runs, else the parsed moments."""
    import numpy as np

    values = vasp_effective_incar(template, extra_incar)
    if vasp_incar_is_spinor(values):
        return None  # spinor run: ISPIN says nothing about the moments, and none are collinear
    if _incar_int(values, "ISPIN", 1) == 1 and n_atoms is not None:
        return np.zeros(n_atoms, dtype=float)
    return parsed_magmoms


def read_vasp_outcar_moment_vectors(work_dir: str, n_atoms: int) -> Any | None:
    """Per-ion moment vectors, shape (N, 3) in POSCAR order, from a spinor run's OUTCAR."""
    import numpy as np

    try:
        with open(os.path.join(work_dir, "OUTCAR"), encoding="utf-8", errors="replace") as handle:
            tables = parse_outcar_site_magnetization(handle.read())
    except OSError:
        return None
    if any(len(tables.get(axis, ())) != n_atoms for axis in "xyz"):
        return None
    return np.column_stack([tables[axis] for axis in "xyz"]).astype(float)


def vasp_outcar_site_moments(work_dir: Any, input_atoms: Any, *, spinor: bool) -> Any | None:
    """Site moments of the last OUTCAR table in the order of ``input_atoms``.

    Shape (N,) for a collinear run and (N, 3) for a spinor run; ``None`` when not printed.
    """
    import numpy as np

    n_atoms = len(input_atoms)
    if spinor:
        moments = read_vasp_outcar_moment_vectors(os.fspath(work_dir), n_atoms)
    else:
        try:
            with open(
                os.path.join(os.fspath(work_dir), "OUTCAR"), encoding="utf-8", errors="replace"
            ) as handle:
                table = parse_outcar_site_magnetization(handle.read()).get("x", ())
        except OSError:
            return None
        moments = np.asarray(table, dtype=float) if len(table) == n_atoms else None
    if moments is None:
        return None
    poscar_indices = _vasp_poscar_indices(input_atoms)
    inverse = np.empty(n_atoms, dtype=int)
    inverse[poscar_indices] = np.arange(n_atoms)
    return moments[inverse]


def _read_vasp_outcar_magmoms(work_dir: str, input_atoms: Any) -> Any | None:
    """Fallback to ASE OUTCAR parsing when vasprun.xml lacks per-site moments."""
    import os

    from ase.io import read as ase_read

    outcar = os.path.join(work_dir, "OUTCAR")
    if not os.path.isfile(outcar):
        return None
    try:
        atoms = ase_read(outcar, index=-1, format="vasp-out")
    except Exception:
        return None
    return vasp_magmoms(atoms, None)


def vasp_magmoms(atoms: Any, input_atoms: Any | None = None) -> Any | None:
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
    if input_atoms is None:
        return moments
    poscar_indices = _vasp_poscar_indices(input_atoms)
    inverse = np.empty(len(poscar_indices), dtype=int)
    inverse[poscar_indices] = np.arange(len(poscar_indices))
    return moments[inverse]


class VASPBackend:
    """DFTBackend implementation for VASP 6.x using a facility placement wrapper."""

    name = "vasp"

    def __init__(self, cfg: VASPConfig) -> None:
        self.cfg = cfg
        self.timeout_sec = cfg.timeout_sec

    def run_one(self, spec: DFTJobSpec) -> DFTResult:
        return self.run_magnetic(spec, vasp_magnetic_incar(spec.magnetic_config, spec.atoms))

    def run_magnetic(self, spec: DFTJobSpec, magnetic_incar: dict[str, object]) -> DFTResult:
        """Run ``spec`` with ``magnetic_incar`` as the magnetic INCAR layer (wins over the rest)."""
        cfg = self.cfg
        launch = spec.require_launch()
        extra_incar = vasp_job_incar(cfg.extra_incar, spec.extra, magnetic_incar)

        if spec.magnetic_config is not None:
            _validate_effective_vasp_incar(
                cfg.incar_template, extra_incar, vasp_magnetism_model(spec.magnetic_config)
            )
        effective_incar = vasp_effective_incar(cfg.incar_template, extra_incar)
        spinor = vasp_incar_is_spinor(effective_incar)
        # A spinor state requested through the magnetic contract needs the spinor binary; an
        # INCAR that only the user made spinor runs with whichever binary the user configured.
        vasp_bin = cfg.executable(
            spinor=spinor, required=vasp_magnetism_model(spec.magnetic_config) != "collinear"
        )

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
            str(vasp_bin),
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
                    env={**launch.environment(), **cfg.runtime_environment(spinor=spinor)},
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = 124
        elapsed = time.time() - t0

        parsed = parse_vasp_workdir(spec.work_dir, return_code=rc)
        parsed_magmoms = None
        if spinor:
            # With another SAXIS the printed components are not Cartesian; leave them unresolved.
            if _saxis_is_cartesian(effective_incar):
                parsed_magmoms = read_vasp_outcar_moment_vectors(spec.work_dir, len(spec.atoms))
        else:
            if parsed.final_atoms is not None:
                parsed_magmoms = vasp_magmoms(parsed.final_atoms, None)
            if parsed_magmoms is None:
                parsed_magmoms = _read_vasp_outcar_magmoms(spec.work_dir, spec.atoms)
        final_atoms, forces, magmoms, stress = _restore_vasp_input_order(
            parsed.final_atoms,
            spec.atoms,
            parsed.forces_eV_per_A,
            parsed_magmoms,
            parsed.stress_eV_per_A3,
        )
        vectors = magmoms if spinor else None
        magmoms = vasp_result_magmoms(
            cfg.incar_template,
            extra_incar,
            parsed.n_atoms,
            None if spinor else magmoms,
        )
        return DFTResult(
            backend=self.name,
            work_dir=parsed.work_dir,
            return_code=parsed.return_code,
            converged=parsed.converged,
            energy_eV=parsed.energy_eV,
            forces_eV_per_A=forces,
            stress_eV_per_A3=stress,
            n_atoms=parsed.n_atoms,
            wall_time_sec=parsed.wall_time_sec if parsed.wall_time_sec is not None else elapsed,
            final_atoms=final_atoms,
            magmoms_muB=magmoms,
            magmom_vectors_muB=vectors,
            notes=parsed.notes,
        )
