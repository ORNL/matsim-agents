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

"""Read/write VASP I/O via ASE, with composition-aware POTCAR concatenation.

We deliberately use ASE's ``ase.io.vasp`` for POSCAR + ``ase.io.vasp_parsers``
(or ``vasprun.xml`` parser) for outputs rather than rolling our own parser.
ASE's POTCAR support requires ``$VASP_PP_PATH`` pointing at the parent of the
``potpaw_PBE/`` directory; we work around that by concatenating per-element
POTCAR files manually so the user only needs to point ``potcar_dir`` at a
directory with one entry per element: ``<element>/POTCAR`` (or a preferred
variant such as ``Nb_pv/POTCAR``) or a bare ``<element>`` file.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ASE is a hard dep of matsim-agents (see pyproject.toml).
from ase import Atoms
from ase.io import read as ase_read
from ase.io.vasp import write_vasp

# --------------------------------------------------------------------------- #
# Result dataclass                                                            #
# --------------------------------------------------------------------------- #


@dataclass
class VASPResult:
    """Outcome of one VASP single-point (or relax) calculation."""

    work_dir: str
    return_code: int
    converged: bool
    energy_eV: float | None
    forces_eV_per_A: Any | None  # numpy array (N, 3); Any avoids a hard numpy import
    stress_eV_per_A3: Any | None  # numpy array, shape (3, 3) or (6,)
    n_atoms: int | None
    wall_time_sec: float | None
    final_atoms: Atoms | None  # parsed from CONTCAR or vasprun.xml
    notes: str | None = None


# --------------------------------------------------------------------------- #
# Inputs                                                                      #
# --------------------------------------------------------------------------- #


def write_poscar(atoms: Atoms, path: str | Path, sort: bool = True) -> str:
    """Write a POSCAR for ``atoms``. Returns the absolute path written."""
    path = os.path.abspath(str(path))
    write_vasp(path, atoms, direct=True, sort=sort, vasp5=True)
    return path


def _incar_statements(line: str) -> tuple[list[str], bool]:
    """Split one INCAR line at ``;`` after dropping ``#``/``!`` comments; empty parts are kept.

    The flag reports a trailing backslash, which continues the last statement on the next line.
    """
    body = line.split("#", 1)[0].split("!", 1)[0].rstrip()
    return body.split(";"), body.endswith("\\")


def _incar_tag(statement: str) -> str | None:
    if "=" not in statement:
        return None
    return statement.split("=", 1)[0].strip().upper()


def parse_incar_assignments(text: str) -> dict[str, str]:
    """Return ``{TAG: value}`` for INCAR text; tags are upper-cased and a later one replaces.

    A statement ending in a backslash continues with the first ``;``-separated part of the next
    line; the parts are joined with one space and the backslash is not part of the value.
    """
    values: dict[str, str] = {}
    pending: str | None = None  # statement still waiting for its continuation
    for line in text.splitlines():
        parts, continues = _incar_statements(line)
        if pending is not None:
            parts[0] = f"{pending} {parts[0].strip()}"
            pending = None
        if continues:
            pending = parts.pop().rstrip()[:-1].rstrip()
        _record_incar_statements(values, parts)
    if pending is not None:
        _record_incar_statements(values, [pending])
    return values


def _record_incar_statements(values: dict[str, str], statements: list[str]) -> None:
    for statement in statements:
        tag = _incar_tag(statement)
        if tag:
            values[tag] = statement.split("=", 1)[1].strip()


def _drop_incar_tags(text: str, tags: set[str]) -> str:
    """Remove every assignment of ``tags`` from INCAR text, keeping all other content.

    A dropped value continued with a backslash ends at the first ``;`` of the next line; the
    statements after that ``;`` are separate assignments and are kept.
    """
    kept: list[str] = []
    in_dropped_value = False
    for line in text.splitlines():
        parts, continues = _incar_statements(line)
        statements = parts[1:] if in_dropped_value else parts
        present = [s for s in statements if s.strip()]
        remaining = [s for s in present if _incar_tag(s) not in tags]
        changed = in_dropped_value or len(remaining) != len(present)
        # The backslash belongs to the last part: a dropped tag, or the dropped value itself.
        if statements:
            in_dropped_value = continues and _incar_tag(statements[-1]) in tags
        else:
            in_dropped_value = continues
        if not changed:
            kept.append(line)
        elif remaining:
            kept.append(";".join(remaining).rstrip())
    return "\n".join(kept)


def write_incar(
    template_path: str | Path,
    out_path: str | Path,
    extra: dict[str, Any] | None = None,
    **fmt_kwargs: Any,
) -> str:
    """Render an INCAR from a template file.

    The template is read as text and ``str.format(**fmt_kwargs)`` is applied. Each ``extra``
    tag then replaces the template's assignment of that tag (tags compare case-insensitively)
    and is written once in a trailing block, so the INCAR never states a tag twice and does not
    depend on which duplicate VASP would read.
    """
    template_path = Path(template_path)
    out_path = os.path.abspath(str(out_path))
    text = template_path.read_text()
    if fmt_kwargs:
        text = text.format(**fmt_kwargs)
    if extra:
        overrides: dict[str, tuple[str, Any]] = {}
        for key, value in extra.items():
            tag = str(key).strip().upper()
            overrides.pop(tag, None)  # a later spelling of the same tag wins and keeps its place
            overrides[tag] = (str(key), value)
        text = _drop_incar_tags(text, set(overrides))
        appended = "\n".join(f"{key} = {value}" for key, value in overrides.values())
        text = text.rstrip() + "\n\n# --- per-job overrides ---\n" + appended + "\n"
    Path(out_path).write_text(text)
    return out_path


def write_kpoints_auto(out_path: str | Path, kspacing_per_A: float = 0.3) -> str:
    """Write a minimal KPOINTS file using the Auto scheme (length parameter).

    For most AL workflows we recommend setting KSPACING in the INCAR instead
    (no KPOINTS file needed). This helper exists for templates that prefer an
    explicit file. ``kspacing_per_A`` is mapped to VASP's KSPACING via the
    ``Auto N`` line where N ≈ 2π / kspacing.
    """
    out_path = os.path.abspath(str(out_path))
    n = max(1, int(round(2 * 3.141592653589793 / kspacing_per_A)))
    Path(out_path).write_text(f"K-Points\n0\nAuto\n{n}\n")
    return out_path


def resolve_potcar_paths(
    symbols_in_poscar_order: list[str],
    potcar_dir: str | Path,
) -> list[Path]:
    """Resolve per-element POTCAR files in the order they appear in POSCAR.

    Looks for ``potcar_dir/<Symbol>/POTCAR`` first, then ``potcar_dir/<Symbol>``,
    then ``potcar_dir/POTCAR.<Symbol>``. Raises ``FileNotFoundError`` if any
    element is missing — this fails fast so a typo in ``potcar_dir`` never
    silently produces a wrong calculation.
    """
    potcar_dir = Path(potcar_dir)
    if not potcar_dir.is_dir():
        raise FileNotFoundError(f"potcar_dir not a directory: {potcar_dir}")

    # Deduplicate while preserving order; POSCAR's POTCAR ordering matches the
    # *unique* symbols in the order they first appear.
    seen: list[str] = []
    for s in symbols_in_poscar_order:
        if s not in seen:
            seen.append(s)

    # Preferred PAW variant when the bare element directory is absent.
    # Keys are element symbols; values are the subdirectory names to try next.
    _PREFERRED_VARIANTS: dict[str, list[str]] = {
        "Ba": ["Ba_sv"],
        "Ca": ["Ca_sv", "Ca_pv"],
        "Sr": ["Sr_sv"],
        "K": ["K_sv", "K_pv"],
        "Rb": ["Rb_sv", "Rb_pv"],
        "Cs": ["Cs_sv"],
        "Na": ["Na_pv"],
        "Li": ["Li_sv"],
        "Pb": ["Pb_d"],
        "Bi": ["Bi_d"],
        "In": ["In_d"],
        "Tl": ["Tl_d"],
        "Hf": ["Hf_pv"],
        "Zr": ["Zr_sv"],
        "Y": ["Y_sv"],
        "Sc": ["Sc_sv"],
        "La": ["La"],
        "Ce": ["Ce"],
    }

    paths: list[Path] = []
    for sym in seen:
        # Build candidate list: plain element first, then preferred variants.
        variant_dirs = [sym] + _PREFERRED_VARIANTS.get(sym, [])
        candidates = []
        for vd in variant_dirs:
            candidates += [
                potcar_dir / vd / "POTCAR",
                potcar_dir / vd,
            ]
        match = next((c for c in candidates if c.is_file()), None)
        if match is None:
            raise FileNotFoundError(
                f"No POTCAR found for element {sym!r}. Tried: "
                + ", ".join(str(c) for c in candidates)
            )
        paths.append(match)

    return paths


def concat_potcar(
    symbols_in_poscar_order: list[str],
    potcar_dir: str | Path,
    out_path: str | Path,
) -> str:
    """Concatenate per-element POTCAR files in the order they appear in POSCAR."""
    out_path = os.path.abspath(str(out_path))
    paths = resolve_potcar_paths(symbols_in_poscar_order, potcar_dir)
    pieces = [path.read_bytes() for path in paths]

    Path(out_path).write_bytes(b"".join(pieces))
    return out_path


def prepare_vasp_workdir(
    atoms: Atoms,
    work_dir: str | Path,
    incar_template: str | Path,
    potcar_dir: str | Path,
    kpoints_template: str | Path | None = None,
    kspacing_per_A: float | None = None,
    extra_incar: dict[str, Any] | None = None,
) -> str:
    """Create ``work_dir`` and populate it with POSCAR, INCAR, KPOINTS, POTCAR.

    Returns the absolute work_dir path. ``kpoints_template`` takes precedence;
    if both it and ``kspacing_per_A`` are None, no KPOINTS file is written and
    the INCAR is expected to set ``KSPACING``.
    """
    work_dir = os.path.abspath(str(work_dir))
    Path(work_dir).mkdir(parents=True, exist_ok=True)

    write_poscar(atoms, os.path.join(work_dir, "POSCAR"))

    write_incar(
        incar_template,
        os.path.join(work_dir, "INCAR"),
        extra=extra_incar,
        natoms=len(atoms),
    )

    if kpoints_template is not None:
        shutil.copyfile(str(kpoints_template), os.path.join(work_dir, "KPOINTS"))
    elif kspacing_per_A is not None:
        write_kpoints_auto(os.path.join(work_dir, "KPOINTS"), kspacing_per_A)

    # POTCAR ordering must match POSCAR's unique-symbol order.
    poscar = Path(work_dir) / "POSCAR"
    symbols_line = poscar.read_text().splitlines()[5]
    symbols = symbols_line.split()
    concat_potcar(symbols, potcar_dir, os.path.join(work_dir, "POTCAR"))

    return work_dir


# --------------------------------------------------------------------------- #
# Outputs                                                                     #
# --------------------------------------------------------------------------- #


# OSZICAR omits the leading zero: "E0= -.30112240E+02".
_OSZICAR_E_RE = re.compile(r"E0\s*=\s*([-+]?\d*\.\d+(?:E[-+]?\d+)?)")


_RE_SITE_MAGNETIZATION = re.compile(r"^\s*magnetization \(([xyz])\)\s*$")


def parse_outcar_site_magnetization(text: str) -> dict[str, list[float]]:
    """Last per-ion ``magnetization (x|y|z)`` table of each axis in OUTCAR text.

    Returns ``{axis: [total moment of ion 1, ion 2, ...]}`` in POSCAR order, taking the ``tot``
    column. A collinear run prints only ``x``; a spinor run prints all three. An axis whose
    last table is incomplete is left out.
    """
    lines = text.splitlines()
    tables: dict[str, list[float]] = {}
    for start, line in enumerate(lines):
        match = _RE_SITE_MAGNETIZATION.match(line)
        if match is None:
            continue
        rows: list[float] = []
        in_table = False
        complete = False
        for row in lines[start + 1 :]:
            words = row.split()
            if not in_table:
                if row.lstrip().startswith("# of ion"):
                    in_table = True
                elif words:
                    break  # another section started before the table header
                continue
            if not words or set(row.strip()) == {"-"}:
                if rows:
                    complete = True
                    break
                continue
            try:
                if int(words[0]) != len(rows) + 1:
                    break
                rows.append(float(words[-1]))
            except ValueError:
                complete = bool(rows) and words[0] == "tot"
                break
        else:
            complete = bool(rows)
        if complete:
            tables[match.group(1)] = rows
        else:
            tables.pop(match.group(1), None)
    return tables


def _parse_walltime_outcar(outcar_path: str) -> float | None:
    """Best-effort wall-time extraction from OUTCAR's ``Total CPU time used``."""
    try:
        with open(outcar_path) as f:
            for line in f:
                if "Elapsed time" in line:
                    parts = line.strip().split(":")
                    if len(parts) >= 2:
                        try:
                            return float(parts[-1].strip())
                        except ValueError:
                            return None
    except OSError:
        pass
    return None


def _scf_unconverged(outcar_path: str) -> bool:
    """True when the last electronic loop in OUTCAR stopped at NELM without reaching EDIFF."""
    reached = True
    with open(outcar_path, errors="replace") as handle:
        for line in handle:
            if "aborting loop" in line:
                reached = "EDIFF is reached" in line
    return not reached


def parse_vasp_workdir(work_dir: str | Path, return_code: int = 0) -> VASPResult:
    """Parse VASP outputs from ``work_dir``.

    Strategy: prefer ``vasprun.xml`` (gives Atoms + energy + forces + stress
    in one shot via ASE). Fall back to ``OUTCAR`` if vasprun is missing or
    truncated. Convergence is reported as True iff the output files parsed
    cleanly, return_code == 0 and the last electronic loop reached EDIFF.
    """
    import numpy as np  # local to keep module import cheap

    work_dir = os.path.abspath(str(work_dir))
    vasprun = os.path.join(work_dir, "vasprun.xml")
    outcar = os.path.join(work_dir, "OUTCAR")
    contcar = os.path.join(work_dir, "CONTCAR")

    energy: float | None = None
    forces: np.ndarray | None = None
    stress: np.ndarray | None = None
    final_atoms: Atoms | None = None
    converged = False
    notes: list[str] = []

    if os.path.isfile(vasprun) and os.path.getsize(vasprun) > 0:
        try:
            final_atoms = ase_read(vasprun, index=-1, format="vasp-xml")
            calc = final_atoms.calc
            if calc is not None:
                energy = float(calc.results.get("energy", calc.results.get("free_energy", 0.0)))
                if "forces" in calc.results:
                    forces = np.asarray(calc.results["forces"], dtype=np.float64)
                if "stress" in calc.results:
                    stress = np.asarray(calc.results["stress"], dtype=np.float64)
            converged = (return_code == 0) and (energy is not None) and (forces is not None)
        except Exception as exc:  # noqa: BLE001 — many possible XML errors
            notes.append(f"vasprun.xml parse failed: {exc}")

    if energy is None and os.path.isfile(outcar):
        # Last-resort: scrape OSZICAR / OUTCAR for the final energy
        oszicar = os.path.join(work_dir, "OSZICAR")
        if os.path.isfile(oszicar):
            with open(oszicar) as f:
                for m in _OSZICAR_E_RE.finditer(f.read()):
                    with contextlib.suppress(ValueError):
                        energy = float(m.group(1))
        # Try ASE's OUTCAR reader too (slower)
        try:
            final_atoms = final_atoms or ase_read(outcar, index=-1, format="vasp-out")
            if final_atoms is not None and final_atoms.calc is not None:
                forces = forces or np.asarray(
                    final_atoms.calc.results.get("forces", []), dtype=np.float64
                )
        except Exception as exc:  # noqa: BLE001
            notes.append(f"OUTCAR parse failed: {exc}")

    if converged and os.path.isfile(outcar) and _scf_unconverged(outcar):
        converged = False
        notes.append("electronic self-consistency was not reached within NELM")

    if final_atoms is None and os.path.isfile(contcar):
        try:
            final_atoms = ase_read(contcar, format="vasp")
        except Exception as exc:  # noqa: BLE001
            notes.append(f"CONTCAR parse failed: {exc}")

    return VASPResult(
        work_dir=work_dir,
        return_code=return_code,
        converged=converged,
        energy_eV=energy,
        forces_eV_per_A=forces,
        stress_eV_per_A3=stress,
        n_atoms=len(final_atoms) if final_atoms is not None else None,
        wall_time_sec=_parse_walltime_outcar(outcar) if os.path.isfile(outcar) else None,
        final_atoms=final_atoms,
        notes="; ".join(notes) if notes else None,
    )
