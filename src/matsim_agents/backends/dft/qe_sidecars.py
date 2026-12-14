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

"""Per-calculation ``workload.json`` and ``outcome.json`` sidecars for Quantum ESPRESSO runs.

An external launcher, scheduler or monitor needs to know what a prepared calculation is and how
a finished one ended without parsing ``pw.in`` and ``pw.out`` itself. Two small JSON files are
written next to the existing files of a calculation directory, one pair per directory:

``workload.json`` (:class:`WorkloadDescriptor`)
    What is to be run: atoms, species, electrons, cutoffs, k-points, smearing, spin, calculation
    type, the intended parallel layout when known, the input's SHA-256 and the engine version.
    Every field is a copy of what the input already says; nothing here changes the run.
``outcome.json`` (:class:`OutcomeRecord`)
    How a run ended, read from ``pw.out`` with the repository's existing parsers:
    ``job_done``, ``converged``, iteration count, total energy, estimated SCF accuracy, Fermi
    energy, wall time, whether forces and stress were printed, the pw.x error text, and the
    node-hours consumed when a caller knows them.

The files are new: ``pw.in``, ``pw.out`` and the campaign manifests are not touched, and no
existing manifest key changes. Both carry ``schema_version``.
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.backends.dft.qe_convergence import parse_observables
from matsim_agents.backends.dft.qe_probe import PROBE_ALLOWED_KEYS
from matsim_agents.backends.dft.qe_relax import parse_pw_stdout
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.core.node_hour_cap import external_node_hour_cap
from matsim_agents.core.upf import UPFError, parse_upf_header
from matsim_agents.execution.budget import BudgetLedger

WORKLOAD_FILE = "workload.json"
OUTCOME_FILE = "outcome.json"
INPUT_FILE = "pw.in"
OUTPUT_FILE = "pw.out"
WORKLOAD_SCHEMA_VERSION = 1
OUTCOME_SCHEMA_VERSION = 1

_RY_TO_EV = 13.605693122994
_BOHR_TO_ANGSTROM = 0.529177210903
_RELAX_CALCULATIONS = ("relax", "vc-relax")
_FORCE_CALCULATIONS = ("relax", "vc-relax", "md", "vc-md")


# --------------------------------------------------------------------------- #
# Schemas                                                                     #
# --------------------------------------------------------------------------- #


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InputFile(_Record):
    path: str
    sha256: str


class PseudopotentialRef(_Record):
    """One ATOMIC_SPECIES entry; the header fields are ``None`` when the UPF cannot be read."""

    label: str
    file: str
    element: str | None = None
    sha256: str | None = None
    z_valence: float | None = None
    paw: bool | None = None


class SystemSummary(_Record):
    n_atoms: int
    species: dict[str, int] = Field(description="Atom count per element, summed over labels.")
    n_electrons: float | None = Field(
        None, description="Valence electrons from the UPF headers and tot_charge; None if unknown."
    )
    nspin: int = 1
    noncollinear: bool = False
    magnetic: bool = False
    hubbard: bool = False
    volume_A3: float | None = None


class Numerics(_Record):
    calculation: str
    ecutwfc_ry: float | None = None
    ecutrho_ry: float | None = None
    occupations: str | None = None
    smearing: str | None = None
    degauss_ry: float | None = None
    conv_thr_ry: float | None = None
    electron_maxstep: int | None = None
    kmesh: list[int] | None = None
    kmesh_shift: list[int] | None = None
    n_kpoints_mesh: int | None = Field(
        None,
        description="Points of the full mesh (or the listed points); not the irreducible count.",
    )
    n_kpoints: int | None = Field(
        None, description="Irreducible k-points; None before pw.x has run (it is in pw.out)."
    )
    forces: bool = False
    stress: bool = False


class IntendedLayout(_Record):
    """The parallel layout the caller intends to use; ``None`` where it is not known."""

    nodes: int | None = None
    ranks_per_node: int | None = None
    total_ranks: int | None = None
    threads_per_rank: int | None = None
    npool: int | None = None


class SizeAwareLayout(_Record):
    """Pools and nodes chosen for this calculation from its k-points (``qe_layout`` pools)."""

    nodes: int
    ranks_per_node: int
    npool: int
    devices_per_pool: int
    kpoints: int = Field(description="Irreducible k-points counted before the run.")
    pool_units: int = Field(description="K-point sets the pools divide (k-points x spins).")
    memory_gb_per_kpoint: float
    reason: str


class AppliedOverride(_Record):
    """One configuration value a caller changed through the overlay (see ``campaign_overlay``)."""

    key: str = Field(description="Dotted configuration key, for example ``qe.conv_thr_ry``.")
    kind: str = Field(description="``site``, ``solver`` or ``physics``.")
    value: Any = Field(description="The value that was used.")
    file_value: Any = Field(None, description="The value in the configuration file, if any.")
    source: str = Field(description="How it was given, for example ``--set``.")


class WorkloadDescriptor(_Record):
    """What a prepared QE calculation is (``workload.json``)."""

    schema_version: int = WORKLOAD_SCHEMA_VERSION
    engine_version: str
    engine_commit: str | None = None
    calc_id: str
    code: str = "qe"
    input: InputFile
    system: SystemSummary
    numerics: Numerics
    pseudopotentials: list[PseudopotentialRef] = Field(default_factory=list)
    intended: IntendedLayout = Field(default_factory=IntendedLayout)
    layout: SizeAwareLayout | None = Field(
        None, description="Size-aware layout; ``None`` when the pool uses fixed job shapes."
    )
    probe_allowed_keys: list[str] = Field(default_factory=lambda: list(PROBE_ALLOWED_KEYS))
    overrides: list[AppliedOverride] | None = Field(
        None,
        description=(
            "Overlay overrides applied when the input was prepared; ``None`` when the "
            "calculation was prepared without the overlay."
        ),
    )


class OutcomeRecord(_Record):
    """How a QE run ended (``outcome.json``)."""

    schema_version: int = OUTCOME_SCHEMA_VERSION
    engine_version: str
    engine_commit: str | None = None
    calc_id: str
    code: str = "qe"
    input_sha256: str | None = None
    output_present: bool
    job_done: bool = False
    scf_converged: bool = False
    converged: bool = Field(
        False,
        description=(
            "JOB DONE, the SCF converged, an energy was printed, and for relax/vc-relax the "
            "geometry optimization converged."
        ),
    )
    n_iterations: int | None = Field(None, description="SCF iterations of the last SCF cycle.")
    scf_iterations_total: int | None = None
    total_energy_ry: float | None = None
    total_energy_eV: float | None = None
    estimated_scf_accuracy_ry: float | None = None
    fermi_energy_eV: float | None = None
    n_kpoints: int | None = Field(None, description="Irreducible k-points pw.x printed.")
    npool: int | None = Field(None, description="K-point pools pw.x reports having used.")
    mpi_processes: int | None = None
    wall_time_sec: float | None = None
    has_forces: bool = False
    has_stress: bool = False
    return_code: int | None = None
    error_text: str | None = None
    node_hours_consumed: float | None = Field(None, ge=0.0)
    node_hours_source: str | None = Field(
        None, description="Where node_hours_consumed came from, e.g. 'ledger' or 'caller'."
    )
    node_hour_cap: float | None = Field(
        None, description="External node-hour cap (MATSIM_MAX_NODE_HOURS) in force, if any."
    )


# --------------------------------------------------------------------------- #
# Engine identity                                                             #
# --------------------------------------------------------------------------- #


_SHA = re.compile(r"[0-9a-f]{40}")


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def git_head_commit(start: str | Path) -> str | None:
    """The commit a git checkout containing *start* is at, read from ``.git`` (no subprocess).

    Handles linked worktrees and packed refs; returns ``None`` outside a checkout or when the
    head cannot be resolved to a 40-hex commit.
    """
    here = Path(start).resolve()
    for root in (here, *here.parents):
        dot_git = root / ".git"
        if dot_git.exists():
            break
    else:
        return None
    if dot_git.is_file():
        pointer = (_read(dot_git) or "").removeprefix("gitdir:").strip()
        if not pointer:
            return None
        git_dir = (root / pointer).resolve()
    else:
        git_dir = dot_git
    head = _read(git_dir / "HEAD")
    if head is None:
        return None
    if _SHA.fullmatch(head):
        return head
    if not head.startswith("ref:"):
        return None
    ref = head.removeprefix("ref:").strip()
    common_text = _read(git_dir / "commondir")
    common = (git_dir / common_text).resolve() if common_text else git_dir
    for base in (git_dir, common):
        value = _read(base / ref)
        if value and _SHA.fullmatch(value):
            return value
    for line in (_read(common / "packed-refs") or "").splitlines():
        sha, _, name = line.partition(" ")
        if name == ref and _SHA.fullmatch(sha):
            return sha
    return None


@lru_cache(maxsize=1)
def engine_version() -> str:
    """The installed matsim-agents version (``unknown`` when run from an uninstalled tree)."""
    try:
        return metadata.version("matsim-agents")
    except metadata.PackageNotFoundError:
        return "unknown"


@lru_cache(maxsize=1)
def engine_commit() -> str | None:
    """The git commit of the checkout this package runs from, or ``None`` outside a checkout."""
    return git_head_commit(Path(__file__).parent)


# --------------------------------------------------------------------------- #
# pw.in reading                                                               #
# --------------------------------------------------------------------------- #

_CARD = re.compile(
    r"^\s*(ATOMIC_SPECIES|ATOMIC_POSITIONS|K_POINTS|CELL_PARAMETERS|ADDITIONAL_K_POINTS|"
    r"CONSTRAINTS|OCCUPATIONS|ATOMIC_FORCES|HUBBARD)\b(.*)$",
    re.I,
)


def _parse_input(text: str) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[str, list[str]]]]:
    """Namelists (lower-case keys, typed values) and cards ``{NAME: (option, body lines)}``."""
    from ase.io.espresso import read_fortran_namelist

    raw, card_lines = read_fortran_namelist(io.StringIO(text))
    namelists = {
        str(name).lower(): {str(key).lower(): value for key, value in block.items()}
        for name, block in raw.items()
    }
    cards: dict[str, tuple[str, list[str]]] = {}
    current: list[str] | None = None
    for line in card_lines:
        header = _CARD.match(line)
        if header:
            current = []
            option = header.group(2).strip().strip("{}()").strip().lower()
            cards[header.group(1).upper()] = (option, current)
        elif current is not None and line.strip():
            current.append(line.strip())
    return namelists, cards


def _element(label: str) -> str:
    match = re.match(r"[A-Z][a-z]?", label)
    return match.group(0) if match else label


def _volume(cards: Mapping[str, tuple[str, list[str]]], system: Mapping[str, Any]) -> float | None:
    if system.get("ibrav", 0) != 0 or "CELL_PARAMETERS" not in cards:
        return None
    unit, rows = cards["CELL_PARAMETERS"]
    scale = {"angstrom": 1.0, "bohr": _BOHR_TO_ANGSTROM}.get(unit)
    if scale is None or len(rows) < 3:
        return None
    try:
        (a, b, c) = ([float(x) * scale for x in row.split()[:3]] for row in rows[:3])
    except ValueError:
        return None
    det = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    return abs(det)


def _kpoints(cards: Mapping[str, tuple[str, list[str]]]) -> dict[str, Any]:
    if "K_POINTS" not in cards:
        return {}
    option, rows = cards["K_POINTS"]
    try:
        if option == "gamma":
            return {"kmesh": [1, 1, 1], "kmesh_shift": [0, 0, 0], "n_kpoints_mesh": 1}
        if option == "automatic" and rows:
            numbers = [int(x) for x in rows[0].split()[:6]]
            mesh, shift = numbers[:3], numbers[3:6] or [0, 0, 0]
            return {
                "kmesh": mesh,
                "kmesh_shift": shift,
                "n_kpoints_mesh": math.prod(mesh),
            }
        if rows:
            return {"n_kpoints_mesh": int(rows[0].split()[0])}
    except (ValueError, IndexError):
        pass
    return {}


def _pseudopotentials(
    species_rows: list[str], pseudo_dir: str | None, input_dir: Path
) -> list[PseudopotentialRef]:
    refs: list[PseudopotentialRef] = []
    for row in species_rows:
        parts = row.split()
        if len(parts) < 3:
            continue
        label, filename = parts[0], parts[2]
        candidates = [Path(filename)]
        if pseudo_dir:
            candidates.insert(0, Path(pseudo_dir) / filename)
            candidates.append(input_dir / pseudo_dir / filename)
        path = next((p for p in candidates if p.is_file()), None)
        ref = PseudopotentialRef(label=label, file=filename, element=_element(label))
        if path is not None:
            try:
                header = parse_upf_header(path)
                ref = ref.model_copy(
                    update={
                        "element": header.element or ref.element,
                        "sha256": header.sha256,
                        "z_valence": header.z_valence,
                        "paw": header.is_paw,
                    }
                )
            except (UPFError, OSError):
                ref = ref.model_copy(update={"sha256": sha256_file(path)})
        refs.append(ref)
    return refs


def _positive_int(value: Any) -> int | None:
    return (
        int(value) if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None
    )


# --------------------------------------------------------------------------- #
# workload.json                                                               #
# --------------------------------------------------------------------------- #


def intended_layout(
    launch: Any | None = None, environ: Mapping[str, str] | None = None
) -> IntendedLayout:
    """Nodes, ranks, threads and pools the caller intends, from *launch* and the environment.

    *launch* is an ``execution.placement.ProcessLaunch`` (or any object with its attributes).
    The pool count comes from ``MATSIM_DFT_NPOOL`` or ``QE_NPOOL`` and the thread count from
    ``OMP_NUM_THREADS`` when no launch gives one; an unusable value is reported as unknown.
    """
    import os

    env = os.environ if environ is None else environ

    def from_env(*names: str) -> int | None:
        for name in names:
            raw = env.get(name, "").strip()
            if raw.isdigit() and int(raw) > 0:
                return int(raw)
        return None

    layout: dict[str, int | None] = {"npool": from_env("MATSIM_DFT_NPOOL", "QE_NPOOL")}
    if launch is not None:
        layout.update(
            nodes=launch.node_count,
            ranks_per_node=launch.ranks_per_node,
            total_ranks=launch.total_ranks,
            threads_per_rank=launch.threads_per_rank,
        )
    else:
        layout["threads_per_rank"] = from_env("OMP_NUM_THREADS")
    return IntendedLayout(**layout)


def build_workload(
    input_path: str | Path,
    *,
    calc_id: str | None = None,
    commit: str | None = None,
    launch: Any | None = None,
    environ: Mapping[str, str] | None = None,
    overrides: Sequence[Mapping[str, Any] | AppliedOverride] | None = None,
    layout: Any | None = None,
) -> WorkloadDescriptor:
    """Describe the ``pw.in`` at *input_path*; it is read, never modified."""
    path = Path(input_path)
    text = path.read_text(errors="replace")
    namelists, cards = _parse_input(text)
    control = namelists.get("control", {})
    system = namelists.get("system", {})
    electrons = namelists.get("electrons", {})
    species_rows = cards.get("ATOMIC_SPECIES", ("", []))[1]
    pseudos = _pseudopotentials(species_rows, control.get("pseudo_dir"), path.parent)
    by_label = {ref.label: ref for ref in pseudos}

    nat = _positive_int(system.get("nat"))
    position_rows = cards.get("ATOMIC_POSITIONS", ("", []))[1][: nat or None]
    species: dict[str, int] = {}
    electron_count: float | None = 0.0
    for row in position_rows:
        label = row.split()[0]
        ref = by_label.get(label)
        element = ref.element if ref is not None and ref.element else _element(label)
        species[element] = species.get(element, 0) + 1
        if ref is None or ref.z_valence is None or electron_count is None:
            electron_count = None
        else:
            electron_count += ref.z_valence
    if electron_count is not None:
        electron_count -= float(system.get("tot_charge", 0.0) or 0.0)

    calculation = str(control.get("calculation", "scf"))
    noncollinear = bool(system.get("noncolin", False))
    nspin = 4 if noncollinear else int(system.get("nspin", 1) or 1)
    magnetic = nspin != 1 or any(key.startswith("starting_magnetization") for key in system)
    hubbard = "HUBBARD" in cards or bool(system.get("lda_plus_u", False))
    smearing = system.get("smearing") if system.get("occupations") == "smearing" else None
    numerics = Numerics(
        calculation=calculation,
        ecutwfc_ry=_number(system.get("ecutwfc")),
        ecutrho_ry=_number(system.get("ecutrho")),
        occupations=_text(system.get("occupations")),
        smearing=_text(smearing),
        degauss_ry=_number(system.get("degauss")) if smearing is not None else None,
        conv_thr_ry=_number(electrons.get("conv_thr")),
        electron_maxstep=_positive_int(electrons.get("electron_maxstep")),
        forces=bool(control.get("tprnfor", False)) or calculation in _FORCE_CALCULATIONS,
        stress=bool(control.get("tstress", False)) or calculation.startswith("vc-"),
        **_kpoints(cards),
    )
    return WorkloadDescriptor(
        engine_version=engine_version(),
        engine_commit=commit if commit is not None else engine_commit(),
        calc_id=calc_id or path.parent.name,
        input=InputFile(path=path.name, sha256=sha256_file(path)),
        system=SystemSummary(
            n_atoms=nat if nat is not None else len(position_rows),
            species=species,
            n_electrons=electron_count,
            nspin=nspin,
            noncollinear=noncollinear,
            magnetic=magnetic,
            hubbard=hubbard,
            volume_A3=_volume(cards, system),
        ),
        numerics=numerics,
        pseudopotentials=pseudos,
        intended=(
            intended_layout(launch, environ)
            if layout is None
            else intended_layout(launch, environ).model_copy(update={"npool": layout.npool})
        ),
        layout=None if layout is None else SizeAwareLayout(**layout.as_record()),
        overrides=None
        if overrides is None
        else [AppliedOverride.model_validate(o) for o in overrides],
    )


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def write_workload(
    calc_dir: str | Path,
    *,
    calc_id: str | None = None,
    commit: str | None = None,
    launch: Any | None = None,
    environ: Mapping[str, str] | None = None,
    overrides: Sequence[Mapping[str, Any] | AppliedOverride] | None = None,
    layout: Any | None = None,
) -> Path | None:
    """Write ``workload.json`` next to ``pw.in``; ``None`` when the directory has no ``pw.in``."""
    directory = Path(calc_dir)
    input_path = directory / INPUT_FILE
    if not input_path.is_file():
        return None
    descriptor = build_workload(
        input_path,
        calc_id=calc_id or directory.name,
        commit=commit,
        launch=launch,
        environ=environ,
        overrides=overrides,
        layout=layout,
    )
    return atomic_write_text(directory / WORKLOAD_FILE, descriptor.model_dump_json(indent=2) + "\n")


# --------------------------------------------------------------------------- #
# outcome.json                                                                #
# --------------------------------------------------------------------------- #

_FLOAT = r"[-+]?\d+(?:\.\d*)?(?:[EeDd][-+]?\d+)?"
_RE_ACCURACY = re.compile(rf"estimated scf accuracy\s*[<=]\s*({_FLOAT})\s*Ry")
_RE_FERMI = re.compile(rf"the Fermi energy is\s+({_FLOAT})\s+ev", re.I)
_RE_NKPT = re.compile(r"number of k points=\s*(\d+)")
_RE_NPOOL = re.compile(r"K-points division:\s+npool\s*=\s*(\d+)")
_RE_MPI = re.compile(r"Number of MPI processes:\s+(\d+)")
_RE_SCF_DONE = re.compile(r"convergence has been achieved in\s+(\d+)\s+iterations")
_RE_ERROR = re.compile(r"Error in routine\s+(\S+)\s+\((\d+)\):\s*\n\s*(.+)")
_RE_GEOMETRY = re.compile(r"bfgs|Geometry Optimization", re.I)


def _calculation_of(input_path: Path) -> str | None:
    if not input_path.is_file():
        return None
    control = _parse_input(input_path.read_text(errors="replace"))[0].get("control", {})
    value = control.get("calculation", "scf")
    return value if isinstance(value, str) else None


def _last_float(pattern: re.Pattern[str], text: str, *, scale: float = 1.0) -> float | None:
    found = pattern.findall(text)
    return float(found[-1].lower().replace("d", "e")) * scale if found else None


def _first_int(pattern: re.Pattern[str], text: str) -> int | None:
    match = pattern.search(text)
    return int(match.group(1)) if match else None


def build_outcome(
    calc_dir: str | Path,
    *,
    calc_id: str | None = None,
    commit: str | None = None,
    return_code: int | None = None,
    wall_time_sec: float | None = None,
    node_hours: float | None = None,
    node_hours_source: str | None = None,
    ledger: BudgetLedger | None = None,
    output_name: str = OUTPUT_FILE,
) -> OutcomeRecord:
    """Summarize the finished (or interrupted) run in *calc_dir* from its ``pw.out``.

    *wall_time_sec* is used only when pw.x printed no wall time (a killed run). A missing or
    empty output gives an unconverged record with ``error_text`` set, never an exception.

    Node-hours: *node_hours* (with *node_hours_source*) if given; otherwise, when a *ledger* is
    given, the actual node-hours it recorded for this calculation's latest attempt, if that
    attempt is consumed. The external ``MATSIM_MAX_NODE_HOURS`` cap in force is recorded as
    ``node_hour_cap``.
    """
    directory = Path(calc_dir)
    output = directory / output_name
    input_path = directory / INPUT_FILE
    if node_hours is None and ledger is not None:
        entry = ledger.latest_entry(calc_id or directory.name)
        if entry is not None and entry.state == "consumed":
            node_hours, node_hours_source = entry.actual_node_hours or 0.0, "ledger"
    fields: dict[str, Any] = {
        "engine_version": engine_version(),
        "engine_commit": commit if commit is not None else engine_commit(),
        "calc_id": calc_id or directory.name,
        "input_sha256": sha256_file(input_path) if input_path.is_file() else None,
        "return_code": return_code,
        "wall_time_sec": wall_time_sec,
        "node_hours_consumed": node_hours,
        "node_hours_source": node_hours_source if node_hours is not None else None,
        "node_hour_cap": external_node_hour_cap(),
    }
    if not output.is_file() or output.stat().st_size == 0:
        return OutcomeRecord(
            output_present=False, error_text=f"{output_name} missing or empty", **fields
        )

    text = output.read_text(errors="replace")
    pw = parse_pw_stdout(str(output), return_code or 0)
    observed = parse_observables(output, 0, return_code or 0)
    calculation = _calculation_of(input_path)
    geometry = (
        calculation in _RELAX_CALCULATIONS
        if calculation is not None
        else bool(_RE_GEOMETRY.search(text))
    )
    energy_ry = None if math.isnan(pw.final_energy_ry) else pw.final_energy_ry
    scf_ok = observed.scf_converged
    done = pw.job_done
    converged = done and scf_ok and energy_ry is not None and (pw.converged or not geometry)
    scf_done = _RE_SCF_DONE.findall(text)
    n_iterations = (
        int(scf_done[-1])
        if scf_done
        else (pw.scf_iterations_per_step[-1] if pw.scf_iterations_per_step else None)
    )
    error = _RE_ERROR.search(text)
    fields["wall_time_sec"] = pw.wall_time_sec if pw.wall_time_sec is not None else wall_time_sec
    return OutcomeRecord(
        output_present=True,
        job_done=done,
        scf_converged=scf_ok,
        converged=converged,
        n_iterations=n_iterations,
        scf_iterations_total=pw.scf_iterations_total or None,
        total_energy_ry=energy_ry,
        total_energy_eV=None if energy_ry is None else energy_ry * _RY_TO_EV,
        estimated_scf_accuracy_ry=_last_float(_RE_ACCURACY, text),
        fermi_energy_eV=_last_float(_RE_FERMI, text),
        n_kpoints=_first_int(_RE_NKPT, text),
        npool=_first_int(_RE_NPOOL, text),
        mpi_processes=_first_int(_RE_MPI, text),
        has_forces=pw.final_forces_eV_per_A is not None,
        has_stress=observed.stress_kbar is not None,
        error_text=(
            f"Error in routine {error.group(1)} ({error.group(2)}): {error.group(3).strip()}"
            if error
            else None
        ),
        **fields,
    )


def write_outcome(calc_dir: str | Path, **kwargs: Any) -> Path:
    """Write ``outcome.json`` into *calc_dir* (see :func:`build_outcome`) and return its path."""
    directory = Path(calc_dir)
    outcome = build_outcome(directory, **kwargs)
    return atomic_write_text(directory / OUTCOME_FILE, outcome.model_dump_json(indent=2) + "\n")


__all__ = [
    "INPUT_FILE",
    "OUTCOME_FILE",
    "OUTCOME_SCHEMA_VERSION",
    "OUTPUT_FILE",
    "WORKLOAD_FILE",
    "WORKLOAD_SCHEMA_VERSION",
    "IntendedLayout",
    "OutcomeRecord",
    "WorkloadDescriptor",
    "build_outcome",
    "build_workload",
    "engine_commit",
    "engine_version",
    "git_head_commit",
    "intended_layout",
    "write_outcome",
    "write_workload",
]
