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

"""Size-aware layout of one ``pw.x`` run: k-point pools and nodes from the structure.

``pw.x -nk <npool>`` splits the irreducible k-points between pools; inside a pool the plane
waves and FFTs of each k-point are distributed over the pool's ranks. Pools barely communicate,
so they scale much better than more ranks per k-point (one Lux GPU per k-point ran SCF
iterations ~9x faster than all eight GPUs on one k-point, at identical inputs). The layout only
changes how pw.x distributes the work: the inputs (mesh, cutoffs, thresholds) are unchanged.

:func:`irreducible_kpoints` counts the k-points pw.x will use before it runs. :func:`choose`
picks, for that count and the memory one k-point needs, the number of pools (a divisor of the
k-points, so no pool waits for another) and the fewest whole nodes that hold them.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LayoutError(ValueError):
    """No layout within the configured nodes fits one k-point in device memory."""


@dataclass(frozen=True)
class KPointCount:
    """Irreducible k-points of a mesh, and the sets pw.x divides between pools."""

    irreducible: int
    mesh: tuple[int, int, int]
    symmetry_operations: int
    spin_channels: int
    # Plane waves of one k-point x bands: pw.x holds a rank's share as one record whose length
    # is a 32-bit integer. None when the bands could not be counted before the run.
    wavefunction_words: int | None = None

    @property
    def pool_units(self) -> int:
        """Units pools divide: pw.x lists every k-point once per spin in a collinear LSDA run."""
        return self.irreducible * self.spin_channels


def _mesh_points(mesh: tuple[int, int, int], shift) -> np.ndarray:
    axes = [(np.arange(n) + 0.5 * bool(s)) / n for n, s in zip(mesh, shift, strict=True)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _time_reversal_classes(points: np.ndarray) -> int:
    """Classes of k ~ -k (mod 1) among *points*."""
    keys: set[tuple[int, ...]] = set()
    for k in points:
        a = tuple(np.round(np.mod(k, 1.0) * 1e6).astype(int) % 1_000_000)
        b = tuple(np.round(np.mod(-k, 1.0) * 1e6).astype(int) % 1_000_000)
        keys.add(min(a, b))
    return len(keys)


def irreducible_kpoints(
    atoms,
    mesh,
    shift=(0, 0, 0),
    *,
    labels=None,
    spin_polarized: bool = False,
    use_symmetry: bool = True,
    time_reversal: bool = True,
    symprec: float = 1e-5,
) -> KPointCount:
    """Count the irreducible k-points of a Monkhorst-Pack *mesh* for *atoms*, as pw.x does.

    *labels* are the per-site species labels of the input (``Cr1``/``Cr2`` for a magnetic
    split), so sites pw.x treats as different are not related by symmetry. ``use_symmetry`` and
    ``time_reversal`` follow pw.x's ``nosym`` and ``noinv``.

    pw.x (``setup.f90``) first reduces the mesh with the rotations of the Bravais lattice
    (``kpoint_grid``), then ``irreducible_BZ`` unfolds each point's star under those rotations
    and reduces it with the crystal's own symmetry. When the mesh or its shift lacks the
    lattice's symmetry, that star holds points off the mesh, so the count is taken over the
    lattice-rotated mesh, not the mesh alone.
    """
    import spglib

    labels = list(atoms.get_chemical_symbols()) if labels is None else list(labels)
    if len(labels) != len(atoms):
        raise ValueError(f"{len(labels)} species labels for {len(atoms)} atoms")
    mesh = tuple(int(n) for n in mesh)
    shift = tuple(int(bool(s)) for s in shift)
    spins = 2 if spin_polarized else 1
    if not use_symmetry:
        points = _mesh_points(mesh, shift)  # type: ignore[arg-type]
        count = _time_reversal_classes(points) if time_reversal else len(points)
        return KPointCount(count, mesh, 1, spins)  # type: ignore[arg-type]
    types = {label: index for index, label in enumerate(sorted(set(labels)))}
    lattice = np.asarray(atoms.cell[:])
    cell = (lattice, atoms.get_scaled_positions(), [types[x] for x in labels])
    crystal = (spglib.get_symmetry(cell, symprec=symprec) or {}).get("rotations")
    bravais = (spglib.get_symmetry((lattice, [[0, 0, 0]], [0]), symprec=symprec) or {}).get(
        "rotations"
    )
    identity = np.eye(3, dtype=int)[None]
    crystal = identity if crystal is None else np.asarray(crystal)
    bravais = identity if bravais is None else np.asarray(bravais)
    return KPointCount(
        irreducible=_star_count(mesh, shift, bravais, crystal, time_reversal),
        mesh=mesh,  # type: ignore[arg-type]
        symmetry_operations=len(crystal),
        spin_channels=spins,
    )


def _star_count(mesh, shift, bravais, crystal, time_reversal: bool) -> int:
    """Orbits of the crystal group on the mesh closed under the lattice rotations (exact ints)."""
    # k_i = (2 m_i + s_i) / (2 n_i): integers modulo a common denominator keep the rotations exact.
    denom = 2 * math.lcm(*mesh)
    scale = np.array([denom // (2 * n) for n in mesh])
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in mesh], indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    points = ((2 * grid + np.array(shift)) * scale) % denom
    # Direct-space rotation R acts on reciprocal crystal coordinates as R^-T; over a group the set
    # {R^-T} equals {R^T}.
    signs = (1, -1) if time_reversal else (1,)
    lattice_ops = [sign * r.T for r in bravais for sign in signs]
    crystal_ops = [sign * r.T for r in crystal for sign in signs]
    closure = {tuple(int(v) for v in (op @ k) % denom) for k in points for op in lattice_ops}
    seen: set[tuple[int, ...]] = set()
    orbits = 0
    for k in closure:
        if k in seen:
            continue
        orbits += 1
        vec = np.array(k)
        seen.update(tuple(int(v) for v in (op @ vec) % denom) for op in crystal_ops)
    return orbits


class QELayoutSpec(BaseModel):
    """How a ``dft`` pool sizes each ``pw.x`` run (``resources.pools.dft.qe_layout``).

    ``memory_gb_per_kpoint`` maps a cell size (atoms) to the device memory one k-point needs on
    one device. The largest entry at or below the structure's atom count applies; a structure
    smaller than every entry uses the smallest. Measured values come from pw.x's
    "Estimated max dynamical RAM per process" at one k-point per rank.
    """

    model_config = ConfigDict(extra="forbid")

    max_nodes: int = Field(ge=1, description="Most nodes one pw.x run may use.")
    memory_gb_per_kpoint: dict[int, float] = Field(min_length=1)
    memory_margin: float = Field(
        0.9, gt=0, le=1, description="Fraction of device memory a k-point may use."
    )
    device_memory_gb: float | None = Field(
        None, gt=0, description="Device memory; defaults to the node geometry's."
    )
    seconds_per_unit_iteration: dict[int, float] = Field(
        default_factory=dict,
        description=(
            "Cell size (atoms) -> measured SCF seconds per iteration for one pool unit on one "
            "pool (iteration time / pool units per pool)."
        ),
    )
    target_seconds_per_iteration: float | None = Field(
        None,
        gt=0,
        description=(
            "Use the fewest nodes whose estimated SCF iteration takes at most this long. "
            "Unset (or no timing for the cell): the fewest nodes that fit memory."
        ),
    )

    host_memory_gb: float | None = Field(
        None, gt=0, description="Host RAM per node; needed with the host tables."
    )
    host_wfc_gb_per_kpoint: dict[int, float] = Field(
        default_factory=dict,
        description=(
            "Cell size (atoms) -> one k-point's wavefunctions (pw.x 'Dynamical RAM for wfc' x "
            "ranks per pool, GB). Every rank keeps its pool's k-points in a host buffer."
        ),
    )
    host_base_gb_per_rank: dict[int, float] = Field(
        default_factory=dict,
        description="Cell size (atoms) -> peak rank RSS minus its wavefunction buffer (GB).",
    )

    @model_validator(mode="after")
    def _positive(self) -> QELayoutSpec:
        if (self.host_wfc_gb_per_kpoint or self.host_base_gb_per_rank) and (
            self.host_memory_gb is None
            or not self.host_wfc_gb_per_kpoint
            or not self.host_base_gb_per_rank
        ):
            raise ValueError(
                "qe_layout host RAM needs host_memory_gb, host_wfc_gb_per_kpoint and "
                "host_base_gb_per_rank together"
            )
        for name in (
            "memory_gb_per_kpoint",
            "seconds_per_unit_iteration",
            "host_wfc_gb_per_kpoint",
            "host_base_gb_per_rank",
        ):
            bad = {k: v for k, v in getattr(self, name).items() if k < 1 or v <= 0}
            if bad:
                raise ValueError(f"qe_layout.{name} entries must be positive: {bad}")
        if self.target_seconds_per_iteration is not None and not self.seconds_per_unit_iteration:
            raise ValueError(
                "qe_layout.target_seconds_per_iteration needs seconds_per_unit_iteration"
            )
        return self

    @staticmethod
    def _nearest_below(table: dict[int, float], n_atoms: int) -> float | None:
        if not table:
            return None
        sizes = sorted(table)
        below = [size for size in sizes if size <= n_atoms]
        return table[below[-1] if below else sizes[0]]

    def memory_for(self, n_atoms: int) -> float:
        value = self._nearest_below(self.memory_gb_per_kpoint, n_atoms)
        assert value is not None  # memory_gb_per_kpoint has min_length=1
        return value

    def seconds_for(self, n_atoms: int) -> float | None:
        """Seconds per iteration per pool unit for this cell size, or ``None`` when untimed.

        Only exact cell sizes are used: an iteration's cost grows faster than its atom count.
        """
        return self.seconds_per_unit_iteration.get(n_atoms)

    def host_gb_per_rank(
        self, n_atoms: int, kpoints_per_pool: int, devices_per_pool: int
    ) -> float | None:
        """Peak host RSS of one rank, or ``None`` when host RAM is not modelled."""
        wfc = self._nearest_below(self.host_wfc_gb_per_kpoint, n_atoms)
        base = self._nearest_below(self.host_base_gb_per_rank, n_atoms)
        if wfc is None or base is None:
            return None
        # The buffer holds every k-point of the pool plus one working copy (pw.x "w. buffer").
        return base + wfc / devices_per_pool * (kpoints_per_pool + 1)


@dataclass(frozen=True)
class QELayout:
    """Nodes, ranks and pools for one pw.x run, with what they were chosen from."""

    nodes: int
    ranks_per_node: int
    npool: int
    devices_per_pool: int
    kpoints: int
    pool_units: int
    memory_gb_per_kpoint: float
    reason: str

    def as_record(self) -> dict:
        return asdict(self)


# pw.x's buffer record length (nwordwfc = nbnd x npwx) is a default INTEGER; past this it
# turns negative and open_buffer stops with "cannot open unit".
MAX_RECORD_WORDS = 2**31 - 1
# npwx is the largest k-point's plane waves on the busiest rank; the sphere estimate is ~2% low.
RECORD_MARGIN = 1.10


def _divisors(n: int) -> list[int]:
    return sorted({d for i in range(1, math.isqrt(n) + 1) if n % i == 0 for d in (i, n // i)})


def choose(
    count: KPointCount,
    *,
    n_atoms: int,
    spec: QELayoutSpec,
    devices_per_node: int,
    device_memory_gb: float,
) -> QELayout:
    """The fewest nodes that fit device memory and, when timed, meet the iteration target.

    A pool needs ``devices_per_pool`` devices so that one k-point fits (its memory split over
    the pool's ranks). ``npool`` is a divisor of the pool units, so every pool gets the same
    number of k-points. More nodes cost node-hours (pools do not scale perfectly), so the
    smallest layout is used: the fewest nodes whose estimated iteration time (units per pool x
    ``seconds_per_unit_iteration``) is within ``target_seconds_per_iteration``, or, without a
    target, the fewest nodes that fit memory. ``max_nodes`` caps it; when even ``max_nodes``
    misses the target, the fastest layout within ``max_nodes`` is used and the reason says so.
    """
    if devices_per_node < 1:
        raise LayoutError("a size-aware QE layout needs devices on the node (GPU builds)")
    memory = spec.memory_for(n_atoms)
    usable = device_memory_gb * spec.memory_margin
    min_width = max(1, math.ceil(memory / usable))
    record_width = 1
    if count.wavefunction_words is not None:
        record_width = math.ceil(count.wavefunction_words * RECORD_MARGIN / MAX_RECORD_WORDS)
        min_width = max(min_width, record_width)
    max_devices = spec.max_nodes * devices_per_node
    if min_width > max_devices:
        raise LayoutError(
            f"one k-point of a {n_atoms}-atom cell needs ~{memory:g} GB, {min_width} "
            f"device(s) of {device_memory_gb:g} GB; max_nodes={spec.max_nodes} gives "
            f"{max_devices}"
        )
    units = count.pool_units
    candidates = []
    for npool in _divisors(units):
        # A pool may be wider than memory needs when that lets its ranks split evenly.
        for width in range(min_width, max_devices // npool + 1):
            devices = npool * width
            host = spec.host_gb_per_rank(n_atoms, units // npool, width)
            ranks_cap = devices_per_node
            if host is not None:
                ranks_cap = min(ranks_cap, int(spec.host_memory_gb * spec.memory_margin // host))
                if ranks_cap < 1:
                    continue
            # The launcher starts the same ranks on every node, so they must split evenly.
            nodes = next(
                (
                    n
                    for n in range(math.ceil(devices / ranks_cap), spec.max_nodes + 1)
                    if devices % n == 0
                ),
                None,
            )
            if nodes is not None:
                candidates.append((npool, width, devices, nodes))
    if not candidates:
        raise LayoutError(
            f"no pool count divides {units} pool unit(s) into pools of >= {min_width} "
            f"device(s) within max_nodes={spec.max_nodes} and host RAM"
        )
    seconds = spec.seconds_for(n_atoms)
    target = spec.target_seconds_per_iteration
    if target is not None and seconds is None:
        raise LayoutError(
            f"no seconds_per_unit_iteration for {n_atoms}-atom cells (timed: "
            f"{sorted(spec.seconds_per_unit_iteration)}); time one SCF iteration of this size first"
        )

    def estimate(c: tuple[int, int, int, int]) -> float | None:
        return None if seconds is None else seconds * units / c[0]

    # Fewest nodes, then the most pools (fewer k-points each), then the narrowest pools.
    ordered = sorted(candidates, key=lambda c: (c[3], -c[0], c[1]))
    if target is not None and seconds is not None:
        meeting = [c for c in ordered if estimate(c) <= target]
        if meeting:
            chosen = meeting[0]
            why = f"fewest nodes with ~{estimate(chosen):.0f} s/iteration <= {target:g} s"
        else:
            chosen = min(ordered, key=lambda c: (estimate(c), c[3], c[1]))
            why = (
                f"no layout within max_nodes={spec.max_nodes} meets {target:g} s/iteration; "
                f"fastest is ~{estimate(chosen):.0f} s"
            )
    else:
        chosen = ordered[0]
        why = "fewest nodes that fit memory"
    npool, devices_per_pool, devices, nodes = chosen
    ranks_per_node = devices // nodes
    host = spec.host_gb_per_rank(n_atoms, units // npool, devices_per_pool)
    if host is not None:
        why += f"; ~{host:.0f} GB host RAM per rank"
    reason = (
        f"{count.irreducible} irreducible k-point(s) x {count.spin_channels} spin = {units} "
        f"pool unit(s); ~{memory:g} GB per k-point"
        + (f", 32-bit wavefunction record -> >= {record_width} rank(s)" if record_width > 1 else "")
        + f" -> >= {min_width} device(s) per pool; "
        f"{devices_per_pool} used; "
        f"npool={npool} on {nodes} node(s): {why}"
    )
    return QELayout(
        nodes=nodes,
        ranks_per_node=ranks_per_node,
        npool=npool,
        devices_per_pool=devices_per_pool,
        kpoints=count.irreducible,
        pool_units=units,
        memory_gb_per_kpoint=memory,
        reason=reason,
    )


def kpoints_of_input(text: str) -> KPointCount:
    """Count the k-points of a ``pw.in``: its mesh, site labels, spin and symmetry switches."""
    import io
    import re

    from ase.io import read

    mesh_match = re.search(r"K_POINTS\s*\{?\s*automatic\s*\}?\s*\n\s*([-\d\s]+)", text, re.I)
    if mesh_match is None:
        raise ValueError("pw.in has no K_POINTS automatic mesh; a size-aware layout needs one")
    numbers = [int(x) for x in mesh_match.group(1).split()[:6]]
    mesh, shift = numbers[:3], (numbers[3:6] or [0, 0, 0])

    from ase.io.espresso import read_fortran_namelist

    namelists, _ = read_fortran_namelist(io.StringIO(text))
    system = namelists.get("system", {})

    def flag(name: str) -> bool:
        return bool(system.get(name, False))

    if flag("noncolin") or flag("lspinorb"):
        raise ValueError("a size-aware layout supports collinear runs only (noncolin is set)")
    if flag("force_symmorphic"):
        # pw.x then drops the operations with fractional translations; not counted here.
        raise ValueError("a size-aware layout does not count k-points with force_symmorphic set")
    if flag("nosym_evc"):
        # pw.x then uses the full mesh plus lattice-rotated points; not counted here.
        raise ValueError("a size-aware layout does not count k-points with nosym_evc set")
    control = namelists.get("control", {})
    berry = [name for name in ("lberry", "lelfield", "lorbm") if control.get(name, False)]
    if berry:
        # pw.x (setup.f90) stops these with npool > 1 and builds its own k-point strings.
        raise ValueError(f"a size-aware layout does not support {', '.join(berry)} (no pools)")
    atoms = read(io.StringIO(text), format="espresso-in")
    block = re.split(r"ATOMIC_POSITIONS[^\n]*\n", text, maxsplit=1, flags=re.I)[1]
    labels = [line.split()[0] for line in block.strip().splitlines()[: len(atoms)]]
    count = irreducible_kpoints(
        atoms,
        mesh,
        shift,
        labels=labels,
        spin_polarized=int(system.get("nspin", 1)) == 2,
        use_symmetry=not flag("nosym"),
        time_reversal=not flag("noinv"),
    )
    words = _wavefunction_words(text, namelists, atoms, labels)
    if words is None:
        return count
    return KPointCount(
        count.irreducible, count.mesh, count.symmetry_operations, count.spin_channels, words
    )


_BOHR_ANGSTROM = 0.529177210903
# QE set_occupations.f90: the modes for which setup.f90 pads the default bands by 20%.
_METALLIC_OCCUPATIONS = {
    "smearing",
    "tetrahedra",
    "tetrahedra_lin",
    "tetrahedra-lin",
    "tetrahedra_opt",
    "tetrahedra-opt",
}


def _wavefunction_words(text: str, namelists, atoms, labels: list[str]) -> int | None:
    """Plane waves of one k-point x bands, or ``None`` if the bands cannot be counted."""
    import re
    from pathlib import Path

    system = namelists.get("system", {})
    ecutwfc = system.get("ecutwfc")
    if ecutwfc is None:
        return None
    nbnd = system.get("nbnd")
    if nbnd is None:
        species = re.search(r"ATOMIC_SPECIES\s*\n(.*?)(?:\n\s*\n|\n[A-Z_]{4,})", text, re.S)
        pseudo_dir = Path(str(namelists.get("control", {}).get("pseudo_dir", ".")))
        if species is None:
            return None
        valence = {}
        for line in species.group(1).splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            upf = pseudo_dir / parts[2]
            try:
                head = upf.read_text(errors="replace")[:200_000]
            except OSError:
                return None
            z = re.search(r'z_valence\s*=\s*"\s*([-+0-9.eEdD]+)', head) or re.search(
                r"([-+0-9.eEdD]+)\s+Z valence", head
            )
            if z is None:
                return None
            valence[parts[0]] = float(z.group(1).replace("d", "e").replace("D", "e"))
        try:
            nelec = sum(valence[label] for label in labels) - float(system.get("tot_charge", 0.0))
        except KeyError:
            return None
        nelup = neldw = nelec / 2
        magnetization = system.get("tot_magnetization")
        if magnetization is not None and float(magnetization) > -9999:
            nelup = (nelec + float(magnetization)) / 2
            neldw = (nelec - float(magnetization)) / 2
        # QE setup.f90: the larger of nelec/2 and either spin population, +20% with smearing.
        nbnd = max(round(nelec / 2), round(nelup), round(neldw))
        if str(system.get("occupations", "")).lower() in _METALLIC_OCCUPATIONS:
            nbnd = max(round(1.2 * nelec / 2), round(1.2 * nelup), round(1.2 * neldw), nbnd + 4)
    # Plane waves inside |k+G|^2 < ecutwfc (Ry, bohr^-2): V k^3 / (6 pi^2).
    volume = atoms.get_volume() / _BOHR_ANGSTROM**3
    plane_waves = volume * float(ecutwfc) ** 1.5 / (6 * math.pi**2)
    return int(plane_waves * int(nbnd))


__all__ = [
    "KPointCount",
    "LayoutError",
    "QELayout",
    "QELayoutSpec",
    "choose",
    "irreducible_kpoints",
    "kpoints_of_input",
]
