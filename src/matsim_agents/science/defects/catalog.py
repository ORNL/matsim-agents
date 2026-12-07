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

"""Defect catalog: many point-defect and small-cluster families on one BCC supercell.

Every entry is an unrelaxed structure with a stable integer ``atom_id`` array and a record
naming its family, composition and the single-defect references its binding energy is measured
against. Existing generators (dumbbells, tetrahedral/octahedral sites, crowdions, Frenkel pairs,
divacancies, gas complexes, prismatic loops) are reused; the families that had no generator
(vacancy clusters, voids, parallel <111> SIA bundles, substitutional solutes and their
complexes) are built here from site selections on the perfect parent.

Nothing is relaxed, qualified or assigned an energy in this module. Composition, element and
lattice choices come from the spec.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from ase import Atoms
from ase.build import bulk
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from matsim_agents.core.site_moments import set_species_with_moments
from matsim_agents.science.defects.bcc import (
    DUMBBELL_ORIENTATIONS,
    generate_bcc_interstitial,
    generate_crowdion,
    generate_divacancy,
    generate_dumbbell_interstitial,
    generate_frenkel_pair,
)
from matsim_agents.science.defects.gas import (
    GasComplexSpec,
    GasPlacement,
    complex_notation,
    generate_gas_complex,
)
from matsim_agents.science.defects.point_defects import DefectType, geometry_fingerprint
from matsim_agents.science.extended_defects.loops import build_prismatic_loop

# Squared neighbour distances of a BCC lattice in units of (a/2)^2: 1nn, 2nn, ... 6nn.
SHELL_SQUARED = (3, 4, 8, 11, 12, 16)
SHELL_TOLERANCE = 0.03  # relative

FAMILIES = (
    "vacancy",
    "vacancy_cluster",
    "void",
    "sia_dumbbell",
    "sia_site",
    "crowdion",
    "sia_cluster",
    "loop",
    "vi_pair",
    "solute_sub",
    "transmutation_sub",
    "solute_vacancy",
    "solute_sia",
    "solute_pair",
    "solute_cluster",
    "gas_interstitial",
    "gas_vacancy_complex",
    "bubble",
)

# Nearest class the NEB endpoint contract can express; the family stays in the record.
NEB_DEFECT_TYPE: dict[str, DefectType] = {
    "vacancy": "vacancy",
    "vacancy_cluster": "vacancy",
    "void": "vacancy",
    "sia_dumbbell": "interstitial",
    "sia_site": "interstitial",
    "crowdion": "interstitial",
    "sia_cluster": "interstitial",
    "loop": "interstitial",
    "vi_pair": "frenkel_pair",
    "solute_sub": "vacancy",
    "transmutation_sub": "vacancy",
    "solute_vacancy": "vacancy",
    "solute_sia": "interstitial",
    "solute_pair": "vacancy",
    "solute_cluster": "vacancy",
    "gas_interstitial": "interstitial",
    "gas_vacancy_complex": "vacancy",
    "bubble": "vacancy",
}


class CatalogError(ValueError):
    """The spec is inconsistent or a requested defect cannot be built."""


# --------------------------------------------------------------------------- spec #


class _Family(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VacancyClusterSpec(_Family):
    max_size: StrictInt = Field(4, ge=2, le=8)
    max_shell: StrictInt = Field(3, ge=1, le=len(SHELL_SQUARED))
    max_per_size: StrictInt = Field(12, ge=1)


class VoidSpec(_Family):
    sizes: tuple[StrictInt, ...] = (9, 15, 27)


class DumbbellSpec(_Family):
    orientations: tuple[Literal["111", "110", "100"], ...] = ("111", "110", "100")


class SiaSiteSpec(_Family):
    site_types: tuple[Literal["tetrahedral", "octahedral"], ...] = ("tetrahedral", "octahedral")
    crowdion: bool = True


class SiaClusterSpec(_Family):
    sizes: tuple[StrictInt, ...] = (2, 3, 4)
    shells: tuple[StrictInt, ...] = (1, 2)
    separation_A: float | None = Field(None, gt=0, allow_inf_nan=False)
    # BCC has no mutually-1nn triangle, so a 3- or 4-bundle cannot have every pair at the
    # requested shell when shell=1. With a fallback shell (the maximum; the smallest shell above
    # the requested one that admits a bundle is used: 2nn suffices for 3, 3nn is needed for 4),
    # all site sets whose pairs are mutually within that shell (and not on one <111> row) are
    # enumerated instead, deduplicated by pair-distance signature.
    # None disables the fallback (the request is only skipped).
    fallback_shell: StrictInt | None = Field(3, ge=2, le=len(SHELL_SQUARED))
    max_per_size: StrictInt = Field(6, ge=1)


class LoopSpec(_Family):
    radii_A: tuple[float, ...] = (4.0,)


class VIPairSpec(_Family):
    anchor_shells: tuple[StrictInt, ...] = (1, 2, 3, 4)
    site_type: Literal["tetrahedral", "octahedral"] = "octahedral"


class SoluteVacancySpec(_Family):
    shells: tuple[StrictInt, ...] = (1, 2, 3)


class SoluteSiaSpec(_Family):
    orientations: tuple[Literal["111", "110", "100"], ...] = ("110", "111")


class SolutePairSpec(_Family):
    shells: tuple[StrictInt, ...] = (1, 2)
    clusters: bool = True


class GasSpec(_Family):
    species: tuple[Literal["He", "H"], ...] = ("He", "H")
    max_vacancies: StrictInt = Field(4, ge=1, le=8)
    counts: tuple[StrictInt, ...] = (1, 2)
    interstitial_sites: tuple[Literal["tetrahedral", "octahedral"], ...] = (
        "tetrahedral",
        "octahedral",
    )


class BubbleSpec(_Family):
    """Gas-filled voids: the ``size`` vacancies nearest the supercell centre hold He or H.

    ``gas_per_vacancy`` ratios give ``round(ratio * size)`` gas atoms spread round-robin over
    the vacancies (at most 14 per cavity, the limit of the cavity placement). Starting
    geometries only: nothing is relaxed and no equilibrium bubble pressure is implied.
    """

    species: tuple[Literal["He", "H"], ...] = ("He", "H")
    sizes: tuple[StrictInt, ...] = (9, 15)
    gas_per_vacancy: tuple[float, ...] = (0.5, 1.0, 2.0)

    @field_validator("gas_per_vacancy")
    @classmethod
    def _ratios(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value or any(not 0 < v <= 14 or v != v for v in value):
            raise ValueError("gas_per_vacancy must hold ratios in (0, 14]")
        return value


class CatalogSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(min_length=1)
    lattice_parameter_A: float = Field(gt=0, allow_inf_nan=False)
    supercell: StrictInt = Field(4, ge=3)
    solutes: tuple[str, ...] = ()
    transmutation: tuple[str, ...] = ()
    vacancy_clusters: VacancyClusterSpec | None = None
    voids: VoidSpec | None = None
    sia_dumbbells: DumbbellSpec | None = None
    sia_sites: SiaSiteSpec | None = None
    sia_clusters: SiaClusterSpec | None = None
    loops: LoopSpec | None = None
    vi_pairs: VIPairSpec | None = None
    solute_vacancy: SoluteVacancySpec | None = None
    solute_sia: SoluteSiaSpec | None = None
    solute_pairs: SolutePairSpec | None = None
    gas: GasSpec | None = None
    bubbles: BubbleSpec | None = None

    @field_validator("solutes", "transmutation")
    @classmethod
    def _distinct(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value) or any(not v.strip() for v in value):
            raise ValueError("element lists must hold distinct nonempty symbols")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> CatalogSpec:
        elements = (*self.solutes, *self.transmutation)
        if len(set(elements)) != len(elements) or self.host in elements:
            raise ValueError("solutes and transmutation products must be distinct from the host")
        needs = {
            "solute_vacancy": self.solute_vacancy,
            "solute_sia": self.solute_sia,
            "solute_pairs": self.solute_pairs,
        }
        for name, value in needs.items():
            if value is not None and not elements:
                raise ValueError(f"{name} needs at least one solute or transmutation element")
        return self


# ------------------------------------------------------------------------- entries #


class CatalogEntry(BaseModel):
    """Identity and provenance of one catalog structure (geometry lives in the extxyz)."""

    model_config = ConfigDict(extra="forbid")

    entry_id: str
    family: str
    label: str
    n_atoms: StrictInt
    composition: dict[str, int]
    neb_defect_type: DefectType
    ref_keys: tuple[str, ...] = ()
    components: tuple[str, ...] = ()
    parameters: dict[str, str | int | float | bool] = Field(default_factory=dict)
    geometry_fingerprint: str
    generator: str
    exploratory: bool = True


@dataclass
class CatalogBuild:
    parent: Atoms
    parent_id: str
    entries: list[tuple[Atoms, CatalogEntry]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        counts = Counter(entry.family for _, entry in self.entries)
        return dict(sorted(counts.items()))


# ------------------------------------------------------------------------ geometry #


def host_parent(spec: CatalogSpec) -> tuple[Atoms, str]:
    """Perfect cubic BCC supercell; ``parent_id`` encodes host, lattice parameter and size."""
    cell = bulk(spec.host, "bcc", a=spec.lattice_parameter_A, cubic=True)
    parent = cell.repeat((spec.supercell,) * 3)
    # ASE seeds moments for magnetic elements; the catalog assigns none (magnetic state is
    # not assessed), so drop them rather than force a moment on every inserted atom.
    parent.arrays.pop("initial_magmoms", None)
    parent_id = f"{spec.host}-bcc-a{spec.lattice_parameter_A:g}-{spec.supercell}x3"
    return parent, parent_id


def shell_distance(shell: int, lattice_parameter: float) -> float:
    if not 1 <= shell <= len(SHELL_SQUARED):
        raise CatalogError(f"shell must be 1..{len(SHELL_SQUARED)}, got {shell}")
    return 0.5 * lattice_parameter * math.sqrt(SHELL_SQUARED[shell - 1])


def _shell_of(distance: float, a: float) -> int | None:
    for k in range(1, len(SHELL_SQUARED) + 1):
        if abs(distance - shell_distance(k, a)) <= SHELL_TOLERANCE * shell_distance(k, a):
            return k
    return None


class _Lattice:
    """Minimum-image site distances of the perfect parent."""

    def __init__(self, parent: Atoms, a: float) -> None:
        self.parent = parent
        self.a = a
        self.distances = parent.get_all_distances(mic=True)
        centre = parent.cell.array.sum(axis=0) / 2
        offsets = parent.positions - centre
        # parent sites sit on the cell origin; the nearest to the cell centre anchors defects
        self.centre = int(np.argmin(np.linalg.norm(offsets, axis=1)))

    def shell_sites(self, site: int, shell: int) -> list[int]:
        target = shell_distance(shell, self.a)
        close = np.abs(self.distances[site] - target) <= SHELL_TOLERANCE * target
        return [int(i) for i in np.flatnonzero(close)]

    def signature(self, sites: Sequence[int]) -> tuple[float, ...]:
        idx = np.asarray(sites)
        sub = self.distances[np.ix_(idx, idx)]
        upper = sub[np.triu_indices(len(sites), 1)]
        return tuple(sorted(round(float(d), 2) for d in upper))

    def pair_shells(self, sites: Sequence[int]) -> str:
        idx = np.asarray(sites)
        sub = self.distances[np.ix_(idx, idx)]
        shells = sorted(
            _shell_of(float(d), self.a) or 99 for d in sub[np.triu_indices(len(sites), 1)]
        )
        return "-".join("far" if s == 99 else f"{s}nn" for s in shells)


def _with_ids(parent: Atoms) -> Atoms:
    atoms = parent.copy()
    atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
    return atoms


def _edit(
    parent: Atoms,
    *,
    remove: Sequence[int] = (),
    substitute: dict[int, str] | None = None,
) -> Atoms:
    """Substitute then remove parent sites; surviving atoms keep their parent ``atom_id``."""
    atoms = _with_ids(parent)
    if substitute:
        # A parent with per-site initial_magmoms is refused: the substituted site would keep the
        # host's moment (core.site_moments).
        symbols = atoms.get_chemical_symbols()
        for site, symbol in substitute.items():
            symbols[site] = symbol
        set_species_with_moments(atoms, symbols)
    for site in sorted(set(remove), reverse=True):
        del atoms[site]
    return atoms


def _entry_id(family: str, parent_id: str, label: str, atoms: Atoms) -> str:
    digest = hashlib.sha256(
        f"{parent_id}|{family}|{label}|{geometry_fingerprint(atoms)}".encode()
    ).hexdigest()[:10]
    return f"{family}-{digest}"


def _entry(
    build: CatalogBuild,
    atoms: Atoms,
    *,
    family: str,
    label: str,
    generator: str,
    ref_keys: Sequence[str] = (),
    components: Sequence[str] = (),
    parameters: dict | None = None,
) -> None:
    if "atom_id" not in atoms.arrays:
        raise CatalogError(f"{label}: structure has no atom_id array")
    if len(set(atoms.get_array("atom_id").tolist())) != len(atoms):
        raise CatalogError(f"{label}: atom_id values are not unique")
    if any(entry.label == label for _, entry in build.entries):
        label = f"{label}#{sum(e.label.startswith(label) for _, e in build.entries) + 1}"
    atoms = atoms.copy()
    entry = CatalogEntry(
        entry_id=_entry_id(family, build.parent_id, label, atoms),
        family=family,
        label=label,
        n_atoms=len(atoms),
        composition=dict(sorted(Counter(atoms.get_chemical_symbols()).items())),
        neb_defect_type=NEB_DEFECT_TYPE[family],
        ref_keys=tuple(ref_keys),
        components=tuple(components),
        parameters={k: v for k, v in (parameters or {}).items()},
        geometry_fingerprint=geometry_fingerprint(atoms),
        generator=generator,
    )
    build.entries.append((atoms, entry))


def _try(build: CatalogBuild, label: str, make) -> None:
    """Record a refused request instead of aborting the whole catalog."""
    try:
        make()
    except (ValueError, IndexError, KeyError) as exc:
        build.skipped.append({"label": label, "reason": str(exc)})


# ---------------------------------------------------------------------- vacancy sets #


def enumerate_vacancy_clusters(
    lattice: _Lattice, max_size: int, max_shell: int, max_per_size: int
) -> dict[int, list[tuple[int, ...]]]:
    """Connected V_n site sets grown from the centre, deduplicated by pair-distance signature."""
    cutoff = shell_distance(max_shell, lattice.a) * (1 + SHELL_TOLERANCE)
    adjacency = (lattice.distances > 1e-6) & (lattice.distances <= cutoff)
    levels: dict[int, list[tuple[int, ...]]] = {1: [(lattice.centre,)]}
    for size in range(2, max_size + 1):
        seen: dict[tuple[float, ...], tuple[int, ...]] = {}
        for sites in levels[size - 1]:
            neighbours = np.flatnonzero(adjacency[list(sites)].any(axis=0))
            for candidate in sorted(int(i) for i in neighbours if i not in sites):
                grown = (*sites, candidate)
                seen.setdefault(lattice.signature(grown), grown)
        ordered = sorted(seen.values(), key=lambda s: (sum(lattice.signature(s)), s))
        levels[size] = ordered[:max_per_size]
    return levels


# ----------------------------------------------------------------------- families #


def _build_vacancies(build: CatalogBuild, spec: CatalogSpec, lat: _Lattice) -> None:
    cfg = spec.vacancy_clusters
    max_size = cfg.max_size if cfg else 1
    levels = enumerate_vacancy_clusters(
        lat, max_size, cfg.max_shell if cfg else 1, cfg.max_per_size if cfg else 1
    )
    _entry(
        build,
        _edit(build.parent, remove=levels[1][0]),
        family="vacancy",
        label="V1",
        generator="catalog._edit",
        ref_keys=("V",),
        parameters={"site": lat.centre},
    )
    if cfg is None:
        return
    for size in range(2, cfg.max_size + 1):
        for sites in levels[size]:
            label = f"V{size}_{lat.pair_shells(sites)}"

            def make(sites=sites, size=size, label=label):
                if size == 2:
                    shell = _shell_of(float(lat.distances[sites[0], sites[1]]), lat.a)
                    atoms, config = generate_divacancy(
                        build.parent, build.parent_id, sites[0], partner=sites[1]
                    )
                    generator, extra = "generate_divacancy", {"generator_config": config.config_id}
                    extra["pair_shell"] = shell or 0
                else:
                    atoms, generator, extra = _edit(build.parent, remove=sites), "catalog._edit", {}
                _entry(
                    build,
                    atoms,
                    family="vacancy_cluster",
                    label=label,
                    generator=generator,
                    components=("V",) * size,
                    parameters={"sites": ",".join(map(str, sites)), "n_vacancies": size, **extra},
                )

            _try(build, label, make)


def _build_voids(build: CatalogBuild, spec: CatalogSpec, lat: _Lattice) -> None:
    for size in spec.voids.sizes if spec.voids else ():
        if not 2 <= size < len(build.parent) // 4:
            build.skipped.append({"label": f"void{size}", "reason": "size outside 2..N/4"})
            continue
        order = np.lexsort((np.arange(len(build.parent)), lat.distances[lat.centre]))
        sites = tuple(int(i) for i in order[:size])
        _entry(
            build,
            _edit(build.parent, remove=sites),
            family="void",
            label=f"void{size}",
            generator="catalog._edit",
            components=("V",) * size,
            parameters={"n_vacancies": size, "sites": ",".join(map(str, sites))},
        )


def _build_sia(build: CatalogBuild, spec: CatalogSpec, lat: _Lattice) -> None:
    a, host, pid = spec.lattice_parameter_A, spec.host, build.parent_id
    for orientation in spec.sia_dumbbells.orientations if spec.sia_dumbbells else ():

        def make_db(orientation=orientation):
            atoms, config = generate_dumbbell_interstitial(
                build.parent, pid, lat.centre, host, orientation, a
            )
            _entry(
                build,
                atoms,
                family="sia_dumbbell",
                label=f"I_{orientation}",
                generator="generate_dumbbell_interstitial",
                ref_keys=(f"I_{orientation}", "I"),
                parameters={"orientation": orientation, "generator_config": config.config_id},
            )

        _try(build, f"I_{orientation}", make_db)
    if spec.sia_sites:
        for site_type in spec.sia_sites.site_types:

            def make_site(site_type=site_type):
                atoms, config = generate_bcc_interstitial(
                    build.parent, pid, lat.centre, host, site_type, a
                )
                _entry(
                    build,
                    atoms,
                    family="sia_site",
                    label=f"I_{site_type[:5]}",
                    generator="generate_bcc_interstitial",
                    ref_keys=(f"I_{site_type[:5]}", "I"),
                    parameters={"site_type": site_type, "generator_config": config.config_id},
                )

            _try(build, f"I_{site_type}", make_site)
        if spec.sia_sites.crowdion:

            def make_crowdion():
                atoms, config = generate_crowdion(build.parent, pid, lat.centre, host, a)
                _entry(
                    build,
                    atoms,
                    family="crowdion",
                    label="crowdion_111",
                    generator="generate_crowdion",
                    ref_keys=("I_crowdion", "I"),
                    parameters={"generator_config": config.config_id},
                )

            _try(build, "crowdion_111", make_crowdion)


def _split_dumbbell(atoms: Atoms, site: int, axis: np.ndarray, separation: float, symbol: str):
    """Replace the atom at ``site`` by two atoms ``separation`` apart along ``axis``."""
    centre = atoms.positions[site].copy()
    ids = atoms.get_array("atom_id")
    new_id = int(ids.max()) + 1
    atoms.positions[site] = centre - 0.5 * separation * axis
    atoms.extend(Atoms(symbol, positions=[centre + 0.5 * separation * axis]))
    atoms.set_array("atom_id", np.append(ids, new_id).astype(np.int64))


def _build_sia_clusters(build: CatalogBuild, spec: CatalogSpec, lat: _Lattice) -> None:
    cfg = spec.sia_clusters
    if cfg is None:
        return
    axis = np.ones(3) / math.sqrt(3.0)
    separation = cfg.separation_A or 0.5 * spec.lattice_parameter_A
    for shell in cfg.shells:
        cutoff = shell_distance(shell, lat.a) * (1 + SHELL_TOLERANCE)
        for size in cfg.sizes:
            chosen = [lat.centre]
            candidates = np.argsort(lat.distances[lat.centre], kind="stable")
            for site in (int(i) for i in candidates):
                if len(chosen) == size:
                    break
                if site in chosen or lat.distances[lat.centre, site] > cutoff * 1.5:
                    continue
                vector = lat.parent.positions[site] - lat.parent.positions[chosen[0]]
                vector -= np.round(vector @ np.linalg.inv(lat.parent.cell.array)) @ (
                    lat.parent.cell.array
                )
                if np.linalg.norm(np.cross(vector, axis)) < 1e-6:
                    continue  # same <111> row: not a parallel bundle
                if all(lat.distances[site, c] <= cutoff for c in chosen):
                    chosen.append(site)
            label = f"I{size}_111_{shell}nn"
            if len(chosen) < size:
                if cfg.fallback_shell is not None and cfg.fallback_shell > shell:
                    _build_mutual_bundles(build, spec, lat, size, shell, label)
                else:
                    build.skipped.append({"label": label, "reason": "no compact bundle found"})
                continue
            atoms = _with_ids(build.parent)
            for site in chosen:
                _split_dumbbell(atoms, site, axis, separation, spec.host)
            _entry(
                build,
                atoms,
                family="sia_cluster",
                label=label,
                generator="catalog._split_dumbbell",
                components=("I",) * size,
                parameters={
                    "n_sia": size,
                    "shell": shell,
                    "rule": "greedy_mutual_within_shell",
                    "sites": ",".join(map(str, chosen)),
                    "separation_A": separation,
                },
            )


def _build_mutual_bundles(
    build: CatalogBuild, spec: CatalogSpec, lat: _Lattice, size: int, shell: int, label: str
) -> None:
    """Rule ``mutual_within_fallback_shell``, trying fallback shells in increasing order.

    Per shell: all parallel <111> bundles of ``size`` dumbbells
    containing the centre site whose every pair lies within ``fallback_shell`` (and not on one
    <111> row), one per distinct pair-distance signature."""
    cfg = spec.sia_clusters
    for fallback in range(shell + 1, cfg.fallback_shell + 1):
        if _mutual_bundles(build, spec, lat, size, shell, fallback):
            return
    build.skipped.append(
        {"label": label, "reason": f"no bundle mutually within {cfg.fallback_shell}nn found"}
    )


def _mutual_bundles(
    build: CatalogBuild, spec: CatalogSpec, lat: _Lattice, size: int, shell: int, fallback: int
) -> bool:
    from itertools import combinations

    cfg = spec.sia_clusters
    cutoff = shell_distance(fallback, lat.a) * (1 + SHELL_TOLERANCE)
    axis = np.ones(3) / math.sqrt(3.0)
    separation = cfg.separation_A or 0.5 * spec.lattice_parameter_A
    inverse = np.linalg.inv(lat.parent.cell.array)

    def same_row(i: int, j: int) -> bool:
        vector = lat.parent.positions[j] - lat.parent.positions[i]
        vector -= np.round(vector @ inverse) @ lat.parent.cell.array
        return bool(np.linalg.norm(np.cross(vector, axis)) < 1e-6)

    near = [
        int(i)
        for i in np.flatnonzero(
            (lat.distances[lat.centre] > 1e-6) & (lat.distances[lat.centre] <= cutoff)
        )
        if not same_row(lat.centre, int(i))
    ]
    seen: dict[tuple[float, ...], tuple[int, ...]] = {}
    for rest in combinations(near, size - 1):
        sites = (lat.centre, *rest)
        if all(
            lat.distances[a, b] <= cutoff and not same_row(a, b) for a, b in combinations(sites, 2)
        ):
            seen.setdefault(lat.signature(sites), sites)
    ordered = sorted(seen.values(), key=lambda t: (sum(lat.signature(t)), t))[: cfg.max_per_size]
    existing = {
        (
            e.parameters.get("n_sia"),
            lat.signature([int(x) for x in str(e.parameters["sites"]).split(",")]),
        )
        for _, e in build.entries
        if e.family == "sia_cluster" and "sites" in e.parameters
    }
    kept = 0
    for sites in ordered:
        if (size, lat.signature(sites)) in existing:
            continue
        kept += 1
        atoms = _with_ids(build.parent)
        for site in sites:
            _split_dumbbell(atoms, site, axis, separation, spec.host)
        _entry(
            build,
            atoms,
            family="sia_cluster",
            label=f"I{size}_111_mutual{fallback}nn_{lat.pair_shells(sites)}",
            generator="catalog._split_dumbbell",
            components=("I",) * size,
            parameters={
                "n_sia": size,
                "shell": shell,
                "rule": "mutual_within_fallback_shell",
                "fallback_shell": fallback,
                "pair_shells": lat.pair_shells(sites),
                "sites": ",".join(map(str, sites)),
                "separation_A": separation,
            },
        )
    return bool(ordered)


def _build_loops(build: CatalogBuild, spec: CatalogSpec) -> None:
    if spec.loops is None:
        return
    burgers = 0.5 * spec.lattice_parameter_A * np.ones(3)
    for radius in spec.loops.radii_A:
        label = f"loop_I_111_r{radius:g}"

        def make(radius=radius, label=label):
            loop = build_prismatic_loop(build.parent, burgers, radius, "interstitial")
            atoms = loop.atoms.copy()
            atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
            _entry(
                build,
                atoms,
                family="loop",
                label=label,
                generator="build_prismatic_loop",
                components=("I",) * loop.n_defects,
                parameters={"radius_A": radius, "n_sia": loop.n_defects},
            )

        _try(build, label, make)


def _build_vi_pairs(build: CatalogBuild, spec: CatalogSpec, lat: _Lattice) -> None:
    cfg = spec.vi_pairs
    if cfg is None:
        return
    for shell in cfg.anchor_shells:
        label = f"VI_{shell}nn_{cfg.site_type[:5]}"

        def make(shell=shell, label=label):
            anchors = lat.shell_sites(lat.centre, shell)
            if not anchors:
                raise ValueError(f"no {shell}nn anchor")
            atoms, config = generate_frenkel_pair(
                build.parent,
                build.parent_id,
                lat.centre,
                anchors[0],
                spec.lattice_parameter_A,
                site_type=cfg.site_type,
            )
            _entry(
                build,
                atoms,
                family="vi_pair",
                label=label,
                generator="generate_frenkel_pair",
                components=("V", "I"),
                parameters={
                    "anchor_shell": shell,
                    "site_type": cfg.site_type,
                    "generator_config": config.config_id,
                },
            )

        _try(build, label, make)


def _build_solutes(build: CatalogBuild, spec: CatalogSpec, lat: _Lattice) -> None:
    tagged = [(x, "solute_sub") for x in spec.solutes] + [
        (x, "transmutation_sub") for x in spec.transmutation
    ]
    elements = [x for x, _ in tagged]
    for element, family in tagged:
        _entry(
            build,
            _edit(build.parent, substitute={lat.centre: element}),
            family=family,
            label=f"{element}_sub",
            generator="catalog._edit",
            ref_keys=(f"{element}_sub",),
            parameters={"element": element, "site": lat.centre},
        )
    if spec.solute_vacancy:
        for element in elements:
            for shell in spec.solute_vacancy.shells:
                label = f"{element}-V_{shell}nn"

                def make(element=element, shell=shell, label=label):
                    partners = lat.shell_sites(lat.centre, shell)
                    if not partners:
                        raise ValueError(f"no {shell}nn site")
                    _entry(
                        build,
                        _edit(
                            build.parent,
                            remove=(partners[0],),
                            substitute={lat.centre: element},
                        ),
                        family="solute_vacancy",
                        label=label,
                        generator="catalog._edit",
                        components=(f"{element}_sub", "V"),
                        parameters={"element": element, "shell": shell},
                    )

                _try(build, label, make)
    if spec.solute_sia:
        for element in elements:
            for orientation in spec.solute_sia.orientations:
                label = f"{element}-{spec.host}_{orientation}"

                def make(element=element, orientation=orientation, label=label):
                    atoms, config = generate_dumbbell_interstitial(
                        build.parent,
                        build.parent_id,
                        lat.centre,
                        element,
                        orientation,
                        spec.lattice_parameter_A,
                    )
                    _entry(
                        build,
                        atoms,
                        family="solute_sia",
                        label=label,
                        generator="generate_dumbbell_interstitial",
                        components=(f"{element}_sub", "I"),
                        parameters={
                            "element": element,
                            "orientation": orientation,
                            "generator_config": config.config_id,
                        },
                    )

                _try(build, label, make)
    if spec.solute_pairs:
        for i, first in enumerate(elements):
            for second in elements[i:]:
                for shell in spec.solute_pairs.shells:
                    label = f"{first}-{second}_{shell}nn"

                    def make(first=first, second=second, shell=shell, label=label):
                        partners = lat.shell_sites(lat.centre, shell)
                        if not partners:
                            raise ValueError(f"no {shell}nn site")
                        _entry(
                            build,
                            _edit(
                                build.parent,
                                substitute={lat.centre: first, partners[0]: second},
                            ),
                            family="solute_pair",
                            label=label,
                            generator="catalog._edit",
                            components=(f"{first}_sub", f"{second}_sub"),
                            parameters={"elements": f"{first},{second}", "shell": shell},
                        )

                    _try(build, label, make)
        if spec.solute_pairs.clusters:
            for element in elements:
                label = f"{element}3_chain"

                def make(element=element, label=label):
                    first = lat.shell_sites(lat.centre, 1)
                    # BCC has no 1nn triangle: take the compact chain 1nn + 1nn (2nn from centre)
                    second = next(
                        (
                            s
                            for s in lat.shell_sites(first[0], 1)
                            if _shell_of(float(lat.distances[lat.centre, s]), lat.a) == 2
                        ),
                        None,
                    )
                    if second is None:
                        raise ValueError("no compact triple found")
                    sites = (lat.centre, first[0], second)
                    _entry(
                        build,
                        _edit(build.parent, substitute=dict.fromkeys(sites, element)),
                        family="solute_cluster",
                        label=label,
                        generator="catalog._edit",
                        components=(f"{element}_sub",) * 3,
                        parameters={"element": element, "sites": ",".join(map(str, sites))},
                    )

                _try(build, label, make)


def _build_gas(build: CatalogBuild, spec: CatalogSpec, lat: _Lattice) -> None:
    cfg = spec.gas
    if cfg is None:
        return
    a = spec.lattice_parameter_A
    for gas in cfg.species:
        for site_type in cfg.interstitial_sites:
            label = f"{gas}_{site_type[:5]}"

            def make_int(gas=gas, site_type=site_type, label=label):
                gas_spec = GasComplexSpec(
                    gas=(GasPlacement(species=gas, placement=site_type, anchor_site=lat.centre),),
                    lattice_parameter=a,
                )
                atoms, config = generate_gas_complex(build.parent, build.parent_id, gas_spec)
                _entry(
                    build,
                    atoms,
                    family="gas_interstitial",
                    label=label,
                    generator="generate_gas_complex",
                    ref_keys=(f"{gas}_{site_type[:5]}", f"{gas}_int"),
                    parameters={
                        "species": gas,
                        "site_type": site_type,
                        "notation": config.notation,
                    },
                )

            _try(build, label, make_int)
    levels = enumerate_vacancy_clusters(lat, cfg.max_vacancies, 2, 1)
    for n_vac in range(1, cfg.max_vacancies + 1):
        sites = levels[n_vac][0]
        for gas in cfg.species:
            for count in cfg.counts:
                n_he, n_h = (count, 0) if gas == "He" else (0, count)
                label = complex_notation(n_vac, n_he, n_h)

                def make_cx(sites=sites, gas=gas, count=count, label=label, n_vac=n_vac):
                    placements = tuple(
                        GasPlacement(
                            species=gas, placement="vacancy", anchor_site=sites[i % len(sites)]
                        )
                        for i in range(count)
                    )
                    gas_spec = GasComplexSpec(
                        vacancy_sites=tuple(sites), gas=placements, lattice_parameter=a
                    )
                    atoms, config = generate_gas_complex(build.parent, build.parent_id, gas_spec)
                    _entry(
                        build,
                        atoms,
                        family="gas_vacancy_complex",
                        label=label,
                        generator="generate_gas_complex",
                        components=("V",) * n_vac + (f"{gas}_int",) * count,
                        parameters={
                            "species": gas,
                            "n_vacancies": n_vac,
                            "n_gas": count,
                            "notation": config.notation,
                        },
                    )

                _try(build, label, make_cx)


def _build_bubbles(build: CatalogBuild, spec: CatalogSpec, lat: _Lattice) -> None:
    cfg = spec.bubbles
    if cfg is None:
        return
    a = spec.lattice_parameter_A
    order = np.lexsort((np.arange(len(build.parent)), lat.distances[lat.centre]))
    for size in cfg.sizes:
        if not 2 <= size < len(build.parent) // 4:
            build.skipped.append({"label": f"bubble_v{size}", "reason": "size outside 2..N/4"})
            continue
        sites = tuple(int(i) for i in order[:size])
        for gas in cfg.species:
            counts = sorted({max(1, round(r * size)) for r in cfg.gas_per_vacancy})
            for count in counts:
                label = f"bubble_V{size}_{gas}{count}"

                def make(sites=sites, gas=gas, count=count, label=label, size=size):
                    if count > 14 * size:
                        raise ValueError(
                            f"{count} {gas} atoms exceed 14 per cavity in {size} cavities"
                        )
                    placements = tuple(
                        GasPlacement(species=gas, placement="vacancy", anchor_site=sites[i % size])
                        for i in range(count)
                    )
                    gas_spec = GasComplexSpec(
                        vacancy_sites=sites, gas=placements, lattice_parameter=a
                    )
                    atoms, config = generate_gas_complex(build.parent, build.parent_id, gas_spec)
                    _entry(
                        build,
                        atoms,
                        family="bubble",
                        label=label,
                        generator="generate_gas_complex",
                        components=("V",) * size + (f"{gas}_int",) * count,
                        parameters={
                            "species": gas,
                            "n_vacancies": size,
                            "n_gas": count,
                            "gas_per_vacancy": round(count / size, 4),
                            "sites": ",".join(map(str, sites)),
                            "notation": config.notation,
                        },
                    )

                _try(build, label, make)


# ------------------------------------------------------------------------ driver #


def build_catalog(spec: CatalogSpec) -> CatalogBuild:
    """Build every requested family; refused requests are listed in ``skipped``."""
    parent, parent_id = host_parent(spec)
    lattice = _Lattice(parent, spec.lattice_parameter_A)
    build = CatalogBuild(parent=parent, parent_id=parent_id)
    _build_vacancies(build, spec, lattice)
    _build_voids(build, spec, lattice)
    _build_sia(build, spec, lattice)
    _build_sia_clusters(build, spec, lattice)
    _build_loops(build, spec)
    _build_vi_pairs(build, spec, lattice)
    _build_solutes(build, spec, lattice)
    _build_gas(build, spec, lattice)
    _build_bubbles(build, spec, lattice)
    return build


__all__ = [
    "DUMBBELL_ORIENTATIONS",
    "FAMILIES",
    "NEB_DEFECT_TYPE",
    "CatalogBuild",
    "CatalogEntry",
    "CatalogError",
    "CatalogSpec",
    "build_catalog",
    "enumerate_vacancy_clusters",
    "host_parent",
    "shell_distance",
]
