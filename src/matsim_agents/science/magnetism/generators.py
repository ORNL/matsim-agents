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

"""Generators of collinear magnetic initializations keyed by stable ``atom_id``.

Sublattices are never inferred from ASE atom order. For BCC they are derived from geometry
(cube corners versus body centres) or supplied by the user as ``atom_id -> label``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from matsim_agents.core.seeding import numpy_rng
from matsim_agents.science.magnetism.config import MagneticConfiguration, MagneticMode

Sublattices = Mapping[int, str]


def _atom_ids(atoms: Atoms) -> list[int]:
    if "atom_id" not in atoms.arrays:
        raise ValueError("structure has no atom_id array; stable identities are required")
    ids = [int(i) for i in atoms.get_array("atom_id")]
    if len(set(ids)) != len(ids):
        raise ValueError("atom_id values must be unique")
    return ids


def _label_groups(
    species: Sequence[str], subs: Sequence[str], moments: Sequence[float]
) -> list[str]:
    """Group label per atom; atoms in one group share species and initial moment."""
    by_base: dict[str, list[float]] = {}
    for sym, sub, moment in zip(species, subs, moments, strict=True):
        values = by_base.setdefault(f"{sym}_{sub}", [])
        if moment not in values:
            values.append(moment)
    ranks = {base: sorted(values) for base, values in by_base.items()}
    labels = []
    for sym, sub, moment in zip(species, subs, moments, strict=True):
        base = f"{sym}_{sub}"
        labels.append(base if len(ranks[base]) == 1 else f"{base}_{ranks[base].index(moment)}")
    return labels


def _build(
    atoms: Atoms,
    structure_id: str,
    mode: MagneticMode,
    moments_by_id: Mapping[int, float],
    subs_by_id: Mapping[int, str],
    *,
    method: str,
    seed: int | None = None,
    assumptions: Sequence[str] = (),
    config_id: str | None = None,
) -> MagneticConfiguration:
    ids = _atom_ids(atoms)
    symbols = atoms.get_chemical_symbols()
    moments = [float(moments_by_id.get(i, 0.0)) for i in ids]
    subs = [subs_by_id.get(i, "all") for i in ids]
    cfg = MagneticConfiguration(
        structure_id=structure_id,
        config_id=config_id or f"{structure_id}-{mode}",
        mode=mode,
        atom_ids=tuple(ids),
        species=tuple(symbols),
        group_labels=tuple(_label_groups(symbols, subs, moments)),
        spin_polarized=mode != "nonmagnetic",
        initial_moments_muB=tuple(moments),
        generation_method=method,
        seed=seed,
        assumptions=tuple(assumptions),
    )
    if config_id is None:
        short = cfg.fingerprint()[:10]
        cfg = cfg.model_copy(update={"config_id": f"{structure_id}-{mode}-{short}"})
    return cfg


def nonmagnetic(atoms: Atoms, structure_id: str) -> MagneticConfiguration:
    return _build(
        atoms,
        structure_id,
        "nonmagnetic",
        {},
        {},
        method="nonmagnetic",
        assumptions=("spin-unpolarized reference",),
    )


def ferromagnetic(
    atoms: Atoms,
    structure_id: str,
    magnitudes: Mapping[str, float],
    *,
    other_moments: Mapping[str, float] | None = None,
) -> MagneticConfiguration:
    """Parallel moments on the selected species; others get zero or ``other_moments``."""
    if not magnitudes or any(v <= 0 for v in magnitudes.values()):
        raise ValueError("ferromagnetic magnitudes must be positive and non-empty")
    symbols = atoms.get_chemical_symbols()
    extra = dict(other_moments or {})
    moments = {
        i: float(magnitudes[s]) if s in magnitudes else float(extra.get(s, 0.0))
        for i, s in zip(_atom_ids(atoms), symbols, strict=True)
    }
    return _build(
        atoms, structure_id, "ferromagnetic", moments, {}, method="ferromagnetic_parallel"
    )


def bcc_two_sublattices(atoms: Atoms, lattice_parameter: float) -> dict[int, str]:
    """Corner ('A') versus body-centre ('B') sublattice of a cubic BCC supercell by position."""
    cell = atoms.cell.array
    lengths = np.linalg.norm(cell, axis=1)
    multiples = lengths / lattice_parameter
    unit = cell / lengths[:, None]
    if not np.allclose(unit @ unit.T, np.eye(3), atol=1e-6) or not np.allclose(
        multiples, np.rint(multiples), atol=1e-6
    ):
        raise ValueError("cell is not an orthogonal integer supercell of the cubic BCC cell")
    half = np.rint(2.0 * (atoms.positions @ unit.T) / lattice_parameter).astype(int)
    labels: dict[int, str] = {}
    for atom_id, row in zip(_atom_ids(atoms), half, strict=True):
        parity = set((row % 2).tolist())
        if len(parity) != 1:
            raise ValueError(f"atom_id {atom_id} is not on a BCC site of a={lattice_parameter}")
        labels[atom_id] = "B" if parity == {1} else "A"
    return labels


def bcc_nn_cutoff(lattice_parameter: float) -> float:
    """Distance between the BCC first (sqrt(3)/2 a) and second (a) neighbour shells."""
    return 0.5 * (math.sqrt(3.0) / 2.0 + 1.0) * lattice_parameter


def bipartite_sublattices(atoms: Atoms, nn_cutoff_A: float) -> dict[int, str]:
    """Two-colour the graph of atom pairs closer than ``nn_cutoff_A`` ('A' and 'B').

    Meant for an ideal lattice (a defect-free parent): the pattern is carried to defect cells
    by ``atom_id``. Raises when the graph is not bipartite (e.g. a close-packed lattice) or has
    several components, because the relative sublattice of separate components is undefined.
    """
    ids = _atom_ids(atoms)
    first, second = neighbor_list("ij", atoms, nn_cutoff_A)
    adjacency: list[list[int]] = [[] for _ in ids]
    for a, b in zip(first.tolist(), second.tolist(), strict=True):
        adjacency[a].append(b)
    color = [-1] * len(ids)
    color[0] = 0
    stack = [0]
    while stack:
        k = stack.pop()
        for m in adjacency[k]:
            if color[m] == -1:
                color[m] = 1 - color[k]
                stack.append(m)
            elif color[m] == color[k]:
                raise ValueError(
                    "nearest-neighbour graph is not bipartite; no two-sublattice order"
                )
    if -1 in color:
        raise ValueError("nearest-neighbour graph is disconnected; sublattices are undefined")
    return {atom_id: "AB"[c] for atom_id, c in zip(ids, color, strict=True)}


def _check_sublattices(atoms: Atoms, sublattices: Sublattices) -> None:
    missing = set(_atom_ids(atoms)) - set(sublattices)
    if missing:
        raise ValueError(f"sublattice not given for atom_ids {sorted(missing)[:5]}")


def _signed(
    atoms: Atoms,
    sublattices: Sublattices,
    signs: Mapping[str, int],
    magnitudes: Mapping[str, float],
    overrides: Mapping[str, Mapping[str, float]] | None,
) -> dict[int, float]:
    if set(signs.values()) - {-1, 1}:
        raise ValueError("sublattice signs must be +1 or -1")
    unknown = {sublattices[i] for i in _atom_ids(atoms)} - set(signs)
    if unknown:
        raise ValueError(f"no sign for sublattices {sorted(unknown)}")
    moments = {}
    for atom_id, sym in zip(_atom_ids(atoms), atoms.get_chemical_symbols(), strict=True):
        sub = sublattices[atom_id]
        by_sub = (overrides or {}).get(sub, {})
        magnitude = by_sub.get(sym, magnitudes.get(sym, 0.0))
        if magnitude < 0:
            raise ValueError("magnitudes must be non-negative")
        moments[atom_id] = signs[sub] * float(magnitude)
    return moments


def antiferromagnetic(
    atoms: Atoms,
    structure_id: str,
    sublattices: Sublattices,
    magnitudes: Mapping[str, float],
    *,
    signs: Mapping[str, int] | None = None,
) -> MagneticConfiguration:
    """User-supplied sublattices; the first sublattice (sorted) is +1 and the rest -1."""
    _check_sublattices(atoms, sublattices)
    labels = sorted(set(sublattices.values()))
    if len(labels) != 2 and signs is None:
        raise ValueError("pass explicit signs when there are not exactly two sublattices")
    chosen = dict(signs) if signs else {labels[0]: 1, labels[1]: -1}
    moments = _signed(atoms, sublattices, chosen, magnitudes, None)
    return _build(
        atoms,
        structure_id,
        "antiferromagnetic",
        moments,
        sublattices,
        method="antiferromagnetic_sublattices",
        assumptions=("net moment is not constrained to zero",),
    )


def bcc_afm(
    atoms: Atoms, structure_id: str, lattice_parameter: float, magnitudes: Mapping[str, float]
) -> MagneticConfiguration:
    """Two-sublattice (corner/body-centre) AFM of a cubic BCC supercell."""
    return antiferromagnetic(
        atoms, structure_id, bcc_two_sublattices(atoms, lattice_parameter), magnitudes
    )


def ferrimagnetic(
    atoms: Atoms,
    structure_id: str,
    sublattices: Sublattices,
    magnitudes_by_sublattice: Mapping[str, Mapping[str, float]],
    *,
    signs: Mapping[str, int],
) -> MagneticConfiguration:
    """Antiparallel sublattices with different magnitudes, per sublattice and species."""
    _check_sublattices(atoms, sublattices)
    moments = _signed(atoms, sublattices, signs, {}, magnitudes_by_sublattice)
    return _build(
        atoms,
        structure_id,
        "ferrimagnetic",
        moments,
        sublattices,
        method="ferrimagnetic_sublattices",
    )


def custom_collinear(
    atoms: Atoms,
    structure_id: str,
    moments_by_atom_id: Mapping[int, float],
    *,
    sublattices: Sublattices | None = None,
    config_id: str | None = None,
) -> MagneticConfiguration:
    """Explicit per-atom moments (e.g. environment-dependent moments of one element)."""
    ids = set(_atom_ids(atoms))
    if set(moments_by_atom_id) - ids:
        raise ValueError("moments given for atom_ids not present in the structure")
    return _build(
        atoms,
        structure_id,
        "custom_collinear",
        moments_by_atom_id,
        sublattices or {},
        method="custom_per_atom",
        config_id=config_id,
    )


def seeded_collinear_alternatives(
    atoms: Atoms,
    structure_id: str,
    magnitudes: Mapping[str, float],
    *,
    n: int,
    seed: int,
    up_fraction: float = 0.5,
) -> list[MagneticConfiguration]:
    """Distinct random up/down assignments on magnetic species; no full enumeration.

    Returns fewer than ``n`` when the cell has fewer distinct assignments (``C(sites, up)``);
    drawing stops as soon as they are all found.
    """
    if n < 1 or not 0.0 < up_fraction < 1.0:
        raise ValueError("n must be >= 1 and up_fraction in (0, 1)")
    ids = _atom_ids(atoms)
    symbols = atoms.get_chemical_symbols()
    magnetic = [i for i, s in zip(ids, symbols, strict=True) if magnitudes.get(s, 0.0) > 0]
    if len(magnetic) < 2:
        raise ValueError("at least two magnetic atoms are needed for antiparallel patterns")
    n_up = min(max(1, round(up_fraction * len(magnetic))), len(magnetic) - 1)
    available = math.comb(len(magnetic), n_up)
    rng = numpy_rng(seed)
    sym_of = dict(zip(ids, symbols, strict=True))
    seen: set[str] = set()
    out: list[MagneticConfiguration] = []
    for _ in range(20 * n):
        if len(out) == n or len(out) == available:
            break
        up = set(rng.choice(magnetic, size=n_up, replace=False).tolist())
        moments = {i: (1.0 if i in up else -1.0) * float(magnitudes[sym_of[i]]) for i in magnetic}
        cfg = custom_collinear(atoms, structure_id, moments)
        cfg = cfg.model_copy(update={"seed": seed, "generation_method": "seeded_random_collinear"})
        key = cfg.fingerprint()
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out


def _magnetic_symmetry_permutations(
    atoms: Atoms,
    magnetic_atom_ids: Sequence[int],
    *,
    symprec_A: float,
) -> list[tuple[int, ...]]:
    """Site permutations preserving the periodic structure and magnetic species."""
    identity = tuple(range(len(magnetic_atom_ids)))
    if not atoms.pbc.all() or len(magnetic_atom_ids) < 2:
        return [identity]

    import spglib

    fractional = atoms.get_scaled_positions(wrap=True)
    symmetry = spglib.get_symmetry(
        (atoms.cell.array, fractional, atoms.numbers),
        symprec=symprec_A,
    )
    if symmetry is None:
        raise ValueError("spglib could not determine crystal symmetry for magnetic enumeration")

    id_to_index = {atom_id: index for index, atom_id in enumerate(_atom_ids(atoms))}
    magnetic_indices = [id_to_index[atom_id] for atom_id in magnetic_atom_ids]
    magnetic_position = {atom_index: i for i, atom_index in enumerate(magnetic_indices)}
    permutations: set[tuple[int, ...]] = set()
    for rotation, translation in zip(symmetry["rotations"], symmetry["translations"], strict=True):
        permutation: list[int] = []
        valid = True
        for magnetic_index in magnetic_indices:
            transformed = rotation @ fractional[magnetic_index] + translation
            same_species = np.flatnonzero(atoms.numbers == atoms.numbers[magnetic_index])
            delta = fractional[same_species] - transformed
            delta -= np.rint(delta)
            cartesian = delta @ atoms.cell.array
            distances = np.linalg.norm(cartesian, axis=1)
            nearest = int(np.argmin(distances))
            target_index = int(same_species[nearest])
            if distances[nearest] > symprec_A or target_index not in magnetic_position:
                valid = False
                break
            permutation.append(magnetic_position[target_index])
        if valid and len(set(permutation)) == len(magnetic_indices):
            permutations.add(tuple(permutation))
    if not permutations:
        raise ValueError("crystal symmetry did not yield a valid magnetic-site permutation")
    return sorted(permutations)


def _magnetic_orbit_key(
    signs: tuple[int, ...], permutations: Sequence[tuple[int, ...]]
) -> tuple[int, ...]:
    representatives: list[tuple[int, ...]] = []
    for permutation in permutations:
        mapped = [0] * len(signs)
        for source, target in enumerate(permutation):
            mapped[target] = signs[source]
        representatives.append(tuple(mapped))
        representatives.append(tuple(-value for value in mapped))
    return min(representatives)


def _symmetry_distinct_magnetic_states(
    permutations: Sequence[tuple[int, ...]],
) -> int:
    """Burnside count modulo crystal symmetry and global spin reversal."""
    n_sites = len(permutations[0])
    fixed_collinear = 0
    fixed_reversed = 0
    for permutation in permutations:
        visited: set[int] = set()
        cycle_lengths: list[int] = []
        for start in range(n_sites):
            if start in visited:
                continue
            current = start
            length = 0
            while current not in visited:
                visited.add(current)
                length += 1
                current = permutation[current]
            cycle_lengths.append(length)
        choices = 1 << len(cycle_lengths)
        fixed_collinear += choices
        if all(length % 2 == 0 for length in cycle_lengths):
            fixed_reversed += choices
    orbit_count = (fixed_collinear + fixed_reversed) // (2 * len(permutations))
    return max(1, orbit_count)


def enumerate_bounded_collinear_states(
    atoms: Atoms,
    structure_id: str,
    magnitudes: Mapping[str, float],
    *,
    limit: int,
    symprec_A: float = 1e-5,
) -> tuple[list[MagneticConfiguration], bool]:
    """Enumerate symmetry-distinct collinear sign assignments, capped by ``limit``.

    Crystal symmetry and global spin reversal are quotiented out. Symmetry class count is
    computed with Burnside's lemma; iteration is bounded even when the complete state space is
    too large to materialize.
    """
    if limit < 1 or not math.isfinite(symprec_A) or symprec_A <= 0:
        raise ValueError("limit and symprec_A must be positive")
    ids = _atom_ids(atoms)
    symbols = atoms.get_chemical_symbols()
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in magnitudes.values()):
        raise ValueError("magnetic moment magnitudes must be finite and nonnegative")
    magnetic = [
        atom_id
        for atom_id, symbol in zip(ids, symbols, strict=True)
        if magnitudes.get(symbol, 0.0) > 0
    ]
    if not magnetic:
        return ([nonmagnetic(atoms, structure_id)], True)

    sym_of = dict(zip(ids, symbols, strict=True))
    if any(
        not math.isfinite(magnitudes[sym_of[atom_id]]) or magnitudes[sym_of[atom_id]] <= 0
        for atom_id in magnetic
    ):
        raise ValueError("magnetic moment magnitudes must be finite and positive")
    permutations = _magnetic_symmetry_permutations(
        atoms,
        magnetic,
        symprec_A=symprec_A,
    )
    n_orbits = _symmetry_distinct_magnetic_states(permutations)
    n_raw = 1 << (len(magnetic) - 1)
    search_budget = min(
        n_raw,
        max(128, limit * max(8, 2 * len(permutations))),
    )
    seen: set[tuple[int, ...]] = set()
    out: list[MagneticConfiguration] = []
    for assignment in range(search_budget):
        signs = (1,) + tuple(
            -1 if assignment & (1 << bit) else 1 for bit in range(len(magnetic) - 1)
        )
        key = _magnetic_orbit_key(signs, permutations)
        if key in seen:
            continue
        seen.add(key)
        moments = {
            atom_id: sign * float(magnitudes[sym_of[atom_id]])
            for atom_id, sign in zip(magnetic, key, strict=True)
        }
        cfg = custom_collinear(atoms, structure_id, moments)
        cfg = cfg.model_copy(
            update={
                "generation_method": "bounded_exact_collinear_enumeration",
                "provenance": {
                    **cfg.provenance,
                    "symmetry_distinct_state_count": n_orbits,
                    "search_budget_assignments": search_budget,
                },
            }
        )
        out.append(cfg)
        if len(out) >= limit:
            break
    complete = len(out) == n_orbits
    return [
        cfg.model_copy(
            update={
                "provenance": {
                    **cfg.provenance,
                    "enumeration_complete": complete,
                }
            }
        )
        for cfg in out
    ], complete
