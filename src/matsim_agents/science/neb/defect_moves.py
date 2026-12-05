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

"""Endpoint generators for defect-catalog mechanisms.

Every generator displaces named atoms of an ``atom_id``-carrying structure and returns a
:class:`~matsim_agents.science.neb.endpoints.MigrationPair`. The state identity of each endpoint
is a declared label (``initial_state`` / ``final_state``), not the relaxed geometry, so chained
hops connect after relaxation. Two labels are equal only because the caller said so.

Nothing is relaxed and no barrier is created; the saddle path is unknown.
"""

from __future__ import annotations

import hashlib

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

from matsim_agents.science.defects.point_defects import DefectType, geometry_fingerprint
from matsim_agents.science.kinetics.transitions import get_mechanism
from matsim_agents.science.neb.contracts import (
    MigrationMechanism,
    NebTransition,
    build_correspondence,
    endpoint_from_atoms,
)
from matsim_agents.science.neb.endpoints import MigrationPair
from matsim_agents.science.neb.paths import minimum_image

NEIGHBOR_TOLERANCE = 0.1
MIN_DISTANCE_FACTOR = 0.55  # of the nearest-neighbour distance


def _index(atoms: Atoms, atom_id: int) -> int:
    if "atom_id" not in atoms.arrays:
        raise ValueError("structure has no atom_id array; stable identities are required")
    found = np.flatnonzero(atoms.get_array("atom_id") == atom_id)
    if found.size != 1:
        raise ValueError(f"atom_id {atom_id} is not present exactly once")
    return int(found[0])


def vacant_sites(initial: Atoms, parent: Atoms, tolerance: float) -> list[int]:
    """Parent sites with no atom of ``initial`` within ``tolerance`` (angstrom)."""
    vacant = []
    for site, position in enumerate(parent.positions):
        _, distances = get_distances(
            position, initial.positions, cell=initial.cell, pbc=initial.pbc
        )
        if distances.min() > tolerance:
            vacant.append(site)
    return vacant


def _mic(atoms: Atoms, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    vector, _, _ = minimum_image(np.asarray(target - source, float)[None, :], atoms.cell.array)
    return vector[0]


def _pair(
    initial: Atoms,
    final: Atoms,
    *,
    kind: str,
    moving_ids: tuple[int, ...],
    parent_id: str,
    defect_type: DefectType,
    initial_state: str,
    final_state: str,
    parameters: dict,
    notes: tuple[str, ...],
    parent_ordering_id: str | None = None,
) -> MigrationPair:
    get_mechanism(kind)  # unregistered mechanisms are rejected here, not later in the network
    min_distance = _nearest_neighbour(initial) * MIN_DISTANCE_FACTOR
    d = final.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    if d.min() < min_distance:
        raise ValueError(f"final structure has atoms {d.min():.3f} A apart (< {min_distance:.3f})")
    common = {
        "parent_id": parent_id,
        "parent_ordering_id": parent_ordering_id,
        "defect_type": defect_type,
    }
    start = endpoint_from_atoms(initial, initial_state, "initial", **common).model_copy(
        update={"defect_config_id": initial_state}
    )
    end = endpoint_from_atoms(final, final_state, "final", **common).model_copy(
        update={"defect_config_id": final_state}
    )
    mechanism = MigrationMechanism(
        kind=kind,
        moving_atom_ids=moving_ids,
        parameters=parameters,
        notes=notes,
    )
    payload = f"{initial_state}|{final_state}|{kind}|{moving_ids}|{geometry_fingerprint(final)}"
    transition = NebTransition(
        transition_id=f"{kind}-{hashlib.sha256(payload.encode()).hexdigest()[:12]}",
        initial=start,
        final=end,
        correspondence=build_correspondence(start, end),
        mechanism=mechanism,
    )
    return MigrationPair(initial, final, transition, None)


def _nearest_neighbour(atoms: Atoms) -> float:
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def default_final_state(initial_state: str, kind: str, moving_ids, final: Atoms) -> str:
    digest = hashlib.sha256(
        f"{initial_state}|{kind}|{tuple(moving_ids)}|{geometry_fingerprint(final)}".encode()
    ).hexdigest()[:10]
    return f"{initial_state}->{kind}-{digest}"


def generate_hop_into_vacancy(
    initial: Atoms,
    parent: Atoms,
    *,
    mover_atom_id: int,
    into_site: int,
    kind: str,
    parent_id: str,
    defect_type: DefectType,
    initial_state: str,
    final_state: str | None = None,
    hop_distance: float | None = None,
    parent_ordering_id: str | None = None,
) -> MigrationPair:
    """Move ``mover_atom_id`` into the vacant parent site ``into_site``.

    Serves the divacancy hop, vacancy-cluster rearrangement, solute-vacancy exchange and a
    vacancy hop next to a gas atom, depending on ``kind``. The mover must be one first-shell
    distance from the vacant site.
    """
    target = parent.positions[into_site]
    nn = hop_distance or _nearest_neighbour(parent)
    index = _index(initial, mover_atom_id)
    vector = _mic(initial, initial.positions[index], target)
    length = float(np.linalg.norm(vector))
    if abs(length - nn) > NEIGHBOR_TOLERANCE * nn:
        raise ValueError(
            f"atom_id {mover_atom_id} is {length:.3f} A from site {into_site}, not a first "
            f"neighbour ({nn:.3f} A)"
        )
    if vacant_sites(initial, parent, 0.3 * nn).count(into_site) != 1:
        raise ValueError(f"parent site {into_site} is not vacant")
    final = initial.copy()
    final.positions[index] = initial.positions[index] + vector
    final_state = final_state or default_final_state(initial_state, kind, (mover_atom_id,), final)
    return _pair(
        initial,
        final,
        kind=kind,
        moving_ids=(int(mover_atom_id),),
        parent_id=parent_id,
        defect_type=defect_type,
        initial_state=initial_state,
        final_state=final_state,
        parameters={
            "into_site": int(into_site),
            "mover_species": initial[index].symbol,
            "displacement_length": length,
            "hop_distance": float(nn),
        },
        notes=("nearest-neighbour hop hypothesis; the saddle path is not known",),
        parent_ordering_id=parent_ordering_id,
    )


def generate_dumbbell_motion(
    initial: Atoms,
    *,
    atom_ids: tuple[int, int],
    new_axis: tuple[float, float, float],
    centre_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    kind: str | None = None,
    parent_id: str,
    defect_type: DefectType = "interstitial",
    initial_state: str,
    final_state: str | None = None,
    parent_ordering_id: str | None = None,
) -> MigrationPair:
    """Re-orient a two-atom dumbbell about its midpoint (rotation) and optionally translate it.

    ``kind`` defaults to ``dumbbell_rotation`` without a shift and ``dumbbell_translation`` with
    one. The two atoms keep their separation; the new axis is a direction in Cartesian space.
    """
    if len(set(atom_ids)) != 2:
        raise ValueError("a dumbbell needs two distinct atom ids")
    i, j = (_index(initial, a) for a in atom_ids)
    axis = np.asarray(new_axis, float)
    if np.linalg.norm(axis) < 1e-9:
        raise ValueError("new_axis must be nonzero")
    axis = axis / np.linalg.norm(axis)
    shift = np.asarray(centre_shift, float)
    separation_vector = _mic(initial, initial.positions[i], initial.positions[j])
    centre = initial.positions[i] + 0.5 * separation_vector
    half = 0.5 * float(np.linalg.norm(separation_vector))
    new_centre = centre + shift
    final = initial.copy()
    final.positions[i] = new_centre - half * axis
    final.positions[j] = new_centre + half * axis
    kind = kind or ("dumbbell_translation" if np.linalg.norm(shift) > 1e-9 else "dumbbell_rotation")
    # both atoms may swap roles; keep the closer assignment so the path is the shorter one
    straight = np.linalg.norm(_mic(initial, initial.positions[i], final.positions[i]))
    swapped = np.linalg.norm(_mic(initial, initial.positions[i], final.positions[j]))
    if swapped < straight:
        final.positions[[i, j]] = final.positions[[j, i]]
    final_state = final_state or default_final_state(initial_state, kind, atom_ids, final)
    return _pair(
        initial,
        final,
        kind=kind,
        moving_ids=tuple(int(a) for a in atom_ids),
        parent_id=parent_id,
        defect_type=defect_type,
        initial_state=initial_state,
        final_state=final_state,
        parameters={
            "separation": 2 * half,
            "axis_x": float(axis[0]),
            "axis_y": float(axis[1]),
            "axis_z": float(axis[2]),
            "shift_length": float(np.linalg.norm(shift)),
        },
        notes=("dumbbell reorientation hypothesis; the saddle path is not known",),
        parent_ordering_id=parent_ordering_id,
    )


def pair_from_structures(
    initial: Atoms,
    final: Atoms,
    *,
    kind: str,
    parent_id: str,
    defect_type: DefectType,
    initial_state: str,
    final_state: str,
    moving_atom_ids: tuple[int, ...] | None = None,
    displacement_threshold_A: float = 0.3,
    parent_ordering_id: str | None = None,
) -> MigrationPair:
    """Wrap two prepared structures that share ``atom_id`` values.

    Moving atoms default to those displaced more than ``displacement_threshold_A`` (minimum
    image). Use this for relaxed catalog endpoints and for clusters dissociating or binding
    gas atoms, where the endpoint is built by hand.
    """
    if "atom_id" not in initial.arrays or "atom_id" not in final.arrays:
        raise ValueError("both structures need an atom_id array")
    if sorted(initial.get_array("atom_id")) != sorted(final.get_array("atom_id")):
        raise ValueError("endpoints do not hold the same atom ids")
    order = [_index(final, int(a)) for a in initial.get_array("atom_id")]
    final = final[order]  # initial atom order
    if final.get_chemical_symbols() != initial.get_chemical_symbols():
        raise ValueError("endpoints differ in the species of an atom id")
    if moving_atom_ids is None:
        moved = [
            int(a)
            for k, a in enumerate(initial.get_array("atom_id"))
            if np.linalg.norm(_mic(initial, initial.positions[k], final.positions[k]))
            > displacement_threshold_A
        ]
        if not moved:
            raise ValueError("no atom moves more than the displacement threshold")
        moving_atom_ids = tuple(moved)
    return _pair(
        initial,
        final,
        kind=kind,
        moving_ids=tuple(int(a) for a in moving_atom_ids),
        parent_id=parent_id,
        defect_type=defect_type,
        initial_state=initial_state,
        final_state=final_state,
        parameters={"n_moving": len(moving_atom_ids)},
        notes=("endpoints supplied as structures; the mechanism label is the caller's claim",),
        parent_ordering_id=parent_ordering_id,
    )


__all__ = [
    "default_final_state",
    "generate_dumbbell_motion",
    "generate_hop_into_vacancy",
    "pair_from_structures",
    "vacant_sites",
]
