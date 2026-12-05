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

"""Interstitial, crowdion, Frenkel-pair and divacancy generators for cubic (BCC) supercells.

All generators return the defective ``Atoms`` and a
:class:`~matsim_agents.science.defects.point_defects.DefectConfiguration`; nothing is relaxed.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import permutations, product
from math import lcm
from types import MappingProxyType

import numpy as np
from ase import Atoms
from ase.geometry import get_distances, wrap_positions

from matsim_agents.core.site_moments import extend_with_moments
from matsim_agents.science.defects.point_defects import (
    DefectConfiguration,
    DefectSite,
    DefectSpec,
    ParameterValue,
    _check_species,
    geometry_fingerprint,
    make_defect_config_id,
)
from matsim_agents.science.structures.alloy_ensemble import occupation_fingerprint
from matsim_agents.science.structures.alloys import first_neighbor_list, second_neighbor_list

# Dumbbell axis in units of the unit vectors along the three cell vectors.
DUMBBELL_ORIENTATIONS: Mapping[str, tuple[int, int, int]] = MappingProxyType(
    {"111": (1, 1, 1), "110": (1, 1, 0), "100": (1, 0, 0)}
)
_AXIS_TOL = 1e-6


def _cubic_axes(parent: Atoms, lattice_parameter: float) -> np.ndarray:
    """Unit vectors of the conventional cubic axes: the cell vectors of a BCC supercell."""
    cell = parent.cell.array
    lengths = np.linalg.norm(cell, axis=1)
    axes = cell / lengths[:, None]
    multiples = lengths / lattice_parameter
    if (
        not np.allclose(axes @ axes.T, np.eye(3), atol=_AXIS_TOL)
        or not np.allclose(multiples, np.rint(multiples), atol=_AXIS_TOL)
        or (np.rint(multiples) < 1).any()
    ):
        raise ValueError(
            f"cell is not an orthogonal supercell of a cubic lattice with a={lattice_parameter}"
        )
    return axes


def _probe_moment(parent: Atoms) -> float | None:
    """0 for a position-only probe insertion into a parent with per-site moments."""
    return 0.0 if "initial_magmoms" in parent.arrays else None


def generate_dumbbell_interstitial(
    parent: Atoms,
    parent_id: str,
    site: int,
    species: str,
    orientation: str,
    lattice_parameter: float,
    *,
    separation: float | None = None,
    min_distance: float | None = None,
    inserted_moment: float | None = None,
    parent_ordering_id: str | None = None,
) -> tuple[Atoms, DefectConfiguration]:
    """Split the lattice atom at ``site`` into a dumbbell with an incoming ``species`` atom.

    The two atoms are centred on the original site and separated by ``separation`` (angstrom,
    default ``0.5 * lattice_parameter``) along ``orientation`` (``"111"``, ``"110"`` or
    ``"100"``), taken relative to the cell vectors so a rotated cell rotates the dumbbell. The
    original atom moves to ``-separation / 2`` along the axis and keeps its parent index and
    ``atom_id``; the incoming atom is appended with ``atom_id = len(parent)`` at
    ``+separation / 2`` with ``inserted_moment`` (muB; required when ``parent`` carries per-site
    ``initial_magmoms``). Nothing is relaxed, and the result is only an initial candidate: its
    stability is not implied. Any pair closer than ``min_distance`` (minimum image, default
    ``0.35 * lattice_parameter``) is rejected as a severe overlap.
    """
    if not parent_id:
        raise ValueError("parent_id must be a nonempty string")
    if isinstance(site, bool) or not isinstance(site, int | np.integer):
        raise ValueError(f"site must be an integer index, got {site!r}")
    site = int(site)
    if not 0 <= site < len(parent):
        raise ValueError(f"site {site} is outside the {len(parent)}-atom parent")
    if orientation not in DUMBBELL_ORIENTATIONS:
        raise ValueError(
            f"unsupported orientation {orientation!r}; use one of {sorted(DUMBBELL_ORIENTATIONS)}"
        )
    if not (np.isfinite(lattice_parameter) and lattice_parameter > 0):
        raise ValueError(f"lattice_parameter must be positive and finite, got {lattice_parameter}")
    separation = 0.5 * lattice_parameter if separation is None else float(separation)
    min_distance = 0.35 * lattice_parameter if min_distance is None else float(min_distance)
    if not (np.isfinite(separation) and separation > 0):
        raise ValueError(f"separation must be positive and finite, got {separation}")
    if not (np.isfinite(min_distance) and min_distance > 0):
        raise ValueError(f"min_distance must be positive and finite, got {min_distance}")
    if not parent.pbc.all():
        raise ValueError("parent must be periodic in all directions")

    spec = DefectSpec(
        defect_type="interstitial",
        site_indices=(site,),
        species=(species,),
        parameters={
            "orientation": orientation,
            "separation": separation,
            "min_distance": min_distance,
            "lattice_parameter": float(lattice_parameter),
        },
    )
    axes = _cubic_axes(parent, lattice_parameter)
    direction = np.array(DUMBBELL_ORIENTATIONS[orientation]) @ axes
    direction /= np.linalg.norm(direction)
    centre = parent.positions[site]
    moved, added = wrap_positions(
        np.array([centre - 0.5 * separation * direction, centre + 0.5 * separation * direction]),
        parent.cell,
        pbc=True,
    )

    defective = parent.copy()
    defective.set_array("atom_id", np.arange(len(parent), dtype=np.int64))
    defective.positions[site] = moved
    extend_with_moments(defective, Atoms(species, positions=[added]), inserted_moment)
    defective.arrays["atom_id"][-1] = len(parent)

    for k in (site, len(parent)):
        _, dist = get_distances(
            defective.positions[k], defective.positions, cell=defective.cell, pbc=True
        )
        dist[0, k] = np.inf
        if dist.min() < min_distance:
            raise ValueError(
                f"severe overlap: atom {k} is {dist.min():.3f} A from another atom "
                f"(minimum {min_distance:.3f} A)"
            )

    config = DefectConfiguration(
        config_id=make_defect_config_id(parent_id, spec),
        parent_id=parent_id,
        parent_ordering_id=parent_ordering_id or occupation_fingerprint(parent),
        spec=spec,
        n_parent_atoms=len(parent),
        n_atoms=len(defective),
        cell=tuple(tuple(float(x) for x in row) for row in parent.cell.array),
        sites=(
            DefectSite(
                role="displaced",
                species=parent[site].symbol,
                atom_id=site,
                lattice_site=site,
                position=tuple(float(x) for x in moved),
            ),
            DefectSite(
                role="interstitial",
                species=species,
                atom_id=len(parent),
                position=tuple(float(x) for x in added),
            ),
        ),
        geometry_fingerprint=geometry_fingerprint(defective),
        validation_status="valid",
    )
    return defective, config


# Offsets from a BCC lattice atom in units of the lattice parameter along the cell vectors.
_OCTAHEDRAL_OFFSETS = tuple(
    sorted(
        tuple(sign * 0.5 if k == axis else 0.0 for k in range(3))
        for axis in range(3)
        for sign in (-1, 1)
    )
)
_TETRAHEDRAL_OFFSETS = tuple(
    sorted(
        {
            perm
            for signs in product((-1, 1), repeat=2)
            for perm in permutations((signs[0] * 0.5, signs[1] * 0.25, 0.0))
        }
    )
)
BCC_INTERSTITIAL_OFFSETS: Mapping[str, tuple[tuple[float, float, float], ...]] = MappingProxyType(
    {"tetrahedral": _TETRAHEDRAL_OFFSETS, "octahedral": _OCTAHEDRAL_OFFSETS}
)
# Ideal distances (in lattice parameters) from the site to its nearest lattice atoms.
_SITE_SHELLS = MappingProxyType(
    {
        "tetrahedral": (5**0.5 / 4,) * 4,
        "octahedral": (0.5, 0.5, *(0.5**0.5,) * 4),
    }
)
_SHELL_TOL = 0.02


def generate_bcc_interstitial(
    parent: Atoms,
    parent_id: str,
    site: int,
    species: str,
    site_type: str,
    lattice_parameter: float,
    *,
    variant: int = 0,
    min_distance: float | None = None,
    inserted_moment: float | None = None,
    parent_ordering_id: str | None = None,
) -> tuple[Atoms, DefectConfiguration]:
    """Insert one ``species`` atom at a BCC tetrahedral or octahedral site next to ``site``.

    The ideal position is the lattice atom ``site`` plus ``BCC_INTERSTITIAL_OFFSETS[site_type]
    [variant]`` (crystallographic offsets scaled by ``lattice_parameter`` along the cell vectors,
    wrapped periodically). Existing atoms are untouched and the new atom gets
    ``atom_id = len(parent)`` and ``inserted_moment`` (muB; required when ``parent`` carries
    per-site ``initial_magmoms``). The position must have the ideal nearest-neighbour shell of the
    site type in the parent, otherwise the parent is not BCC there and an error is raised. Pairs
    closer than ``min_distance`` (minimum image, default ``0.35 * lattice_parameter``) are
    rejected. Nothing is relaxed and stability is not implied.
    """
    if not parent_id:
        raise ValueError("parent_id must be a nonempty string")
    if isinstance(site, bool) or not isinstance(site, int | np.integer):
        raise ValueError(f"site must be an integer index, got {site!r}")
    site = int(site)
    if not 0 <= site < len(parent):
        raise ValueError(f"site {site} is outside the {len(parent)}-atom parent")
    if site_type not in BCC_INTERSTITIAL_OFFSETS:
        raise ValueError(
            f"unsupported site_type {site_type!r}; use one of {sorted(BCC_INTERSTITIAL_OFFSETS)}"
        )
    offsets = BCC_INTERSTITIAL_OFFSETS[site_type]
    if isinstance(variant, bool) or not isinstance(variant, int | np.integer):
        raise ValueError(f"variant must be an integer, got {variant!r}")
    if not 0 <= variant < len(offsets):
        raise ValueError(f"variant {variant} is outside 0..{len(offsets) - 1} for {site_type}")
    if not (np.isfinite(lattice_parameter) and lattice_parameter > 0):
        raise ValueError(f"lattice_parameter must be positive and finite, got {lattice_parameter}")
    min_distance = 0.35 * lattice_parameter if min_distance is None else float(min_distance)
    if not (np.isfinite(min_distance) and min_distance > 0):
        raise ValueError(f"min_distance must be positive and finite, got {min_distance}")
    if not parent.pbc.all():
        raise ValueError("parent must be periodic in all directions")

    spec = DefectSpec(
        defect_type="interstitial",
        site_indices=(site,),
        species=(species,),
        parameters={
            "site_type": site_type,
            "variant": int(variant),
            "min_distance": min_distance,
            "lattice_parameter": float(lattice_parameter),
        },
    )
    axes = _cubic_axes(parent, lattice_parameter)
    offset = np.array(offsets[variant]) * lattice_parameter @ axes
    (position,) = wrap_positions((parent.positions[site] + offset)[None], parent.cell, pbc=True)

    _, dist = get_distances(position, parent.positions, cell=parent.cell, pbc=True)
    shell = np.array(_SITE_SHELLS[site_type]) * lattice_parameter
    nearest = np.sort(dist[0])[: len(shell)]
    if not np.allclose(nearest, shell, atol=_SHELL_TOL * lattice_parameter):
        raise ValueError(
            f"parent is not BCC with a={lattice_parameter} around site {site}: the {site_type} "
            f"position has nearest-atom distances {np.round(nearest, 3).tolist()} A, "
            f"expected {np.round(shell, 3).tolist()} A"
        )
    if dist.min() < min_distance:
        raise ValueError(
            f"severe overlap: inserted atom is {dist.min():.3f} A from an atom "
            f"(minimum {min_distance:.3f} A)"
        )

    defective = parent.copy()
    defective.set_array("atom_id", np.arange(len(parent), dtype=np.int64))
    extend_with_moments(defective, Atoms(species, positions=[position]), inserted_moment)
    defective.arrays["atom_id"][-1] = len(parent)

    config = DefectConfiguration(
        config_id=make_defect_config_id(parent_id, spec),
        parent_id=parent_id,
        parent_ordering_id=parent_ordering_id or occupation_fingerprint(parent),
        spec=spec,
        n_parent_atoms=len(parent),
        n_atoms=len(defective),
        cell=tuple(tuple(float(x) for x in row) for row in parent.cell.array),
        sites=(
            DefectSite(
                role="interstitial",
                species=species,
                atom_id=len(parent),
                position=tuple(float(x) for x in position),
            ),
        ),
        geometry_fingerprint=geometry_fingerprint(defective),
        validation_status="valid",
    )
    return defective, config


# The eight <111> senses as sign triples along the cell vectors; keys such as "1-11".
BCC_111_DIRECTIONS: Mapping[str, tuple[int, int, int]] = MappingProxyType(
    {"".join("-1" if s < 0 else "1" for s in signs): signs for signs in product((1, -1), repeat=3)}
)


def generate_crowdion(
    parent: Atoms,
    parent_id: str,
    site: int,
    species: str,
    lattice_parameter: float,
    *,
    direction: str = "111",
    n_participating: int = 4,
    amplitude: float | None = None,
    min_distance: float | None = None,
    inserted_moment: float | None = None,
    parent_ordering_id: str | None = None,
) -> tuple[Atoms, DefectConfiguration]:
    """Insert a ``species`` atom into a <111> row and push the row atoms away from it.

    The row is the chain of BCC atoms ``site + k * s`` with ``s = (a / 2) * direction`` (periodic,
    closing after ``2 * lcm(supercell repeats)`` atoms). The new atom sits midway between rows
    atoms ``k = 0`` (``site``) and ``k = 1``. ``n_participating`` (even) row atoms, half on each
    side, are displaced along the row away from it by ``amplitude * (h - j + 1) / h`` for the
    j-th atom from the insertion point (``h = n_participating / 2``), a linear taper to zero
    beyond the participants. ``amplitude`` defaults to ``0.25 * |s|`` and must be below
    ``0.5 * |s|``. Atoms keep their species and ids; the new atom gets ``atom_id = len(parent)``
    and ``inserted_moment`` (muB; required when ``parent`` carries per-site ``initial_magmoms``).
    Pairs closer than ``min_distance`` (minimum image, default ``0.35 * lattice_parameter``)
    among the moved and inserted atoms are rejected. Nothing is relaxed, and the geometry is
    only an initial candidate: stability is not implied.
    """
    if not parent_id:
        raise ValueError("parent_id must be a nonempty string")
    if isinstance(site, bool) or not isinstance(site, int | np.integer):
        raise ValueError(f"site must be an integer index, got {site!r}")
    site = int(site)
    if not 0 <= site < len(parent):
        raise ValueError(f"site {site} is outside the {len(parent)}-atom parent")
    _check_species(species)
    if direction not in BCC_111_DIRECTIONS:
        raise ValueError(
            f"unsupported direction {direction!r}; use one of {sorted(BCC_111_DIRECTIONS)}"
        )
    if not (np.isfinite(lattice_parameter) and lattice_parameter > 0):
        raise ValueError(f"lattice_parameter must be positive and finite, got {lattice_parameter}")
    if not parent.pbc.all():
        raise ValueError("parent must be periodic in all directions")
    axes = _cubic_axes(parent, lattice_parameter)
    repeats = np.rint(np.linalg.norm(parent.cell.array, axis=1) / lattice_parameter).astype(int)
    row_length = 2 * lcm(*(int(r) for r in repeats))
    if isinstance(n_participating, bool) or not isinstance(n_participating, int | np.integer):
        raise ValueError(f"n_participating must be an integer, got {n_participating!r}")
    if n_participating < 2 or n_participating % 2:
        raise ValueError(f"n_participating must be even and >= 2, got {n_participating}")
    if n_participating >= row_length:
        raise ValueError(
            f"n_participating {n_participating} must be below the periodic row length {row_length}"
        )
    step = 0.5 * lattice_parameter * np.array(BCC_111_DIRECTIONS[direction]) @ axes
    step_length = float(np.linalg.norm(step))
    unit = step / step_length
    amplitude = 0.25 * step_length if amplitude is None else float(amplitude)
    if not (np.isfinite(amplitude) and 0 < amplitude < 0.5 * step_length):
        raise ValueError(f"amplitude must be in (0, {0.5 * step_length:.3f}) A, got {amplitude}")
    min_distance = 0.35 * lattice_parameter if min_distance is None else float(min_distance)
    if not (np.isfinite(min_distance) and min_distance > 0):
        raise ValueError(f"min_distance must be positive and finite, got {min_distance}")

    half = n_participating // 2
    ks = np.arange(-(half - 1), half + 1)
    targets = parent.positions[site] + ks[:, None] * step
    _, dist = get_distances(targets, parent.positions, cell=parent.cell, pbc=True)
    row = dist.argmin(axis=1)
    if (dist.min(axis=1) > 0.05 * lattice_parameter).any() or len(set(row.tolist())) != len(row):
        raise ValueError(f"no continuous <{direction}> BCC row of atoms through site {site}")
    if row[half - 1] != site:
        raise ValueError(f"site {site} is not on its own <{direction}> row")

    shifts = np.where(ks > 0, 1.0, -1.0) * amplitude * (half - np.where(ks > 0, ks, 1 - ks) + 1)
    shifts /= half
    initial = parent.positions[row]
    final_unwrapped = targets + shifts[:, None] * unit
    midpoint = parent.positions[site] + 0.5 * step
    moved_all = wrap_positions(np.vstack([final_unwrapped, midpoint]), parent.cell, pbc=True)
    moved, added = moved_all[:-1], moved_all[-1]

    defective = parent.copy()
    defective.set_array("atom_id", np.arange(len(parent), dtype=np.int64))
    defective.positions[row] = moved
    extend_with_moments(defective, Atoms(species, positions=[added]), inserted_moment)
    defective.arrays["atom_id"][-1] = len(parent)

    changed = np.append(row, len(parent))
    _, dist = get_distances(
        defective.positions[changed], defective.positions, cell=defective.cell, pbc=True
    )
    dist[np.arange(len(changed)), changed] = np.inf
    if dist.min() < min_distance:
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        raise ValueError(
            f"severe overlap: atom {changed[i]} is {dist[i, j]:.3f} A from atom {j} "
            f"(minimum {min_distance:.3f} A)"
        )

    length = float(np.linalg.norm(final_unwrapped[-1] - final_unwrapped[0]))
    spec = DefectSpec(
        defect_type="interstitial",
        site_indices=(site,),
        species=(species,),
        parameters={
            "structure": "crowdion",
            "direction": direction,
            "n_participating": int(n_participating),
            "amplitude": amplitude,
            "taper": "linear",
            "row_atom_ids": ",".join(str(int(i)) for i in row),
            "row_shifts": ",".join(f"{x:.6f}" for x in shifts),
            "row_length": row_length,
            "crowdion_length": length,
            "min_distance": min_distance,
            "lattice_parameter": float(lattice_parameter),
        },
    )
    displaced = tuple(
        DefectSite(
            role="displaced",
            species=parent[int(i)].symbol,
            atom_id=int(i),
            lattice_site=int(i),
            position=tuple(float(x) for x in new),
            initial_position=tuple(float(x) for x in old),
        )
        for i, old, new in zip(row, initial, moved, strict=True)
    )
    config = DefectConfiguration(
        config_id=make_defect_config_id(parent_id, spec),
        parent_id=parent_id,
        parent_ordering_id=parent_ordering_id or occupation_fingerprint(parent),
        spec=spec,
        n_parent_atoms=len(parent),
        n_atoms=len(defective),
        cell=tuple(tuple(float(x) for x in row_) for row_ in parent.cell.array),
        sites=(
            *displaced,
            DefectSite(
                role="interstitial",
                species=species,
                atom_id=len(parent),
                position=tuple(float(x) for x in added),
            ),
        ),
        geometry_fingerprint=geometry_fingerprint(defective),
        validation_status="valid",
    )
    return defective, config


def generate_frenkel_pair(
    parent: Atoms,
    parent_id: str,
    site: int,
    anchor: int,
    lattice_parameter: float,
    *,
    site_type: str = "octahedral",
    variant: int = 0,
    min_separation: float | None = None,
    min_distance: float | None = None,
    parent_ordering_id: str | None = None,
) -> tuple[Atoms, DefectConfiguration]:
    """Move the atom at lattice ``site`` to the BCC interstitial site next to atom ``anchor``.

    The interstitial position is the ``site_type``/``variant`` position of
    :func:`generate_bcc_interstitial` around ``anchor``. The moved atom keeps its species, its
    index and its ``atom_id``, so the atom count and composition are unchanged. The vacancy and
    interstitial sites share that ``atom_id``. The minimum-image vacancy-interstitial separation
    is recorded and must be at least ``min_separation`` (default 0). Nothing is relaxed and
    stability is not implied.
    """
    if isinstance(site, bool) or not isinstance(site, int | np.integer):
        raise ValueError(f"site must be an integer index, got {site!r}")
    site = int(site)
    if not 0 <= site < len(parent):
        raise ValueError(f"site {site} is outside the {len(parent)}-atom parent")
    min_separation = 0.0 if min_separation is None else float(min_separation)
    if not (np.isfinite(min_separation) and min_separation >= 0):
        raise ValueError(f"min_separation must be nonnegative and finite, got {min_separation}")
    species = parent[site].symbol
    inserted, insertion = generate_bcc_interstitial(
        parent,
        parent_id,
        anchor,
        species,
        site_type,
        lattice_parameter,
        variant=variant,
        min_distance=min_distance,
        inserted_moment=_probe_moment(parent),
    )
    new_position = inserted.positions[-1]
    _, separation = get_distances(new_position, parent.positions[site], cell=parent.cell, pbc=True)
    separation = float(separation[0, 0])
    if separation < min_separation:
        raise ValueError(
            f"vacancy-interstitial separation {separation:.3f} A is below {min_separation:.3f} A"
        )

    defective = parent.copy()
    defective.set_array("atom_id", np.arange(len(parent), dtype=np.int64))
    defective.positions[site] = new_position

    spec = DefectSpec(
        defect_type="frenkel_pair",
        site_indices=(site,),
        parameters={
            "anchor": int(anchor),
            "site_type": site_type,
            "variant": int(variant),
            "separation": separation,
            "min_separation": min_separation,
            "min_distance": float(insertion.spec.parameters["min_distance"]),
            "lattice_parameter": float(lattice_parameter),
        },
    )
    config = DefectConfiguration(
        config_id=make_defect_config_id(parent_id, spec),
        parent_id=parent_id,
        parent_ordering_id=parent_ordering_id or occupation_fingerprint(parent),
        spec=spec,
        n_parent_atoms=len(parent),
        n_atoms=len(defective),
        cell=tuple(tuple(float(x) for x in row) for row in parent.cell.array),
        sites=(
            DefectSite(
                role="vacancy",
                species=species,
                atom_id=site,
                lattice_site=site,
                position=tuple(float(x) for x in parent.positions[site]),
            ),
            DefectSite(
                role="interstitial",
                species=species,
                atom_id=site,
                position=tuple(float(x) for x in new_position),
                initial_position=tuple(float(x) for x in parent.positions[site]),
            ),
        ),
        geometry_fingerprint=geometry_fingerprint(defective),
        validation_status="valid",
    )
    return defective, config


def _site_index(parent: Atoms, site: object, name: str) -> int:
    if isinstance(site, bool) or not isinstance(site, int | np.integer):
        raise ValueError(f"{name} must be an integer index, got {site!r}")
    if not 0 <= int(site) < len(parent):
        raise ValueError(f"{name} {site} is outside the {len(parent)}-atom parent")
    return int(site)


def generate_divacancy(
    parent: Atoms,
    parent_id: str,
    site: int,
    *,
    partner: int | None = None,
    shell: int | None = None,
    variant: int = 0,
    lattice_parameter: float | None = None,
    parent_ordering_id: str | None = None,
) -> tuple[Atoms, DefectConfiguration]:
    """Remove two atoms: ``site`` and either an explicit ``partner`` or a neighbour by ``shell``.

    Give exactly one of ``partner`` (explicit site) or ``shell`` (1 or 2: the ``variant``-th
    neighbour of ``site`` in that BCC shell, ordered by index; needs ``lattice_parameter``).
    The minimum-image separation, the shell it falls in (0 when it is neither shell, or when
    ``lattice_parameter`` is not given) and both removed species are recorded. The two sites
    are stored in increasing index order. The parent is not modified and nothing is relaxed.
    """
    if not parent_id:
        raise ValueError("parent_id must be a nonempty string")
    if not parent.pbc.all():
        raise ValueError("divacancy generation requires a fully periodic parent")
    if (partner is None) == (shell is None):
        raise ValueError("give exactly one of partner and shell")
    if isinstance(variant, bool) or not isinstance(variant, int | np.integer) or variant < 0:
        raise ValueError(f"variant must be a nonnegative integer, got {variant!r}")
    if lattice_parameter is not None and not (
        np.isfinite(lattice_parameter) and lattice_parameter > 0
    ):
        raise ValueError(f"lattice_parameter must be positive and finite, got {lattice_parameter}")
    first = _site_index(parent, site, "site")
    if shell is not None:
        if isinstance(shell, bool) or shell not in (1, 2):
            raise ValueError(f"shell must be 1 or 2, got {shell!r}")
        if lattice_parameter is None:
            raise ValueError("lattice_parameter is required to select a neighbour shell")
        listing = first_neighbor_list if shell == 1 else second_neighbor_list
        i, j, _ = listing(parent, lattice_parameter)
        candidates = sorted({int(k) for k in j[i == first]})
        if variant >= len(candidates):
            raise ValueError(f"variant {variant} exceeds the {len(candidates)} shell-{shell} sites")
        second = candidates[int(variant)]
    else:
        second = _site_index(parent, partner, "partner")
    if first == second:
        raise ValueError("the two vacancy sites must be distinct")

    _, separation = get_distances(
        parent.positions[first], parent.positions[second], cell=parent.cell, pbc=True
    )
    separation = float(separation[0, 0])
    found_shell = 0
    if lattice_parameter is not None:
        ratio = separation / lattice_parameter
        for number, target in ((1, 3**0.5 / 2), (2, 1.0)):
            if abs(ratio - target) < 1e-3:
                found_shell = number
    if shell is not None and found_shell != shell:
        raise ValueError(f"selected pair is not a shell-{shell} pair (separation {separation:.3f})")
    low, high = sorted((first, second))
    parameters: dict[str, ParameterValue] = {
        "selection": "explicit" if shell is None else "shell",
        "shell": found_shell,
        "separation": separation,
        "removed_species": ",".join(parent[k].symbol for k in (low, high)),
    }
    if shell is not None:
        parameters["variant"] = int(variant)
    if lattice_parameter is not None:
        parameters["lattice_parameter"] = float(lattice_parameter)
    spec = DefectSpec(defect_type="divacancy", site_indices=(low, high), parameters=parameters)

    defective = parent.copy()
    defective.set_array("atom_id", np.arange(len(parent), dtype=np.int64))
    del defective[[low, high]]
    config = DefectConfiguration(
        config_id=make_defect_config_id(parent_id, spec),
        parent_id=parent_id,
        parent_ordering_id=parent_ordering_id or occupation_fingerprint(parent),
        spec=spec,
        n_parent_atoms=len(parent),
        n_atoms=len(defective),
        cell=tuple(tuple(float(x) for x in row) for row in parent.cell.array),
        sites=tuple(
            DefectSite(
                role="vacancy",
                species=parent[k].symbol,
                atom_id=k,
                lattice_site=k,
                position=tuple(float(x) for x in parent.positions[k]),
            )
            for k in (low, high)
        ),
        geometry_fingerprint=geometry_fingerprint(defective),
        validation_status="valid",
    )
    return defective, config


__all__ = [
    "BCC_111_DIRECTIONS",
    "BCC_INTERSTITIAL_OFFSETS",
    "DUMBBELL_ORIENTATIONS",
    "generate_bcc_interstitial",
    "generate_crowdion",
    "generate_divacancy",
    "generate_dumbbell_interstitial",
    "generate_frenkel_pair",
]
