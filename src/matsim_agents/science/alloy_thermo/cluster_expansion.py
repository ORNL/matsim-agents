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

"""General multicomponent cluster expansion on a fixed parent lattice (BCC in practice).

This complements ``PairModel`` (two-shell pair model in ``hamiltonians.py``, unchanged). The
expansion here has point, pair, triplet and optional quadruplet clusters.

Basis choice. Each site carries ``K - 1`` orthonormal point functions ``phi_m(sigma)``,
``m = 1..K-1``, built by Gram-Schmidt of ``1, x, x^2, ...`` (``x`` the species index) under the
uniform measure on the ``K`` species, so ``mean(phi_m) = 0`` and ``mean(phi_m phi_n) = delta``.
This is the Sanchez-Ducastelle-Gratias construction; for ``K = 2`` it is the familiar
``phi = +-1`` spin. A cluster function is the product of point functions over its sites. For
an orbit ``o`` of ``k``-site clusters and a multiset ``d`` of ``k`` function indices, the
correlation sum is

    S_{o,d} = sum_{c in o} sum_{distinct perms p of d} prod_i phi_{p_i}(sigma_{c_i}),

and the energy is ``E = N J_0 + sum_{o,d} J_{o,d} S_{o,d}``. The expansion is complete (and
non-redundant on the full composition space) for the clusters included. ``J`` is in eV per
cluster term, so for a binary the pair ECI is the coefficient of ``sigma_i sigma_j`` per bond.

Orbits are classified by the sorted neighbour-shell indices of the legs of the cluster (the
cluster's pair-distance fingerprint), which fixes a cluster up to congruence. Congruent
clusters not related by a lattice symmetry would be merged into one orbit; this does not
occur for the small BCC pair, triplet and quadruplet clusters used here, but orbits are not
derived from the space group explicitly.

Energies and single-move energy changes use per-orbit lookup tables (value of a cluster for
every occupation of its sites), so a swap costs only the clusters touching the two sites.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from pydantic import BaseModel, Field, model_validator

from matsim_agents.core.seeding import numpy_rng
from matsim_agents.science.structures.alloys import shell_radii

_SHELL_TOL = 0.02  # fraction of the lattice parameter, as in shell_radii
_MAX_CLUSTERS = 20_000_000


def point_functions(n_species: int) -> np.ndarray:
    """Orthonormal point functions, shape ``(K - 1, K)``: ``phi[m - 1][sigma]``."""
    if n_species < 2:
        raise ValueError("a cluster expansion needs at least two species")
    x = np.arange(n_species, dtype=float) - (n_species - 1) / 2
    basis: list[np.ndarray] = [np.ones(n_species)]
    for power in range(1, n_species):
        v = x**power
        for b in basis:
            v = v - b * float(np.mean(v * b)) / float(np.mean(b * b))
        basis.append(v)
    out = np.array([b / math.sqrt(float(np.mean(b * b))) for b in basis[1:]])
    # Sign convention: increasing with the species index at the first sign change.
    for row in out:
        first = next(v for v in row if abs(v) > 1e-12)
        if first < 0:
            row *= -1
    return out


class ClusterSpace(BaseModel):
    """Which clusters are in the expansion. Shell counts are neighbour shells of the lattice."""

    model_config = {"frozen": True}

    species: tuple[str, ...] = Field(min_length=2)
    lattice_parameter_A: float = Field(gt=0)
    pair_shells: int = Field(default=2, ge=1, le=6, description="Pair shells, 1 = nearest.")
    triplet_shells: int = Field(
        default=0, ge=0, le=4, description="Triplets with every leg in the first N shells; 0 = off."
    )
    quadruplet_shells: int = Field(
        default=0,
        ge=0,
        le=3,
        description="Quadruplets with every leg in the first N shells; 0 = off.",
    )

    @model_validator(mode="after")
    def _check(self) -> ClusterSpace:
        if len(set(self.species)) != len(self.species):
            raise ValueError("duplicate species")
        if self.quadruplet_shells and not self.triplet_shells:
            raise ValueError("quadruplets require triplets (triplet_shells >= 1)")
        if self.quadruplet_shells > self.triplet_shells:
            raise ValueError(
                "quadruplet_shells must not exceed triplet_shells: quadruplets are built from "
                "triangles within the triplet cutoff"
            )
        return self

    @property
    def n_shells_needed(self) -> int:
        return max(self.pair_shells, self.triplet_shells, self.quadruplet_shells)


@dataclass
class _Group:
    """All clusters of one size ``k``: site tuples, orbit ids and site -> cluster CSR."""

    k: int
    clusters: np.ndarray  # (n, k)
    orbit: np.ndarray  # (n,) orbit index within the group
    site_ptr: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(1, int))
    site_cid: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, int))

    def finalize(self, n_sites: int) -> None:
        sites = self.clusters.ravel()
        cid = np.repeat(np.arange(len(self.clusters)), self.k)
        order = np.argsort(sites, kind="stable")
        self.site_cid = cid[order]
        self.site_ptr = np.searchsorted(sites[order], np.arange(n_sites + 1))

    def touching(self, *sites: int) -> np.ndarray:
        parts = [self.site_cid[self.site_ptr[s] : self.site_ptr[s + 1]] for s in sites]
        return parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts))


def orbit_decorations(
    size: int, shells: tuple[int, ...], n_species: int
) -> list[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]]:
    """Decoration classes of an orbit: ``(representative, members)``.

    ``shells`` lists the leg shells of the canonically ordered cluster in pair order
    (01, 02, ..., 12, ...). Two assignments of point-function indices to the vertices are the same
    cluster function only if a vertex permutation that preserves the leg labels maps one onto
    the other, so the apex and base sites of a BCC (0, 0, 1) triangle stay distinct.
    """
    pairs = list(itertools.combinations(range(size), 2))
    label = dict(zip(pairs, shells, strict=True))

    def leg_of(a: int, b: int) -> int:
        return label[(min(a, b), max(a, b))]

    autos = [
        perm
        for perm in itertools.permutations(range(size))
        if all(leg_of(perm[a], perm[b]) == leg_of(a, b) for a, b in pairs)
    ]
    seen: set[tuple[int, ...]] = set()
    out = []
    for d in itertools.product(range(n_species - 1), repeat=size):
        if d in seen:
            continue
        members = sorted({tuple(d[perm[p]] for p in range(size)) for perm in autos})
        seen.update(members)
        out.append((members[0], tuple(members)))
    return out


class OrbitInfo(BaseModel):
    size: int
    shells: tuple[int, ...]
    n_clusters: int = 0
    clusters_per_site: float = 0.0


class ClusterLattice:
    """Clusters of a ``ClusterSpace`` enumerated on one supercell (ideal lattice sites)."""

    def __init__(self, space: ClusterSpace, atoms: Atoms) -> None:
        self.space = space
        self.n_sites = len(atoms)
        self.n_species = len(space.species)
        a = space.lattice_parameter_A
        radii = shell_radii(atoms, a, space.n_shells_needed)
        self.shell_radii_A = radii
        cutoff = radii[-1] + _SHELL_TOL * a
        widths = np.abs(np.linalg.det(atoms.cell.array)) / np.linalg.norm(
            np.cross(np.roll(atoms.cell.array, -1, axis=0), np.roll(atoms.cell.array, -2, axis=0)),
            axis=1,
        )
        if np.any(widths < 2 * cutoff):
            raise ValueError(
                f"supercell is too small for {space.n_shells_needed} shells: every perpendicular "
                f"width must be at least {2 * cutoff:.2f} A (smallest is {widths.min():.2f} A)"
            )
        if space.triplet_shells:
            # Two sites each within the cutoff of a root can be 2 cutoffs apart; their minimum
            # image must then still be farther than the cutoff, or a spurious (wrapped) leg
            # makes a cluster that does not exist in the infinite lattice.
            multi = radii[space.triplet_shells - 1] + _SHELL_TOL * a
            if np.any(widths < 3 * multi):
                raise ValueError(
                    f"supercell is too small for triplets in {space.triplet_shells} shells: "
                    f"every perpendicular width must be at least {3 * multi:.2f} A "
                    f"(smallest is {widths.min():.2f} A)"
                )
        i, j, d = neighbor_list("ijd", atoms, cutoff)
        idx = np.argmin(np.abs(d[:, None] - np.asarray(radii)[None, :]), axis=1)
        ok = np.abs(d - np.asarray(radii)[idx]) < _SHELL_TOL * a
        n = self.n_sites
        leg = np.full((n, n), -1, dtype=np.int8)
        leg[i[ok], j[ok]] = idx[ok]
        self.leg = leg
        self.orbits: list[OrbitInfo] = []
        self.groups: dict[int, _Group] = {}
        self._enumerate()

    def _enumerate(self) -> None:
        sp, n, leg = self.space, self.n_sites, self.leg
        point = np.arange(n)[:, None]
        self._add_group(1, point)
        iu, ju = np.nonzero(np.triu(leg >= 0, 1) & (leg < sp.pair_shells))
        self._add_group(2, np.stack([iu, ju], axis=1))
        if sp.triplet_shells:
            valid = (leg >= 0) & (leg < sp.triplet_shells)
            triples = []
            for a in range(n):
                nb = np.flatnonzero(valid[a, a + 1 :]) + a + 1
                for x in range(len(nb)):
                    ok = valid[nb[x], nb[x + 1 :]]
                    for b in nb[x + 1 :][ok]:
                        triples.append((a, nb[x], b))
            tri = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
            self._add_group(3, tri)
            if sp.quadruplet_shells:
                vq = (leg >= 0) & (leg < sp.quadruplet_shells)
                quads: list[tuple[int, int, int, int]] = []
                for a, b, c in tri:
                    if not (vq[a, b] and vq[a, c] and vq[b, c]):
                        continue
                    common = np.flatnonzero(vq[a] & vq[b] & vq[c])
                    quads.extend((int(a), int(b), int(c), int(dd)) for dd in common[common > c])
                    if len(quads) > _MAX_CLUSTERS:
                        raise ValueError("too many quadruplets: reduce quadruplet_shells")
                quad = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
                self._add_group(4, quad)

    def _canonical(self, clusters: np.ndarray) -> tuple[np.ndarray, list[tuple[int, ...]]]:
        """Order each cluster's sites so its leg-label tuple is lexicographically minimal."""
        k = clusters.shape[1]
        if k < 3 or not len(clusters):
            keys: list[tuple[int, ...]] = []
            for c in clusters:
                keys.append((int(self.leg[c[0], c[1]]),) if k == 2 else ())
            return clusters, keys
        pairs = list(itertools.combinations(range(k), 2))
        perms = list(itertools.permutations(range(k)))
        legs = np.empty((len(perms), len(clusters), len(pairs)), dtype=np.int64)
        for q, perm in enumerate(perms):
            c = clusters[:, list(perm)]
            for r, (a, b) in enumerate(pairs):
                legs[q, :, r] = self.leg[c[:, a], c[:, b]]
        code = np.zeros((len(perms), len(clusters)), dtype=np.int64)
        for r in range(len(pairs)):
            code = code * 8 + legs[:, :, r]
        best = np.argmin(code, axis=0)
        rows = np.arange(len(clusters))
        order = np.asarray(perms)[best]
        out = clusters[rows[:, None], order]
        keys = [tuple(int(v) for v in legs[best[c], c]) for c in rows]
        return out, keys

    def _add_group(self, k: int, clusters: np.ndarray) -> None:
        clusters, keys = self._canonical(np.asarray(clusters, dtype=np.int64))
        if len(clusters) > _MAX_CLUSTERS:
            raise ValueError("too many clusters")
        unique = sorted(set(keys))
        position = {key: o for o, key in enumerate(unique)}
        orbit = np.array([position[key] for key in keys], dtype=np.int64)
        group = _Group(k, np.asarray(clusters, dtype=np.int64), orbit)
        group.finalize(self.n_sites)
        self.groups[k] = group
        counts = np.bincount(orbit, minlength=len(unique))
        for key, c in zip(unique, counts, strict=True):
            self.orbits.append(
                OrbitInfo(
                    size=k,
                    shells=key,
                    n_clusters=int(c),
                    clusters_per_site=float(c) * k / self.n_sites,
                )
            )

    # ---- feature layout -------------------------------------------------------------------
    def columns(self) -> list[tuple[int, tuple[int, ...]]]:
        """``(orbit index, representative decoration)`` per correlation column."""
        return [
            (o, rep)
            for o, orbit in enumerate(self.orbits)
            for rep, _ in orbit_decorations(orbit.size, orbit.shells, self.n_species)
        ]

    def _group_offsets(self) -> dict[int, int]:
        offsets, o = {}, 0
        for k in sorted(self.groups):
            offsets[k] = o
            o += int(self.groups[k].orbit.max()) + 1 if len(self.groups[k].orbit) else 0
        return offsets

    def correlations(self, index: np.ndarray) -> np.ndarray:
        """Per-atom correlation sums ``S / N`` for the non-constant columns (see module doc)."""
        phi = point_functions(self.n_species)
        pos = {c: p for p, c in enumerate(self.columns())}
        out = np.zeros(len(pos))
        offsets = self._group_offsets()
        for k, group in self.groups.items():
            if not len(group.clusters):
                continue
            occ = index[group.clusters]  # (n, k)
            n_orb = int(group.orbit.max()) + 1
            sums = {}
            for d in itertools.product(range(self.n_species - 1), repeat=k):
                val = np.ones(len(group.clusters))
                for p, m in enumerate(d):
                    val = val * phi[m][occ[:, p]]
                sums[d] = np.bincount(group.orbit, weights=val, minlength=n_orb)
            for o in range(n_orb):
                info = self.orbits[offsets[k] + o]
                for rep, members in orbit_decorations(k, info.shells, self.n_species):
                    out[pos[(offsets[k] + o, rep)]] = sum(sums[m][o] for m in members)
        return out / self.n_sites

    def design_row(self, index: np.ndarray) -> np.ndarray:
        return np.concatenate([[1.0], self.correlations(index)])

    def tables(self, eci: np.ndarray) -> dict[int, np.ndarray]:
        """Per-group energy lookup ``(n_orbits, K, ..., K)`` from the non-constant ECIs."""
        phi = point_functions(self.n_species)
        pos = {c: p for p, c in enumerate(self.columns())}
        offsets = self._group_offsets()
        out: dict[int, np.ndarray] = {}
        for k, group in self.groups.items():
            n_orb = int(group.orbit.max()) + 1 if len(group.orbit) else 0
            table = np.zeros((n_orb,) + (self.n_species,) * k)
            states = list(itertools.product(range(self.n_species), repeat=k))
            dec = {}
            for d in itertools.product(range(self.n_species - 1), repeat=k):
                arr = np.zeros((self.n_species,) * k)
                for st in states:
                    arr[st] = math.prod(phi[m][st[p]] for p, m in enumerate(d))
                dec[d] = arr
            for o in range(n_orb):
                info = self.orbits[offsets[k] + o]
                for rep, members in orbit_decorations(k, info.shells, self.n_species):
                    coeff = eci[pos[(offsets[k] + o, rep)]]
                    for m in members:
                        table[o] += coeff * dec[m]
            out[k] = table
        return out


class ClusterExpansionModel(BaseModel):
    """Fitted ECIs: ``E = N * intercept_eV_atom + sum_col eci * S_col`` (eV)."""

    space: ClusterSpace
    intercept_eV_atom: float
    eci_eV: list[float]
    orbits: list[OrbitInfo]

    def lattice(self, atoms: Atoms) -> ClusterLattice:
        lat = ClusterLattice(self.space, atoms)
        if [(o.size, o.shells) for o in lat.orbits] != [(o.size, o.shells) for o in self.orbits]:
            raise ValueError("this supercell does not contain the orbits the model was fit on")
        if len(lat.columns()) != len(self.eci_eV):
            raise ValueError("ECI vector does not match the cluster space")
        return lat

    def energy_of_index(self, index: np.ndarray, lattice: ClusterLattice) -> float:
        row = lattice.design_row(index)
        return float(lattice.n_sites * (self.intercept_eV_atom + row[1:] @ np.asarray(self.eci_eV)))

    def nonzero_ecis(self, tol: float = 0.0) -> list[dict[str, object]]:
        """Orbit-resolved ECIs, for reporting. Uses the template-independent orbit list."""
        lat_cols = [
            (o, rep)
            for o, orbit in enumerate(self.orbits)
            for rep, _ in orbit_decorations(orbit.size, orbit.shells, len(self.space.species))
        ]
        return [
            {
                "size": self.orbits[o].size,
                "shells": list(self.orbits[o].shells),
                "decoration": list(d),
                "eci_eV": v,
            }
            for (o, d), v in zip(lat_cols, self.eci_eV, strict=True)
            if abs(v) > tol
        ]


class ClusterExpansionHamiltonian:
    """``LatticeHamiltonian`` for ``run_monte_carlo``: exact local energy changes."""

    def __init__(self, model: ClusterExpansionModel, atoms: Atoms) -> None:
        self.model = model
        self.lattice = model.lattice(atoms)
        self._tables = self.lattice.tables(np.asarray(model.eci_eV))
        self.n = self.lattice.n_sites

    def _cluster_energy(self, index: np.ndarray, k: int, ids: np.ndarray) -> float:
        g = self.lattice.groups[k]
        occ = index[g.clusters[ids]]
        return float(self._tables[k][(g.orbit[ids], *occ.T)].sum())

    def _local(self, index: np.ndarray, sites: tuple[int, ...]) -> float:
        total = 0.0
        for k, g in self.lattice.groups.items():
            ids = g.touching(*sites)
            if len(ids):
                total += self._cluster_energy(index, k, ids)
        return total

    def total(self, index: np.ndarray) -> float:
        energy = self.n * self.model.intercept_eV_atom
        for k, g in self.lattice.groups.items():
            energy += self._cluster_energy(index, k, np.arange(len(g.clusters)))
        return energy

    def delta_swap(self, index: np.ndarray, i: int, j: int) -> float:
        if index[i] == index[j]:
            return 0.0
        before = self._local(index, (i, j))
        index[i], index[j] = index[j], index[i]
        after = self._local(index, (i, j))
        index[i], index[j] = index[j], index[i]
        return after - before

    def delta_flip(self, index: np.ndarray, i: int, new: int) -> float:
        old = int(index[i])
        if new == old:
            return 0.0
        before = self._local(index, (i,))
        index[i] = new
        after = self._local(index, (i,))
        index[i] = old
        return after - before

    def accepted(self) -> None:
        return None


# ---- fitting ------------------------------------------------------------------------------


class ClusterExpansionFit(BaseModel):
    model: ClusterExpansionModel
    method: str
    alpha: float
    n_structures: int
    n_parameters: int
    n_nonzero: int
    train_rmse_meV_atom: float
    cv_rmse_meV_atom: float
    cv_folds: int
    cv_by_alpha: dict[str, float]
    compositions_varied: bool
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    status: str = "exploratory"


def _ridge_solve(xc: np.ndarray, yc: np.ndarray, alpha: float) -> np.ndarray:
    p = xc.shape[1]
    return np.linalg.pinv(xc.T @ xc + alpha * np.eye(p)) @ xc.T @ yc


def _lasso_solve(
    xc: np.ndarray, yc: np.ndarray, alpha: float, beta0: np.ndarray | None = None
) -> np.ndarray:
    """Coordinate descent for ``(1/2M)|y - X b|^2 + alpha |b|_1`` (centred data)."""
    m, p = xc.shape
    beta = np.zeros(p) if beta0 is None else beta0.copy()
    norms = (xc**2).sum(axis=0) / m
    resid = yc - xc @ beta
    for _ in range(5000):
        biggest = 0.0
        for c in range(p):
            if norms[c] < 1e-14:
                continue
            old = beta[c]
            rho = float(xc[:, c] @ resid) / m + norms[c] * old
            new = math.copysign(max(abs(rho) - alpha, 0.0), rho) / norms[c]
            if new != old:
                resid -= xc[:, c] * (new - old)
                beta[c] = new
                biggest = max(biggest, abs(new - old))
        if biggest < 1e-10:
            break
    return beta


def _solve(method: str, x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    xm, ym = x.mean(axis=0), y.mean()
    xc, yc = x - xm, y - ym
    beta = _ridge_solve(xc, yc, alpha) if method == "ridge" else _lasso_solve(xc, yc, alpha)
    return float(ym - xm @ beta), beta


def fit_cluster_expansion(
    lattice: ClusterLattice,
    occupations: np.ndarray,
    energies_eV: Sequence[float],
    *,
    method: str = "ridge",
    alphas: Sequence[float] | None = None,
    n_folds: int = 5,
    seed: int,
) -> ClusterExpansionFit:
    """Regularised fit of total energies of occupations of ``lattice``'s supercell.

    ``alpha`` is chosen by k-fold cross-validation, and the reported ``cv_rmse_meV_atom`` is
    the out-of-fold RMSE at that alpha. Because alpha is chosen on the same folds, it is
    slightly optimistic; hold out a separate test set for an unbiased figure.
    """
    if method not in {"ridge", "lasso"}:
        raise ValueError("method must be 'ridge' or 'lasso'")
    occ = np.asarray(occupations, dtype=np.int64)
    if occ.ndim != 2 or occ.shape[1] != lattice.n_sites or len(occ) != len(energies_eV):
        raise ValueError("occupations must be (n_structures, n_sites), one energy each")
    m = len(occ)
    if m < 4:
        raise ValueError("at least 4 structures are needed")
    rows = np.array([lattice.design_row(o) for o in occ])
    x = rows[:, 1:]
    y = np.asarray(energies_eV, float) / lattice.n_sites
    if not np.all(np.isfinite(y)):
        raise ValueError("non-finite energies in the fit data")
    grid: list[float] = (
        [float(v) for v in alphas]
        if alphas is not None
        else [
            float(v)
            for v in (np.logspace(-10, -3, 8) if method == "ridge" else np.logspace(-8, -3, 11))
        ]
    )
    folds = min(n_folds, m)
    perm = numpy_rng(seed, "cluster-expansion-cv").permutation(m)
    parts = np.array_split(perm, folds)
    scores: list[float] = []
    for trial in grid:
        err = np.zeros(m)
        for test in parts:
            train = np.setdiff1d(perm, test)
            b0, beta = _solve(method, x[train], y[train], trial)
            err[test] = y[test] - (b0 + x[test] @ beta)
        scores.append(float(np.sqrt(np.mean(err**2))))
    best = int(np.argmin(scores))
    alpha = grid[best]
    # Keys are lossless (repr of the float), so no two alphas share an entry.
    cv = {repr(t): sc for t, sc in zip(grid, scores, strict=True)}
    b0, beta = _solve(method, x, y, float(alpha))
    train_rmse = float(np.sqrt(np.mean((b0 + x @ beta - y) ** 2)))
    model = ClusterExpansionModel(
        space=lattice.space,
        intercept_eV_atom=b0,
        eci_eV=[float(v) for v in beta],
        orbits=lattice.orbits,
    )
    varied = bool(
        np.ptp(np.array([np.bincount(o, minlength=lattice.n_species) for o in occ]), axis=0).max()
    )
    problems: list[str] = []
    n_par = x.shape[1] + 1
    rank = int(np.linalg.matrix_rank(rows))
    if m < 2 * n_par:
        problems.append(f"{m} structures for {n_par} parameters: fewer than twice as many")
    if rank < n_par:
        problems.append(
            f"design matrix rank {rank} < {n_par} parameters: some ECIs are not identified "
            "by the data (for example at a single composition); regularisation picks one solution"
        )
    return ClusterExpansionFit(
        model=model,
        method=method,
        alpha=float(alpha),
        n_structures=m,
        n_parameters=n_par,
        n_nonzero=int(np.count_nonzero(np.abs(beta) > 1e-12)) + 1,
        train_rmse_meV_atom=train_rmse * 1e3,
        cv_rmse_meV_atom=scores[best] * 1e3,
        cv_folds=folds,
        cv_by_alpha={k: v * 1e3 for k, v in cv.items()},
        compositions_varied=varied,
        problems=problems,
        limitations=[
            "Fit on ideal-lattice occupations: relaxation enters only through the reference "
            "energies, and only as an effective many-body interaction.",
            "Random configurations sample ordered states poorly; check the Monte Carlo states "
            "against the reference calculator before using them.",
            "CV error is an in-sample estimate for the training distribution, not a "
            "qualification; the status of the result is exploratory.",
        ],
    )


def random_occupations(
    n_sites: int,
    fractions: Sequence[float],
    n: int,
    seed: int,
    *,
    composition_spread: float = 0.0,
) -> np.ndarray:
    """``n`` random occupations; composition drawn within +-``composition_spread`` of target."""
    rng = numpy_rng(seed, "cluster-expansion-training")
    base = np.asarray(fractions, float)
    if base.ndim != 1 or len(base) < 2 or base.min() < 0 or not math.isclose(base.sum(), 1.0):
        raise ValueError("fractions must be non-negative and sum to 1")
    out = np.empty((n, n_sites), dtype=np.int64)
    for s in range(n):
        f = np.clip(base + rng.uniform(-composition_spread, composition_spread, len(base)), 0, None)
        f = f / f.sum() if f.sum() > 0 else base
        counts = np.floor(f * n_sites).astype(int)
        counts[np.argmax(f)] += n_sites - counts.sum()
        out[s] = rng.permutation(np.repeat(np.arange(len(base)), counts))
    return out


__all__ = [
    "ClusterExpansionFit",
    "ClusterExpansionHamiltonian",
    "ClusterExpansionModel",
    "ClusterLattice",
    "ClusterSpace",
    "OrbitInfo",
    "fit_cluster_expansion",
    "point_functions",
    "random_occupations",
]
