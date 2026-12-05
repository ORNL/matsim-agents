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

"""Lattice Hamiltonians for configurational Monte Carlo on a fixed parent lattice.

A configuration is an integer occupation vector ``index`` (one species index per site) on a
lattice whose first- and second-shell neighbour pairs come from
``science.structures.alloys.shell_topology``.

``PairModel`` is a two-shell pair cluster expansion,

    E = N e0 + sum_i mu[a_i] + sum_s sum_<ij>_s W_s[a_i, a_j],

with ``W_s`` symmetric and zero on the diagonal. At fixed coordination that form is complete
for pair interactions: the like-pair terms ``V_aa`` are linear in composition and unlike-pair
counts, so ``W_ab = V_ab - (V_aa + V_bb) / 2`` is the effective (ordering) interaction.
``W < 0`` favours unlike neighbours (ordering) and ``W > 0`` favours clustering. The model is
fit by ridge regression to reference energies (an MLIP or DFT), with leave-one-out
cross-validation, so long Monte Carlo runs can be cheap and then checked against the reference.

``CalculatorHamiltonian`` evaluates every trial with the reference energy function directly.
It is exact for that function, and correspondingly expensive.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
from ase import Atoms
from pydantic import BaseModel, Field

from matsim_agents.core.site_moments import set_species_with_moments
from matsim_agents.science.structures.alloys import ShellTopology, shell_topology

EnergyFn = Callable[[Atoms], tuple[float, bool]]


def species_index(atoms: Atoms, species: Sequence[str]) -> np.ndarray:
    """Occupation vector of ``atoms`` in the ordering ``species``; unknown symbols are refused."""
    position = {s: k for k, s in enumerate(species)}
    if len(position) != len(species):
        raise ValueError(f"duplicate species in {tuple(species)}")
    symbols = atoms.get_chemical_symbols()
    missing = sorted(set(symbols) - set(position))
    if missing:
        raise ValueError(f"structure contains species not listed: {missing}")
    return np.array([position[s] for s in symbols], dtype=np.int64)


def unlike_pair_counts(index: np.ndarray, topology: ShellTopology, n_species: int) -> np.ndarray:
    """Undirected unlike-pair counts per shell, flattened as (shell, a < b)."""
    out = []
    for i, j in (topology.first, topology.second):
        directed = np.bincount(
            index[i] * n_species + index[j], minlength=n_species * n_species
        ).reshape(n_species, n_species)
        # Each unlike bond appears once as (a, b) and once as (b, a): directed[a, b] counts it.
        out.extend(int(directed[a, b]) for a in range(n_species) for b in range(a + 1, n_species))
    return np.asarray(out, float)


class PairModel(BaseModel):
    """Two-shell pair cluster expansion; energies are totals in eV."""

    species: tuple[str, ...] = Field(min_length=2)
    lattice_parameter_A: float = Field(gt=0)
    e0_eV: float
    point_eV: list[float]
    pair_eV: list[list[list[float]]]

    def model_post_init(self, __context: object) -> None:
        k = len(self.species)
        w = np.asarray(self.pair_eV, float)
        if len(self.point_eV) != k or w.shape != (2, k, k):
            raise ValueError("point terms need one value per species and pair terms (2, K, K)")
        if not np.allclose(w, w.transpose(0, 2, 1)) or np.any(np.diagonal(w, axis1=1, axis2=2)):
            raise ValueError("pair interactions must be symmetric with a zero diagonal")

    def pair_array(self) -> np.ndarray:
        return np.asarray(self.pair_eV, float)

    def energy_of_index(self, index: np.ndarray, topology: ShellTopology) -> float:
        w = self.pair_array()
        point = np.asarray(self.point_eV)
        energy = len(index) * self.e0_eV + float(point[index].sum())
        for s, (i, j) in enumerate((topology.first, topology.second)):
            energy += 0.5 * float(w[s][index[i], index[j]].sum())
        return energy

    def predict(self, atoms: Atoms, topology: ShellTopology | None = None) -> float:
        topology = topology or shell_topology(atoms, self.lattice_parameter_A)
        return self.energy_of_index(species_index(atoms, self.species), topology)

    @property
    def effective_pair_interactions_eV(self) -> dict[str, list[float]]:
        """``{"A-B": [W_1, W_2]}`` for every unlike pair."""
        w = self.pair_array()
        k = len(self.species)
        return {
            f"{self.species[a]}-{self.species[b]}": [float(w[0, a, b]), float(w[1, a, b])]
            for a in range(k)
            for b in range(a + 1, k)
        }


class PairModelFit(BaseModel):
    model: PairModel
    n_structures: int
    n_parameters: int
    ridge_alpha: float
    rms_meV_atom: float
    loo_rms_meV_atom: float
    compositions_varied: bool
    converged: bool
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def _design_row(atoms: Atoms, species: Sequence[str], a: float) -> np.ndarray:
    k = len(species)
    index = species_index(atoms, species)
    n = len(atoms)
    comp = np.bincount(index, minlength=k) / n
    pairs = unlike_pair_counts(index, shell_topology(atoms, a), k) / n
    return np.concatenate([[1.0], comp[1:], pairs])


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    penalty = alpha * np.eye(x.shape[1])
    penalty[0, 0] = 0.0  # the constant is not shrunk
    inverse = np.linalg.pinv(x.T @ x + penalty)
    beta = inverse @ x.T @ y
    hat = np.einsum("ij,jk,ik->i", x, inverse, x)
    residual = y - x @ beta
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = residual / (1.0 - hat)
    loo[~np.isfinite(loo)] = np.inf
    return beta, loo


def fit_pair_model(
    structures: Sequence[Atoms],
    energies_eV: Sequence[float],
    species: Sequence[str],
    lattice_parameter_A: float,
    *,
    ridge_alphas: Sequence[float] = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2),
    max_loo_meV_atom: float = 5.0,
) -> PairModelFit:
    """Ridge fit of a two-shell pair model to total energies; alpha chosen by LOO-CV.

    The structures must be occupations of the same parent lattice (any supercell). Energies
    should come from the same calculator, and the same relaxation protocol, that the model
    replaces.
    """
    species = tuple(species)
    if len(structures) != len(energies_eV) or not structures:
        raise ValueError("one energy per structure is required")
    rows = np.array([_design_row(s, species, lattice_parameter_A) for s in structures])
    n_atoms = np.array([len(s) for s in structures], float)
    y = np.asarray(energies_eV, float) / n_atoms
    m, p = rows.shape
    problems: list[str] = []
    k = len(species)
    varied = bool(np.ptp(rows[:, 1:k], axis=0).max() > 1e-12) if k > 1 else False
    if m < 2 * p:
        problems.append(f"{m} structures for {p} parameters: fewer than twice as many as needed")
    best = None
    for alpha in ridge_alphas:
        beta, loo = _ridge(rows, y, alpha)
        score = float(np.sqrt(np.mean(loo**2)))
        if best is None or score < best[2]:
            best = (alpha, beta, score)
    assert best is not None
    alpha, beta, loo_rms = best
    rms = float(np.sqrt(np.mean((rows @ beta - y) ** 2)))
    point = [0.0, *[float(v) for v in beta[1:k]]]
    pair = np.zeros((2, k, k))
    col = k
    for s in range(2):
        for a in range(k):
            for b in range(a + 1, k):
                pair[s, a, b] = pair[s, b, a] = beta[col]
                col += 1
    if not varied:
        problems.append(
            "all training structures share one composition: point terms are not identified, so "
            "the model is valid for canonical Monte Carlo at that composition only"
        )
        # The point terms are then a constant: fold them into e0 so predictions are unchanged.
        beta = beta.copy()
        beta[0] += float(beta[1:k] @ rows[0, 1:k])
        point = [0.0] * k
    if not np.isfinite(loo_rms) or loo_rms * 1e3 > max_loo_meV_atom:
        problems.append(
            f"LOO-CV error {loo_rms * 1e3:.2f} meV/atom exceeds {max_loo_meV_atom} meV/atom: "
            "pair-only, two-shell physics is insufficient or the data are noisy"
        )
    model = PairModel(
        species=species,
        lattice_parameter_A=lattice_parameter_A,
        e0_eV=float(beta[0]),
        point_eV=point,
        pair_eV=pair.tolist(),
    )
    return PairModelFit(
        model=model,
        n_structures=m,
        n_parameters=p,
        ridge_alpha=float(alpha),
        rms_meV_atom=rms * 1e3,
        loo_rms_meV_atom=loo_rms * 1e3,
        compositions_varied=varied,
        converged=not problems,
        problems=problems,
        limitations=[
            "Pair interactions in two shells only: no triplets, no relaxation-dependent "
            "many-body terms; validate Monte Carlo states against the reference calculator.",
        ],
    )


class LatticeHamiltonian(Protocol):
    """Energy of an occupation vector and of single-move changes; ``None`` means a failed
    evaluation. ``accepted`` is called after a move whose delta was taken is accepted."""

    def total(self, index: np.ndarray) -> float | None: ...

    def delta_swap(self, index: np.ndarray, i: int, j: int) -> float | None: ...

    def delta_flip(self, index: np.ndarray, i: int, new: int) -> float | None: ...

    def accepted(self) -> None: ...


class PairHamiltonian:
    """Exact local energy changes of a ``PairModel`` on one lattice."""

    def __init__(self, model: PairModel, topology: ShellTopology) -> None:
        self.model = model
        self.topology = topology
        self._w = model.pair_array()
        self._point = np.asarray(model.point_eV)
        n = topology.n_atoms
        shells = []
        neighbours = []
        sources = []
        for s, (i, j) in enumerate((topology.first, topology.second)):
            sources.append(np.asarray(i))
            neighbours.append(np.asarray(j))
            shells.append(np.full(len(i), s))
        src = np.concatenate(sources)
        dst = np.concatenate(neighbours)
        shl = np.concatenate(shells)
        order = np.argsort(src, kind="stable")
        src, dst, shl = src[order], dst[order], shl[order]
        bounds = np.searchsorted(src, np.arange(n + 1))
        self._nbr = [dst[bounds[k] : bounds[k + 1]] for k in range(n)]
        self._shell = [shl[bounds[k] : bounds[k + 1]] for k in range(n)]

    def total(self, index: np.ndarray) -> float:
        return self.model.energy_of_index(index, self.topology)

    def _site(self, index: np.ndarray, i: int, exclude: int | None = None) -> float:
        js, sh = self._nbr[i], self._shell[i]
        if exclude is not None:
            keep = js != exclude
            js, sh = js[keep], sh[keep]
        return float(self._w[sh, index[i], index[js]].sum())

    def delta_swap(self, index: np.ndarray, i: int, j: int) -> float:
        if index[i] == index[j]:
            return 0.0
        before = self._site(index, i) + self._site(index, j, exclude=i)
        index[i], index[j] = index[j], index[i]
        after = self._site(index, i) + self._site(index, j, exclude=i)
        index[i], index[j] = index[j], index[i]
        return after - before

    def delta_flip(self, index: np.ndarray, i: int, new: int) -> float:
        old = int(index[i])
        if new == old:
            return 0.0
        js, sh = self._nbr[i], self._shell[i]
        keep = js != i  # a self-image bond is like-like (zero) before and after
        js, sh = js[keep], sh[keep]
        nb = index[js]
        pair = float((self._w[sh, new, nb] - self._w[sh, old, nb]).sum())
        return pair + float(self._point[new] - self._point[old])

    def accepted(self) -> None:
        return None


class CalculatorHamiltonian:
    """Every trial evaluated with ``energy_fn`` (static or relaxing, the caller's choice)."""

    def __init__(self, template: Atoms, species: Sequence[str], energy_fn: EnergyFn) -> None:
        self.template = template.copy()
        self.template.calc = None
        self.species = tuple(species)
        self.energy_fn = energy_fn
        self.current: float | None = None
        self._pending: float | None = None
        self.evaluations = 0

    def _evaluate(self, index: np.ndarray) -> float | None:
        atoms = self.template.copy()
        set_species_with_moments(atoms, [self.species[k] for k in index])
        self.evaluations += 1
        energy, ok = self.energy_fn(atoms)
        return float(energy) if ok and np.isfinite(energy) else None

    def total(self, index: np.ndarray) -> float | None:
        self.current = self._evaluate(index)
        return self.current

    def _trial(self, index: np.ndarray) -> float | None:
        if self.current is None:
            raise RuntimeError("total() must be evaluated before moves")
        energy = self._evaluate(index)
        if energy is None:
            return None
        self._pending = energy
        return energy - self.current

    def delta_swap(self, index: np.ndarray, i: int, j: int) -> float | None:
        self._pending = None
        if index[i] == index[j]:
            return 0.0
        trial = index.copy()
        trial[i], trial[j] = trial[j], trial[i]
        return self._trial(trial)

    def delta_flip(self, index: np.ndarray, i: int, new: int) -> float | None:
        self._pending = None
        if index[i] == new:
            return 0.0
        trial = index.copy()
        trial[i] = new
        return self._trial(trial)

    def accepted(self) -> None:
        if self._pending is not None:
            self.current = self._pending
            self._pending = None


__all__ = [
    "CalculatorHamiltonian",
    "EnergyFn",
    "LatticeHamiltonian",
    "PairHamiltonian",
    "PairModel",
    "PairModelFit",
    "fit_pair_model",
    "species_index",
    "unlike_pair_counts",
]
