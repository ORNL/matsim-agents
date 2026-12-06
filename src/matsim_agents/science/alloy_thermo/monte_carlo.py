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

"""Metropolis Monte Carlo on a fixed lattice: canonical swaps and semi-grand-canonical flips.

Canonical moves exchange two sites of different species. The first site is uniform, and the
second is uniform among sites of another species, so the proposal is symmetric. Semi-grand
moves change one site's species to a uniformly chosen other species and accept on
``dE - (mu_new - mu_old)``, sampling ``exp(-(E - sum_a mu_a N_a) / kT)``. In the
semi-grand case only chemical-potential differences matter.

A temperature ladder (``temperatures_K``) is run in the order given, with the state carried
over, which is simulated annealing when the ladder decreases. At each temperature the run
reports:

* block-averaged energy and its standard error
* the fluctuation heat capacity d<E>/dT, from Cov(E, E - mu.N) (Var(E) when canonical)
* the acceptance ratio
* the mean composition
* the mean first- and second-shell Warren-Cowley SRO
* an equilibration check, comparing the first and second halves of production
* an energy-drift check, comparing the running energy with a fresh evaluation
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from ase import Atoms
from pydantic import BaseModel, Field, field_validator, model_validator

from matsim_agents.core.seeding import numpy_rng
from matsim_agents.core.site_moments import set_species_with_moments
from matsim_agents.science.alloy_thermo.hamiltonians import LatticeHamiltonian, species_index
from matsim_agents.science.kinetics.rates import KB_EV_PER_K
from matsim_agents.science.structures.alloys import (
    ShellTopology,
    shell_topology,
    warren_cowley_sro,
)

Ensemble = Literal["canonical", "semigrand"]

# Energy changes this small are round-off of degenerate moves: accept them without a random
# draw, so the same seed gives the same chain whether deltas are local or total differences.
_ROUND_OFF_EV = 1e-9


class MCSettings(BaseModel):
    model_config = {"frozen": True}

    temperatures_K: list[float] = Field(min_length=1)
    equilibration_sweeps: int = Field(default=50, ge=0)
    production_sweeps: int = Field(default=200, ge=1)
    sample_every_sweeps: int = Field(default=1, ge=1)
    n_blocks: int = Field(default=8, ge=4)
    seed: int = 0
    ensemble: Ensemble = "canonical"
    chemical_potentials_eV: dict[str, float] | None = None
    measure_sro: bool = True
    max_energy_drift_eV: float = Field(default=1e-6, gt=0)

    @field_validator("temperatures_K")
    @classmethod
    def _positive(cls, v: list[float]) -> list[float]:
        if any(not (t > 0 and math.isfinite(t)) for t in v):
            raise ValueError("temperatures must be positive and finite")
        return v

    @model_validator(mode="after")
    def _ensemble(self) -> MCSettings:
        if self.ensemble == "semigrand" and not self.chemical_potentials_eV:
            raise ValueError("semi-grand Monte Carlo needs chemical potentials for every species")
        if self.production_sweeps // self.sample_every_sweeps < self.n_blocks:
            raise ValueError("fewer production samples than blocks")
        return self


class TemperatureResult(BaseModel):
    temperature_K: float
    n_samples: int
    energy_mean_eV_atom: float
    energy_stderr_eV_atom: float
    heat_capacity_kB_atom: float
    acceptance_ratio: float
    failed_evaluations: int
    composition: dict[str, float]
    sro_alpha_first: list[list[float]] | None = None
    sro_alpha_second: list[list[float]] | None = None
    equilibrated: bool
    energy_drift_eV: float


class MCResult(BaseModel):
    settings: MCSettings
    species: tuple[str, ...]
    n_sites: int
    temperatures: list[TemperatureResult]
    final_symbols: list[str]
    converged: bool
    problems: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    def final_atoms(self, template: Atoms) -> Atoms:
        atoms = template.copy()
        set_species_with_moments(atoms, self.final_symbols)
        return atoms


def mc_energy_evaluations(n_sites: int, settings: MCSettings) -> int:
    """Trial-energy evaluations of a run (what a ``CalculatorHamiltonian`` would pay)."""
    sweeps = settings.equilibration_sweeps + settings.production_sweeps
    return n_sites * sweeps * len(settings.temperatures_K) + len(settings.temperatures_K) + 1


def _block_stats(samples: np.ndarray, n_blocks: int) -> tuple[float, float, bool]:
    usable = len(samples) // n_blocks * n_blocks
    blocks = samples[len(samples) - usable :].reshape(n_blocks, -1).mean(axis=1)
    mean = float(samples.mean())
    stderr = float(blocks.std(ddof=1) / math.sqrt(n_blocks))
    half = len(blocks) // 2
    diff = abs(float(blocks[:half].mean() - blocks[half:].mean()))
    # Each half-mean has roughly sqrt(2) times the full-run error; allow a 3-sigma difference.
    equilibrated = diff <= 3 * 2 * stderr + 1e-12
    return mean, stderr, equilibrated


def run_monte_carlo(
    atoms: Atoms,
    hamiltonian: LatticeHamiltonian,
    settings: MCSettings,
    species: tuple[str, ...],
    *,
    lattice_parameter_A: float | None = None,
    topology: ShellTopology | None = None,
) -> MCResult:
    """Run the temperature ladder from the occupation of ``atoms`` (not modified).

    ``lattice_parameter_A`` (or a precomputed ``topology``) is needed only for SRO.
    """
    index = species_index(atoms, species)
    n = len(index)
    k = len(species)
    rng = numpy_rng(settings.seed, "alloy-monte-carlo")
    problems: list[str] = []
    if settings.ensemble == "canonical" and len(set(index.tolist())) < 2:
        raise ValueError("canonical swaps need at least two species present")
    mu = np.zeros(k)
    if settings.ensemble == "semigrand":
        assert settings.chemical_potentials_eV is not None
        missing = sorted(set(species) - set(settings.chemical_potentials_eV))
        if missing:
            raise ValueError(f"chemical potentials missing for {missing}")
        mu = np.array([settings.chemical_potentials_eV[s] for s in species])
    measure_sro = settings.measure_sro and (topology is not None or lattice_parameter_A)
    if settings.measure_sro and not measure_sro:
        problems.append("SRO not measured: no lattice parameter or topology given")
    if measure_sro and topology is None:
        assert lattice_parameter_A is not None
        topology = shell_topology(atoms, lattice_parameter_A)
    work = atoms.copy()
    work.calc = None

    energy = hamiltonian.total(index)
    if energy is None:
        raise ValueError("the starting configuration could not be evaluated")
    results: list[TemperatureResult] = []
    for temperature in settings.temperatures_K:
        beta = 1.0 / (KB_EV_PER_K * temperature)
        attempts = accepted = failed = 0
        energies: list[float] = []
        # H = E - sum_a mu_a N_a is the sampled weight's exponent (H = E when canonical).
        enthalpies: list[float] = []
        comps: list[np.ndarray] = []
        alpha1: list[np.ndarray] = []
        alpha2: list[np.ndarray] = []
        sro_skipped = 0
        total_sweeps = settings.equilibration_sweeps + settings.production_sweeps
        for sweep in range(total_sweeps):
            for _ in range(n):
                i = int(rng.integers(n))
                if settings.ensemble == "canonical":
                    while True:
                        j = int(rng.integers(n))
                        if index[j] != index[i]:
                            break
                    delta = hamiltonian.delta_swap(index, i, j)
                    bias = 0.0
                else:
                    new = int(rng.integers(k - 1))
                    new += new >= index[i]
                    delta = hamiltonian.delta_flip(index, i, new)
                    bias = float(mu[new] - mu[index[i]])
                attempts += 1
                if delta is None:
                    failed += 1
                    continue
                arg = delta - bias
                if arg <= _ROUND_OFF_EV or rng.random() < math.exp(-beta * arg):
                    if settings.ensemble == "canonical":
                        index[i], index[j] = index[j], index[i]
                    else:
                        index[i] = new
                    energy += delta
                    hamiltonian.accepted()
                    accepted += 1
            production = sweep - settings.equilibration_sweeps
            if production < 0 or (production + 1) % settings.sample_every_sweeps:
                continue
            energies.append(energy)
            counts = np.bincount(index, minlength=k)
            enthalpies.append(energy - float(mu @ counts))
            comps.append(counts / n)
            if measure_sro:
                if np.all(counts > 0):
                    work.set_chemical_symbols([species[s] for s in index])
                    sro = warren_cowley_sro(
                        work, lattice_parameter_A or 1.0, species, topology=topology
                    )
                    alpha1.append(sro.first_shell.alpha)
                    alpha2.append(sro.second_shell.alpha)
                else:
                    sro_skipped += 1
        fresh = hamiltonian.total(index)
        drift = math.inf if fresh is None else abs(fresh - energy)
        if fresh is not None:
            energy = fresh
        if drift > settings.max_energy_drift_eV:
            problems.append(
                f"T={temperature:g} K: running energy drifted {drift:.3g} eV from a fresh "
                "evaluation (inconsistent move energies or a failing calculator)"
            )
        samples = np.asarray(energies)
        mean, stderr, equilibrated = _block_stats(samples, settings.n_blocks)
        if not equilibrated:
            problems.append(f"T={temperature:g} K: energy still drifting during production")
        if failed:
            problems.append(f"T={temperature:g} K: {failed} trial evaluations failed (rejected)")
        if sro_skipped:
            problems.append(
                f"T={temperature:g} K: SRO skipped in {sro_skipped} samples with an absent species"
            )
        # d<E>/dT at fixed mu is k_B beta^2 Cov(E, H): Var(E) only at fixed composition.
        h = np.asarray(enthalpies)
        response = float(np.mean((samples - samples.mean()) * (h - h.mean())))
        mean_comp = np.mean(comps, axis=0)
        results.append(
            TemperatureResult(
                temperature_K=temperature,
                n_samples=len(samples),
                energy_mean_eV_atom=mean / n,
                energy_stderr_eV_atom=stderr / n,
                heat_capacity_kB_atom=response * beta**2 / n,
                acceptance_ratio=accepted / attempts,
                failed_evaluations=failed,
                composition={s: float(c) for s, c in zip(species, mean_comp, strict=True)},
                sro_alpha_first=np.mean(alpha1, axis=0).tolist() if alpha1 else None,
                sro_alpha_second=np.mean(alpha2, axis=0).tolist() if alpha2 else None,
                equilibrated=equilibrated,
                energy_drift_eV=drift,
            )
        )
    limitations = [
        "Rigid-lattice occupations: no vacancies or interstitials; displacive relaxation only "
        "if the energy function relaxes.",
        "Finite periodic cell: order-disorder transitions are rounded and shifted; converge "
        "with cell size before quoting a transition temperature.",
        "No vibrational or electronic entropy: configurational free energy only.",
    ]
    if settings.ensemble == "semigrand":
        limitations.append(
            "Semi-grand heat capacity is from energy fluctuations at fixed chemical potential, "
            "not at fixed composition."
        )
    return MCResult(
        settings=settings,
        species=species,
        n_sites=n,
        temperatures=results,
        final_symbols=[species[s] for s in index],
        converged=not problems,
        problems=problems,
        limitations=limitations,
    )


__all__ = [
    "Ensemble",
    "MCResult",
    "MCSettings",
    "TemperatureResult",
    "mc_energy_evaluations",
    "run_monte_carlo",
]
