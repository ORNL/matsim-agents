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

"""Stage: pair cluster expansion fitted to MLIP energies, then lattice Monte Carlo.

Training structures are random occupations of the host lattice at the model's lattice
parameter (no Vegard's-law correction). After the Monte Carlo run, the final configuration
is evaluated with the MLIP itself and compared with the pair model, a direct check that the
cluster expansion still describes the ordered states the Monte Carlo found.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from ase import Atoms

from matsim_agents.core.methods import method_signature
from matsim_agents.core.seeding import numpy_rng
from matsim_agents.core.site_moments import set_species_with_moments
from matsim_agents.science.alloy_thermo.hamiltonians import PairHamiltonian, fit_pair_model
from matsim_agents.science.alloy_thermo.monte_carlo import MCSettings, run_monte_carlo
from matsim_agents.science.structures.alloys import shell_topology
from matsim_agents.science.thermodynamics.finite_temperature import (
    finite_temperature_entries_from_mc,
)
from matsim_agents.workflows.materials_properties.calculators import ModelCalls
from matsim_agents.workflows.materials_properties.config import AlloyStage, MaterialSpec
from matsim_agents.workflows.materials_properties.equilibrium import cubic_cell


def random_occupation(
    template: Atoms, species: list[str], fractions: list[float], rng: np.random.Generator
) -> Atoms:
    counts = np.floor(np.asarray(fractions) * len(template)).astype(int)
    remainder = len(template) - counts.sum()
    order = np.argsort(-(np.asarray(fractions) * len(template) - counts))
    counts[order[:remainder]] += 1
    symbols = np.repeat(species, counts)
    rng.shuffle(symbols)
    out = template.copy()
    set_species_with_moments(out, symbols.tolist())
    return out


def run_alloy(
    material: MaterialSpec, a0_A: float, stage: AlloyStage, calls: ModelCalls
) -> dict[str, Any]:
    species = list(stage.species)
    template = cubic_cell(material, a0_A, stage.training_supercell)
    structures: list[Atoms] = []
    energies: list[float] = []
    failed = 0
    for ci, fractions in enumerate(stage.training_compositions):
        for k in range(stage.structures_per_composition):
            rng = numpy_rng(stage.seed, "alloy-training", ci, k)
            atoms = random_occupation(template, species, fractions, rng)
            if stage.relax_training:
                _, energy, ok = calls.relax(atoms)
            else:
                energy, ok = calls.energy(atoms)
            if not ok:
                failed += 1
                continue
            structures.append(atoms)
            energies.append(energy)
    problems: list[str] = []
    if failed:
        problems.append(f"{failed} training evaluations failed and were dropped")
    fit = fit_pair_model(
        structures, energies, tuple(species), a0_A, max_loo_meV_atom=stage.max_loo_meV_atom
    )
    problems.extend(fit.problems)
    start = random_occupation(
        cubic_cell(material, a0_A, stage.mc_supercell),
        species,
        stage.mc_composition,
        numpy_rng(stage.seed, "alloy-mc-start"),
    )
    topology = shell_topology(start, a0_A)
    settings = MCSettings(
        temperatures_K=stage.mc_temperatures_K,
        equilibration_sweeps=stage.equilibration_sweeps,
        production_sweeps=stage.production_sweeps,
        seed=stage.seed,
    )
    mc = run_monte_carlo(
        start, PairHamiltonian(fit.model, topology), settings, tuple(species), topology=topology
    )
    problems.extend(mc.problems)
    final = mc.final_atoms(start)
    if stage.relax_training:
        _, e_mlip, ok = calls.relax(final)
    else:
        e_mlip, ok = calls.energy(final)
    e_model = fit.model.predict(final, topology)
    check = {
        "mlip_eV_atom": e_mlip / len(final),
        "pair_model_eV_atom": e_model / len(final),
        "difference_meV_atom": (e_mlip - e_model) / len(final) * 1e3,
        "ok": ok,
    }
    if not ok or abs(check["difference_meV_atom"]) > 2 * stage.max_loo_meV_atom:
        problems.append(
            "the pair model does not reproduce the MLIP energy of the final Monte Carlo "
            f"configuration ({check['difference_meV_atom']:.1f} meV/atom): refit with "
            "structures like it"
        )
    signature = method_signature(
        {
            "workflow": "materials_properties",
            "stage": "alloy",
            "species": species,
            "fit": fit.model.model_dump(mode="json"),
            "mc_settings": mc.settings.model_dump(mode="json"),
        }
    )
    mc_free_energy_method: Literal["ideal_solution", "thermodynamic_integration"] = (
        "thermodynamic_integration"
        if getattr(mc.settings, "ensemble", None) == "canonical" and len(mc.temperatures) >= 2
        else "ideal_solution"
    )
    finite_entries = finite_temperature_entries_from_mc(
        mc,
        phase_id=f"{material.symbol}-alloy",
        method_signature=signature,
        free_energy_method=mc_free_energy_method,
    )
    finite_temperature = [entry.model_dump(mode="json") for entry in finite_entries]
    finite_temperature_limitations: list[str] = []
    if finite_temperature and mc_free_energy_method == "ideal_solution":
        finite_temperature_limitations.append(
            "configurational entropy is the ideal-solution value derived from MC composition; "
            "multiple canonical temperatures are needed for thermodynamic integration"
        )
    elif finite_temperature:
        finite_temperature_limitations.append(
            "canonical free energy uses thermodynamic integration from an ideal high-temperature "
            "mixing reference; finite-temperature quadrature uncertainty is approximate"
        )

    return {
        "species": species,
        "training_structures": len(structures),
        "fit": fit.model_dump(mode="json"),
        "monte_carlo": mc.model_dump(mode="json", exclude={"final_symbols"}),
        "final_configuration_check": check,
        "converged": fit.converged and mc.converged and not problems,
        "problems": problems,
        "limitations": [*fit.limitations, *mc.limitations, *finite_temperature_limitations],
        "finite_temperature_entries": finite_temperature,
    }


__all__ = ["random_occupation", "run_alloy"]
