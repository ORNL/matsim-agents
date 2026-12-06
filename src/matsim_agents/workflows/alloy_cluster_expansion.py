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

"""Cluster-expansion workflow: plan training set -> fit -> Monte Carlo (all exploratory).

Stages and artefacts (all in ``--out``):

* ``plan.json``: the planned training occupations and the number of reference-energy
  evaluations they need. Always written first; nothing is evaluated by planning.
* ``fit.json`` and ``model.json``: the regularised fit with its cross-validation RMSE, only when
  reference energies are available (``training.energies_file``, or ``training.mlip`` and not a
  dry run).
* ``mc.json``: Metropolis swap Monte Carlo with the fitted expansion, only when ``monte_carlo``
  is configured and the fit exists.

Nothing here is labelled qualified or validated: the status is ``exploratory`` throughout.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.build import bulk
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.site_moments import set_species_with_moments, without_default_moments
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.science.alloy_thermo.cluster_expansion import (
    ClusterExpansionFit,
    ClusterExpansionHamiltonian,
    ClusterExpansionModel,
    ClusterLattice,
    ClusterSpace,
    fit_cluster_expansion,
    random_occupations,
)
from matsim_agents.science.alloy_thermo.monte_carlo import (
    MCSettings,
    mc_energy_evaluations,
    run_monte_carlo,
)

STATUS = "exploratory"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LatticeConfig(_Model):
    """Cubic BCC supercell of ``repeats``^3 conventional cells (2 sites each)."""

    lattice_parameter_A: float = Field(gt=0)
    repeats: int = Field(default=4, ge=2)
    reference_element: str = Field(
        default="Fe", description="Only sets the placeholder element of the ASE template."
    )


class TrainingConfig(_Model):
    n_structures: int = Field(default=100, ge=4)
    composition_spread: float = Field(default=0.0, ge=0, lt=0.5)
    seed: int = 0
    energies_file: Path | None = Field(
        default=None, description="JSON list of total energies (eV), one per planned structure."
    )
    mlip: dict[str, Any] | None = Field(
        default=None,
        description="MLIP block for make_mlip_calculator; static (unrelaxed) energies are used.",
    )


class FitConfig(_Model):
    method: Literal["ridge", "lasso"] = "ridge"
    alphas: list[float] | None = None
    n_folds: int = Field(default=5, ge=2)
    seed: int = 0
    max_cv_rmse_meV_atom: float = Field(default=5.0, gt=0)


class MonteCarloConfig(_Model):
    settings: MCSettings
    seed_occupation: int = 0


class ClusterExpansionConfig(_Model):
    species: tuple[str, ...] = Field(min_length=2)
    fractions: tuple[float, ...]
    lattice: LatticeConfig
    cluster_space: dict[str, Any] = Field(default_factory=dict)
    training: TrainingConfig = TrainingConfig()
    fit: FitConfig = FitConfig()
    monte_carlo: MonteCarloConfig | None = None

    @model_validator(mode="after")
    def _check(self) -> ClusterExpansionConfig:
        if len(self.fractions) != len(self.species):
            raise ValueError("one fraction per species is required")
        if abs(sum(self.fractions) - 1.0) > 1e-9 or min(self.fractions) < 0:
            raise ValueError("fractions must be non-negative and sum to 1")
        if self.training.energies_file and self.training.mlip:
            raise ValueError("give training.energies_file or training.mlip, not both")
        return self

    def space(self) -> ClusterSpace:
        return ClusterSpace(
            species=self.species,
            lattice_parameter_A=self.lattice.lattice_parameter_A,
            **self.cluster_space,
        )


def load_config(path: str | Path) -> ClusterExpansionConfig:
    return ClusterExpansionConfig.model_validate(load_yaml_mapping(path))


def build_template(cfg: ClusterExpansionConfig) -> Atoms:
    atoms = bulk(
        cfg.lattice.reference_element, "bcc", a=cfg.lattice.lattice_parameter_A, cubic=True
    ).repeat(cfg.lattice.repeats)
    return without_default_moments(atoms)


def occupied(template: Atoms, species: tuple[str, ...], index: np.ndarray) -> Atoms:
    atoms = template.copy()
    set_species_with_moments(atoms, [species[k] for k in index])
    return atoms


def plan_training(cfg: ClusterExpansionConfig) -> tuple[ClusterLattice, np.ndarray]:
    template = build_template(cfg)
    lattice = ClusterLattice(cfg.space(), template)
    occ = random_occupations(
        lattice.n_sites,
        cfg.fractions,
        cfg.training.n_structures,
        cfg.training.seed,
        composition_spread=cfg.training.composition_spread,
    )
    return lattice, occ


def static_energy_fn(calc: Any) -> Callable[[Atoms], tuple[float, bool]]:
    def energy(atoms: Atoms) -> tuple[float, bool]:
        probe = atoms.copy()
        probe.calc = calc
        try:
            e = float(probe.get_potential_energy())
        except Exception:  # noqa: BLE001 - a failed model call is data, not a crash
            return float("nan"), False
        return e, bool(np.isfinite(e))

    return energy


def evaluate_plan(
    cfg: ClusterExpansionConfig,
    occupations: np.ndarray,
    energy_fn: Callable[[Atoms], tuple[float, bool]],
) -> list[float]:
    template = build_template(cfg)
    out = []
    for k, occ in enumerate(occupations):
        energy, ok = energy_fn(occupied(template, cfg.species, occ))
        if not ok:
            raise ValueError(f"reference energy of planned structure {k} failed")
        out.append(float(energy))
    return out


def _write(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True))


def run_workflow(
    cfg: ClusterExpansionConfig,
    out_dir: str | Path,
    *,
    dry_run: bool = False,
    energy_fn: Callable[[Atoms], tuple[float, bool]] | None = None,
) -> dict[str, Any]:
    """Plan, then fit and sample when energies exist; ``dry_run`` never evaluates anything."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lattice, occ = plan_training(cfg)
    columns = len(lattice.columns()) + 1
    summary: dict[str, Any] = {
        "status": STATUS,
        "dry_run": dry_run,
        "n_sites": lattice.n_sites,
        "n_parameters": columns,
        "orbits": [o.model_dump() for o in lattice.orbits],
        "n_reference_energy_evaluations": len(occ),
        "stages": {"plan": "done"},
        "notes": [],
    }
    if len(occ) < 2 * columns:
        summary["notes"].append(
            f"{len(occ)} planned structures for {columns} parameters: fewer than twice as many"
        )
    if cfg.monte_carlo:
        summary["monte_carlo_cost"] = {
            "cluster_expansion_delta_evaluations": mc_energy_evaluations(
                lattice.n_sites, cfg.monte_carlo.settings
            ),
            "note": "each is a cluster-expansion local energy change, not a reference calculation",
        }
    _write(
        out / "plan.json",
        {
            "status": STATUS,
            "species": list(cfg.species),
            "n_sites": lattice.n_sites,
            "occupations": occ.tolist(),
        },
    )

    energies: list[float] | None = None
    if cfg.training.energies_file and not dry_run:
        energies = [float(v) for v in json.loads(cfg.training.energies_file.read_text())]
        if len(energies) != len(occ):
            raise ValueError(
                f"{cfg.training.energies_file} has {len(energies)} energies for {len(occ)} "
                "planned structures; regenerate the plan or the energies"
            )
    elif cfg.training.mlip and not dry_run:
        fn = energy_fn
        if fn is None:
            from matsim_agents.backends.mlip.calculator import make_mlip_calculator

            fn = static_energy_fn(make_mlip_calculator(cfg.training.mlip))
        energies = evaluate_plan(cfg, occ, fn)
        _write(out / "energies.json", {"status": STATUS, "energies_eV": energies})
    if energies is None or dry_run:
        summary["stages"]["fit"] = "skipped (dry run)" if dry_run else "skipped (no energies)"
        if not dry_run:
            summary["notes"].append(
                "no training energies: set training.energies_file or training.mlip"
            )
        _write(out / "summary.json", summary)
        return summary

    fit = fit_cluster_expansion(
        lattice,
        occ,
        energies,
        method=cfg.fit.method,
        alphas=cfg.fit.alphas,
        n_folds=cfg.fit.n_folds,
        seed=cfg.fit.seed,
    )
    if fit.cv_rmse_meV_atom > cfg.fit.max_cv_rmse_meV_atom:
        fit.problems.append(
            f"CV RMSE {fit.cv_rmse_meV_atom:.2f} meV/atom exceeds the "
            f"{cfg.fit.max_cv_rmse_meV_atom} meV/atom limit: the expansion is not adequate for "
            "these data (add clusters or structures)"
        )
    _write(out / "fit.json", fit.model_dump(mode="json"))
    _write(out / "model.json", fit.model.model_dump(mode="json"))
    summary["stages"]["fit"] = "done"
    summary["fit"] = {
        "cv_rmse_meV_atom": fit.cv_rmse_meV_atom,
        "train_rmse_meV_atom": fit.train_rmse_meV_atom,
        "method": fit.method,
        "alpha": fit.alpha,
        "n_nonzero": fit.n_nonzero,
        "problems": fit.problems,
    }
    if cfg.monte_carlo:
        if fit.problems:
            summary["stages"]["monte_carlo"] = "skipped (fit has problems)"
        else:
            summary["stages"]["monte_carlo"] = "done"
            template = build_template(cfg)
            start_occ = random_occupations(
                lattice.n_sites, cfg.fractions, 1, cfg.monte_carlo.seed_occupation
            )[0]
            result = run_monte_carlo(
                occupied(template, cfg.species, start_occ),
                ClusterExpansionHamiltonian(fit.model, template),
                cfg.monte_carlo.settings,
                cfg.species,
                lattice_parameter_A=cfg.lattice.lattice_parameter_A,
            )
            _write(out / "mc.json", {"status": STATUS, **result.model_dump(mode="json")})
    _write(out / "summary.json", summary)
    return summary


def load_model(path: str | Path) -> ClusterExpansionModel:
    return ClusterExpansionModel.model_validate_json(Path(path).read_text())


__all__ = [
    "ClusterExpansionConfig",
    "ClusterExpansionFit",
    "load_config",
    "run_workflow",
]
