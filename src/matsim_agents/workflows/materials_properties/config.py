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

"""Configuration of the MLIP materials-properties workflow.

Every element, lattice, orientation and composition comes from the YAML file; nothing is
assumed about the material. Lengths given ``*_in_a`` are multiples of the lattice parameter
that the ``equilibrium`` stage finds for the model (or of ``material.lattice_parameter_A``
when that stage is disabled).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Vec3 = tuple[int, int, int]
Size3 = tuple[int, int, int]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MaterialSpec(_Strict):
    symbol: str = Field(min_length=1, max_length=3)
    lattice: Literal["bcc", "fcc", "sc"]
    lattice_parameter_A: float = Field(gt=0, description="Starting guess (or the value used).")


class RelaxSettings(_Strict):
    fmax_eV_A: float = Field(default=0.01, gt=0)
    max_steps: int = Field(default=500, ge=1)
    optimizer: Literal["BFGS", "FIRE", "LBFGS"] = "BFGS"
    energy_plateau_meV_atom: float | None = Field(
        default=None,
        gt=0,
        description="Opt-in: accept a relaxation that misses fmax when the energy over the last "
        "plateau_window steps stays within this band. For models whose energy has kinks (ReLU "
        "activations), where minima sit on a kink and the force never vanishes. Counted as "
        "plateau_relaxations in the run summary.",
    )
    plateau_window: int = Field(default=50, ge=5)


class EquilibriumStage(_Strict):
    enabled: bool = True
    supercell: Size3 = (2, 2, 2)
    linear_strains: list[float] = Field(
        default_factory=lambda: [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03], min_length=5
    )
    relax_positions: bool = False

    @field_validator("linear_strains")
    @classmethod
    def _strains(cls, v: list[float]) -> list[float]:
        if len(set(v)) != len(v) or any(not -0.1 < s < 0.1 for s in v):
            raise ValueError("linear strains must be distinct and in (-0.1, 0.1)")
        return sorted(v)


class PhononStage(_Strict):
    enabled: bool = False
    supercell: Size3 = (3, 3, 3)
    displacements_A: list[float] = Field(default_factory=lambda: [0.01], min_length=1)
    imaginary_tol_THz: float = Field(default=0.3, gt=0)
    max_residual_force_eV_A: float = Field(default=0.01, gt=0)
    thermo_temperatures_K: list[float] = Field(
        default_factory=lambda: [100.0, 300.0, 600.0, 1000.0, 1500.0, 2000.0]
    )
    qha_linear_strains: list[float] = Field(default_factory=list)
    qha_temperatures_K: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _qha(self) -> PhononStage:
        if self.qha_linear_strains and len(set(self.qha_linear_strains)) < 5:
            raise ValueError("QHA needs at least five distinct volumes")
        if bool(self.qha_linear_strains) != bool(self.qha_temperatures_K):
            raise ValueError("give both qha_linear_strains and qha_temperatures_K, or neither")
        return self


class SurfaceStage(_Strict):
    enabled: bool = False
    millers: list[Vec3] = Field(min_length=1)
    layer_counts: list[int] = Field(min_length=3)
    vacuum_A: float = Field(default=15.0, gt=0)
    fix_central_layers: int = Field(default=0, ge=0)
    max_fit_disagreement_J_m2: float = Field(default=0.05, gt=0)


class StackingFaultStage(_Strict):
    """Generalized stacking fault along a path in the fault plane (cell x-y, normal z)."""

    enabled: bool = False
    name: str = "gsf"
    directions: tuple[Vec3, Vec3, Vec3]
    size: Size3
    path_in_a: tuple[float, float]
    n_points: int = Field(default=11, ge=5)
    lattice_translation: bool = Field(
        default=True, description="The path is a lattice vector: gamma(1) must equal gamma(0)."
    )
    max_closure_J_m2: float = Field(default=0.02, gt=0)


class GrainBoundaryStage(_Strict):
    enabled: bool = False
    name: str = "gb"
    axis: Vec3
    normal: Vec3
    size: Size3 = (1, 1, 4)
    n_shift: tuple[int, int] = (3, 3)
    overlap_fractions: list[float] = Field(default_factory=lambda: [0.4, 0.7], min_length=1)


class LoopStage(_Strict):
    enabled: bool = False
    kind: Literal["vacancy", "interstitial"]
    burgers_in_a: tuple[float, float, float]
    supercell_directions: tuple[Vec3, Vec3, Vec3] | None = None
    supercell: Size3
    radii_A: list[float] = Field(min_length=4)


class AlloyStage(_Strict):
    """Pair cluster expansion fitted to MLIP energies of random occupations, then lattice MC.

    ``species`` and ``compositions`` (fractions per training set) are the alloy definition;
    the host lattice is ``material``.
    """

    enabled: bool = False
    species: list[str] = Field(min_length=2)
    training_compositions: list[list[float]] = Field(min_length=2)
    structures_per_composition: int = Field(default=8, ge=1)
    training_supercell: Size3 = (3, 3, 3)
    relax_training: bool = False
    max_loo_meV_atom: float = Field(default=5.0, gt=0)
    mc_composition: list[float]
    mc_supercell: Size3 = (6, 6, 6)
    mc_temperatures_K: list[float] = Field(min_length=1)
    equilibration_sweeps: int = Field(default=200, ge=0)
    production_sweeps: int = Field(default=800, ge=8)
    seed: int = 0

    @model_validator(mode="after")
    def _fractions(self) -> AlloyStage:
        k = len(self.species)
        for c in [*self.training_compositions, self.mc_composition]:
            if len(c) != k or any(x < 0 for x in c) or abs(sum(c) - 1.0) > 1e-6:
                raise ValueError("each composition needs one nonnegative fraction per species")
        return self


class DiffusionStage(_Strict):
    """MD tracer diffusion with an optional point defect, and an Arrhenius fit."""

    enabled: bool = False
    defect: Literal["none", "vacancy", "dumbbell"] = "dumbbell"
    supercell: Size3 = (5, 5, 5)
    dumbbell_direction: Vec3 = (1, 1, 1)
    dumbbell_half_length_in_a: float = Field(default=0.25, gt=0, lt=0.5)
    temperatures_K: list[float] = Field(min_length=3)
    timestep_fs: float = Field(default=2.0, gt=0, le=10)
    equilibration_steps: int = Field(default=1000, ge=0)
    production_steps: int = Field(default=10000, ge=10)
    sample_every: int = Field(default=10, ge=1)
    friction_inv_ps: float = Field(default=1.0, gt=0)
    equilibration_friction_inv_ps: float = Field(
        default=10.0,
        gt=0,
        description="Strong Langevin friction for equilibration only; production is NVE.",
    )
    max_equilibration_extensions: int = Field(default=2, ge=0)
    n_blocks: int = Field(default=4, ge=2)
    min_msd_A2: float = Field(
        default=4.0,
        gt=0,
        description="Per-atom MSD threshold. With one defect in N atoms the tracer MSD is "
        "about 1/N of the defect's, so lower it for defect-mediated diffusion.",
    )
    seed: int = 0


class MaterialsPropertiesConfig(_Strict):
    material: MaterialSpec
    mlip: dict[str, Any]
    output_dir: Path
    relaxation: RelaxSettings = RelaxSettings()
    equilibrium: EquilibriumStage = EquilibriumStage()
    phonons: PhononStage = PhononStage()
    surfaces: SurfaceStage | None = None
    stacking_faults: list[StackingFaultStage] = Field(default_factory=list)
    grain_boundaries: list[GrainBoundaryStage] = Field(default_factory=list)
    loops: LoopStage | None = None
    alloy: AlloyStage | None = None
    diffusion: DiffusionStage | None = None

    @model_validator(mode="after")
    def _unique_names(self) -> MaterialsPropertiesConfig:
        names = [s.name for s in self.stacking_faults] + [g.name for g in self.grain_boundaries]
        if len(set(names)) != len(names):
            raise ValueError("stacking-fault and grain-boundary names must be unique")
        return self


def load_materials_properties_config(
    path: str | Path, *, mlip: Mapping[str, Any] | None = None
) -> MaterialsPropertiesConfig:
    """Read the YAML file; ``${VAR}`` expands from the environment and ``vars:``.

    The ``mlip`` block is validated with the backend's own config (so HydraGNN head and
    source checks apply), and ``output_dir`` resolves against the file's directory. A file
    without an ``mlip`` block loads with an empty one. A caller that supplies the model (the
    agent executor uses the run's MLIP selection) passes it as ``mlip``: the file's own block
    is then neither expanded nor validated, so its unset variables do not matter.
    """
    import yaml

    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.core.yamlio import load_yaml_mapping
    from matsim_agents.execution.variables import expand_variables, variable_defaults

    path = Path(path).expanduser().resolve()
    data = load_yaml_mapping(path)
    defaults = variable_defaults(data.get("vars"), source=path)
    body = {k: v for k, v in data.items() if k not in {"vars", "mlip"}}
    body = yaml.safe_load(expand_variables(yaml.safe_dump(body), defaults, source=path))
    if mlip is not None:
        mlip = dict(mlip)
    else:
        mlip = load_mlip_config(path).model_dump(mode="json") if "mlip" in data else {}
    out = Path(str(body.get("output_dir", "properties-output"))).expanduser()
    body["output_dir"] = out if out.is_absolute() else (path.parent / out).resolve()
    body["mlip"] = mlip
    return MaterialsPropertiesConfig.model_validate(body)


__all__ = [
    "AlloyStage",
    "DiffusionStage",
    "EquilibriumStage",
    "GrainBoundaryStage",
    "LoopStage",
    "MaterialSpec",
    "MaterialsPropertiesConfig",
    "PhononStage",
    "RelaxSettings",
    "StackingFaultStage",
    "SurfaceStage",
    "load_materials_properties_config",
]
