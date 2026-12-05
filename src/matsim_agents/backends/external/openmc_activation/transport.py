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

"""Fixed-source neutron transport with an explicitly specified OpenMC model."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.backends.external.spectra_pka.spectrum import from_groups
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.core.yamlio import load_yaml_mapping


class SlabSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["slab"]
    composition: dict[str, float]
    # Optional explicit isotope fractions within an element (mass number -> fraction summing
    # to 1), shaped like the SPECTRA-PKA campaign's isotope_overrides. Elements not listed use
    # OpenMC's natural abundances. Declare the same isotopics in both tools so they agree.
    isotope_overrides: dict[str, dict[int, float]] = {}
    density_g_cm3: float = Field(gt=0, allow_inf_nan=False)
    dimensions_cm: tuple[float, float, float]
    domain_dimensions_cm: tuple[float, float, float]
    source_position_cm: tuple[float, float, float]
    source_direction: tuple[float, float, float]
    source_energy_eV: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _valid(self) -> SlabSpec:
        if not self.composition or any(
            not math.isfinite(value) or value <= 0 for value in self.composition.values()
        ):
            raise ValueError("composition must contain positive finite atom fractions")
        if not math.isclose(sum(self.composition.values()), 1, abs_tol=1e-6):
            raise ValueError("composition atom fractions must sum to 1")
        for element, isotopes in self.isotope_overrides.items():
            if element not in self.composition:
                raise ValueError(
                    f"isotope_overrides names {element}, which is not in the composition"
                )
            if not isotopes or any(
                mass <= 0 or not math.isfinite(value) or value <= 0
                for mass, value in isotopes.items()
            ):
                raise ValueError(
                    f"isotope_overrides for {element} needs positive mass numbers and fractions"
                )
            if not math.isclose(sum(isotopes.values()), 1, abs_tol=1e-6):
                raise ValueError(f"isotope_overrides for {element} must sum to 1")
        if any(
            not math.isfinite(value) or value <= 0
            for value in (*self.dimensions_cm, *self.domain_dimensions_cm)
        ):
            raise ValueError("slab dimensions must be positive and finite")
        if any(a >= b for a, b in zip(self.dimensions_cm, self.domain_dimensions_cm, strict=True)):
            raise ValueError("domain must be larger than the slab on every axis")
        if any(
            not math.isfinite(value) for value in (*self.source_position_cm, *self.source_direction)
        ):
            raise ValueError("source coordinates and direction must be finite")
        if not any(self.source_direction):
            raise ValueError("source direction must be nonzero")
        if any(
            abs(position) >= size / 2
            for position, size in zip(
                self.source_position_cm, self.domain_dimensions_cm, strict=True
            )
        ):
            raise ValueError("source position must be strictly inside the domain")
        if all(
            abs(position) <= size / 2
            for position, size in zip(self.source_position_cm, self.dimensions_cm, strict=True)
        ):
            raise ValueError("source position must be outside the slab")
        return self


def _check_composition(
    composition: dict[str, float], isotope_overrides: dict[str, dict[int, float]]
) -> None:
    if not composition or any(
        not math.isfinite(value) or value <= 0 for value in composition.values()
    ):
        raise ValueError("composition must contain positive finite fractions")
    if not math.isclose(sum(composition.values()), 1, abs_tol=1e-6):
        raise ValueError("composition fractions must sum to 1")
    for element, isotopes in isotope_overrides.items():
        if element not in composition:
            raise ValueError(f"isotope_overrides names {element}, which is not in the composition")
        if not isotopes or any(
            mass <= 0 or not math.isfinite(value) or value <= 0 for mass, value in isotopes.items()
        ):
            raise ValueError(
                f"isotope_overrides for {element} needs positive mass numbers and fractions"
            )
        if not math.isclose(sum(isotopes.values()), 1, abs_tol=1e-6):
            raise ValueError(f"isotope_overrides for {element} must sum to 1")


class ComponentSpec(BaseModel):
    """One homogeneous material inside a layer, with its share of the layer's volume."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    composition: dict[str, float]
    fraction_type: Literal["ao", "wo"] = "ao"
    isotope_overrides: dict[str, dict[int, float]] = {}
    density_g_cm3: float = Field(gt=0, allow_inf_nan=False)
    volume_fraction: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def _valid(self) -> ComponentSpec:
        _check_composition(self.composition, self.isotope_overrides)
        if self.isotope_overrides and self.fraction_type != "ao":
            raise ValueError("isotope_overrides require fraction_type ao")
        return self


class LayerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    thickness_cm: float = Field(gt=0, allow_inf_nan=False)
    components: tuple[ComponentSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _valid(self) -> LayerSpec:
        if not math.isclose(sum(c.volume_fraction for c in self.components), 1, abs_tol=1e-6):
            raise ValueError(f"layer {self.name}: component volume fractions must sum to 1")
        return self


class LayeredSlabSpec(BaseModel):
    """Planar stack of layers along +z with a plane neutron source in a vacuum gap in front.

    Lateral faces are reflective (an infinite 1D stack) and the back face is vacuum. The flux is
    tallied in ``tally_layer``, which must be a single homogeneous component so its composition
    and isotopics can be checked against the PKA campaign.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["layered_slab"]
    layers: tuple[LayerSpec, ...] = Field(min_length=1)
    tally_layer: str
    lateral_dimensions_cm: tuple[float, float]
    source_gap_cm: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    source_energy_eV: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _valid(self) -> LayeredSlabSpec:
        names = [layer.name for layer in self.layers]
        if len(set(names)) != len(names):
            raise ValueError("layer names must be unique")
        if self.tally_layer not in names:
            raise ValueError("tally_layer is not one of the layers")
        if len(self.layers[names.index(self.tally_layer)].components) != 1:
            raise ValueError("tally_layer must be a single homogeneous component")
        if any(not math.isfinite(value) or value <= 0 for value in self.lateral_dimensions_cm):
            raise ValueError("lateral dimensions must be positive and finite")
        return self

    @property
    def tally_component(self) -> ComponentSpec:
        return next(layer for layer in self.layers if layer.name == self.tally_layer).components[0]

    @property
    def tally_volume_cm3(self) -> float:
        layer = next(layer for layer in self.layers if layer.name == self.tally_layer)
        return self.lateral_dimensions_cm[0] * self.lateral_dimensions_cm[1] * layer.thickness_cm


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["model"]
    geometry: Path
    materials: Path
    settings: Path
    tally_cell_id: int = Field(gt=0)
    volume_cm3: float = Field(gt=0, allow_inf_nan=False)
    composition: dict[str, float]

    @model_validator(mode="after")
    def _valid(self) -> ModelSpec:
        if not self.composition or any(
            not math.isfinite(value) or value <= 0 for value in self.composition.values()
        ):
            raise ValueError("composition must contain positive finite atom fractions")
        if not math.isclose(sum(self.composition.values()), 1, abs_tol=1e-6):
            raise ValueError("composition atom fractions must sum to 1")
        return self


class TransportSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: SlabSpec | LayeredSlabSpec | ModelSpec = Field(discriminator="kind")
    cross_sections: Path
    executable: Path
    energy_boundaries_eV: tuple[float, ...] = Field(min_length=2)
    source_rate_per_s: float = Field(gt=0, allow_inf_nan=False)
    particles: int = Field(gt=0, strict=True)
    batches: int = Field(ge=2, strict=True)
    seed: int = Field(gt=0, strict=True)
    identity: str = Field(min_length=1)

    @model_validator(mode="after")
    def _valid(self) -> TransportSpec:
        if any(not math.isfinite(value) or value <= 0 for value in self.energy_boundaries_eV):
            raise ValueError("energy boundaries must be positive and finite")
        if any(
            a >= b
            for a, b in zip(self.energy_boundaries_eV, self.energy_boundaries_eV[1:], strict=False)
        ):
            raise ValueError("energy boundaries must strictly increase")
        return self


def load_transport_spec(path: Path) -> TransportSpec:
    data = load_yaml_mapping(path)
    base = path.resolve().parent

    def absolute(value: str) -> str:
        candidate = Path(os.path.expandvars(value))
        return str(candidate if candidate.is_absolute() else (base / candidate).resolve())

    for field in ("cross_sections", "executable"):
        if field in data:
            data[field] = absolute(data[field])
    model = data.get("model")
    if isinstance(model, dict) and model.get("kind") == "model":
        for field in ("geometry", "materials", "settings"):
            if field in model:
                model[field] = absolute(model[field])
    return TransportSpec.model_validate(data)


def _slab_model(openmc, spec: SlabSpec):
    material = openmc.Material()
    for element, fraction in spec.composition.items():
        isotopes = spec.isotope_overrides.get(element)
        if isotopes is None:
            material.add_element(element, fraction, percent_type="ao")
            continue
        for mass, within in isotopes.items():
            material.add_nuclide(f"{element}{mass}", fraction * within, percent_type="ao")
    material.set_density("g/cm3", spec.density_g_cm3)
    width, height, depth = spec.dimensions_cm
    region = (
        +openmc.XPlane(x0=-width / 2)
        & -openmc.XPlane(x0=width / 2)
        & +openmc.YPlane(y0=-height / 2)
        & -openmc.YPlane(y0=height / 2)
        & +openmc.ZPlane(z0=-depth / 2)
        & -openmc.ZPlane(z0=depth / 2)
    )
    cell = openmc.Cell(fill=material, region=region)
    outer_width, outer_height, outer_depth = spec.domain_dimensions_cm
    domain = (
        +openmc.XPlane(x0=-outer_width / 2, boundary_type="vacuum")
        & -openmc.XPlane(x0=outer_width / 2, boundary_type="vacuum")
        & +openmc.YPlane(y0=-outer_height / 2, boundary_type="vacuum")
        & -openmc.YPlane(y0=outer_height / 2, boundary_type="vacuum")
        & +openmc.ZPlane(z0=-outer_depth / 2, boundary_type="vacuum")
        & -openmc.ZPlane(z0=outer_depth / 2, boundary_type="vacuum")
    )
    outside = openmc.Cell(region=domain & ~region)
    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(spec.source_position_cm),
        angle=openmc.stats.Monodirectional(spec.source_direction),
        energy=openmc.stats.Discrete([spec.source_energy_eV], [1.0]),
    )
    return openmc.Model(
        openmc.Geometry([cell, outside]), openmc.Materials([material]), settings
    ), cell


def _component_material(openmc, spec: ComponentSpec):
    material = openmc.Material()
    for element, fraction in spec.composition.items():
        isotopes = spec.isotope_overrides.get(element)
        if isotopes is None:
            material.add_element(element, fraction, percent_type=spec.fraction_type)
            continue
        for mass, within in isotopes.items():
            material.add_nuclide(f"{element}{mass}", fraction * within, percent_type="ao")
    material.set_density("g/cm3", spec.density_g_cm3)
    return material


def _layered_slab_model(openmc, spec: LayeredSlabSpec):
    width, height = spec.lateral_dimensions_cm

    def lateral(boundary_type: str = "reflective"):
        return (
            +openmc.XPlane(x0=-width / 2, boundary_type=boundary_type)
            & -openmc.XPlane(x0=width / 2, boundary_type=boundary_type)
            & +openmc.YPlane(y0=-height / 2, boundary_type=boundary_type)
            & -openmc.YPlane(y0=height / 2, boundary_type=boundary_type)
        )

    gap = spec.source_gap_cm
    edges = [0.0]
    for layer in spec.layers:
        edges.append(edges[-1] + layer.thickness_cm)
    planes = [openmc.ZPlane(z0=-gap, boundary_type="vacuum")]
    planes += [openmc.ZPlane(z0=z) for z in edges[:-1]]
    planes.append(openmc.ZPlane(z0=edges[-1], boundary_type="vacuum"))
    # planes[0] is the vacuum front, planes[1] the wall (z=0) ... planes[-1] the vacuum back.
    lateral_region = lateral()
    cells = [openmc.Cell(name="vacuum-gap", region=lateral_region & +planes[0] & -planes[1])]
    materials = []
    tally_cell = None
    for index, layer in enumerate(spec.layers):
        parts = [_component_material(openmc, component) for component in layer.components]
        if len(parts) == 1:
            material = parts[0]
        else:
            material = openmc.Material.mix_materials(
                parts, [c.volume_fraction for c in layer.components], "vo"
            )
        materials.append(material)
        cell = openmc.Cell(
            name=layer.name,
            fill=material,
            region=lateral_region & +planes[index + 1] & -planes[index + 2],
        )
        cells.append(cell)
        if layer.name == spec.tally_layer:
            tally_cell = cell
    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    half = min(gap, 0.2) / 2
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(
            (-width / 2, -height / 2, -gap / 2 - half), (width / 2, height / 2, -gap / 2 + half)
        ),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([spec.source_energy_eV], [1.0]),
    )
    model = openmc.Model(openmc.Geometry(cells), openmc.Materials(materials), settings)
    return model, tally_cell


def _validate_model_material(openmc, cell, expected: dict[str, float]) -> None:
    if not isinstance(cell.fill, openmc.Material):
        raise ValueError("tally cell must be directly filled by a material")
    numbers = cell.fill.get_nuclide_atom_densities()
    by_element: dict[str, float] = {}
    for nuclide, density in numbers.items():
        symbol = openmc.data.ATOMIC_SYMBOL[openmc.data.zam(nuclide)[0]]
        by_element[symbol] = by_element.get(symbol, 0.0) + density
    total = sum(by_element.values())
    if total <= 0 or set(by_element) != set(expected):
        raise ValueError("tally cell material does not match the declared composition")
    if any(
        not math.isclose(by_element[element] / total, fraction, abs_tol=1e-6)
        for element, fraction in expected.items()
    ):
        raise ValueError("tally cell material does not match the declared composition")


def _elemental_composition(openmc, material) -> dict[str, float]:
    """Atom fraction of each element in the tally material, as OpenMC actually built it."""
    by_element: dict[str, float] = {}
    for nuclide, density in material.get_nuclide_atom_densities().items():
        symbol = openmc.data.ATOMIC_SYMBOL[openmc.data.zam(nuclide)[0]]
        by_element[symbol] = by_element.get(symbol, 0.0) + float(density)
    total = sum(by_element.values())
    return {element: value / total for element, value in by_element.items()}


def _isotopic_composition(openmc, material) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, float]] = {}
    for name, density in material.get_nuclide_atom_densities().items():
        number, mass, state = openmc.data.zam(name)
        if state:
            raise ValueError("metastable nuclides are not supported in the tally material")
        symbol = openmc.data.ATOMIC_SYMBOL[number]
        grouped.setdefault(symbol, {})[str(mass)] = density
    return {
        element: {mass: float(density / sum(values.values())) for mass, density in values.items()}
        for element, values in grouped.items()
    }


def _nuclear_data_hashes(openmc, model, cross_sections: Path) -> dict[str, str]:
    needed: set[tuple[str, str]] = set()
    for material in model.geometry.get_all_materials().values():
        needed.update(("neutron", name) for name in material.get_nuclides())
        needed.update(
            ("thermal", element.attrib["name"])
            for element in material.to_xml_element().findall("sab")
        )
    if not needed:
        raise ValueError("transport model has no nuclide data")
    hashes = {}
    resolved: set[tuple[str, str]] = set()
    for library in openmc.data.DataLibrary.from_xml(str(cross_sections)).libraries:
        provided = {(library["type"], name) for name in library["materials"]} & needed
        if provided:
            if provided & resolved:
                raise ValueError(f"duplicate nuclear data entries: {sorted(provided & resolved)}")
            path = Path(library["path"]).resolve()
            if not path.is_file():
                raise ValueError(f"nuclear data file is missing: {path}")
            hashes[str(path)] = sha256_file(path)
            resolved.update(provided)
    if needed - resolved:
        raise ValueError(f"nuclear data are missing for {sorted(needed - resolved)}")
    return hashes


def run_transport(spec: TransportSpec, output_dir: Path) -> Path:
    """Run fixed-source transport and write group-integrated flux in SPECTRA-PKA JSON format."""
    for path in (spec.cross_sections, spec.executable):
        if not path.is_file():
            raise ValueError(f"required OpenMC input is missing: {path}")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"transport output directory is not empty: {output_dir}")
    import openmc

    inputs = {
        "cross_sections.xml": sha256_file(spec.cross_sections),
        "openmc_executable": sha256_file(spec.executable),
    }
    if isinstance(spec.model, SlabSpec):
        model, cell = _slab_model(openmc, spec.model)
        volume = math.prod(spec.model.dimensions_cm)
    elif isinstance(spec.model, LayeredSlabSpec):
        model, cell = _layered_slab_model(openmc, spec.model)
        volume = spec.model.tally_volume_cm3
    else:
        for path in (spec.model.geometry, spec.model.materials, spec.model.settings):
            if not path.is_file():
                raise ValueError(f"OpenMC model input is missing: {path}")
            inputs[str(path)] = sha256_file(path)
        model = openmc.Model.from_xml(
            geometry=spec.model.geometry,
            materials=spec.model.materials,
            settings=spec.model.settings,
            tallies=output_dir / "no-tallies.xml",
            plots=output_dir / "no-plots.xml",
        )
        if model.settings.run_mode != "fixed source":
            raise ValueError("OpenMC model must use fixed-source mode")
        if any(
            isinstance(universe, openmc.DAGMCUniverse)
            for universe in model.geometry.get_all_universes().values()
        ):
            raise ValueError("external DAGMC geometry is not supported")
        if model.settings.weight_windows_file or model.settings.surf_source_read:
            raise ValueError(
                "external OpenMC weight-window or surface-source files are not supported"
            )
        cell = model.geometry.get_all_cells().get(spec.model.tally_cell_id)
        if cell is None:
            raise ValueError("tally cell ID is not in the supplied OpenMC model")
        _validate_model_material(openmc, cell, spec.model.composition)
        volume = spec.model.volume_cm3
    model.materials.cross_sections = str(spec.cross_sections.resolve())
    sources = model.settings.source
    if not sources or any(
        not isinstance(source, openmc.IndependentSource) or source.particle != "neutron"
        for source in sources
    ):
        raise ValueError("transport requires explicitly declared independent neutron sources")
    inputs.update(_nuclear_data_hashes(openmc, model, spec.cross_sections))
    model.settings.particles = spec.particles
    model.settings.batches = spec.batches
    model.settings.seed = spec.seed
    model.settings.statepoint = {"batches": [spec.batches]}
    tally = openmc.Tally(name="matsim_neutron_flux")
    tally.filters = [
        openmc.CellFilter(cell),
        openmc.EnergyFilter(spec.energy_boundaries_eV),
        openmc.ParticleFilter(["neutron"]),
    ]
    tally.scores = ["flux"]
    model.tallies = openmc.Tallies([tally])
    output_dir.mkdir(parents=True, exist_ok=True)
    statepoint = Path(model.run(cwd=output_dir, openmc_exec=str(spec.executable.resolve())))
    with openmc.StatePoint(statepoint) as result:
        saved = result.get_tally(name="matsim_neutron_flux")
        mean = np.asarray(saved.mean).reshape(-1)
        deviation = np.asarray(saved.std_dev).reshape(-1)
    for path, digest in inputs.items():
        if path not in {"cross_sections.xml", "openmc_executable"} and (
            not Path(path).is_file() or sha256_file(path) != digest
        ):
            raise ValueError(f"transport input changed during execution: {path}")
    if sha256_file(spec.cross_sections) != inputs["cross_sections.xml"]:
        raise ValueError("OpenMC cross-section index changed during execution")
    if sha256_file(spec.executable) != inputs["openmc_executable"]:
        raise ValueError("OpenMC executable changed during execution")
    if len(mean) != len(spec.energy_boundaries_eV) - 1 or len(deviation) != len(mean):
        raise ValueError("OpenMC tally dimensions do not match energy bins")
    if not np.all(np.isfinite(deviation)) or np.any(deviation < 0):
        raise ValueError("OpenMC tally uncertainty is invalid")
    scale = spec.source_rate_per_s / volume
    spectrum = from_groups(
        spec.energy_boundaries_eV,
        mean * scale,
        identity=spec.identity,
        source="external_transport",
    )
    doc = {
        "identity": spec.identity,
        "energy_boundaries": list(spectrum.boundaries_eV),
        "energy_units": "eV",
        "flux": list(spectrum.group_flux),
        "flux_units": "n/cm2/s",
        "value_kind": "integrated",
        "normalization": "absolute",
        "provenance": {
            "source": "matsim-openmc-transport",
            "openmc_version": openmc.__version__,
            "input_sha256": inputs,
            "statepoint_sha256": sha256_file(statepoint),
            "source_rate_per_s": spec.source_rate_per_s,
            "tally_volume_cm3": volume,
            "flux_standard_deviation": (deviation * scale).tolist(),
            "model": spec.model.model_dump(mode="json"),
            "tally_composition": _elemental_composition(openmc, cell.fill),
            "isotopic_composition": _isotopic_composition(openmc, cell.fill),
            "particles": spec.particles,
            "batches": spec.batches,
            "seed": spec.seed,
            "qualification": "unvalidated",
        },
    }
    destination = output_dir / "neutron-spectrum.json"
    atomic_write_text(destination, json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return destination
