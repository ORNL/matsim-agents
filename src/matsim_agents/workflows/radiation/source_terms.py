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

"""Build exploratory spectrum-weighted source terms from cascade ensembles."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from ase import Atoms
from ase.data import chemical_symbols
from ase.io.jsonio import decode
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.defects.ensemble import weighted_estimate
from matsim_agents.science.defects.source_terms import (
    YieldBin,
    YieldTable,
    cluster_source_term,
    pka_weighted_source,
)
from matsim_agents.science.defects.survival import summarize_surviving_defects
from matsim_agents.science.defects.wigner_seitz import wigner_seitz_analysis
from matsim_agents.science.irradiation.contracts import (
    RATE_BASIS_PER_ATOM_PER_S,
    ContractError,
    PKASpectrum,
)
from matsim_agents.science.kinetics.cluster_dynamics import ClusterState

Observable = Literal["vacancies", "interstitials", "frenkel_pairs"]
_FIELDS = {
    "vacancies": "n_vacancies",
    "interstitials": "n_interstitials",
    "frenkel_pairs": "n_frenkel_pairs",
}
_CLUSTER_FIELDS = {
    "vacancies": "largest_vacancy_cluster",
    "interstitials": "largest_interstitial_cluster",
}


class InsufficientSourceCoverage(ContractError):
    """The available cascades cannot produce a source under the configured coverage policy."""


class UnsupportedProductSource(InsufficientSourceCoverage):
    """A species-blind source mapping cannot represent these reaction products."""


class ClusterSourceSpec(BaseModel):
    """Explicit mapping of one defect observable into a cluster state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: ClusterState
    n_target_atoms: float = Field(gt=0, allow_inf_nan=False)
    reservoir: str = Field(min_length=1)


class PairClass(BaseModel):
    """A user-defined geometric class, not evidence that a pair is bound."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    vacancy_element: str
    interstitial_element: str
    min_separation_A: float = Field(ge=0, allow_inf_nan=False)
    max_separation_A: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _valid(self) -> PairClass:
        if self.vacancy_element not in chemical_symbols[1:]:
            raise ValueError("pair class vacancy_element must be a chemical element")
        if self.interstitial_element not in chemical_symbols[1:]:
            raise ValueError("pair class interstitial_element must be a chemical element")
        if self.max_separation_A <= self.min_separation_A:
            raise ValueError("pair class maximum separation must exceed its minimum")
        return self


class PairSourceSpec(BaseModel):
    """Disjoint geometric pair classes and the shared source normalization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classes: tuple[PairClass, ...] = Field(min_length=1)
    n_target_atoms: float = Field(gt=0, allow_inf_nan=False)
    reservoir: str = Field(min_length=1)
    justification: str = Field(min_length=1)

    @model_validator(mode="after")
    def _disjoint(self) -> PairSourceSpec:
        if not self.justification.strip():
            raise ValueError("pair class justification is required")
        if len({item.name for item in self.classes}) != len(self.classes):
            raise ValueError("pair class names must be unique")
        for i, first in enumerate(self.classes):
            for second in self.classes[i + 1 :]:
                if (
                    first.vacancy_element == second.vacancy_element
                    and first.interstitial_element == second.interstitial_element
                    and max(first.min_separation_A, second.min_separation_A)
                    < min(first.max_separation_A, second.max_separation_A)
                ):
                    raise ValueError("pair classes with the same elements must not overlap")
        return self


class CascadeSourceSpec(BaseModel):
    """Explicit statistics and missing-bin policy for exploratory source estimates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observables: tuple[Observable, ...] = Field(min_length=1)
    minimum_bin_realizations: StrictInt = Field(ge=2)
    on_uncovered: Literal["error", "exclude"]
    spectrum_relative_sigma: float = Field(ge=0, allow_inf_nan=False)
    cluster_sources: dict[Observable, ClusterSourceSpec] = Field(default_factory=dict)
    pair_source: PairSourceSpec | None = None
    species_interstitial_sources: dict[str, ClusterSourceSpec] = Field(default_factory=dict)
    species_substitutional_sources: dict[str, ClusterSourceSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_observables(self) -> CascadeSourceSpec:
        if len(set(self.observables)) != len(self.observables):
            raise ValueError("source observables must be unique")
        if set(self.cluster_sources) - set(self.observables):
            raise ValueError("cluster source mappings require a requested observable")
        if "frenkel_pairs" in self.cluster_sources:
            raise ValueError("Frenkel-pair counts do not identify a paired cluster state")
        for observable, mapping in self.cluster_sources.items():
            check_unit_defect_mapping(observable, mapping)
        species_mappings = (
            self.species_interstitial_sources,
            self.species_substitutional_sources,
        )
        if any(species_mappings):
            if "interstitials" not in self.observables:
                raise ValueError("species sources require the interstitials observable")
            if self.pair_source is not None:
                raise ValueError("species sources cannot be combined with geometric pair sources")
            check_species_mappings(*species_mappings)
        return self


UNIT_DEFECT_STATES = {"vacancies": (1, 0), "interstitials": (0, 1)}


def check_unit_defect_mapping(observable: str, mapping: ClusterSourceSpec) -> None:
    """A defect-count source must map to the matching unit vacancy or interstitial state."""
    if observable == "frenkel_pairs":
        raise ValueError("Frenkel-pair counts do not identify a paired cluster state")
    expected = UNIT_DEFECT_STATES.get(observable)
    if expected is None:
        raise ValueError(
            f"no unit defect state for {observable!r}; use one of {sorted(UNIT_DEFECT_STATES)}"
        )
    state = mapping.state
    if (
        (state.n_vacancies, state.n_interstitials) != expected
        or state.n_helium
        or state.n_hydrogen
        or state.solutes
    ):
        raise ValueError(f"{observable} source needs a matching unit defect state")


def species_inventory(element: str, interstitial: bool) -> dict[str, int]:
    """The inventory of one atom of ``element`` on an interstitial or a lattice site."""
    if element not in chemical_symbols[1:]:
        raise ValueError(f"invalid species source element {element!r}")
    expected = {element: 1}
    if interstitial and element not in {"H", "He"}:
        expected["I"] = 1
    return expected


def check_species_mappings(
    interstitial_sources: dict[str, ClusterSourceSpec],
    substitutional_sources: dict[str, ClusterSourceSpec],
) -> None:
    """Each species mapping must hold exactly one atom of its element; states must be distinct."""
    species_mappings = (interstitial_sources, substitutional_sources)
    keys = [mapping.state.key for mappings in species_mappings for mapping in mappings.values()]
    if len(set(keys)) != len(keys):
        raise ValueError("species source classes require distinct cluster states")
    for interstitial, mappings in zip((True, False), species_mappings, strict=True):
        for element, mapping in mappings.items():
            if mapping.state.inventory != species_inventory(element, interstitial):
                raise ValueError(f"species source {element} has incompatible state inventory")


def classify_pair_record(
    reference: Atoms, current: Atoms, record: dict, spec: PairSourceSpec
) -> dict[str, Any]:
    """Classify the existing minimum-total-distance matching against explicit pair classes."""
    ws = wigner_seitz_analysis(reference, current)
    if ws.n_ambiguous:
        raise ValueError(f"cascade {record['id']} has ambiguous Wigner-Seitz assignments")
    saved = json.loads(json.dumps(asdict(ws)))
    if not _same_evidence(saved, record["wigner_seitz"]) or (
        ws.n_vacancies != record["n_vacancies"]
        or ws.n_interstitials != record["n_interstitials"]
        or ws.n_frenkel_pairs != record["n_frenkel_pairs"]
    ):
        raise ValueError(f"cascade {record['id']} Wigner-Seitz evidence does not match structures")
    summary = summarize_surviving_defects(
        reference,
        current,
        ws,
        cluster_cutoff=1.05 * float(record["a"]),
        cluster_justification="cascade analysis cutoff",
    )
    clustered_vacancies = {
        ws.vacant_sites[index]
        for cluster in summary.vacancy_clusters
        if len(cluster) > 1
        for index in cluster
    }
    clustered_interstitials = {
        ws.interstitial_atoms[index]
        for cluster in summary.interstitial_clusters
        if len(cluster) > 1
        for index in cluster
    }
    if (
        max((len(cluster) for cluster in summary.vacancy_clusters), default=0)
        != record["largest_vacancy_cluster"]
        or max((len(cluster) for cluster in summary.interstitial_clusters), default=0)
        != record["largest_interstitial_cluster"]
    ):
        raise ValueError(f"cascade {record['id']} cluster evidence does not match structures")
    counts = dict.fromkeys((item.name for item in spec.classes), 0)
    assignments = []
    for pair, recorded in zip(
        ws.frenkel_pairs, record["wigner_seitz"]["frenkel_pairs"], strict=True
    ):
        separation = float(recorded["separation"])
        vacancy_element = reference[pair.vacancy_site].symbol
        interstitial_element = current[pair.interstitial_atom].symbol
        matched = next(
            (
                item
                for item in spec.classes
                if item.vacancy_element == vacancy_element
                and item.interstitial_element == interstitial_element
                and item.min_separation_A <= separation < item.max_separation_A
            ),
            None,
        )
        if matched is None:
            continue
        if (
            pair.vacancy_site in clustered_vacancies
            or pair.interstitial_atom in clustered_interstitials
        ):
            raise ValueError(
                f"cascade {record['id']} pair class {matched.name} contains clustered defects"
            )
        counts[matched.name] += 1
        assignments.append(
            {
                "class": matched.name,
                "vacancy_site": pair.vacancy_site,
                "interstitial_atom": pair.interstitial_atom,
                "separation_A": separation,
            }
        )
    return {"counts": counts, "assignments": assignments}


def _same_evidence(expected: Any, actual: Any) -> bool:
    if isinstance(expected, float):
        return (
            isinstance(actual, (float, int))
            and not isinstance(actual, bool)
            and math.isfinite(actual)
            and math.isclose(expected, actual, rel_tol=0, abs_tol=1e-8)
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and expected.keys() == actual.keys()
            and all(_same_evidence(value, actual[key]) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, (list, tuple))
            and len(expected) == len(actual)
            and all(_same_evidence(a, b) for a, b in zip(expected, actual, strict=True))
        )
    return type(expected) is type(actual) and expected == actual


def _read_pair_structures(tasks_dir: Path, record: dict) -> tuple[Atoms, Atoms]:
    structures = []
    for role in ("reference", "final"):
        artifact = record["defect_structures"][role]
        path = tasks_dir / artifact["path"]
        if not path.is_file() or sha256_file(path) != artifact["sha256"]:
            raise ValueError(f"{path}: cascade {role} structure is missing or changed")
        atoms = decode(path.read_text())
        if not isinstance(atoms, Atoms):
            raise ValueError(f"{path}: cascade {role} is not an ASE structure")
        structures.append(atoms)
    return structures[0], structures[1]


def build_cascade_sources(
    spectrum: PKASpectrum,
    records: list[dict],
    spec: CascadeSourceSpec,
    *,
    temperature_K: float,
    cascade_provenance: str,
    tasks_dir: Path | None = None,
) -> dict[str, Any]:
    """Estimate per-bin yields from all usable independent cascades, then weight by PKA rate."""
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate cascade task IDs cannot be used for source terms")
    events = [record["event_id"] for record in records]
    if any(not isinstance(event, str) or not event for event in events) or len(set(events)) != len(
        events
    ):
        raise ValueError("source terms require unique cascade event IDs")
    elements = [entry.species.element for entry in spectrum.spectra]
    indexed = any(entry.product_kind is not None for entry in spectrum.spectra)
    if indexed and any(entry.product_kind is None for entry in spectrum.spectra):
        raise ValueError("reaction-resolved and legacy spectra cannot be mixed")
    species_sources = bool(spec.species_interstitial_sources or spec.species_substitutional_sources)
    if (
        "interstitials" in spec.cluster_sources
        and not species_sources
        and any(
            entry.total_rate > 0
            and (
                entry.product_kind == "emitted_light_ion"
                or (
                    entry.product_kind == "transmutation_daughter"
                    and entry.parent is not None
                    and entry.parent.element != entry.species.element
                )
            )
            for entry in spectrum.spectra
        )
    ):
        raise UnsupportedProductSource(
            "reaction-product cascades can contain gas or transmutant interstitials; total "
            "interstitial counts cannot be mapped to a species-free lattice-interstitial state"
        )
    if species_sources:
        host_elements = set(spectrum.scenario.composition)
        configured = set(spec.species_interstitial_sources) | set(
            spec.species_substitutional_sources
        )
        if configured & host_elements:
            raise UnsupportedProductSource(
                "species source elements must be distinct from the host composition"
            )
        for entry in spectrum.spectra:
            if not entry.total_rate > 0:
                continue  # never sampled, so it produces no species to map
            if entry.product_kind == "emitted_light_ion":
                if entry.species.element not in spec.species_interstitial_sources:
                    raise UnsupportedProductSource(
                        f"missing interstitial source for emitted {entry.species.element}"
                    )
            elif (
                entry.product_kind == "transmutation_daughter"
                and entry.parent is not None
                and entry.parent.element != entry.species.element
                and (
                    entry.species.element not in spec.species_interstitial_sources
                    or entry.species.element not in spec.species_substitutional_sources
                )
            ):
                raise UnsupportedProductSource(
                    f"transmutation product {entry.species.element} requires both "
                    "interstitial and substitutional source mappings"
                )
    if spec.pair_source is not None and any(
        item.interstitial_element in {"H", "He"} for item in spec.pair_source.classes
    ):
        raise UnsupportedProductSource(
            "gas-containing pair classes cannot be mapped to species-free pair states"
        )
    if not indexed and len(set(elements)) != len(elements):
        raise ValueError("source terms cannot combine multiple isotope spectra for one element")
    if spectrum.rate_basis != RATE_BASIS_PER_ATOM_PER_S:
        raise ContractError(
            f"spectrum rate_basis is {spectrum.rate_basis!r}; a source term needs "
            f"{RATE_BASIS_PER_ATOM_PER_S!r}"
        )
    bins: dict[tuple[str, float, float, int | None], list[dict]] = {}
    for record in records:
        if not record["numerically_stable"] or not record["boundary_ok"]:
            continue
        species_index, bin_index = record["spectrum_bin"]
        if (
            isinstance(species_index, bool)
            or not isinstance(species_index, int)
            or not 0 <= species_index < len(spectrum.spectra)
            or isinstance(bin_index, bool)
            or not isinstance(bin_index, int)
            or not 0 <= bin_index < len(spectrum.spectra[species_index].rates)
        ):
            raise ValueError(f"cascade {record['id']} has an invalid spectrum bin")
        entry = spectrum.spectra[species_index]
        key = (
            entry.species.element,
            entry.bin_low_mev[bin_index],
            entry.bin_high_mev[bin_index],
            species_index if indexed else None,
        )
        bins.setdefault(key, []).append(record)

    positive_bins = [
        (entry.species.element, low, high, index if indexed else None)
        for index, entry in enumerate(spectrum.spectra)
        for low, high, rate in zip(entry.bin_low_mev, entry.bin_high_mev, entry.rates, strict=True)
        if rate > 0
    ]
    covered = {
        key for key in positive_bins if len(bins.get(key, ())) >= spec.minimum_bin_realizations
    }
    if not covered:
        raise InsufficientSourceCoverage(
            f"no yield bin has {spec.minimum_bin_realizations} usable cascades"
        )
    uncovered = [key for key in positive_bins if key not in covered]
    if uncovered and spec.on_uncovered == "error":
        element, low, high, index = uncovered[0]
        raise InsufficientSourceCoverage(
            f"no yield covers {element} recoils"
            f"{f' (spectrum index {index})' if indexed else ''} in [{low:g}, {high:g}] MeV "
            f"with {spec.minimum_bin_realizations} usable cascades"
        )

    classified: dict[int, dict[str, Any]] = {}
    species_counts: dict[int, dict[str, dict[str, int]]] = {}
    if species_sources:
        if tasks_dir is None:
            raise ValueError("species sources require retained cascade structures")
        for group in bins.values():
            if len(group) < spec.minimum_bin_realizations:
                continue
            for record in group:
                reference, final = _read_pair_structures(tasks_dir, record)
                ws = wigner_seitz_analysis(reference, final)
                if ws.n_ambiguous or not _same_evidence(
                    json.loads(json.dumps(asdict(ws))), record["wigner_seitz"]
                ):
                    raise UnsupportedProductSource(
                        f"cascade {record['id']} has ambiguous or inconsistent site assignments"
                    )
                if ws.n_interstitials != record["n_interstitials"]:
                    raise ValueError(f"cascade {record['id']} interstitial count is inconsistent")
                summary = summarize_surviving_defects(
                    reference,
                    final,
                    ws,
                    cluster_cutoff=1.05 * float(record["a"]),
                    cluster_justification="cascade analysis cutoff",
                )
                largest = max(
                    (len(cluster) for cluster in summary.interstitial_clusters), default=0
                )
                if largest != record["largest_interstitial_cluster"]:
                    raise ValueError(
                        f"cascade {record['id']} interstitial cluster evidence differs"
                    )
                if largest > 1:
                    raise UnsupportedProductSource(
                        f"cascade {record['id']} has clustered interstitials"
                    )
                counts: dict[str, dict[str, int]] = {"interstitial": {}, "substitutional": {}}
                for atom in ws.interstitial_atoms:
                    element = final[atom].symbol
                    if element in host_elements:
                        continue
                    if element not in spec.species_interstitial_sources:
                        raise UnsupportedProductSource(f"no interstitial mapping for {element}")
                    counts["interstitial"][element] = counts["interstitial"].get(element, 0) + 1
                for antisite in ws.antisites:
                    element = antisite.occupant_species
                    if element in host_elements:
                        continue
                    if element not in spec.species_substitutional_sources:
                        raise UnsupportedProductSource(f"no substitutional mapping for {element}")
                    counts["substitutional"][element] = counts["substitutional"].get(element, 0) + 1
                species_counts[record["id"]] = counts
    if spec.pair_source is not None:
        if tasks_dir is None:
            raise ValueError("pair sources require the retained cascade structures directory")
        for group in bins.values():
            if len(group) < spec.minimum_bin_realizations:
                continue
            for record in group:
                reference, final = _read_pair_structures(tasks_dir, record)
                classified[record["id"]] = classify_pair_record(
                    reference, final, record, spec.pair_source
                )

    def estimate(defect_class: str, values):
        estimates = [
            YieldBin(
                element=element,
                low_mev=low,
                high_mev=high,
                estimate=weighted_estimate([float(values(record)) for record in group]),
                spectrum_index=index,
            )
            for (element, low, high, index), group in sorted(bins.items())
            if len(group) >= spec.minimum_bin_realizations
        ]
        if not estimates:
            raise ValueError(
                f"no {defect_class} yield bin has {spec.minimum_bin_realizations} usable cascades"
            )
        table = YieldTable(
            defect_class=defect_class,
            bins=tuple(estimates),
            material=spectrum.scenario.parent_alloy_id,
            temperature_K=temperature_K,
            cascade_provenance=cascade_provenance,
        )
        source = pka_weighted_source(
            spectrum,
            table,
            on_uncovered=spec.on_uncovered,
            spectrum_relative_sigma=spec.spectrum_relative_sigma,
        )
        return estimates, source

    def yield_dict(item: YieldBin) -> dict[str, Any]:
        data = asdict(item)
        if item.spectrum_index is None:
            data.pop("spectrum_index")
        return data

    results = {}
    for observable in spec.observables:
        for group in bins.values():
            if len(group) < spec.minimum_bin_realizations:
                continue
            for record in group:
                value = record[_FIELDS[observable]]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"cascade {record['id']} has an invalid {observable} count")
                if observable in spec.cluster_sources:
                    largest = record[_CLUSTER_FIELDS[observable]]
                    if (
                        isinstance(largest, bool)
                        or not isinstance(largest, int)
                        or largest < 0
                        or largest > value
                        or bool(largest) != bool(value)
                    ):
                        raise ValueError(f"cascade {record['id']} has invalid cluster counts")
                    if largest > 1:
                        raise ValueError(
                            f"cascade {record['id']} contains clustered {observable}; "
                            "total counts cannot be mapped to unit-defect sources"
                        )
        estimates, source = estimate(
            observable, lambda record, field=_FIELDS[observable]: record[field]
        )
        results[observable] = {
            "yield_bins": [yield_dict(item) for item in estimates],
            "source": asdict(source),
        }
        if observable in spec.cluster_sources:
            mapping = spec.cluster_sources[observable]
            if observable == "interstitials" and species_sources:
                host_yields, source = estimate(
                    "host_interstitials",
                    lambda record: (
                        record["n_interstitials"]
                        - sum(species_counts[record["id"]]["interstitial"].values())
                    ),
                )
                results[observable]["host_yield_bins"] = [yield_dict(item) for item in host_yields]
                results[observable]["host_source"] = asdict(source)
            if spec.pair_source is not None:
                unpaired, source = estimate(
                    f"unpaired_{observable}",
                    lambda record, field=_FIELDS[observable]: (
                        record[field] - sum(classified[record["id"]]["counts"].values())
                    ),
                )
                results[observable]["unpaired_yield_bins"] = [yield_dict(item) for item in unpaired]
                results[observable]["unpaired_source"] = asdict(source)
            cluster_source = cluster_source_term(
                source,
                state_key=mapping.state.key,
                n_target_atoms=mapping.n_target_atoms,
                reservoir=mapping.reservoir,
            )
            results[observable]["cluster_source"] = cluster_source.model_dump(mode="json")
    result = {
        "status": "exploratory_unqualified",
        "material": spectrum.scenario.parent_alloy_id,
        "temperature_K": temperature_K,
        "cascade_provenance": cascade_provenance,
        "observables": results,
        "caveats": [
            "unstable and boundary-contaminated cascades are excluded and can bias yields",
            "isotope-specific masses and site assignments are not modelled",
            "cascade potential model error is not included in the uncertainty",
            "adaptive stopping and sparse bin counts can affect interval coverage",
            "vacancy and interstitial yields are correlated and are not independent measurements",
            "cluster source contracts do not carry the estimated source uncertainty",
            "cluster assignments use the cascade-analysis cutoff and are not validated",
        ],
    }
    if species_sources:
        result["species_sources"] = {}
        for kind, mappings in (
            ("interstitial", spec.species_interstitial_sources),
            ("substitutional", spec.species_substitutional_sources),
        ):
            for element, mapping in mappings.items():
                estimates, source = estimate(
                    f"{kind}:{element}",
                    lambda record, k=kind, e=element: species_counts[record["id"]][k].get(e, 0),
                )
                name = f"{kind}:{element}"
                result["species_sources"][name] = {
                    "yield_bins": [yield_dict(item) for item in estimates],
                    "source": asdict(source),
                    "cluster_source": cluster_source_term(
                        source,
                        state_key=mapping.state.key,
                        n_target_atoms=mapping.n_target_atoms,
                        reservoir=mapping.reservoir,
                    ).model_dump(mode="json"),
                }
        result["caveats"].extend(
            [
                "species assignments use Wigner-Seitz site occupancy, not chemical binding",
                "substitutional sources do not track the displaced host inventory",
            ]
        )
    if spec.pair_source is not None:
        pair_sources = {}
        for pair_class in spec.pair_source.classes:
            estimates, source = estimate(
                f"pair:{pair_class.name}",
                lambda record, name=pair_class.name: classified[record["id"]]["counts"][name],
            )
            pair_sources[pair_class.name] = {
                "definition": pair_class.model_dump(mode="json"),
                "yield_bins": [yield_dict(item) for item in estimates],
                "source": asdict(source),
                "n_target_atoms": spec.pair_source.n_target_atoms,
                "reservoir": spec.pair_source.reservoir,
                "cluster_source_template": cluster_source_term(
                    source,
                    state_key=pair_class.name,
                    n_target_atoms=spec.pair_source.n_target_atoms,
                    reservoir=spec.pair_source.reservoir,
                ).model_dump(mode="json"),
            }
        result["pair_sources"] = pair_sources
        result["pair_assignments"] = [
            {
                "event_id": record["event_id"],
                "cascade_task_id": record["id"],
                **classified[record["id"]],
            }
            for group in bins.values()
            for record in group
            if record["id"] in classified
        ]
        result["caveats"].extend(
            [
                "pair classes describe minimum-total-distance geometric assignments, "
                "not proof of physical binding",
                "pair matching may be non-unique or sensitive to small displacements",
                "pair and unpaired source errors are correlated but covariance is not propagated",
            ]
        )
    return result
