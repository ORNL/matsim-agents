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

"""Exploratory cluster kinetics from explicit cascade sources and checked NEB paths."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.kinetics.cluster_dynamics import (
    BimolecularReaction,
    ClusterNetwork,
    ClusterReaction,
    ClusterState,
    Mobility,
    SinkTerm,
    SourceTerm,
    import_transition_network,
)
from matsim_agents.science.kinetics.contracts import NetworkProvenance
from matsim_agents.science.kinetics.evidence import attach_neb_result
from matsim_agents.science.kinetics.graph import TransitionNetwork
from matsim_agents.science.kinetics.transitions import add_candidate_transition, state_from_endpoint
from matsim_agents.science.magnetism.consistency import NebMagneticAssessment
from matsim_agents.science.neb.contracts import NebResult
from matsim_agents.science.neb.serialization import read_pathway
from matsim_agents.workflows.active_learning.dft_attempts import read_attempts
from matsim_agents.workflows.radiation.neb_execution import _selected_paths, _verified_files
from matsim_agents.workflows.radiation.source_terms import (
    CascadeSourceSpec,
    Observable,
    classify_pair_record,
)

MAGNETIC_SCENARIOS = ("nonmagnetic", "ferromagnetic", "antiferromagnetic")


class NebClusterMapping(BaseModel):
    """Explicit assignment of one checked magnetic pathway to cluster states."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str | None = Field(default=None, min_length=1)
    selection_index: StrictInt | None = Field(default=None, ge=0)
    magnetic_state: Literal["nonmagnetic", "ferromagnetic", "antiferromagnetic"]
    initial_state_key: str = Field(min_length=1)
    final_state_key: str = Field(min_length=1)
    attempt_frequency_hz: float = Field(gt=0, allow_inf_nan=False)
    prefactor_note: str = Field(min_length=1)
    pair_class: str | None = Field(default=None, min_length=1)
    representative_justification: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _selection(self) -> NebClusterMapping:
        if (self.candidate_id is None) == (self.selection_index is None):
            raise ValueError("specify exactly one of candidate_id or selection_index")
        if (self.pair_class is None) != (self.representative_justification is None):
            raise ValueError(
                "pair class and representative justification must be supplied together"
            )
        if self.representative_justification is not None and not (
            self.representative_justification.strip()
        ):
            raise ValueError("NEB representative justification must not be blank")
        return self


class ClusterKineticsSpec(BaseModel):
    """A fixed-temperature population model with explicitly supplied evidence.

    Without ``bimolecular_reactions`` the model is the linear master equation. With them it is
    mean-field rate theory in the source cell: the volume is ``atomic_volume_m3`` times the
    sources' common ``n_target_atoms``, and diffusion-limited rates take diffusivities from
    ``mobilities``. The linear result is reported next to it as the model-form comparison.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    states: tuple[ClusterState, ...] = Field(min_length=1)
    source_round: StrictInt = Field(ge=0)
    source_observables: tuple[Observable, ...]
    pair_source_classes: tuple[str, ...] = ()
    species_source_classes: tuple[str, ...] = ()
    initial_populations: dict[str, float]
    duration_s: float = Field(gt=0, allow_inf_nan=False)
    reactions: tuple[ClusterReaction, ...] = ()
    sinks: tuple[SinkTerm, ...] = ()
    neb_mappings: tuple[NebClusterMapping, ...] = ()
    atomic_volume_m3: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    atomic_volume_ref: str | None = Field(default=None, min_length=1)
    mobilities: tuple[Mobility, ...] = ()
    bimolecular_reactions: tuple[BimolecularReaction, ...] = ()

    @model_validator(mode="after")
    def _validate_inputs(self) -> ClusterKineticsSpec:
        keys = [state.key for state in self.states]
        if len(set(keys)) != len(keys):
            raise ValueError("cluster kinetics states must be unique")
        if self.bimolecular_reactions and (
            self.atomic_volume_m3 is None or self.atomic_volume_ref is None
        ):
            raise ValueError("bimolecular reactions need atomic_volume_m3 and atomic_volume_ref")
        for reaction in self.bimolecular_reactions:
            used = [*reaction.reactant_keys, reaction.product_key]
            if any(key is not None and key not in keys for key in used):
                raise ValueError("bimolecular reactions reference unknown cluster states")
        if any(mobility.state_key not in keys for mobility in self.mobilities):
            raise ValueError("mobilities reference unknown cluster states")
        if len(set(self.source_observables)) != len(self.source_observables):
            raise ValueError("cluster kinetics source observables must be unique")
        if len(set(self.pair_source_classes)) != len(self.pair_source_classes):
            raise ValueError("cluster kinetics pair source classes must be unique")
        if len(set(self.species_source_classes)) != len(self.species_source_classes):
            raise ValueError("cluster kinetics species source classes must be unique")
        if (
            not self.source_observables
            and not self.pair_source_classes
            and not self.species_source_classes
        ):
            raise ValueError("cluster kinetics requires at least one source")
        if any(
            value < 0 or not math.isfinite(value) for value in self.initial_populations.values()
        ):
            raise ValueError("initial cluster populations must be finite and nonnegative")
        if set(self.initial_populations) - set(keys):
            raise ValueError("initial populations reference unknown cluster states")
        pairs = [
            (mapping.candidate_id, mapping.selection_index, mapping.magnetic_state)
            for mapping in self.neb_mappings
        ]
        if len(set(pairs)) != len(pairs):
            raise ValueError("each magnetic NEB pathway may be mapped only once")
        initial = [mapping.initial_state_key for mapping in self.neb_mappings]
        if len(set(initial)) != len(initial):
            raise ValueError("mapped NEB pathways must have distinct initial cluster states")
        for mapping in self.neb_mappings:
            if mapping.initial_state_key not in keys or mapping.final_state_key not in keys:
                raise ValueError("NEB mappings reference unknown cluster states")
        return self


def validate_source_mappings(spec: ClusterKineticsSpec, sources: CascadeSourceSpec) -> float:
    """Check the mappings and return the sources' common number of target atoms."""
    missing = set(spec.source_observables) - set(sources.cluster_sources)
    if missing:
        raise ValueError(f"cluster kinetics sources lack cluster mappings: {sorted(missing)}")
    known = {state.key for state in spec.states}
    sizes = set()
    for observable in spec.source_observables:
        mapping = sources.cluster_sources[observable]
        if mapping.state.key not in known:
            raise ValueError(f"cluster source {observable} references an unknown state")
        sizes.add(mapping.n_target_atoms)
    species_mappings = {
        **{
            f"interstitial:{key}": value
            for key, value in sources.species_interstitial_sources.items()
        },
        **{
            f"substitutional:{key}": value
            for key, value in sources.species_substitutional_sources.items()
        },
    }
    if set(spec.species_source_classes) != set(species_mappings):
        raise ValueError("cluster kinetics must include every configured species source class")
    for name, mapping in species_mappings.items():
        if mapping.state.key not in known:
            raise ValueError(f"species source {name} references an unknown state")
        sizes.add(mapping.n_target_atoms)
    if sources.pair_source is not None:
        classes = {item.name for item in sources.pair_source.classes}
        if set(spec.pair_source_classes) != classes:
            raise ValueError("cluster kinetics must include every configured pair source class")
        sizes.add(sources.pair_source.n_target_atoms)
        expected = {(name, mode) for name in classes for mode in MAGNETIC_SCENARIOS}
        actual = [
            (mapping.pair_class, mapping.magnetic_state)
            for mapping in spec.neb_mappings
            if mapping.pair_class is not None
        ]
        if set(actual) != expected or len(actual) != len(expected):
            raise ValueError("each pair class requires one NEB mapping per magnetic scenario")
        state_modes = {
            mapping.initial_state_key: mapping.magnetic_state for mapping in spec.neb_mappings
        }
        for reaction in spec.reactions:
            origin = state_modes.get(reaction.source_key)
            target = state_modes.get(reaction.target_key)
            if origin is not None and target is not None and origin != target:
                raise ValueError("cluster reactions cannot connect different magnetic scenarios")
        for pair in spec.bimolecular_reactions:
            modes = {
                state_modes[key]
                for key in (*pair.reactant_keys, pair.product_key)
                if key in state_modes
            }
            if len(modes) > 1:
                raise ValueError(
                    "bimolecular reactions cannot connect different magnetic scenarios"
                )
    elif spec.pair_source_classes or any(mapping.pair_class for mapping in spec.neb_mappings):
        raise ValueError("pair kinetics requires configured pair source classes")
    if len(sizes) != 1:
        raise ValueError("cluster kinetics sources must use the same number of target atoms")
    states = {state.key: state for state in spec.states}
    for mapping in spec.neb_mappings:
        source, target = states[mapping.initial_state_key], states[mapping.final_state_key]
        if (source.n_vacancies, source.n_interstitials) != (1, 1) or (
            target.n_vacancies,
            target.n_interstitials,
        ) != (0, 0):
            raise ValueError(
                "NEB recombination must map a single Frenkel pair to a defect-free state"
            )
        if mapping.pair_class is not None and (
            source.inventory != {"V": 1, "I": 1} or target.inventory
        ):
            raise ValueError("pair-source NEB states must not contain additional species")
    return next(iter(sizes))


def _import_neb(
    network: ClusterNetwork, root: Path, mapping: NebClusterMapping, outcome: dict[str, Any]
) -> dict[str, Any]:
    attempts = read_attempts(root, kind="radiation_neb")
    matching = [attempt for attempt in attempts if attempt["attempt_id"] == outcome["attempt_id"]]
    if len(matching) != 1 or matching[0]["status"] != "converged":
        raise ValueError("checked NEB outcome has no converged attempt")
    attempt = matching[0]
    _verified_files(
        attempt,
        root / "dft_attempts",
        required=(
            "neb/neb-workflow.json",
            "neb/neb-result.json",
            "neb/pathway/pathway.json",
            "neb/pathway/initial.extxyz",
            "neb/pathway/final.extxyz",
            "neb/pathway/images.extxyz",
        ),
    )
    directory = root / "dft_attempts" / attempt["attempt_id"] / "neb"
    pathway = read_pathway(directory / "pathway")
    payload = json.loads((directory / "neb-result.json").read_text())
    result = NebResult.model_validate(payload["result"])
    result_sha256 = sha256_file(directory / "neb-result.json")
    blockers = payload["qualification_blockers"]
    transition = pathway.transition
    if (
        result.state != "converged_unqualified"
        or payload["pathway_id"] != pathway.pathway_id
        or payload["transition_id"] != transition.transition_id
        or transition.mechanism.kind != "frenkel_recombination"
    ):
        raise ValueError("checked NEB result does not match the recombination pathway")
    source = network.state(mapping.initial_state_key)
    target = network.state(mapping.final_state_key)
    transitions = TransitionNetwork(
        NetworkProvenance(
            network_id=pathway.pathway_id,
            parent_id=transition.initial.parent_id,
            parent_ordering_id=transition.initial.parent_ordering_id,
        )
    )
    add_candidate_transition(transitions, transition)
    attach_neb_result(
        transitions,
        transition,
        result,
        attempt_frequency_hz=mapping.attempt_frequency_hz,
        prefactor_note=mapping.prefactor_note,
        magnetic=(
            NebMagneticAssessment.from_dict(payload["magnetic"])
            if payload.get("magnetic") is not None
            else None
        ),
    )
    bridge = import_transition_network(
        network,
        transitions,
        {
            state_from_endpoint(transition.initial).state_id: source,
            state_from_endpoint(transition.final).state_id: target,
        },
        require="exploratory",
    )
    return {
        "candidate_id": outcome["candidate_id"],
        "selection_index": mapping.selection_index,
        "magnetic_state": mapping.magnetic_state,
        "attempt_id": attempt["attempt_id"],
        "pathway_id": pathway.pathway_id,
        "result_sha256": result_sha256,
        "forward_barrier_eV": result.forward_barrier_eV,
        "attempt_frequency_hz": mapping.attempt_frequency_hz,
        "prefactor_note": mapping.prefactor_note,
        "pair_class": mapping.pair_class,
        "representative_justification": mapping.representative_justification,
        "reactions_added": list(bridge.reactions_added),
        "qualification_blockers": blockers,
    }


def _model_form(linear: dict[str, float], mean_field: dict[str, float]) -> dict[str, Any]:
    """Per-state deviation of the linear result from the mean-field result."""
    deviation = {}
    for key, value in mean_field.items():
        delta = linear[key] - value
        deviation[key] = 0.0 if delta == 0 else abs(delta) / abs(value) if value else math.inf
    worst = max(deviation.values(), default=0.0)
    return {
        "linear_final_populations": linear,
        "relative_deviation_of_linear": {
            k: v if math.isfinite(v) else None for k, v in deviation.items()
        },
        "max_relative_deviation_of_linear": worst if math.isfinite(worst) else None,
        "linear_populates_absent_states": not math.isfinite(worst),
    }


def run_cluster_kinetics(
    spec: ClusterKineticsSpec,
    source_spec: CascadeSourceSpec,
    source_report: dict[str, Any],
    *,
    temperature_K: float,
    neb_root: Path | None,
    neb_report: dict[str, Any] | None,
    discovery_rounds: list[dict] | None = None,
) -> dict[str, Any]:
    """Solve explicitly mapped sources and available NEB paths without inventing populations."""
    n_target_atoms = validate_source_mappings(spec, source_spec)
    volume_m3 = (
        spec.atomic_volume_m3 * n_target_atoms
        if spec.bimolecular_reactions and spec.atomic_volume_m3 is not None
        else None
    )
    if source_spec.pair_source is not None:
        for pair_class in source_spec.pair_source.classes:
            entry = source_report["pair_sources"][pair_class.name]
            template = SourceTerm.model_validate(entry["cluster_source_template"])
            if (
                entry["definition"] != pair_class.model_dump(mode="json")
                or entry["n_target_atoms"] != source_spec.pair_source.n_target_atoms
                or entry["reservoir"] != source_spec.pair_source.reservoir
                or template.state_key != pair_class.name
                or template.reservoir != source_spec.pair_source.reservoir
                or not math.isclose(
                    template.rate_per_s,
                    entry["source"]["rate_per_target_atom_per_s"]
                    * source_spec.pair_source.n_target_atoms,
                    rel_tol=1e-12,
                    abs_tol=0,
                )
            ):
                raise ValueError(f"pair source {pair_class.name} does not match its configuration")
    outcomes = {
        (item["candidate_id"], item["magnetic_state"]): item
        for item in (neb_report or {}).get("paths", [])
        if item.get("magnetic_state") is not None
    }
    candidates = list(
        dict.fromkeys(item["candidate_id"] for item in (neb_report or {}).get("paths", []))
    )
    selections = {}
    if source_spec.pair_source is not None and neb_root is not None and discovery_rounds:
        selections = {
            (item["candidate_id"], item["mode"]): item
            for item in _selected_paths(neb_root.parent, discovery_rounds)
            if item.get("plan") is not None
        }

    def run_scenario(mode: str | None) -> dict[str, Any]:
        network = ClusterNetwork(temperature_K, volume_m3=volume_m3)
        inactive = {
            mapping.initial_state_key
            for mapping in spec.neb_mappings
            if mode is not None and mapping.magnetic_state != mode
        }
        for state in spec.states:
            if state.key not in inactive:
                network.add_state(state)
        for reaction in spec.reactions:
            if reaction.source_key not in inactive and reaction.target_key not in inactive:
                network.add_reaction(reaction)
        for sink in spec.sinks:
            if sink.state_key not in inactive:
                network.add_sink(sink)
        for mobility in spec.mobilities:
            if mobility.state_key not in inactive:
                network.add_mobility(mobility)
        for pair in spec.bimolecular_reactions:
            if not {*pair.reactant_keys, pair.product_key} & inactive:
                network.add_bimolecular(pair)
        sources = []
        for observable in spec.source_observables:
            term = SourceTerm.model_validate(
                source_report["observables"][observable]["cluster_source"]
            )
            if term.state_key != source_spec.cluster_sources[observable].state.key:
                raise ValueError(f"cluster source {observable} does not match its configured state")
            network.add_source(term)
            sources.append({"observable": observable, **term.model_dump(mode="json")})
        for name in spec.species_source_classes:
            kind, element = name.split(":", 1)
            mapping = (
                source_spec.species_interstitial_sources[element]
                if kind == "interstitial"
                else source_spec.species_substitutional_sources[element]
            )
            entry = source_report["species_sources"][name]
            term = SourceTerm.model_validate(entry["cluster_source"])
            if (
                term.state_key != mapping.state.key
                or term.reservoir != mapping.reservoir
                or not math.isclose(
                    term.rate_per_s,
                    entry["source"]["rate_per_target_atom_per_s"] * mapping.n_target_atoms,
                    rel_tol=1e-12,
                    abs_tol=0,
                )
            ):
                raise ValueError(f"species source {name} does not match its configuration")
            network.add_source(term)
            sources.append({"species_class": name, **term.model_dump(mode="json")})
        mappings = [
            mapping
            for mapping in spec.neb_mappings
            if mode is None or mapping.magnetic_state == mode
        ]
        for mapping in mappings:
            if mapping.pair_class is None:
                continue
            template = SourceTerm.model_validate(
                source_report["pair_sources"][mapping.pair_class]["cluster_source_template"]
            )
            term = template.model_copy(update={"state_key": mapping.initial_state_key})
            network.add_source(term)
            sources.append({"pair_class": mapping.pair_class, **term.model_dump(mode="json")})
        resolved: set[tuple[str, str]] = set()
        imported, missing = [], []
        for mapping in mappings:
            candidate_id = mapping.candidate_id
            if mapping.selection_index is not None and mapping.selection_index < len(candidates):
                candidate_id = candidates[mapping.selection_index]
            if candidate_id is not None:
                key = (candidate_id, mapping.magnetic_state)
                if key in resolved:
                    raise ValueError("multiple NEB mappings resolve to the same magnetic path")
                resolved.add(key)
                outcome = outcomes.get(key)
            else:
                key = None
                outcome = None
            if (
                neb_root is None
                or outcome is None
                or outcome.get("status") != "converged_unqualified"
            ):
                missing.append(
                    {
                        "candidate_id": candidate_id,
                        "selection_index": mapping.selection_index,
                        "magnetic_state": mapping.magnetic_state,
                        "pair_class": mapping.pair_class,
                        "reason": (
                            "checked NEB path unavailable"
                            if neb_root is None or outcome is None
                            else outcome["status"]
                        ),
                    }
                )
                continue
            if mapping.pair_class is None:
                imported.append(_import_neb(network, neb_root, mapping, outcome))
                continue
            try:
                representative = selections.get(key)
                if representative is None or source_spec.pair_source is None:
                    raise ValueError("mapped NEB path has no verifiable original cascade")
                original = read_pathway(representative["directory"] / "pathway")
                classified = classify_pair_record(
                    representative["parent"],
                    original.initial,
                    representative["record"],
                    source_spec.pair_source,
                )
                if (
                    len(classified["assignments"]) != 1
                    or classified["assignments"][0]["class"] != mapping.pair_class
                ):
                    raise ValueError("NEB representative does not match the requested pair class")
                imported.append(_import_neb(network, neb_root, mapping, outcome))
            except (ValueError, OSError) as error:
                missing.append(
                    {
                        "candidate_id": candidate_id,
                        "selection_index": mapping.selection_index,
                        "magnetic_state": mapping.magnetic_state,
                        "pair_class": mapping.pair_class,
                        "reason": str(error),
                    }
                )
        initial = {
            key: value for key, value in spec.initial_populations.items() if key not in inactive
        }
        populations = network.evolve(initial, spec.duration_s)
        if any(not math.isfinite(value) or value < 0 for value in populations.values()):
            raise ValueError("cluster kinetics produced non-finite or negative populations")
        extra: dict[str, Any] = {}
        if network.bimolecular_reactions:
            linear = network.evolve(initial, spec.duration_s, include_bimolecular=False)
            extra["model_form"] = _model_form(linear, populations)
            extra["bimolecular_reactions"] = [
                {
                    **pair.model_dump(mode="json"),
                    "evaluated_rate_coefficient_m3_s": network.bimolecular_coefficient(pair),
                }
                for pair in network.bimolecular_reactions
            ]
            extra["mobilities"] = [m.model_dump(mode="json") for m in network.mobilities]
            extra["volume_m3"] = volume_m3
        return {
            "state": "partial" if missing else "complete",
            "model": network.model,
            "initial_populations": initial,
            "final_populations": populations,
            **extra,
            "sources": sources,
            "reactions": [
                {
                    **reaction.model_dump(mode="json"),
                    "evaluated_rate_per_s": network.reaction_rate(reaction),
                }
                for reaction in network.reactions
            ],
            "sinks": [sink.model_dump(mode="json") for sink in network.sinks],
            "neb_evidence": imported,
            "unavailable_neb_paths": missing,
        }

    result = {
        "qualification": "exploratory_unqualified",
        "temperature_K": temperature_K,
        "duration_s": spec.duration_s,
        "population_unit": "clusters",
        "states": [state.model_dump(mode="json") for state in spec.states],
        "caveats": [
            *(
                [
                    "mean-field bimolecular rates assume well-mixed populations; correlated "
                    "recombination inside one cascade is not modelled",
                    "model_form reports the linear result's deviation; the mean-field model's "
                    "own model-form error is not estimated",
                ]
                if spec.bimolecular_reactions
                else [
                    "linear first-order cluster dynamics does not model bimolecular recombination",
                    "separate vacancy and interstitial sources do not populate Frenkel-pair states",
                ]
            ),
            "NEB barriers and cascade sources are unqualified",
            "source uncertainty is not propagated",
            "magnetic starting states are not proof of converged magnetic order",
            "cascade sources from different active-learning rounds are not pooled",
        ],
    }
    if spec.pair_source_classes:
        scenarios = {mode: run_scenario(mode) for mode in MAGNETIC_SCENARIOS}
        result["scenarios"] = scenarios
        result["state"] = (
            "complete"
            if all(item["state"] == "complete" for item in scenarios.values())
            else "partial"
        )
        result["caveats"].extend(
            [
                "magnetic scenarios are alternatives and their populations must not be summed",
                "geometric pair classes do not prove binding or NEB representativeness",
            ]
        )
    else:
        result.update(run_scenario(None))
    if spec.species_source_classes:
        excluded_fraction = max(
            source_report["species_sources"][name]["source"]["excluded_rate_fraction"]
            for name in spec.species_source_classes
        )
        result["excluded_rate_fraction"] = excluded_fraction
        if excluded_fraction > 0:
            result["state"] = "partial"
            result["caveats"].append("species sources exclude uncovered recoil-spectrum rates")
    return result
