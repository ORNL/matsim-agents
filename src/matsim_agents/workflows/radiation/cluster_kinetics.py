"""Exploratory cluster kinetics from explicit cascade sources and checked NEB paths."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.kinetics.cluster_dynamics import (
    ClusterNetwork,
    ClusterReaction,
    ClusterState,
    SinkTerm,
    SourceTerm,
    import_transition_network,
)
from matsim_agents.science.kinetics.contracts import NetworkProvenance
from matsim_agents.science.kinetics.evidence import attach_neb_result
from matsim_agents.science.kinetics.graph import TransitionNetwork
from matsim_agents.science.kinetics.transitions import add_candidate_transition, state_from_endpoint
from matsim_agents.science.neb.contracts import NebResult
from matsim_agents.science.neb.serialization import read_pathway
from matsim_agents.workflows.active_learning.dft_attempts import read_attempts
from matsim_agents.workflows.radiation.neb_execution import _verified_files
from matsim_agents.workflows.radiation.source_terms import CascadeSourceSpec, Observable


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

    @model_validator(mode="after")
    def _selection(self) -> NebClusterMapping:
        if (self.candidate_id is None) == (self.selection_index is None):
            raise ValueError("specify exactly one of candidate_id or selection_index")
        return self


class ClusterKineticsSpec(BaseModel):
    """A fixed-temperature, linear population model with explicitly supplied evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    states: tuple[ClusterState, ...] = Field(min_length=1)
    source_observables: tuple[Observable, ...] = Field(min_length=1)
    initial_populations: dict[str, float]
    duration_s: float = Field(gt=0, allow_inf_nan=False)
    reactions: tuple[ClusterReaction, ...] = ()
    sinks: tuple[SinkTerm, ...] = ()
    neb_mappings: tuple[NebClusterMapping, ...] = ()

    @model_validator(mode="after")
    def _validate_inputs(self) -> ClusterKineticsSpec:
        keys = [state.key for state in self.states]
        if len(set(keys)) != len(keys):
            raise ValueError("cluster kinetics states must be unique")
        if len(set(self.source_observables)) != len(self.source_observables):
            raise ValueError("cluster kinetics source observables must be unique")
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


def validate_source_mappings(spec: ClusterKineticsSpec, sources: CascadeSourceSpec) -> None:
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
        "result_sha256": sha256_file(directory / "neb-result.json"),
        "forward_barrier_eV": result.forward_barrier_eV,
        "attempt_frequency_hz": mapping.attempt_frequency_hz,
        "prefactor_note": mapping.prefactor_note,
        "reactions_added": list(bridge.reactions_added),
        "qualification_blockers": payload["qualification_blockers"],
    }


def run_cluster_kinetics(
    spec: ClusterKineticsSpec,
    source_spec: CascadeSourceSpec,
    source_report: dict[str, Any],
    *,
    temperature_K: float,
    neb_root: Path | None,
    neb_report: dict[str, Any] | None,
) -> dict[str, Any]:
    """Solve explicitly mapped sources and available NEB paths without inventing populations."""
    validate_source_mappings(spec, source_spec)
    network = ClusterNetwork(temperature_K)
    for state in spec.states:
        network.add_state(state)
    for reaction in spec.reactions:
        network.add_reaction(reaction)
    for sink in spec.sinks:
        network.add_sink(sink)
    sources = []
    for observable in spec.source_observables:
        term = SourceTerm.model_validate(source_report["observables"][observable]["cluster_source"])
        if term.state_key != source_spec.cluster_sources[observable].state.key:
            raise ValueError(f"cluster source {observable} does not match its configured state")
        network.add_source(term)
        sources.append({"observable": observable, **term.model_dump(mode="json")})
    outcomes = {
        (item["candidate_id"], item["magnetic_state"]): item
        for item in (neb_report or {}).get("paths", [])
        if item.get("magnetic_state") is not None
    }
    candidates = list(
        dict.fromkeys(item["candidate_id"] for item in (neb_report or {}).get("paths", []))
    )
    resolved: set[tuple[str, str]] = set()
    imported, missing = [], []
    for mapping in spec.neb_mappings:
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
            outcome = None
        if neb_root is None or outcome is None or outcome.get("status") != "converged_unqualified":
            missing.append(
                {
                    "candidate_id": candidate_id,
                    "selection_index": mapping.selection_index,
                    "magnetic_state": mapping.magnetic_state,
                    "reason": (
                        "checked NEB path unavailable"
                        if neb_root is None or outcome is None
                        else outcome["status"]
                    ),
                }
            )
            continue
        imported.append(_import_neb(network, neb_root, mapping, outcome))
    populations = network.evolve(spec.initial_populations, spec.duration_s)
    if any(not math.isfinite(value) or value < 0 for value in populations.values()):
        raise ValueError("cluster kinetics produced non-finite or negative populations")
    return {
        "state": "partial" if missing else "complete",
        "qualification": "exploratory_unqualified",
        "temperature_K": temperature_K,
        "duration_s": spec.duration_s,
        "population_unit": "clusters",
        "states": [state.model_dump(mode="json") for state in spec.states],
        "initial_populations": spec.initial_populations,
        "final_populations": populations,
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
        "caveats": [
            "linear first-order cluster dynamics does not model bimolecular recombination",
            "separate vacancy and interstitial sources do not populate Frenkel-pair states",
            "NEB barriers and cascade sources are unqualified",
            "source uncertainty and model-form errors are not propagated",
            "magnetic starting states are not proof of converged magnetic order",
            "cascade sources do not aggregate later active-learning feedback rounds",
        ],
    }
