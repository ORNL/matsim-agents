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

"""Candidate elementary transitions from NEB migration pathways.

Barriers are never guessed: every event created here is a ``candidate`` without evidence.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from matsim_agents.science.kinetics.contracts import DefectState, TransitionEvent
from matsim_agents.science.kinetics.graph import (
    NetworkError,
    TransitionNetwork,
    state_id,
    transition_id,
)
from matsim_agents.science.neb.contracts import NebEndpoint, NebTransition


@dataclass(frozen=True)
class MechanismPolicy:
    """Graph-building policy for a mechanism; the KMC solver never reads it."""

    name: str
    reversible: bool = False
    absorbing_kind: str | None = None


_MECHANISMS: dict[str, MechanismPolicy] = {}


def register_mechanism(
    name: str, *, reversible: bool = False, absorbing_kind: str | None = None
) -> MechanismPolicy:
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError(f"invalid mechanism identifier {name!r}")
    if name in _MECHANISMS:
        raise ValueError(f"mechanism {name!r} is already registered")
    if reversible and absorbing_kind is not None:
        raise ValueError("a reversible mechanism cannot end in an absorbing state")
    policy = MechanismPolicy(name, reversible, absorbing_kind)
    _MECHANISMS[name] = policy
    return policy


def get_mechanism(name: str) -> MechanismPolicy:
    try:
        return _MECHANISMS[name]
    except KeyError:
        raise ValueError(
            f"unregistered mechanism {name!r}; registered: {', '.join(list_mechanisms())}"
        ) from None


def list_mechanisms() -> tuple[str, ...]:
    return tuple(sorted(_MECHANISMS))


def is_reversible(name: str) -> bool:
    """False for unregistered names, so checks on loaded networks never raise."""
    policy = _MECHANISMS.get(name)
    return policy is not None and policy.reversible


register_mechanism("vacancy_hop", reversible=True)
register_mechanism("interstitial_migration", reversible=True)
register_mechanism("frenkel_recombination", absorbing_kind="recombined")

# Defect-catalog mechanisms. Reversible rearrangements only; dissociation and gas
# detrapping/trapping are registered by the gas and event libraries.
register_mechanism("divacancy_hop", reversible=True)
register_mechanism("vacancy_cluster_rearrangement", reversible=True)
register_mechanism("solute_vacancy_exchange", reversible=True)
register_mechanism("dumbbell_rotation", reversible=True)
register_mechanism("dumbbell_translation", reversible=True)
register_mechanism("sia_cluster_glide", reversible=True)
register_mechanism("he_vacancy_hop", reversible=True)


def state_from_endpoint(endpoint: NebEndpoint, *, absorbing_kind: str | None = None) -> DefectState:
    """Identity is the defect configuration, shared by every endpoint role of the same state.

    Endpoints without a configuration fall back to their geometry fingerprint; the path-specific
    ``structure_id`` label is deliberately excluded so consecutive hops connect.
    """
    label = "" if endpoint.defect_config_id is not None else endpoint.geometry_fingerprint
    return DefectState(
        state_id=state_id(
            endpoint.parent_id,
            endpoint.parent_ordering_id,
            endpoint.defect_config_id,
            label,
        ),
        config_id=endpoint.defect_config_id,
        parent_id=endpoint.parent_id,
        parent_ordering_id=endpoint.parent_ordering_id,
        defect_type=endpoint.defect_type,
        n_atoms=len(endpoint.atom_ids),
        atom_ids=endpoint.atom_ids,
        species_counts=dict(sorted(Counter(endpoint.species).items())),
        absorbing=absorbing_kind is not None,
        absorbing_kind=absorbing_kind,
        provenance={"geometry_fingerprint": endpoint.geometry_fingerprint},
    )


def _event(
    transition: NebTransition,
    source: DefectState,
    target: DefectState,
    *,
    reverse: bool,
    extra: dict[str, str] | None = None,
) -> TransitionEvent:
    kind = transition.mechanism.kind
    atoms = tuple(transition.mechanism.moving_atom_ids)
    return TransitionEvent(
        transition_id=transition_id(source.state_id, target.state_id, kind, atoms),
        source_id=source.state_id,
        target_id=target.state_id,
        mechanism=kind,
        moving_atom_ids=atoms,
        provenance={
            "neb_transition_id": transition.transition_id,
            "direction": "reverse" if reverse else "forward",
            **{str(k): str(v) for k, v in transition.mechanism.parameters.items()},
            **(extra or {}),
        },
    )


def _structure(state: DefectState) -> dict:
    data = state.model_dump(exclude={"provenance", "atom_ids"})
    data["atom_ids"] = None if state.atom_ids is None else sorted(state.atom_ids)
    return data


def _canonical(network: TransitionNetwork, state: DefectState) -> DefectState:
    """The stored state of the same identity, after checking it is structurally the same."""
    known = next((s for s in network.states if s.state_id == state.state_id), None)
    if known is None:
        return state
    if _structure(known) != _structure(state):
        raise NetworkError(
            f"state {state.state_id!r} already exists with a different structure "
            "(atoms, species, defect type or absorbing kind)"
        )
    return known


def add_candidate_transition(
    network: TransitionNetwork,
    transition: NebTransition,
    *,
    add_reverse: bool = True,
    reuse_states: bool = False,
) -> tuple[TransitionEvent, ...]:
    """Add the endpoint states and a candidate event (plus its reverse where physical).

    The registered mechanism decides reversibility and the absorbing kind of the target.
    With ``reuse_states`` an endpoint whose state already exists joins that canonical state
    when the two agree in everything but provenance (independently relaxed geometries of
    the same configuration); the record's own endpoint fingerprints go into the event
    provenance instead. A structural disagreement is still rejected.
    """
    mechanism = get_mechanism(transition.mechanism.kind)
    source = state_from_endpoint(transition.initial)
    target = state_from_endpoint(transition.final, absorbing_kind=mechanism.absorbing_kind)
    extra: dict[str, str] | None = None
    if reuse_states:
        source, target = _canonical(network, source), _canonical(network, target)
        extra = {
            "initial_geometry_fingerprint": transition.initial.geometry_fingerprint,
            "final_geometry_fingerprint": transition.final.geometry_fingerprint,
        }
    network.add_state(source)
    network.add_state(target)
    events = [_event(transition, source, target, reverse=False, extra=extra)]
    if add_reverse and mechanism.reversible:
        events.append(_event(transition, target, source, reverse=True, extra=extra))
    for event in events:
        network.add_transition(event)
    return tuple(events)


__all__ = [
    "MechanismPolicy",
    "add_candidate_transition",
    "get_mechanism",
    "is_reversible",
    "list_mechanisms",
    "register_mechanism",
    "state_from_endpoint",
]
