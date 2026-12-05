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

"""TransitionNetwork JSON round trip (synthetic states)."""

import json

import pytest

from matsim_agents.science.kinetics.contracts import (
    BarrierEvidence,
    DefectState,
    NetworkProvenance,
    TransitionEvent,
)
from matsim_agents.science.kinetics.graph import NetworkError, TransitionNetwork, state_id
from matsim_agents.science.kinetics.graph import transition_id as make_tid
from matsim_agents.science.kinetics.serialization import (
    network_to_dict,
    read_network,
    write_network,
)
from matsim_agents.science.kinetics.transitions import list_mechanisms

PROV = NetworkProvenance(network_id="n", parent_id="p", parent_ordering_id="o", synthetic=True)


def _network() -> TransitionNetwork:
    net = TransitionNetwork(PROV)
    states = [
        DefectState(
            state_id=state_id("p", "o", None, label),
            parent_id="p",
            parent_ordering_id="o",
            n_atoms=4,
            atom_ids=(0, 1, 2, 3),
            species_counts={"W": 4},
            provenance={"origin": "fixture"},
        )
        for label in ("a", "b")
    ]
    for s in states:
        net.add_state(s)
    a, b = states
    evidence = BarrierEvidence(
        method_id="ase-neb-test",
        neb_state="converged_unqualified",
        forward_barrier_eV=1.0,
        reverse_barrier_eV=1.0,
        n_images=5,
        magnetic_verdict="not_assessed",
    )
    for src, dst in ((a, b), (b, a)):
        net.add_transition(
            TransitionEvent(
                transition_id=make_tid(src.state_id, dst.state_id, "vacancy_hop", (1,)),
                source_id=src.state_id,
                target_id=dst.state_id,
                mechanism="vacancy_hop",
                moving_atom_ids=(1,),
                attempt_frequency_hz=1e13,
                evidence=evidence,
                qualification="unqualified",
                provenance={"origin": "fixture"},
            )
        )
    return net


def test_round_trip(tmp_path):
    net = _network()
    path = write_network(net, tmp_path / "net.json")
    loaded = read_network(path)
    assert network_to_dict(loaded) == network_to_dict(net)
    assert loaded.events[0].evidence.magnetic_verdict == "not_assessed"


def test_rejects_unknown_schema(tmp_path):
    path = tmp_path / "net.json"
    data = network_to_dict(_network())
    data["schema"] = "other"
    path.write_text(json.dumps(data))
    with pytest.raises(NetworkError):
        read_network(path)


def test_bad_conservation_is_rejected_on_load(tmp_path):
    data = network_to_dict(_network())
    data["states"][1]["species_counts"] = {"W": 3}
    path = tmp_path / "net.json"
    path.write_text(json.dumps(data))
    with pytest.raises(NetworkError):
        read_network(path)


def test_catalog_mechanisms_registered():
    for name in ("divacancy_hop", "solute_vacancy_exchange", "dumbbell_rotation"):
        assert name in list_mechanisms()
