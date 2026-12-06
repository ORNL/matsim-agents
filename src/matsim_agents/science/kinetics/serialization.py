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

"""JSON (de)serialization of a :class:`TransitionNetwork`.

The file stores states and events exactly as validated records. Loading re-adds them through
the network's own checks, so a hand-edited file cannot bypass conservation rules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.science.kinetics.contracts import (
    DefectState,
    NetworkProvenance,
    TransitionEvent,
)
from matsim_agents.science.kinetics.graph import NetworkError, TransitionNetwork

SCHEMA = "matsim-agents.transition-network/1"


def network_to_dict(network: TransitionNetwork) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "provenance": network.provenance.model_dump(mode="json"),
        "states": [s.model_dump(mode="json") for s in network.states],
        "events": [e.model_dump(mode="json") for e in network.events],
    }


def network_from_dict(data: dict[str, Any]) -> TransitionNetwork:
    if data.get("schema") != SCHEMA:
        raise NetworkError(f"unsupported network schema {data.get('schema')!r}")
    network = TransitionNetwork(NetworkProvenance.model_validate(data["provenance"]))
    for state in data["states"]:
        network.add_state(DefectState.model_validate(state))
    for event in data["events"]:
        network.add_transition(TransitionEvent.model_validate(event))
    return network


def write_network(network: TransitionNetwork, path: str | Path) -> Path:
    path = Path(path)
    atomic_write_text(
        path, json.dumps(network_to_dict(network), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return path


def read_network(path: str | Path) -> TransitionNetwork:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NetworkError(f"cannot read network {path}: {exc}") from None
    return network_from_dict(data)


__all__ = ["SCHEMA", "network_from_dict", "network_to_dict", "read_network", "write_network"]
