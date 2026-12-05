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

"""Programmatic example: run the agent graph on a single structure."""

from __future__ import annotations

import uuid

from matsim_agents.agents.objective_graph import build_graph
from matsim_agents.agents.state import MatSimState


def main() -> None:
    objective = (
        "Relax the structure at structures/mos2-B_Defect-Free_PBE.vasp using HydraGNN "
        "and report the final energy."
    )
    graph = build_graph()
    final = graph.invoke(
        MatSimState(objective=objective),
        config={
            "configurable": {
                "thread_id": str(uuid.uuid4()),
                "mlip": {
                    "backend": "hydragnn",
                    "logdir": "multidataset_hpo-BEST6-fp64",
                    "inference_head": "OMat24",
                    "device": "cuda",
                },
            }
        },
    )
    print(final.get("analysis"))


if __name__ == "__main__":
    main()
