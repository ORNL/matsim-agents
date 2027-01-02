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

"""Refuse MLIPs that cannot give conservative, extensive dynamics before a production run.

Two rules from docs/hydragnn-stress-and-phonons.md:

* ``max_neighbours`` must cover every neighbour inside the graph radius. A cap that splits an
  equidistant shell makes the graph, and so the energy, jump under small displacements.
* Production runs need a ``node_sum`` readout (extensive) with SiLU head and backbone (no ReLU
  kinks). ``require_smooth_extensive=False`` allows screening runs on other models.

A calculator without ``radius``/``max_neighbours`` attributes (EMT, UMA, MACE) is not capped
and only the smoothness rule, if required, applies through its own attributes.
"""

from __future__ import annotations

from collections.abc import Iterable

from ase import Atoms

from matsim_agents.core.neighbours import max_neighbour_count

SMOOTH = "silu"
EXTENSIVE = "node_sum"


class ModelSuitabilityError(ValueError):
    pass


def check_neighbour_cap(calculator: object, structures: Iterable[Atoms]) -> int | None:
    """Largest neighbour count within the model radius; raises if it exceeds the cap."""
    radius = getattr(calculator, "radius", None)
    cap = getattr(calculator, "max_neighbours", None)
    if radius is None or cap is None:
        return None
    worst = max((max_neighbour_count(a, radius) for a in structures), default=0)
    if worst > cap:
        raise ModelSuitabilityError(
            f"an atom has {worst} neighbours within the {radius} A graph radius but "
            f"max_neighbours is {cap}: the cap splits a shell and the forces are not "
            f"conservative; set mlip.max_neighbours >= {worst}"
        )
    return worst


def check_smooth_extensive(calculator: object) -> None:
    readout = getattr(calculator, "energy_readout", None)
    activations = getattr(calculator, "activations", None)
    problems = []
    if readout is not None and readout != EXTENSIVE:
        problems.append(f"energy readout is {readout!r}, not {EXTENSIVE!r} (not extensive)")
    if activations is not None and any(a != SMOOTH for a in activations):
        problems.append(f"activations (head, backbone) are {activations}, not SiLU (kinks)")
    if problems:
        raise ModelSuitabilityError(
            "; ".join(problems) + ": fine-tune with finetune_hydragnn_newhead --readout node_sum "
            "--head-activation silu --backbone-activation silu, or set "
            "require_smooth_extensive: false for a screening run"
        )


def check_model(
    calculator: object, structures: Iterable[Atoms], *, require_smooth_extensive: bool
) -> dict[str, object]:
    if require_smooth_extensive:
        check_smooth_extensive(calculator)
    worst = check_neighbour_cap(calculator, structures)
    return {
        "max_neighbour_count": worst,
        "max_neighbours": getattr(calculator, "max_neighbours", None),
        "energy_readout": getattr(calculator, "energy_readout", None),
        "activations": getattr(calculator, "activations", None),
        "require_smooth_extensive": require_smooth_extensive,
    }


__all__ = [
    "ModelSuitabilityError",
    "check_model",
    "check_neighbour_cap",
    "check_smooth_extensive",
]
