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

"""Element-versus-irradiation-time table from an OpenMC depletion inventory.

For a W host this answers "how much Re, Os, Ta, Hf, H and He is in the alloy after t years
of irradiation". It reads a stored :class:`OpenMCInventory` (this module does not run
OpenMC) and reports, for every irradiated step with no cooling, the atoms of each element per
initial atom and as the current atomic fraction, plus the mean production rate over each
interval. The chain check of :mod:`transmutation_inventory` is reused: a thermal-fission
chain, or a missing hard-spectrum declaration, makes the table advisory and blocks the
:class:`DepletionInput` that would feed ``kinetics build-sources``.

Limits recorded in every report: one-group cross sections at one flux held constant over the
run; the table is only as good as the depletion chain and nuclear data (no uncertainty);
nuclide counts are for the bulk material, not for defect sites or segregation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from matsim_agents.backends.external.openmc_activation.inventory import (
    GAS_ELEMENTS,
    OpenMCInventory,
    OpenMCStep,
    _fold,
)
from matsim_agents.workflows.radiation.build_sources import DepletionInput
from matsim_agents.workflows.radiation.source_terms import ClusterSourceSpec
from matsim_agents.workflows.radiation.transmutation_inventory import (
    ChainDeclaration,
    ChainError,
    judge_chain,
)

SECONDS_PER_YEAR = 365.25 * 86400.0
_ISOTOPE = re.compile(r"^([A-Z][a-z]?)(\d+)$")
SCHEMA = "matsim_agents.transmutation_timeline.v1"
LIMITS = (
    "one-group cross sections at one temperature; flux held constant over the run",
    "no nuclear-data uncertainty (OpenMC depletion reports none)",
    "bulk nuclide counts: no defect-site, segregation or recoil-mixing information",
    "no hard-spectrum chain or inventory has been run or validated in this repository",
)


def _element_atoms(step: OpenMCStep) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, count in _fold(step.atoms).items():
        match = _ISOTOPE.match(key)
        if match is not None:
            out[match.group(1)] = out.get(match.group(1), 0.0) + count
    return out


def _irradiated(inventory: OpenMCInventory) -> list[OpenMCStep]:
    steps = [s for s in inventory.steps if s.cooling_time_s == 0 and s.irradiation_time_s > 0]
    return sorted(steps, key=lambda s: s.irradiation_time_s)


def build_timeline(
    inventory: OpenMCInventory,
    declaration: ChainDeclaration,
    *,
    elements: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Atoms per initial atom of each element at each irradiated step, plus interval rates.

    ``elements`` defaults to every element that is not in the unirradiated material or is a
    gas (H, He); host and initial alloying elements are listed only when requested.
    """
    initial = inventory.steps[0]
    if initial.irradiation_time_s != 0 or initial.cooling_time_s != 0:
        raise ChainError("the first step must be the unirradiated material")
    base = _element_atoms(initial)
    total0 = math.fsum(base.values())
    if total0 <= 0:
        raise ChainError("the initial material has no atoms")
    irradiated = _irradiated(inventory)
    if not irradiated:
        raise ChainError("the inventory has no irradiated step (cooling time 0)")
    per_step = [(initial, base)] + [(s, _element_atoms(s)) for s in irradiated]
    seen = set().union(*(atoms for _, atoms in per_step))
    if elements is None:
        chosen = sorted(
            e for e in seen if (e not in base and any(a.get(e, 0.0) > 0 for _, a in per_step))
        )
        chosen = sorted(set(chosen) | (set(GAS_ELEMENTS) & seen))
    else:
        chosen = list(dict.fromkeys(elements))
        unknown = [e for e in chosen if e not in seen]
        if unknown:
            raise ChainError(f"elements not present in the inventory: {unknown}")

    rows = []
    for step, atoms in per_step:
        total = math.fsum(atoms.values())
        years = step.irradiation_time_s / SECONDS_PER_YEAR
        rows.append(
            {
                "irradiation_time_s": step.irradiation_time_s,
                "irradiation_time_years": years,
                "total_atoms": total,
                "elements": {
                    e: {
                        "atoms_per_initial_atom": atoms.get(e, 0.0) / total0,
                        "appm_of_initial": atoms.get(e, 0.0) / total0 * 1e6,
                        "atomic_fraction": atoms.get(e, 0.0) / total,
                    }
                    for e in chosen
                },
            }
        )
    intervals = []
    for (s0, a0), (s1, a1) in zip(per_step, per_step[1:], strict=False):
        span = s1.irradiation_time_s - s0.irradiation_time_s
        intervals.append(
            {
                "start_s": s0.irradiation_time_s,
                "end_s": s1.irradiation_time_s,
                "atoms_per_initial_atom_per_s": {
                    e: (a1.get(e, 0.0) - a0.get(e, 0.0)) / total0 / span for e in chosen
                },
            }
        )
    chain = judge_chain(inventory, declaration)
    caveats = list(LIMITS)
    if not chain.usable_for_declared_spectrum:
        caveats.append(
            "advisory only, chain not accepted for a hard spectrum: " + "; ".join(chain.reasons)
        )
    return {
        "schema": SCHEMA,
        "material": inventory.material_name,
        "flux_cm2_s": inventory.flux_cm2_s,
        "temperature_K": inventory.temperature_K,
        "openmc_version": inventory.openmc_version,
        "nuclear_data_library": inventory.nuclear_data_library,
        "chain": {
            "names": list(chain.chain_names),
            "usable_for_declared_spectrum": chain.usable_for_declared_spectrum,
            "reasons": list(chain.reasons),
            "declaration": {
                "spectrum_kind": declaration.spectrum_kind,
                "citation": declaration.citation,
            },
        },
        "elements": chosen,
        "timeline": rows,
        "intervals": intervals,
        "caveats": caveats,
    }


def build_depletion_input(
    timeline: Mapping[str, Any],
    targets: Mapping[str, Mapping[str, Any]],
    *,
    provenance: str,
) -> DepletionInput:
    """Mean production rate over the whole run per target atom, as a ``DepletionInput``.

    ``targets`` maps each non-gas element to its :class:`ClusterSourceSpec` fields (state,
    n_target_atoms, reservoir). Refused unless the chain was accepted for the declared hard
    spectrum, for gas elements (they enter through the PKA spectrum's light ions) and for a
    net-negative rate (burn-out exceeds production, which a source term cannot express).
    """
    if not timeline["chain"]["usable_for_declared_spectrum"]:
        raise ChainError("; ".join(timeline["chain"]["reasons"]))
    rows = timeline["timeline"]
    span = rows[-1]["irradiation_time_s"] - rows[0]["irradiation_time_s"]
    if span <= 0:
        raise ChainError("the timeline has no irradiated span")
    products = []
    for element, raw in targets.items():
        if element in GAS_ELEMENTS:
            raise ChainError(f"{element} is a gas: its source comes from the PKA light ions")
        if element not in rows[-1]["elements"]:
            raise ChainError(f"{element} is not in the timeline elements {timeline['elements']}")
        rate = (
            rows[-1]["elements"][element]["atoms_per_initial_atom"]
            - rows[0]["elements"][element]["atoms_per_initial_atom"]
        ) / span
        if rate < 0:
            raise ChainError(
                f"{element} has a net negative rate ({rate:.3g} per atom per s): burn-out "
                "exceeds production"
            )
        products.append(
            {
                "solute": element,
                "rate_per_target_atom_per_s": rate,
                "target": ClusterSourceSpec.model_validate(raw).model_dump(mode="json"),
            }
        )
    return DepletionInput.model_validate({"provenance": provenance, "products": products})


__all__ = [
    "LIMITS",
    "SCHEMA",
    "SECONDS_PER_YEAR",
    "build_depletion_input",
    "build_timeline",
]
