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

"""Evaluate finite-temperature phase rankings and hulls from versioned evidence bundles."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.science.thermodynamics.finite_temperature import (
    FiniteTemperatureEntry,
    finite_temperature_hull,
    rank_finite_temperature_phases,
)

SCHEMA = "matsim_agents.finite_temperature_bundle.v1"


def evaluate_finite_temperature_bundle(
    bundle_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Rank and optionally construct a hull from explicit temperature-phase evidence.

    Bundle schema::

        {"schema": "matsim_agents.finite_temperature_bundle.v1",
         "temperatures_K": [300, 600], "target_formula": "FeCr",
         "entries": [{... FiniteTemperatureEntry ...}]}

    Finite-temperature entries derived from MC are matched to their measured sample
    temperature and composition; temperature-independent entries can be reevaluated.
    """
    source = Path(bundle_path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("schema") != SCHEMA:
        raise ValueError(f"bundle schema must be {SCHEMA!r}")
    raw_entries = raw.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError("bundle entries must be a nonempty list")
    entries = tuple(FiniteTemperatureEntry.model_validate(item) for item in raw_entries)
    temperatures = raw.get("temperatures_K")
    if not isinstance(temperatures, list) or not temperatures:
        raise ValueError("bundle temperatures_K must be a nonempty list")

    ranking = rank_finite_temperature_phases(entries, temperatures)
    report: dict[str, Any] = {
        "schema": "matsim_agents.finite_temperature_report.v1",
        "input_sha256": sha256_file(source),
        "ranking": ranking.model_dump(mode="json"),
    }
    target_formula = raw.get("target_formula")
    if target_formula is not None:
        if not isinstance(target_formula, str) or not target_formula.strip():
            raise ValueError("target_formula must be a nonempty formula string")
        report["hull"] = finite_temperature_hull(
            entries,
            temperatures,
            target_formula,
        ).model_dump(mode="json")

    destination = (
        Path(output_path)
        if output_path is not None
        else source.with_name(f"{source.stem}.finite-temperature-report.json")
    )
    if destination.resolve() == source.resolve():
        raise ValueError("finite-temperature report must not overwrite its input bundle")
    atomic_write_text(destination, json.dumps(report, indent=2, sort_keys=True))
    report["output_path"] = str(destination)
    return report


__all__ = ["SCHEMA", "evaluate_finite_temperature_bundle"]
