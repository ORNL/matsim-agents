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

# ruff: noqa: E501
"""Merge independent-seed neutron-spectrum.json files (equal histories each) into one result.

    python3 scripts/neutronics/merge_spectra.py <dir with seed-*/neutron-spectrum.json> --out merged.json

Mean over seeds; standard deviation = sqrt(sum(sigma_i^2)) / N. Pure standard library.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def merge(docs: list[dict]) -> dict:
    if not docs:
        raise ValueError("no spectra to merge")
    first = docs[0]
    for d in docs:
        if (
            d["energy_boundaries"] != first["energy_boundaries"]
            or d["identity"] != first["identity"]
        ):
            raise ValueError("spectra differ in energy grid or identity")
        if d["provenance"]["particles"] != first["provenance"]["particles"] or (
            d["provenance"]["batches"] != first["provenance"]["batches"]
        ):
            raise ValueError("seeds must have equal histories")
    n = len(docs)
    flux = [sum(d["flux"][i] for d in docs) / n for i in range(len(first["flux"]))]
    std = [
        math.sqrt(sum(d["provenance"]["flux_standard_deviation"][i] ** 2 for d in docs)) / n
        for i in range(len(flux))
    ]
    out = json.loads(json.dumps(first))
    out["flux"] = flux
    prov = out["provenance"]
    prov["flux_standard_deviation"] = std
    prov["merged_seeds"] = sorted(d["provenance"]["seed"] for d in docs)
    prov["particles_total"] = first["provenance"]["particles"] * first["provenance"]["batches"] * n
    for k in ("statepoint_sha256", "seed"):
        prov.pop(k, None)
    prov["statepoint_sha256_by_seed"] = {
        str(d["provenance"]["seed"]): d["provenance"]["statepoint_sha256"] for d in docs
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    paths = sorted(args.directory.glob("seed-*/neutron-spectrum.json"))
    merged = merge([json.loads(p.read_text()) for p in paths])
    args.out.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
    print(f"merged {len(paths)} seeds -> {args.out}")


if __name__ == "__main__":
    main()
