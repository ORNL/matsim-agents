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

"""Collect the magnetic-state QE labels into train/validation extxyz datasets.

Parses each ``pw.out`` with the AL QE parser and writes frames with the AL dataset writer, so
the files are what the loop would write. Decoration ``--validation-decoration`` of every
composition is the validation split; all states of one geometry stay in one split.

    python -m benchmarks.magnetic_labels.collect <labels_dir> <data_dir> --magnetic-element Cr
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matsim_agents.backends.dft.qe import _parse_pw_out
from matsim_agents.workflows.active_learning.trainer import (
    append_frames_to_extxyz,
    dft_results_to_frames,
)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("labels", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--magnetic-element", required=True)
    p.add_argument("--validation-decoration", default="d2")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.labels / "manifest.json").read_text())
    splits: dict[str, list] = {"train": [], "validation": []}
    summary = []
    for entry in manifest:
        d = args.labels / entry["dir"]
        result = _parse_pw_out(str(d / "pw.out"), str(d), 0, 0.0, "qe")
        row = {**entry, "converged": result.converged, "notes": result.notes}
        if result.converged:
            frame = dft_results_to_frames([result], 0)[0]
            m = np.asarray(result.magmoms_muB)
            symbols = np.array(frame.atoms.get_chemical_symbols())
            row.update(
                energy_eV=result.energy_eV,
                magnetic_element_moments=[
                    round(float(x), 3) for x in m[symbols == args.magnetic_element]
                ],
                max_abs_moment=float(np.abs(m).max()),
                total_moment=float(m.sum()),
            )
            frame.atoms.info.update(
                config_id=entry["dir"], trajectory_id=entry["structure"],
                magnetic_state=entry["mode"], composition=entry["composition"],
            )  # fmt: skip
            val = entry["structure"].endswith(f"-{args.validation_decoration}")
            splits["validation" if val else "train"].append(frame)
        summary.append(row)
    for split, frames in splits.items():
        path = args.out / f"{split}.extxyz"
        path.unlink(missing_ok=True)
        append_frames_to_extxyz(frames, path)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for row in summary:
        print(row["dir"], row["converged"], row.get("energy_eV"),
              row.get("magnetic_element_moments"), row["notes"])  # fmt: skip
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
