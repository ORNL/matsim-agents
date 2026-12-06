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

"""Validation errors and magnetic-state energy differences of fine-tuned branch-7 heads.

Each model is evaluated at the DFT moments of every frame (``initial_magmoms`` = DFT magmoms);
a model without magnetic inputs ignores them, so it gives one energy per geometry and cannot
separate the states. Writes ``evaluation.json`` next to the validation file.

    python -m benchmarks.magnetic_labels.evaluate <validation.extxyz> <logdir> [<logdir> ...]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import read

from matsim_agents.backends.mlip.calculator import make_mlip_calculator
from matsim_agents.backends.mlip.config import HydraGNNConfig

PAIRS = (("ferromagnetic", "nonmagnetic"), ("antiferromagnetic", "ferromagnetic"))


def evaluate(frames: list, logdir: str) -> dict:
    calc = make_mlip_calculator(HydraGNNConfig(logdir=logdir))
    rows = []
    for frame in frames:
        dft_e = frame.get_potential_energy()
        dft_f = frame.get_forces()
        moments = np.asarray(frame.calc.results["magmoms"])
        atoms = frame.copy()
        atoms.calc = None
        atoms.set_initial_magnetic_moments(moments)
        atoms.calc = calc
        rows.append(dict(
            structure=frame.info["trajectory_id"], state=frame.info["magnetic_state"],
            n=len(atoms), dft=dft_e, pred=float(atoms.get_potential_energy()),
            force_mae=float(np.abs(atoms.get_forces() - dft_f).mean()),
        ))  # fmt: skip
    err = np.array([(r["pred"] - r["dft"]) / r["n"] for r in rows])
    by: dict[str, dict] = defaultdict(dict)
    for r in rows:
        by[r["structure"]][r["state"]] = r
    diffs = []
    for structure, states in sorted(by.items()):
        for a, b in PAIRS:
            if a in states and b in states:
                diffs.append(dict(
                    structure=structure, pair=f"{a[:3]}-{b[:3]}",
                    dft_meV=1e3 * (states[a]["dft"] - states[b]["dft"]),
                    pred_meV=1e3 * (states[a]["pred"] - states[b]["pred"]),
                ))  # fmt: skip
    agree = sum(np.sign(d["pred_meV"]) == np.sign(d["dft_meV"]) for d in diffs)
    return dict(
        energy_mae_meV_per_atom=1e3 * float(np.abs(err).mean()),
        energy_mae_offset_removed_meV_per_atom=1e3 * float(np.abs(err - err.mean()).mean()),
        force_mae_eV_per_A=float(np.mean([r["force_mae"] for r in rows])),
        state_difference_mae_meV=(
            float(np.mean([abs(d["pred_meV"] - d["dft_meV"]) for d in diffs])) if diffs else None
        ),
        sign_agreement=f"{agree}/{len(diffs)}",
        differences=diffs,
    )


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        raise SystemExit(__doc__)
    frames = read(args[0], index=":")
    report = {}
    for logdir in args[1:]:
        report[logdir] = evaluate(frames, logdir)
        print(Path(logdir).name, {k: v for k, v in report[logdir].items() if k != "differences"})
    Path(args[0]).with_name("evaluation.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
