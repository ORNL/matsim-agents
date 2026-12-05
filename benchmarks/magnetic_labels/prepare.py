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

"""Prepare spin-polarized QE single points of W-rich alloy cells in NM/FM/AFM states.

Inputs are written through the AL QE backend (``QEBackend._settings_for`` + ``write_pw_input``)
with the AL campaign's QE protocol and the magnetism block of a campaign file, so these labels
are the ones the AL loop would produce. Three decorations per composition; each decoration puts
Cr on both simple-cubic sublattices so the antiparallel trial exists.

    python -m benchmarks.magnetic_labels.prepare --al-config <al.yaml> \
        --magnetism-campaign <campaign.yaml> --pseudo-dir <dir> --pw-bin <pw.x> \
        --pw-wrapper <_qe-step-frontier.sh> --compositions <compositions.json> --out <labels_dir>

``compositions.json`` maps a name to element counts (32 atoms, a 2x2x4 bcc cell).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from ase.build import bulk
from ase.io import write

from matsim_agents.backends.dft.config import DFTConfig
from matsim_agents.backends.dft.qe import QEBackend
from matsim_agents.backends.dft.qe_relax import write_pw_input
from matsim_agents.science.magnetism.generators import bcc_nn_cutoff
from matsim_agents.science.magnetism.survey import MagneticSurvey, survey_configurations


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--al-config", type=Path, required=True)
    p.add_argument("--magnetism-campaign", type=Path, required=True)
    p.add_argument("--pseudo-dir", required=True)
    p.add_argument("--pw-bin", required=True)
    p.add_argument("--pw-wrapper", required=True)
    p.add_argument("--compositions", type=Path, required=True)
    p.add_argument("--magnetic-element", required=True, help="element split across sublattices")
    p.add_argument("--host", required=True, help="bcc host element of the template cell")
    p.add_argument("--lattice-a", type=float, required=True)
    p.add_argument("--decorations", type=int, default=3)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    al = yaml.safe_load(args.al_config.read_text())
    camp = yaml.safe_load(args.magnetism_campaign.read_text())
    if al["dft"]["qe"].get("pw_template") is not None:
        raise SystemExit(
            f"{args.al_config}: dft.qe.pw_template is not supported here; the inputs are "
            "written from the QE settings, so the template's namelists would be ignored"
        )
    qe = {**al["dft"]["qe"], "pw_bin": args.pw_bin, "pw_wrapper": args.pw_wrapper}
    qe["pseudo_dir"] = args.pseudo_dir
    backend = QEBackend(DFTConfig(backend="qe", qe=qe).qe)
    survey = MagneticSurvey.model_validate(camp["magnetism"])
    a = args.lattice_a
    nn = bcc_nn_cutoff(a)
    compositions = json.loads(args.compositions.read_text())
    rng = np.random.default_rng(args.seed)
    manifest = []
    for comp, counts in compositions.items():
        for dec in range(args.decorations):
            base = bulk(args.host, "bcc", a=a, cubic=True).repeat((2, 2, 4))
            n = len(base)
            if sum(counts.values()) != n:
                raise SystemExit(f"{comp}: {sum(counts.values())} atoms, the cell has {n}")
            sub = np.array([round(float(2 * p_.sum() / a)) % 2 for p_ in base.positions])
            if counts.get(args.magnetic_element, 0) < 2:
                raise SystemExit(
                    f"{comp}: needs at least 2 {args.magnetic_element} atoms, one per sublattice"
                )
            while True:
                symbols = np.array([s for s, k in counts.items() for _ in range(k)])
                rng.shuffle(symbols)
                mag = symbols == args.magnetic_element
                if set(sub[mag]) == {0, 1}:
                    break
            atoms = base.copy()
            atoms.set_chemical_symbols(list(symbols))
            strain = np.eye(3) + np.triu(rng.uniform(-0.01, 0.01, (3, 3)))
            strain = 0.5 * (strain + strain.T)
            atoms.set_cell(atoms.cell @ strain, scale_atoms=True)
            atoms.positions += rng.normal(0.0, 0.04, atoms.positions.shape)
            atoms.wrap()
            atoms.arrays["atom_id"] = np.arange(n)
            sid = f"{comp}-d{dec}"
            for config in survey_configurations(atoms, sid, survey, nn_cutoff_A=nn):
                d = args.out / f"{sid}-{config.mode}"
                d.mkdir(parents=True, exist_ok=True)
                settings = backend._settings_for(atoms)
                write_pw_input(
                    atoms, settings, str(d / "pw.in"), prefix="pwscf", outdir="./tmp",
                    magnetic_config=config,
                )  # fmt: skip
                write(d / "structure.extxyz", atoms, format="extxyz")
                (d / "magnetic_config.json").write_text(config.to_json())
                manifest.append(
                    {"dir": d.name, "structure": sid, "composition": comp, "mode": config.mode}
                )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(len(manifest), "calculations")


if __name__ == "__main__":
    main()
