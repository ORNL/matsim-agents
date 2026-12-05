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

"""Extensivity gate for a HydraGNN branch-7 single-head model.

On perfect lattices of one element, E/atom must not depend on the supercell size and the
forces must vanish. The script also reports the equation of state and the errors on a held-out
split from ``hydragnn_adios_subset``. With ``--baseline-logdir``, pretrained branch-7 (graph
readout) is measured on the same structures for comparison.

    python scripts/diagnostics/hydragnn_extensivity_gate.py --logdir NEW --element W \\
        --lattice bcc --a 3.165 --test-split SUBSET/testset.extxyz --out gate.json \\
        [--baseline-logdir BEST6 --baseline-spin 1 --baseline-max-neighbours 80]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from ase.build import bulk
from ase.eos import EquationOfState
from ase.io import read
from ase.units import GPa

from matsim_agents.backends.mlip.config import parse_mlip_config
from matsim_agents.core.fileio import atomic_write_text

# Cubic repeats; with the primitive cell this gives 1, 2, 16, 54, 128, 250 and 432 atoms (bcc).
REPEATS = (1, 2, 3, 4, 5, 6)


def _lattice_series(calc, element, lattice, a):
    cells = [bulk(element, lattice, a=a)]
    cells += [bulk(element, lattice, a=a, cubic=True).repeat((n, n, n)) for n in REPEATS]
    rows = []
    for atoms in cells:
        atoms.calc = calc
        e = atoms.get_potential_energy() / len(atoms)
        forces = atoms.get_forces()
        # max() over a list skips a NaN that follows a finite value; refuse it outright.
        if not (np.isfinite(e) and np.isfinite(forces).all()):
            raise ValueError(f"non-finite energy or forces on the {len(atoms)}-atom cell")
        f = float(np.abs(forces).max())
        rows.append({"natoms": len(atoms), "energy_per_atom": e, "max_abs_force": f})
    epa = [r["energy_per_atom"] for r in rows]
    return {
        "cells": rows,
        "energy_per_atom_spread": float(max(epa) - min(epa)),
        "max_abs_force": float(max(r["max_abs_force"] for r in rows)),
    }


def _eos(calc, element, lattice, a):
    vols, ens = [], []
    for s in np.linspace(0.94, 1.06, 13):
        atoms = bulk(element, lattice, a=a * s, cubic=True).repeat((3, 3, 3))
        atoms.calc = calc
        vols.append(atoms.get_volume() / len(atoms))
        ens.append(atoms.get_potential_energy() / len(atoms))
    try:
        v0, e0, b = EquationOfState(vols, ens, eos="birchmurnaghan").fit()
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc), "energies_per_atom": ens}
    atoms_per_cell = len(bulk(element, lattice, a=a, cubic=True))
    return {
        "a0": float((atoms_per_cell * v0) ** (1 / 3)),
        "bulk_modulus_GPa": float(b / GPa),
        "e0_per_atom": float(e0),
        "energies_per_atom": [float(e) for e in ens],
    }


def _test_errors(calc, frames, energy_key):
    de, df = [], []
    for ref in frames:
        atoms = ref.copy()
        atoms.calc = calc
        target = ref.info[energy_key] if energy_key in ref.info else ref.get_potential_energy()
        de.append((atoms.get_potential_energy() - target) / len(atoms))
        df.append(np.abs(atoms.get_forces() - ref.get_forces()).ravel())
    de = np.asarray(de)
    df = np.concatenate(df)
    return {
        "n_frames": len(frames),
        "energy_per_atom_mae": float(np.abs(de).mean()),
        "energy_per_atom_mae_after_mean_shift": float(np.abs(de - de.mean()).mean()),
        "energy_per_atom_mean_error": float(de.mean()),
        "force_mae": float(df.mean()),
    }


def measure(calc, args, frames, energy_key):
    return {
        "lattice": _lattice_series(calc, args.element, args.lattice, args.a),
        "eos": _eos(calc, args.element, args.lattice, args.a),
        "test": _test_errors(calc, frames, energy_key) if frames else None,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--logdir", required=True)
    p.add_argument("--element", required=True)
    p.add_argument("--lattice", required=True)
    p.add_argument("--a", type=float, required=True)
    p.add_argument("--test-split", default=None)
    p.add_argument("--baseline-logdir", default=None)
    p.add_argument("--baseline-spin", type=float, default=0.0)
    p.add_argument("--baseline-max-neighbours", type=int, default=None)
    p.add_argument("--spread-tol", type=float, default=1e-4, help="eV/atom")
    p.add_argument("--force-tol", type=float, default=1e-4, help="eV/A")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    frames = list(read(args.test_split, index=":")) if args.test_split else []
    calc = parse_mlip_config({"backend": "hydragnn", "logdir": args.logdir}).build_calculator()
    # The new model returns DFT totals; compare against the dataset's raw DFT energies.
    report = {"model": {"logdir": args.logdir, **measure(calc, args, frames, "dft_total_energy")}}
    if args.baseline_logdir:
        base_cfg = {
            "backend": "hydragnn",
            "logdir": args.baseline_logdir,
            "inference_head": "OMat24",
            "spin": args.baseline_spin,
        }
        if args.baseline_max_neighbours is not None:
            base_cfg["max_neighbours"] = args.baseline_max_neighbours
        base = parse_mlip_config(base_cfg).build_calculator()
        # Pretrained branch-7 predicts the pretraining label (the extxyz ``energy``).
        report["baseline_branch7_graph_head"] = {
            "logdir": args.baseline_logdir,
            **measure(base, args, frames, "energy"),
        }
    lat = report["model"]["lattice"]
    report["gate"] = {
        "spread_tol_eV_per_atom": args.spread_tol,
        "force_tol_eV_per_A": args.force_tol,
        "extensive": lat["energy_per_atom_spread"] <= args.spread_tol,
        "zero_forces": lat["max_abs_force"] <= args.force_tol,
    }
    report["gate"]["passed"] = report["gate"]["extensive"] and report["gate"]["zero_forces"]
    atomic_write_text(args.out, json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["gate"], indent=2))
    for name in ("model", "baseline_branch7_graph_head"):
        if name in report:
            r = report[name]
            print(
                f"{name}: E/atom spread {r['lattice']['energy_per_atom_spread']:.3e} eV, "
                f"max|F| {r['lattice']['max_abs_force']:.3e}, a0 {r['eos'].get('a0')}, "
                f"B {r['eos'].get('bulk_modulus_GPa')}, test {r['test']}"
            )
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
