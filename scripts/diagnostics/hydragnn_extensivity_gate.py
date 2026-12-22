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
        [--magnetic afm=0.8] \\
        [--baseline-logdir BEST6 --baseline-spin 1 --baseline-max-neighbours 80]

``--mlip-config mlip.yaml`` instead of ``--logdir`` measures the model with that file's settings.
``mlip_qualify.py`` needs it: the report's ``model_sha256`` covers the settings too.

``--magnetic`` is the state a magnetic model is evaluated in, as per-site ``initial_magmoms`` with
the convention of ``mlip_physics_eval.py --crystal ...:MAG``: ``nm`` (explicit zeros), ``fm=M``
(``M`` muB on every site) or ``afm=M`` (``bcc`` only: ``+M`` and ``-M`` on the two sublattices of
the cubic cell, which every supercell repeats, so the primitive one-atom cell is left out). Without
it the cells carry no moments, which a magnetic model refuses for a magnetizable element. Held-out
frames are evaluated at their DFT ``magmoms`` (the state they were labelled in), via
``evaluation_probe``: their own ``initial_magmoms`` (the SCF starting guess) are dropped, and a
frame without DFT moments carries none. A model without moment inputs ignores the moments.

``hcp`` cells use ``--c-over-a`` (ASE's reference c/a for the element when unset; pass the same
value as ``mlip_physics_eval.py --crystal El:hcp:A:C_OVER_A``). An hcp crystal has no cubic cell,
so its repeated unit is the 4-atom orthorhombic cell (1-atom primitive cell excluded: hcp has 2).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.eos import EquationOfState
from ase.io import read
from ase.units import GPa

from matsim_agents.backends.mlip.config import load_mlip_config, parse_mlip_config
from matsim_agents.backends.mlip.gate import report_model_sha256
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.magnetic_labels import evaluation_probe

# Repeats of the conventional cell (cubic; orthorhombic for hcp); with the primitive cell this
# gives 1, 2, 16, 54, 128, 250 and 432 atoms for bcc, and 2, 4, 32, 108, 256, 500, 864 for hcp.
REPEATS = (1, 2, 3, 4, 5, 6)


def magnetic_state(field: str | None) -> tuple[str, float] | None:
    """``nm``, ``fm=M`` or ``afm=M``, parsed as in ``mlip_physics_eval.py``; ``None``: no field."""
    if field is None:
        return None
    spec = importlib.util.spec_from_file_location(
        "mlip_physics_eval", Path(__file__).with_name("mlip_physics_eval.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._magnetic_state(field)


def _cell(element, lattice, a, magnetic, cubic=True, c_over_a=None):
    """One cell with the moments of ``magnetic`` (set before any repeat, which tiles them).

    ``cubic``: the repeated unit, the cubic cell, or for ``hcp`` the 4-atom orthorhombic one;
    otherwise the primitive cell. ``c_over_a`` sets c of an ``hcp`` cell.
    """
    if lattice == "hcp":
        kw = {"orthorhombic": cubic}
        if c_over_a is not None:
            kw["c"] = a * c_over_a
    elif c_over_a is not None:
        raise ValueError("c/a is defined for hcp only")
    else:
        kw = {"cubic": cubic}
    atoms = bulk(element, lattice, a=a, **kw)
    if magnetic is None:
        return atoms
    kind, moment = magnetic
    if kind == "afm":  # cubic bcc: corner and body centre, the two sublattices
        atoms.set_initial_magnetic_moments([moment, -moment])
    else:  # explicit zeros for nm: a magnetic model reads per-site moments
        atoms.set_initial_magnetic_moments([moment] * len(atoms))
    return atoms


def _lattice_series(calc, element, lattice, a, magnetic=None, c_over_a=None):
    afm = magnetic is not None and magnetic[0] == "afm"
    cells = [] if afm else [_cell(element, lattice, a, magnetic, cubic=False, c_over_a=c_over_a)]
    cells += [
        _cell(element, lattice, a, magnetic, c_over_a=c_over_a).repeat((n, n, n)) for n in REPEATS
    ]
    rows = []
    for atoms in cells:
        atoms.calc = calc
        e = atoms.get_potential_energy() / len(atoms)
        forces = atoms.get_forces()
        # max() over a list skips a NaN that follows a finite value; refuse it outright.
        if not (np.isfinite(e) and np.isfinite(forces).all()):
            raise ValueError(f"non-finite energy or forces on the {len(atoms)}-atom cell")
        f = float(np.abs(forces).max())
        row = {"natoms": len(atoms), "energy_per_atom": e, "max_abs_force": f}
        if magnetic is not None:
            row["total_initial_moment_muB"] = float(atoms.get_initial_magnetic_moments().sum())
        rows.append(row)
    epa = [r["energy_per_atom"] for r in rows]
    return {
        "cells": rows,
        "energy_per_atom_spread": float(max(epa) - min(epa)),
        "max_abs_force": float(max(r["max_abs_force"] for r in rows)),
    }


def _eos(calc, element, lattice, a, magnetic=None, c_over_a=None):
    vols, ens = [], []
    for s in np.linspace(0.94, 1.06, 13):  # c/a held fixed: a uniform scaling of the cell
        atoms = _cell(element, lattice, a * s, magnetic, c_over_a=c_over_a).repeat((3, 3, 3))
        atoms.calc = calc
        vols.append(atoms.get_volume() / len(atoms))
        ens.append(atoms.get_potential_energy() / len(atoms))
    try:
        v0, e0, b = EquationOfState(vols, ens, eos="birchmurnaghan").fit()
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc), "energies_per_atom": ens}
    ref = _cell(element, lattice, a, None, c_over_a=c_over_a)
    return {
        "a0": float(a * (v0 / (ref.get_volume() / len(ref))) ** (1 / 3)),
        "bulk_modulus_GPa": float(b / GPa),
        "e0_per_atom": float(e0),
        "energies_per_atom": [float(e) for e in ens],
    }


def _test_errors(calc, frames, energy_key):
    de, df = [], []
    for ref in frames:
        # Score at the DFT moments the frame was labelled with; starting guesses are dropped.
        atoms = evaluation_probe(ref)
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
    mag = magnetic_state(args.magnetic)
    coa = getattr(args, "c_over_a", None)
    return {
        "magnetic": None if mag is None else {"state": mag[0], "moment_muB": mag[1]},
        "c_over_a": coa,
        "lattice": _lattice_series(calc, args.element, args.lattice, args.a, mag, coa),
        "eos": _eos(calc, args.element, args.lattice, args.a, mag, coa),
        "test": _test_errors(calc, frames, energy_key) if frames else None,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--logdir")
    model.add_argument("--mlip-config", type=Path)
    p.add_argument("--element", required=True)
    p.add_argument("--lattice", required=True)
    p.add_argument("--a", type=float, required=True)
    p.add_argument("--c-over-a", type=float, default=None, help="hcp only; default: ASE's value")
    p.add_argument("--test-split", default=None)
    p.add_argument(
        "--magnetic",
        default=None,
        metavar="nm|fm=M|afm=M",
        help="magnetic state of the cells (per-site initial_magmoms); afm needs bcc",
    )
    p.add_argument("--baseline-logdir", default=None)
    p.add_argument("--baseline-spin", type=float, default=0.0)
    p.add_argument("--baseline-max-neighbours", type=int, default=None)
    p.add_argument("--spread-tol", type=float, default=1e-4, help="eV/atom")
    p.add_argument("--force-tol", type=float, default=1e-4, help="eV/A")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        mag = magnetic_state(args.magnetic)
    except ValueError as exc:
        p.error(str(exc))
    if mag is not None and mag[0] == "afm" and args.lattice != "bcc":
        p.error("--magnetic afm is defined for bcc only")
    if args.c_over_a is not None and (args.lattice != "hcp" or not args.c_over_a > 0):
        p.error("--c-over-a must be a positive value, for --lattice hcp only")

    frames = list(read(args.test_split, index=":")) if args.test_split else []
    if args.mlip_config:
        cfg = load_mlip_config(args.mlip_config)
        if cfg.backend != "hydragnn":
            p.error(f"{args.mlip_config}: backend {cfg.backend}, this gate is for hydragnn")
    else:
        cfg = parse_mlip_config({"backend": "hydragnn", "logdir": args.logdir})
    model_sha256 = report_model_sha256(cfg)
    calc = cfg.build_calculator()
    # The new model returns DFT totals; compare against the dataset's raw DFT energies.
    report = {
        "model_sha256": model_sha256,
        "model": {"logdir": str(cfg.logdir), **measure(calc, args, frames, "dft_total_energy")},
    }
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
