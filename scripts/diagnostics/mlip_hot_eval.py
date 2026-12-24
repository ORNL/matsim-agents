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

"""High-temperature check of an MLIP against DFT-labelled MD snapshots it was not trained on.

    python scripts/diagnostics/mlip_hot_eval.py --mlip-config mlip.yaml --frames hot.extxyz \\
        --training-dataset train.extxyz --out hot-eval.json

``--frames`` are labelled snapshots (energy, forces, stress) with ``temperature_K`` in their info,
for example active-learning labels. A composition that also occurs in a ``--training-dataset`` is
refused: the test holds out whole compositions, not frames.

Per composition and temperature:
- force error: the mean over frames of the per-frame mean absolute force-component error, also
  relative to the mean absolute DFT force component of the same frames (the gated value: thermal
  forces grow with temperature);
- pressure error: the mean of P(model) - P(DFT) on the same snapshots;
- lattice-constant error at temperature: pressure error / (3 B), with B the model's bulk modulus on
  those snapshots. It estimates how far the model's zero-pressure lattice is from the DFT one
  without DFT molecular dynamics;
- energy error per atom after removing the group's mean offset (reported, not gated: the model and
  the labels may use different energy references);
- zero-pressure NPT from the first snapshot: stable when it finishes, the volume stays within
  15 % and the atoms keep vibrating about their sites (Lindemann ratio below 0.15).

``mlip_qualification_gate.py --hot-frames`` applies the limits.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np
from ase import units

STRAIN = 0.003
MAX_VOLUME_CHANGE = 0.15
MAX_LINDEMANN = 0.15
MIN_SAMPLES = 10


def composition(atoms) -> str:
    counts = Counter(atoms.get_chemical_symbols())
    div = reduce(gcd, counts.values())
    return "".join(f"{el}{n // div}" for el, n in sorted(counts.items()))


def pressure_GPa(atoms) -> float:
    return float(-np.mean(atoms.get_stress(voigt=True, apply_constraint=False)[:3]) / units.GPa)


def bulk_modulus_GPa(atoms, calc) -> float:
    """-V dP/dV of the model at fixed scaled positions."""
    p = []
    for s in (-STRAIN, STRAIN):
        a = atoms.copy()
        a.set_cell(atoms.cell.array * (1 + s), scale_atoms=True)
        a.calc = calc
        p.append(pressure_GPa(a))
    return -(p[1] - p[0]) / (6 * STRAIN)


def md_stability(atoms, calc, temperature_K: float, *, steps: int, dt_fs: float, seed: int) -> dict:
    from ase.md.nptberendsen import NPTBerendsen
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    if not (np.isfinite(dt_fs) and dt_fs > 0):
        raise ValueError(f"dt_fs must be positive and finite, got {dt_fs}")
    a = atoms.copy()
    a.set_constraint()  # fixed atoms could not leave their sites
    a.calc = calc
    MaxwellBoltzmannDistribution(a, temperature_K=temperature_K, rng=np.random.default_rng(seed))
    Stationary(a)
    dyn = NPTBerendsen(
        a,
        timestep=dt_fs * units.fs,
        temperature_K=temperature_K,
        taut=100 * units.fs,
        pressure_au=0.0,
        taup=1000 * units.fs,
        compressibility_au=1.0 / (150.0 * units.GPa),
    )
    v0, scaled, volumes = a.get_volume(), [], []
    every = max(1, steps // 200)
    for step in range(1, steps + 1):
        try:
            dyn.run(1)
        except Exception as exc:  # noqa: BLE001 - a diverging model is the result
            return {"stable": False, "reason": f"MD failed at step {step}: {exc!r}"}
        change = a.get_volume() / v0 - 1
        if not abs(change) <= MAX_VOLUME_CHANGE:
            return {"stable": False, "reason": f"volume changed by {change:+.1%} at step {step}"}
        if step > steps // 2 and step % every == 0:
            scaled.append(a.get_scaled_positions(wrap=False))
            volumes.append(a.get_volume())
    if len(scaled) < MIN_SAMPLES:
        return {
            "stable": False,
            "reason": f"{len(scaled)} MD samples, at least {MIN_SAMPLES} needed: run more steps",
        }
    x = np.array(scaled)
    rms = float(np.sqrt((((x - x.mean(axis=0)) @ a.cell.array) ** 2).sum(axis=2).mean()))
    mean = atoms.copy()
    mean.set_cell(a.cell.array)
    mean.set_scaled_positions(x.mean(axis=0))
    d = mean.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    lindemann = rms / float(np.median(d.min(axis=1)))
    stable = lindemann <= MAX_LINDEMANN
    return {
        "stable": stable,
        "lindemann": lindemann,
        "volume_change": float(np.mean(volumes) / v0 - 1),
        "ps": steps * dt_fs / 1000,
        **(
            {} if stable else {"reason": f"Lindemann ratio {lindemann:.2f}: atoms left their sites"}
        ),
    }


def evaluate(frames, calc, *, md_steps: int = 5000, dt_fs: float = 2.0, seed: int = 0) -> dict:
    from matsim_agents.workflows.active_learning.evaluate import evaluation_probe

    groups = defaultdict(list)
    for i, f in enumerate(frames):
        if "temperature_K" not in f.info:
            raise ValueError(f"frame {i} has no temperature_K")
        source = f.info.get("label_source", "dft")
        if source != "dft":
            raise ValueError(f"frame {i} has {source} labels, not DFT ones")
        groups[composition(f), float(f.info["temperature_K"])].append(f)
    out = {}
    for (comp, t), members in sorted(groups.items()):
        force, scale, dp, bulk, de = [], [], [], [], []
        for f in members:
            probe = evaluation_probe(f)
            probe.set_constraint()
            probe.calc = calc
            reference = f.get_forces(apply_constraint=False)
            force.append(float(np.abs(probe.get_forces() - reference).mean()))
            scale.append(float(np.abs(reference).mean()))
            dp.append(pressure_GPa(probe) - pressure_GPa(f))
            bulk.append(bulk_modulus_GPa(probe, calc))
            de.append((probe.get_potential_energy() - f.get_potential_energy()) / len(f))
        b = float(np.mean(bulk))
        mean_force = float(np.mean(scale))
        row = {
            "composition": comp,
            "temperature_K": t,
            "n_frames": len(members),
            "force_mae_eV_per_A": float(np.mean(force)),
            "force_mae_max_frame_eV_per_A": float(np.max(force)),
            "dft_mean_abs_force_eV_per_A": mean_force,
            "force_error_rel": float(np.mean(force)) / mean_force if mean_force > 0 else None,
            "pressure_error_GPa": float(np.mean(dp)),
            "bulk_modulus_GPa": b,
            "lattice_error_rel": float(np.mean(dp) / (3 * b)) if 0 < b < np.inf else None,
            "energy_mae_after_shift_eV_per_atom": float(np.abs(np.array(de) - np.mean(de)).mean()),
        }
        if md_steps:
            start = evaluation_probe(members[0])
            row["md"] = md_stability(start, calc, t, steps=md_steps, dt_fs=dt_fs, seed=seed)
        out[f"{comp}@{repr(t).removesuffix('.0')}K"] = row
    return out


def main(argv=None) -> int:
    from ase.io import iread, read

    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.backends.mlip.gate import report_model_sha256
    from matsim_agents.core.fileio import atomic_write_text

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mlip-config", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--training-dataset", required=True, action="append", type=Path)
    ap.add_argument(
        "--md-steps", type=int, default=5000, help="0 skips the MD (then not gated as stable)"
    )
    ap.add_argument("--dt-fs", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    frames = read(args.frames, index=":")
    seen = {composition(a) for p in args.training_dataset for a in iread(p, index=":")}
    leaked = sorted({composition(f) for f in frames} & seen)
    if leaked:
        print(f"refused: compositions also in the training data: {leaked}", file=sys.stderr)
        return 2
    cfg = load_mlip_config(args.mlip_config)
    model_sha256 = report_model_sha256(cfg)
    calc = make_mlip_calculator(cfg)
    groups = evaluate(frames, calc, md_steps=args.md_steps, dt_fs=args.dt_fs, seed=args.seed)
    report = {
        "mlip_config": str(args.mlip_config),
        "model_sha256": model_sha256,
        "frames": str(args.frames),
        "training_datasets": [str(p) for p in args.training_dataset],
        "groups": groups,
    }
    atomic_write_text(args.out, json.dumps(report, indent=2) + "\n")
    for name, r in groups.items():
        lattice, rel = r["lattice_error_rel"], r["force_error_rel"]
        print(
            f"{name}: force MAE {r['force_mae_eV_per_A']:.3f} eV/A "
            f"({'n/a' if rel is None else format(rel, '.1%')} of the DFT force), pressure error "
            f"{r['pressure_error_GPa']:+.2f} GPa, lattice error "
            f"{'n/a' if lattice is None else format(lattice, '+.2%')}, "
            f"MD {r.get('md', {}).get('stable')}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
