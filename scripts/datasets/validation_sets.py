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

"""Small DFT validation sets for what the W-alloy campaign simulates but the near-equilibrium
dataset (pure elements) does not cover: mixing energies, point defects and close collisions.

    validation_sets.py build --a 3.18 --out DIR [--families mixing defects collisions]
        [--mlip-config mlip.yaml]   # relax defect geometries with the MLIP first
    near_equilibrium_qe.py label --structures DIR/structures.extxyz \
        --qe-config qe.yaml --workdir DIR/runs ...
    near_equilibrium_qe.py collect --structures DIR/structures.extxyz \
        --workdir DIR/runs --out DIR/labelled.extxyz
    validation_sets.py compare --labelled DIR/labelled.extxyz \
        --mlip-config mlip.yaml --out DIR/report.json

``build`` writes ``structures.extxyz`` in the format of ``near_equilibrium_qe.py`` (``frame_id``,
``family``, ``kpts``), so its ``label`` and ``collect`` run them with one DFT protocol. Families:

* ``mixing``     B2 W-X (X = Ta, Cr, V, Hf, Mo) and random 16-atom cells at the target composition,
                 at a Vegard lattice constant, with the pure-element cells at the same constant;
* ``defects``    W 3x3x3: vacancy, 1NN divacancy, <110>/<111>/<100> dumbbells, solute
                 substitution, solute-vacancy 1NN pair, and three unrelaxed positions along the
                 <111> vacancy jump (the saddle neighbourhood);
* ``collisions`` an atom of each element pushed toward its neighbour along <111> and
                 <100> in a 16-atom cell,
                 at 1.2-2.4 A (the range ZBL is joined over).

``compare`` reports the MLIP error of *excess* energies, ``E - sum_i n_i e_i`` with ``e_i`` the
per-atom energy of the reference cells named in each frame's ``ref_terms``, so the DFT-code
offsets (QE vs the VASP training data) cancel, plus the force error. It applies no threshold:
these sets are validation, not training data, and the verdict belongs to the report.
Geometries are single points; defect and saddle cells are not DFT-relaxed. Pass ``--mlip-config``
to build to relax them with the model (positions only): the DFT then tests the model
where it believes the minimum is.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from ase import Atom

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "near_equilibrium_qe", HERE / "near_equilibrium_qe.py"
)
nq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nq)

# DFT-PBE lattice constants (benchmarks/refractory_physics/pbe.yaml) for the Vegard constant.
# These are BCC constants: every cell built from them is BCC. pbe.yaml holds Hf only in its HCP
# ground state (a = 3.2027, c = 5.0649 Å), and that a is not a BCC constant (a BCC cell at
# 3.2027 Å holds 16.4 Å^3/atom against 22.5). BCC Hf is taken at the HCP atomic volume,
# a = (2 V_hcp)^(1/3), until the round-0 QE EOS of BCC Hf replaces it.
HF_HCP_A, HF_HCP_C = 3.2027, 5.0649


def bcc_a_at_hcp_volume(a: float, c: float) -> float:
    """BCC lattice constant with the atomic volume of an HCP crystal of lattice ``a``, ``c``."""
    return (2 * (3**0.5 / 2) * a * a * c / 2) ** (1 / 3)


A_PBE = {"W": 3.184, "Mo": 3.163, "Ta": 3.319, "V": 2.997, "Cr": 2.846,
         "Hf": round(bcc_a_at_hcp_volume(HF_HCP_A, HF_HCP_C), 4)}  # fmt: skip
TARGET = {"W": 640, "Ta": 128, "Cr": 64, "V": 96, "Hf": 32, "Mo": 64}  # examples/fusion_bcc_1024
SOLUTES = ("Ta", "Cr", "V", "Hf", "Mo")
KSPACING = 0.22
COLLISION_R = (1.2, 1.6, 2.0, 2.4)


def _bcc(el, a, rep=1):
    from ase.build import bulk

    return bulk(el, "bcc", a=a, cubic=True).repeat((rep,) * 3)


def _add(frames, atoms, family, fid, **info):
    atoms.info.update(
        {"family": family, "frame_id": fid, **{k: v for k, v in info.items() if v is not None}}
    )
    atoms.info["kpts"] = " ".join(map(str, nq.kmesh(atoms, KSPACING)))
    atoms.pbc = True
    frames.append(atoms)
    return fid


def _terms(atoms, ref_ids):
    """``ref_terms``: ``id:count`` per element; count x per-atom energy of reference ``id``."""
    from collections import Counter

    return " ".join(
        f"{ref_ids[s]}:{n}" for s, n in sorted(Counter(atoms.get_chemical_symbols()).items())
    )


def counts_for(n_atoms, fractions):
    """Largest-remainder integer composition summing to ``n_atoms``; every element present."""
    raw = {k: v * n_atoms for k, v in fractions.items()}
    out = {k: max(1, math.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - math.floor(raw[k]), reverse=True):
        if sum(out.values()) >= n_atoms:
            break
        out[k] += 1
    while sum(out.values()) > n_atoms:
        out[max(out, key=out.get)] -= 1
    return out


def mixing(frames, rng):
    for x in SOLUTES:
        a = 0.5 * (A_PBE["W"] + A_PBE[x])
        refs = {
            el: _add(frames, _bcc(el, a), "mixref", f"mixref-{el}-W{x}", role="ref")
            for el in ("W", x)
        }
        b2 = _bcc("W", a)
        b2.symbols[1] = x
        _add(frames, b2, "mixing", f"mix-b2-W{x}", ref_terms=_terms(b2, refs), kind="b2")
    fr = {k: v / sum(TARGET.values()) for k, v in TARGET.items()}
    a = sum(fr[k] * A_PBE[k] for k in fr)
    refs = {
        el: _add(frames, _bcc(el, a), "mixref", f"mixref-{el}-target", role="ref") for el in TARGET
    }
    for i in range(4):
        cell = _bcc("W", a, rep=2)
        syms = [s for s, n in counts_for(len(cell), fr).items() for _ in range(n)]
        cell.set_chemical_symbols([syms[j] for j in rng.permutation(len(syms))])
        cell.positions += rng.normal(scale=0.02, size=cell.positions.shape)
        _add(
            frames,
            cell,
            "mixing",
            f"mix-random-target-{i}",
            ref_terms=_terms(cell, refs),
            kind="random_target",
        )


def _nn(atoms, i, n=1):
    d = atoms.get_distances(i, range(len(atoms)), mic=True)
    d[i] = np.inf
    return list(np.argsort(d)[:n])


def defects(frames, a, relax):
    host = _bcc("W", a, rep=3)
    refs = {
        el: _add(frames, _bcc(el, a), "defref", f"defref-{el}", role="ref")
        for el in ("W", *SOLUTES)
    }
    _add(frames, host.copy(), "defects", "def-bulk", ref_terms=_terms(host, refs), kind="bulk")

    def add(atoms, fid, kind, **kw):
        _add(
            frames,
            atoms,
            "defects",
            fid,
            ref_terms=_terms(atoms, refs),
            kind=kind,
            relax=relax or None,
            **kw,
        )

    j = _nn(host, 0)[0]
    v = host.copy()
    del v[0]
    add(v, "def-vac", "vacancy")
    dv = host.copy()
    del dv[[0, j]]
    add(dv, "def-divac-1nn", "divacancy")
    for name, d in (("110", (1, 1, 0)), ("111", (1, 1, 1)), ("100", (1, 0, 0))):
        u = np.array(d, float) / np.linalg.norm(d)
        s = host.copy()
        p = s.positions[0].copy()
        s.positions[0] = p + 0.35 * a * u
        s.append(Atom("W", position=p - 0.35 * a * u))
        add(s, f"def-sia-{name}", "dumbbell", direction=name)
    for x in SOLUTES:
        s = host.copy()
        s.symbols[0] = x
        add(s, f"def-sub-{x}", "solute")
        sv = s.copy()
        del sv[j]
        add(sv, f"def-vsol-{x}", "solute_vacancy")
    # unrelaxed vacancy jump: 1NN j moved a fraction t of the way into the vacancy at site 0
    for t in (0.25, 0.5, 0.75):
        m = host.copy()
        vec = m.get_distance(j, 0, mic=True, vector=True)
        m.positions[j] += t * vec
        del m[0]
        add(m, f"def-jump-{int(t * 100):02d}", "saddle", jump_fraction=t)


def collisions(frames, a, elements):
    for el in elements:
        a_el = A_PBE[el]
        ref = _add(
            frames,
            _bcc(el, a_el, rep=2),
            "collision",
            f"coll-{el}-unperturbed",
            kind="unperturbed",
            element=el,
        )
        for name, d in (("111", (1, 1, 1)), ("100", (1, 0, 0))):
            u = np.array(d, float) / np.linalg.norm(d)
            length = a_el * (
                math.sqrt(3) / 2 if name == "111" else 1.0
            )  # distance to the atom pushed toward
            for r in COLLISION_R:
                c = _bcc(el, a_el, rep=2)
                c.positions[0] += (
                    length - r
                ) * u  # atom 0 now sits r from that neighbour (others may be closer)
                _add(
                    frames,
                    c,
                    "collision",
                    f"coll-{el}-{name}-r{r:.1f}",
                    kind="pushed",
                    element=el,
                    direction=name,
                    nn_distance=float(c.get_distances(0, range(1, len(c)), mic=True).min()),
                    ref_terms=f"{ref}:{len(c)}",
                )


def build(args) -> int:
    from ase.io import write

    rng = np.random.default_rng(args.seed)
    frames: list = []
    if "mixing" in args.families:
        mixing(frames, rng)
    relax = args.mlip_config is not None
    if "defects" in args.families:
        defects(frames, args.a, relax)
    if "collisions" in args.families:
        collisions(frames, args.a, args.elements)
    if relax:
        _relax(frames, args.mlip_config)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "structures.extxyz", frames, format="extxyz")
    print(
        json.dumps({"frames": len(frames), "families": sorted({f.info["family"] for f in frames})})
    )
    return 0


def _relax(frames, config):
    from ase.optimize import BFGS

    from matsim_agents.backends.mlip.config import load_mlip_config

    calc = load_mlip_config(config).build_calculator()
    for f in frames:
        if f.info.get("relax"):
            f.calc = calc
            BFGS(f, logfile=None).run(fmax=0.02, steps=200)
            f.calc = None
            f.info["relax"] = "mlip"  # the model's own minimum; DFT is a single point there


def _excess(energies, frames):
    """Excess energy per frame from ``ref_terms``; frames without terms are skipped."""
    by_id = {f.info["frame_id"]: len(f) for f in frames}
    out = {}
    for f in frames:
        terms = f.info.get("ref_terms")
        if not terms:
            continue
        e = energies[f.info["frame_id"]]
        for t in str(terms).split():
            rid, n = t.rsplit(":", 1)
            e -= int(n) * energies[rid] / by_id[rid]
        out[f.info["frame_id"]] = e
    return out


def compare(args) -> int:
    from ase.io import read

    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.core.fileio import atomic_write_text

    frames = read(args.labelled, index=":", format="extxyz")
    calc = load_mlip_config(args.mlip_config).build_calculator()
    dft, mlip, dforce = {}, {}, {}
    for f in frames:
        fid = f.info["frame_id"]
        dft[fid] = f.get_potential_energy()
        g = f.copy()
        g.calc = calc
        mlip[fid] = g.get_potential_energy()
        dforce[fid] = float(np.abs(g.get_forces() - f.get_forces()).mean())
    return _report(frames, dft, mlip, dforce, args.out, atomic_write_text)


def _report(frames, dft, mlip, dforce, out, writer) -> int:
    ex_d, ex_m = _excess(dict(dft), frames), _excess(dict(mlip), frames)
    fam: dict[str, dict] = {}
    for f in frames:
        fid, family = f.info["frame_id"], f.info["family"]
        if fid not in ex_d:
            continue
        err = (ex_m[fid] - ex_d[fid]) / (len(f) if family == "mixing" else 1.0)
        row = {
            "frame": fid,
            "kind": f.info.get("kind"),
            "dft_excess": ex_d[fid] / (len(f) if family == "mixing" else 1.0),
            "mlip_excess": ex_m[fid] / (len(f) if family == "mixing" else 1.0),
            "error": err,
            "force_mae_eV_per_A": dforce[fid],
        }
        fam.setdefault(family, {"unit": "eV/atom" if family == "mixing" else "eV", "rows": []})[
            "rows"
        ].append(row)
    for v in fam.values():
        e = np.array([r["error"] for r in v["rows"]])
        v["n"], v["mae"], v["max_abs"] = len(e), float(np.abs(e).mean()), float(np.abs(e).max())
        v["force_mae_eV_per_A"] = float(np.mean([r["force_mae_eV_per_A"] for r in v["rows"]]))
    writer(Path(out), json.dumps(fam, indent=1) + "\n")
    for k, v in fam.items():
        print(
            f"{k}: n={v['n']} excess-energy MAE {v['mae']:.4g} {v['unit']}, "
            f"max {v['max_abs']:.4g}; force MAE {v['force_mae_eV_per_A']:.3g} eV/A"
        )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument(
        "--a", type=float, default=A_PBE["W"], help="host (W) lattice constant for the defect cells"
    )
    b.add_argument(
        "--families",
        nargs="+",
        default=["mixing", "defects", "collisions"],
        choices=["mixing", "defects", "collisions"],
    )
    b.add_argument("--elements", nargs="+", default=list(TARGET), help="collision elements")
    b.add_argument("--mlip-config", type=Path, default=None)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--labelled", required=True)
    c.add_argument("--mlip-config", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    return build(args) if args.cmd == "build" else compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
