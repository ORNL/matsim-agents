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

"""Three cheap QE checks that fix the one DFT protocol used for every label.

1. Cutoff: stress and C_ij of a 2-atom cell at two cutoff pairs (80/960 Ry of the near-equilibrium
   labels vs 100/1200 Ry of the engine campaign).

    qe_protocol_check.py cutoff-build   --element W --a 3.184 --out DIR
    near_equilibrium_qe.py label --structures DIR/structures.extxyz \
        --qe-config qe-80.yaml --workdir DIR/runs-80 ...     (and qe-100.yaml, runs-100)
    near_equilibrium_qe.py collect ... --out DIR/lab-80.extxyz   (and lab-100.extxyz)
    qe_protocol_check.py cutoff-compare --a DIR/lab-80.extxyz --b DIR/lab-100.extxyz \
        --out DIR/report.json

2. Magnetism: antiferromagnetic vs non-magnetic energy of the 2-atom bcc cell (default Cr) over a
   range of lattice constants, with the same QE settings. The energy gain of the AFM state decides
   whether non-magnetic labels are acceptable for that element.

    qe_protocol_check.py magnetism-run --element Cr --qe-config qe.yaml \
        --workdir DIR/mag [--gpu ...]
    qe_protocol_check.py magnetism-report --workdir DIR/mag --out DIR/mag.json

3. Magnetism of one alloy frame: the same frame non-magnetic, with parallel and with alternating
   starting moments on one element (default Cr). One state per call, so the states can run on
   separate GPUs at once:

    qe_protocol_check.py alloy-magnetism-run --structures S.extxyz --frame-id ID --state fm \
        --qe-config qe.yaml --workdir DIR/alloy-mag [--gpu ...]
    qe_protocol_check.py alloy-magnetism-report --workdir DIR/alloy-mag --out DIR/alloy-mag.json

Both reports apply the stated tolerances and exit 1 when exceeded; the tolerances are arguments.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "near_equilibrium_qe", HERE / "near_equilibrium_qe.py"
)
nq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nq)

GPA = 160.21766208
AMPS = (-0.01, -0.005, 0.005, 0.01)
# Cubic: strain e1 gives C11 (sigma_1) and C12 (sigma_2); shear e4 gives C44.
MAG_LATTICE_SCAN = (-0.04, -0.02, 0.0, 0.02, 0.04)  # relative to --a


def cutoff_build(args) -> int:
    from ase.build import bulk
    from ase.io import write

    cell0 = bulk(args.element, "bcc", a=args.a, cubic=True)
    k = " ".join(map(str, nq.kmesh(cell0, args.kspacing)))
    frames = []
    for s in (-0.01, 0.0, 0.01):
        f = nq._strained(cell0, s * np.eye(3))
        f.info.update(
            {"family": "cutoff-eos", "frame_id": f"{args.element}-cut-eos-{s:+.3f}", "kpts": k}
        )
        frames.append(f)
    for voigt in (0, 3):
        for amp in AMPS:
            f = nq._strained(cell0, nq._voigt_strain(voigt, amp))
            f.info.update(
                {
                    "family": "cutoff-elastic",
                    "voigt": voigt,
                    "amp": amp,
                    "frame_id": f"{args.element}-cut-v{voigt}-{amp:+.3f}",
                    "kpts": k,
                }
            )
            frames.append(f)
    for f in frames:
        f.pbc = True
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "structures.extxyz", frames, format="extxyz")
    print(f"{len(frames)} 2-atom frames, k-mesh {k}")
    return 0


def cij_from_frames(frames) -> dict:
    """C11, C12, C44 (GPa) from central stress differences, plus the pressure at V0."""
    rows: dict[tuple[int, float], np.ndarray] = {}
    p0 = None
    for f in frames:
        s = np.asarray(f.get_stress(voigt=True)) * GPA  # ASE: tensile positive
        if f.info["family"] == "cutoff-elastic":
            rows[(int(f.info["voigt"]), round(float(f.info["amp"]), 6))] = s
        elif abs(float(f.info["frame_id"].rsplit("-", 1)[1])) < 1e-9:
            p0 = float(-np.mean(s[:3]))

    def slope(v, comp):
        # the +-0.005 and +-0.01 pairs are averaged; shear amplitudes are engineering (gamma)
        out = [(rows[(v, a)][comp] - rows[(v, -a)][comp]) / (2 * a) for a in (0.005, 0.01)]
        return float(np.mean(out))

    return {
        "C11_GPa": slope(0, 0),
        "C12_GPa": slope(0, 1),
        "C44_GPa": slope(3, 3),
        "pressure_at_V0_GPa": p0,
        "stress_voigt_GPa": {
            f.info["frame_id"]: (np.asarray(f.get_stress(voigt=True)) * GPA).tolist()
            for f in frames
        },
    }


def cutoff_compare(args) -> int:
    from ase.io import read

    ra = cij_from_frames(read(args.a, index=":", format="extxyz"))
    rb = cij_from_frames(read(args.b, index=":", format="extxyz"))
    out = {"a": str(args.a), "b": str(args.b), "differences": {}, "stress_max_abs_diff_GPa": 0.0}
    bad = []
    for k in ("C11_GPa", "C12_GPa", "C44_GPa"):
        rel = (ra[k] - rb[k]) / abs(rb[k])
        out["differences"][k] = {"a": ra[k], "b": rb[k], "rel_diff": rel}
        if abs(rel) > args.max_cij_rel:
            bad.append(k)
    sa, sb = ra["stress_voigt_GPa"], rb["stress_voigt_GPa"]
    common = sorted(set(sa) & set(sb))
    if not common:
        print("no frames in common", file=sys.stderr)
        return 1
    out["stress_max_abs_diff_GPa"] = float(
        max(np.abs(np.array(sa[i]) - np.array(sb[i])).max() for i in common)
    )
    out["pressure_at_V0_GPa"] = {"a": ra["pressure_at_V0_GPa"], "b": rb["pressure_at_V0_GPa"]}
    if out["stress_max_abs_diff_GPa"] > args.max_stress_gpa:
        bad.append("stress")
    out["tolerances"] = {"cij_rel": args.max_cij_rel, "stress_GPa": args.max_stress_gpa}
    out["converged_between_cutoffs"] = not bad
    out["exceeded"] = bad
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(
        json.dumps(
            {k: out[k] for k in ("differences", "stress_max_abs_diff_GPa", "exceeded")}, indent=1
        )
    )
    return 1 if bad else 0


def _mag_cells(element, a0):
    from ase.build import bulk

    for rel in MAG_LATTICE_SCAN:
        a = a0 * (1 + rel)
        atoms = bulk(element, "bcc", a=a, cubic=True)
        atoms.new_array(
            "atom_id", np.arange(len(atoms))
        )  # the magnetism generators need stable ids
        yield a, atoms


def afm_config(atoms, element, a, polarization):
    """Two-sublattice AFM with an explicit QE starting polarization (+/- per sublattice)."""
    from matsim_agents.science.magnetism.generators import bcc_afm

    afm = bcc_afm(atoms, f"{element}-a{a:.4f}", a, {element: polarization})
    return afm.model_copy(update={"qe_starting_magnetization": afm.initial_moments_muB})


def magnetism_run(args) -> int:
    from matsim_agents.backends.dft.base import DFTJobSpec
    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.backends.dft.qe import QEBackend
    from matsim_agents.core.yamlio import load_yaml_mapping

    cfg = QEBackendConfig(**load_yaml_mapping(args.qe_config))
    work = Path(args.workdir)
    for a, atoms in _mag_cells(args.element, args.a):
        cfg_k = cfg.model_copy(update={"kpts": nq.kmesh(atoms, args.kspacing)})
        for state in ("nm", "afm"):
            wd = work / f"a{a:.4f}-{state}"
            done = wd / "result.json"
            if done.exists() and json.loads(done.read_text()).get("converged"):
                continue
            mag = (
                afm_config(atoms, args.element, a, args.starting_magnetization)
                if state == "afm"
                else None
            )
            res = QEBackend(cfg_k).run_one(
                DFTJobSpec(
                    job_id=f"{args.element}-{state}-{a:.4f}",
                    atoms=atoms.copy(),
                    work_dir=str(wd),
                    launch=nq._launch(0, args),
                    magnetic_config=mag,
                )
            )
            rec = {
                "a": a,
                "state": state,
                "converged": bool(res.converged),
                "energy_eV": res.energy_eV,
                "natoms": len(atoms),
                "notes": res.notes,
            }
            wd.mkdir(parents=True, exist_ok=True)
            done.write_text(json.dumps(rec) + "\n")
            print(
                f"[magnetism] a={a:.4f} {state} converged={res.converged} E={res.energy_eV}",
                flush=True,
            )
    return 0


def magnetism_summary(records: list[dict], tol_meV: float) -> dict:
    """Energy of AFM minus NM per atom at each lattice constant and at each state's minimum."""
    by_a: dict[float, dict] = {}
    for r in records:
        if r.get("converged") and r.get("energy_eV") is not None:
            by_a.setdefault(round(r["a"], 6), {})[r["state"]] = r["energy_eV"] / r["natoms"]
    rows = [
        {
            "a": a,
            "E_nm": v["nm"],
            "E_afm": v["afm"],
            "dE_afm_minus_nm_meV": 1e3 * (v["afm"] - v["nm"]),
        }
        for a, v in sorted(by_a.items())
        if {"nm", "afm"} <= set(v)
    ]
    if len(rows) < 3:
        return {
            "rows": rows,
            "verdict": "INCOMPLETE",
            "reason": "fewer than 3 lattice constants with both states converged",
        }
    min_nm, min_afm = min(r["E_nm"] for r in rows), min(r["E_afm"] for r in rows)
    gain = 1e3 * (min_afm - min_nm)  # negative: AFM is lower
    return {
        "rows": rows,
        "minimum_dE_afm_minus_nm_meV": gain,
        "tolerance_meV_per_atom": tol_meV,
        "verdict": "AFM_MATTERS" if gain < -tol_meV else "NM_ACCEPTABLE",
        "note": "minima of the scanned points, not a fit; AFM_MATTERS: non-magnetic labels "
        "miss the DFT ground state at this tolerance",
    }


def magnetism_report(args) -> int:
    recs = [json.loads(p.read_text()) for p in sorted(Path(args.workdir).glob("a*/result.json"))]
    rep = magnetism_summary(recs, args.tol_meV)
    Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
    return 0 if rep["verdict"] == "NM_ACCEPTABLE" else 1


ALLOY_MAG_STATES = ("nm", "fm", "alt")


def alloy_magnetic_config(atoms, frame_id, state, element, magnitude):
    """``fm``: parallel moments on every ``element`` atom; ``alt``: signs alternating in atom order.

    Other species start at zero. ``nm`` returns None (spin-unpolarized, as the labels).
    """
    from matsim_agents.science.magnetism.generators import custom_collinear

    if state == "nm":
        return None
    ids = [int(i) for i in atoms.arrays["atom_id"]]
    sel = [i for i, s in zip(ids, atoms.get_chemical_symbols(), strict=True) if s == element]
    if not sel:
        raise SystemExit(f"{frame_id} has no {element}")
    if state == "alt" and len(sel) < 2:
        raise SystemExit(f"{frame_id}: alternating moments need two {element} atoms")
    sign = {i: (1 if state == "fm" or k % 2 == 0 else -1) for k, i in enumerate(sel)}
    moments = {i: magnitude * sign.get(i, 0) for i in ids}
    cfg = custom_collinear(atoms, f"{frame_id}-{state}", moments, config_id=f"{frame_id}-{state}")
    return cfg.model_copy(update={"qe_starting_magnetization": cfg.initial_moments_muB})


def alloy_magnetism_run(args) -> int:
    from ase.io import read

    from matsim_agents.backends.dft.base import DFTJobSpec
    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.backends.dft.qe import QEBackend
    from matsim_agents.core.yamlio import load_yaml_mapping

    frames = [f for f in read(args.structures, index=":", format="extxyz")
              if f.info.get("frame_id") == args.frame_id]  # fmt: skip
    if len(frames) != 1:
        raise SystemExit(f"{args.frame_id}: found {len(frames)} frames")
    atoms = frames[0]
    atoms.new_array("atom_id", np.arange(len(atoms)))
    cfg = QEBackendConfig(**load_yaml_mapping(args.qe_config))
    cfg = cfg.model_copy(update={"kpts": nq._frame_kpts(atoms)})
    wd = Path(args.workdir) / args.state
    done = wd / "result.json"
    if done.exists() and json.loads(done.read_text()).get("converged"):
        return 0
    mag = alloy_magnetic_config(atoms, args.frame_id, args.state, args.element,
                                args.starting_magnetization)  # fmt: skip
    res = QEBackend(cfg).run_one(
        DFTJobSpec(
            job_id=f"{args.frame_id}-{args.state}",
            atoms=atoms.copy(),
            work_dir=str(wd),
            launch=nq._launch(0, args),
            magnetic_config=mag,
        )
    )
    rec = {
        "frame_id": args.frame_id,
        "state": args.state,
        "element": args.element,
        "converged": bool(res.converged),
        "energy_eV": res.energy_eV,
        "natoms": len(atoms),
        "formula": atoms.get_chemical_formula(),
        "notes": res.notes,
    }
    wd.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(rec) + "\n")
    print(f"[alloy-magnetism] {args.state} converged={res.converged} E={res.energy_eV}", flush=True)
    return 0 if res.converged else 1


def alloy_magnetism_summary(records: list[dict], tol_meV: float) -> dict:
    """Lowest spin-polarized state minus non-magnetic, per atom of the whole cell."""
    e = {r["state"]: r["energy_eV"] / r["natoms"] for r in records
         if r.get("converged") and r.get("energy_eV") is not None}  # fmt: skip
    rows = {s: 1e3 * (e[s] - e["nm"]) for s in ("fm", "alt") if s in e and "nm" in e}
    if "nm" not in e or not rows:
        return {"dE_meV_per_atom": rows, "verdict": "INCOMPLETE",
                "reason": "need nm and at least one converged spin-polarized state"}  # fmt: skip
    gain = min(rows.values())
    return {
        "frame_id": records[0].get("frame_id"),
        "formula": records[0].get("formula"),
        "dE_meV_per_atom": rows,
        "minimum_dE_meV_per_atom": gain,
        "tolerance_meV_per_atom": tol_meV,
        "verdict": "MAGNETISM_MATTERS" if gain < -tol_meV else "NM_ACCEPTABLE",
        "note": "energy per atom of the whole cell; negative: spin-polarized is lower",
    }


def alloy_magnetism_report(args) -> int:
    recs = [json.loads(p.read_text()) for p in sorted(Path(args.workdir).glob("*/result.json"))]
    rep = alloy_magnetism_summary(recs, args.tol_meV)
    Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0 if rep["verdict"] == "NM_ACCEPTABLE" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("cutoff-build")
    b.add_argument("--element", required=True)
    b.add_argument("--a", type=float, required=True)
    b.add_argument("--kspacing", type=float, default=0.11)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("cutoff-compare")
    c.add_argument("--a", required=True, help="labelled extxyz at the first cutoff")
    c.add_argument("--b", required=True, help="labelled extxyz at the second (reference) cutoff")
    c.add_argument("--max-cij-rel", type=float, default=0.02)
    c.add_argument("--max-stress-gpa", type=float, default=0.5)
    c.add_argument("--out", required=True)
    r = sub.add_parser("magnetism-run")
    r.add_argument("--element", default="Cr")
    r.add_argument("--a", type=float, default=2.846, help="NM lattice constant to scan around")
    r.add_argument(
        "--starting-magnetization",
        type=float,
        default=0.1,
        help="QE starting_magnetization per sublattice (valence fraction; sign alternates)",
    )
    r.add_argument("--qe-config", required=True)
    r.add_argument("--workdir", required=True)
    r.add_argument("--kspacing", type=float, default=0.11)
    r.add_argument("--ranks", type=int, default=16)
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--gpu", action="store_true")
    r.add_argument("--gpus-per-slot", type=int, default=1)
    r.add_argument("--device-offset", type=int, default=0)
    r.add_argument("--node-devices", type=int, default=8)
    m = sub.add_parser("magnetism-report")
    m.add_argument("--workdir", required=True)
    m.add_argument(
        "--tol-meV",
        type=float,
        default=5.0,
        help="AFM gain (meV/atom) above which NM labels are not acceptable",
    )
    m.add_argument("--out", required=True)
    ar = sub.add_parser("alloy-magnetism-run")
    ar.add_argument("--structures", required=True)
    ar.add_argument("--frame-id", required=True)
    ar.add_argument("--state", choices=ALLOY_MAG_STATES, required=True)
    ar.add_argument("--element", default="Cr")
    ar.add_argument("--starting-magnetization", type=float, default=0.1,
                    help="QE starting_magnetization of the element (valence fraction)")  # fmt: skip
    ar.add_argument("--qe-config", required=True)
    ar.add_argument("--workdir", required=True)
    ar.add_argument("--ranks", type=int, default=16)
    ar.add_argument("--threads", type=int, default=1)
    ar.add_argument("--gpu", action="store_true")
    ar.add_argument("--gpus-per-slot", type=int, default=1)
    ar.add_argument("--device-offset", type=int, default=0)
    ar.add_argument("--node-devices", type=int, default=8)
    am = sub.add_parser("alloy-magnetism-report")
    am.add_argument("--workdir", required=True)
    am.add_argument(
        "--tol-meV",
        type=float,
        default=1.0,
        help="gain (meV/atom of the cell) above which NM labels are not acceptable",
    )
    am.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {
        "alloy-magnetism-run": alloy_magnetism_run,
        "alloy-magnetism-report": alloy_magnetism_report,
        "cutoff-build": cutoff_build,
        "cutoff-compare": cutoff_compare,
        "magnetism-run": magnetism_run,
        "magnetism-report": magnetism_report,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
