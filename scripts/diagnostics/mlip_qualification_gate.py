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

"""Pass/fail qualification of an MLIP from its physics evaluation against PBE.

    python scripts/diagnostics/mlip_qualification_gate.py --physics-eval physics-eval.json \
        [--extensivity extensivity-gate.json] [--hot-frames hot-eval.json] \
        [--thresholds benchmarks/refractory_physics/gate.yaml] \
        [--reference-physics base-physics-eval.json] \
        [--element W --element Ta] --out qualification.json

``mlip_physics_eval.py`` records numbers and relative errors but applies no thresholds. This
applies the limits in the thresholds YAML (default ``benchmarks/refractory_physics/gate.yaml``;
see its header for the rationale) to every crystal, or to the ``--element`` list, where a
missing crystal fails. Per crystal it checks the reference errors (``tolerances``, with
``required`` properties failing when absent) and the internal checks (relaxation, residual
stress, E(V) fit, B_Voigt vs B_EOS, elastic stability and convergence, phonon stability and
linearity, QHA alpha at 300 K). The HydraGNN extensivity report, when given, must have
``gate.passed`` and the ``model_sha256`` of the physics evaluation (both may lack one, for a model
that cannot be hashed; ``mlip_qualify.py`` refuses such a model).

``--hot-frames`` is the report of ``mlip_hot_eval.py`` (errors on held-out high-temperature DFT
snapshots); its groups are checked against ``hot_frames`` in the thresholds. Both reports must
record the same ``model_sha256``, else exit 2 without a verdict.

Writes a verdict JSON with every check (value, limit, passed) and exits 1 when any fails.

``--reference-physics`` is the evaluation of a reference model (for example the base
branch-7 model) under the same limits. Each failure is then labelled a regression (the
reference passes), shared (the reference fails too: limits, protocol or data coverage) or
unknown (no reference crystal). The labels never change the verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

DEFAULT_THRESHOLDS = Path(__file__).resolve().parents[2] / "benchmarks/refractory_physics/gate.yaml"


def _check(name: str, value, limit, passed: bool, note: str | None = None) -> dict:
    row = {"check": name, "value": value, "limit": limit, "passed": bool(passed)}
    if note:
        row["note"] = note
    return row


def _reference_checks(res: dict, tolerances: dict, required: list, skip: set) -> list[dict]:
    out = []
    vs = res.get("vs_reference") or {}
    for key, tol in tolerances.items():
        if key in skip:
            continue
        if key not in vs:
            if key in required:
                out.append(_check(key, None, tol, False, "required but not in vs_reference"))
            continue
        row = vs[key]
        rel = abs(row["rel_err"])
        diff = abs(row["model"] - row["reference"])
        ok = rel <= tol["rel"] or ("abs" in tol and diff <= tol["abs"])
        out.append(
            _check(
                key,
                {"model": row["model"], "reference": row["reference"], "rel_err": row["rel_err"]},
                tol,
                ok,
            )
        )
    return out


def _internal_checks(res: dict, c: dict) -> list[dict]:
    out = []
    eq = res.get("equilibrium", {})
    if c.get("relax_converged"):
        out.append(
            _check(
                "relax_converged",
                eq.get("relax_converged"),
                True,
                eq.get("relax_converged") is True,
            )
        )
    if "max_residual_stress_GPa" in c:
        s = eq.get("residual_stress_GPa")
        v = None if s is None else max(abs(x) for x in s)
        lim = c["max_residual_stress_GPa"]
        out.append(_check("residual_stress_GPa", v, lim, v is not None and v <= lim))
    eos = res.get("eos", {})
    if "max_eos_fit_rms_meV_per_atom" in c:
        v = eos.get("fit_rms_meV_per_atom")
        lim = c["max_eos_fit_rms_meV_per_atom"]
        out.append(_check("eos_fit_rms_meV_per_atom", v, lim, v is not None and v <= lim))
    el = res.get("elastic", {})
    if "max_B_Voigt_vs_EOS_rel" in c:
        bv, be = el.get("B_Voigt_GPa"), eos.get("B_EOS_GPa")
        lim = c["max_B_Voigt_vs_EOS_rel"]
        if bv is None or not be:
            out.append(_check("B_Voigt_vs_EOS_rel", None, lim, False, el.get("error", "missing B")))
        else:
            v = (bv - be) / abs(be)
            out.append(_check("B_Voigt_vs_EOS_rel", v, lim, abs(v) <= lim))
    for key in ("mechanically_stable", "elastic_converged"):
        if c.get(key):
            v = el.get(key.removeprefix("elastic_"))
            out.append(_check(key, v, True, v is True, el.get("error")))
    ph = res.get("phonons", {})
    if c.get("dynamically_stable"):
        out.append(
            _check(
                "dynamically_stable",
                ph.get("min_mesh_THz"),
                "min_mesh_THz > -0.05",
                ph.get("dynamically_stable") is True,
            )
        )
    if "max_phonon_linearity_dTHz" in c:
        v = ph.get("linearity_max_dTHz")
        lim = c["max_phonon_linearity_dTHz"]
        out.append(
            _check(
                "phonon_linearity_dTHz",
                v,
                lim,
                v is not None and v <= lim,
                None if v is not None else "needs two --deltas",
            )
        )
    if c.get("qha_alpha_300K_required"):
        rows = (res.get("qha") or {}).get("points", [])
        v = next((r["alpha_L_1e-6_per_K"] for r in rows if r.get("T_K") == 300), None)
        note = None
        if v is None:
            note = "; ".join((res.get("qha") or {}).get("problems", [])) or "no QHA at 300 K"
        out.append(_check("qha_alpha_L_300K", v, "present", v is not None, note))
    return out


def hot_checks(report: dict, limits: dict) -> dict:
    """Per composition and temperature: the ``mlip_hot_eval.py`` errors against ``limits``."""
    out = {}
    for name, g in report.get("groups", {}).items():
        rows = []
        for key, lim_key in (
            ("force_mae_eV_per_A", "max_force_mae_eV_per_A"),
            ("pressure_error_GPa", "max_pressure_error_GPa"),
            ("lattice_error_rel", "max_lattice_error_rel"),
        ):
            v, lim = g.get(key), limits[lim_key]
            rows.append(_check(key, v, lim, v is not None and abs(v) <= lim))
        md = g.get("md", {})
        rows.append(
            _check("md_stable", md.get("stable"), True, md.get("stable") is True, md.get("reason"))
        )
        out[name] = {
            "passed": all(r["passed"] for r in rows),
            "failed": [r["check"] for r in rows if not r["passed"]],
            "checks": rows,
        }
    return out


def add_hot_checks(verdict: dict, report: dict, thresholds: dict) -> None:
    verdict["hot_frames"] = hot_checks(report, thresholds["hot_frames"])
    ok = [g["passed"] for g in verdict["hot_frames"].values()]
    verdict["passed"] = verdict["passed"] and bool(ok) and all(ok)


def qualify(physics: dict, thresholds: dict, extensivity: dict | None, elements=None) -> dict:
    tolerances = thresholds.get("tolerances", {})
    required = thresholds.get("required", [])
    checks = thresholds.get("checks", {})
    per_el = thresholds.get("elements") or {}
    crystals = physics.get("crystals", {})
    verdict = {"crystals": {}}
    for sym in elements or sorted(crystals):
        if sym not in crystals:
            verdict["crystals"][sym] = {
                "passed": False,
                "checks": [_check("present", None, True, False, "not in physics eval")],
            }
            continue
        over = per_el.get(sym) or {}
        tol = {**tolerances, **(over.get("tolerances") or {})}
        rows = _reference_checks(crystals[sym], tol, required, set(over.get("skip") or []))
        rows += _internal_checks(crystals[sym], checks)
        verdict["crystals"][sym] = {
            "passed": all(r["passed"] for r in rows),
            "failed": [r["check"] for r in rows if not r["passed"]],
            "checks": rows,
        }
    ok = all(v["passed"] for v in verdict["crystals"].values()) and bool(verdict["crystals"])
    if checks.get("extensivity_passed") and extensivity is not None:
        gate = extensivity.get("gate", {})
        verdict["extensivity"] = _check("extensivity", gate, True, gate.get("passed") is True)
        ok = ok and verdict["extensivity"]["passed"]
    verdict["passed"] = ok
    return verdict


def _evaluated(crystal: dict) -> tuple[list[str], set[str]]:
    rows = crystal.get("checks", [])
    return [r["check"] for r in rows if not r["passed"]], {r["check"] for r in rows if r["passed"]}


def triage(verdict: dict, reference: dict) -> dict:
    """Per crystal: failures the reference model passes, shares, or cannot be compared on."""
    out = {}
    ref_crystals = reference.get("crystals", {})
    for sym, crystal in verdict["crystals"].items():
        failed, passed = _evaluated(crystal)
        ref = ref_crystals.get(sym)
        # A crystal missing from the reference eval has only the synthetic "present" check.
        ref_failed, ref_passed = _evaluated(ref) if ref and "failed" in ref else ([], set())
        out[sym] = {
            "regression": [c for c in failed if c in ref_passed],
            "shared": [c for c in failed if c in ref_failed],
            "unknown": [c for c in failed if c not in ref_passed and c not in ref_failed],
            "fixed": [c for c in ref_failed if c in passed],
        }
    return out


def compare_reference(
    verdict: dict, reference_physics: dict, thresholds: dict, elements=None
) -> dict:
    ref_verdict = qualify(reference_physics, thresholds, None, elements)
    return {
        "mlip_config": reference_physics.get("mlip_config"),
        "passed": ref_verdict["passed"],
        "triage": triage(verdict, ref_verdict),
    }


def main(argv=None) -> int:
    from matsim_agents.core.fileio import atomic_write_text

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--physics-eval", required=True, type=Path)
    ap.add_argument("--extensivity", type=Path, default=None)
    ap.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    ap.add_argument("--reference-physics", type=Path, default=None)
    ap.add_argument("--hot-frames", type=Path, default=None, help="mlip_hot_eval.py report")
    ap.add_argument(
        "--element", action="append", default=None, help="required crystal (repeatable)"
    )
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    thresholds = yaml.safe_load(args.thresholds.read_text())
    physics = json.loads(args.physics_eval.read_text())
    ext = json.loads(args.extensivity.read_text()) if args.extensivity else None
    if ext is not None and ext.get("model_sha256") != physics.get("model_sha256"):
        print("refused: --physics-eval and --extensivity differ in model_sha256", file=sys.stderr)
        return 2
    verdict = qualify(physics, thresholds, ext, args.element)
    if args.hot_frames:
        hot = json.loads(args.hot_frames.read_text())
        if not physics.get("model_sha256") or hot.get("model_sha256") != physics["model_sha256"]:
            print(
                "refused: --physics-eval and --hot-frames need the same model_sha256",
                file=sys.stderr,
            )
            return 2
        add_hot_checks(verdict, hot, thresholds)
    if args.reference_physics:
        ref_physics = json.loads(args.reference_physics.read_text())
        verdict["reference"] = compare_reference(verdict, ref_physics, thresholds, args.element)
    verdict["inputs"] = {
        "physics_eval": str(args.physics_eval),
        "extensivity": str(args.extensivity) if args.extensivity else None,
        "thresholds": str(args.thresholds),
        "reference_physics": str(args.reference_physics) if args.reference_physics else None,
        "hot_frames": str(args.hot_frames) if args.hot_frames else None,
        "mlip_config": physics.get("mlip_config"),
    }
    atomic_write_text(args.out, json.dumps(verdict, indent=2) + "\n")
    triaged = verdict.get("reference", {}).get("triage", {})
    for sym, v in verdict["crystals"].items():
        print(
            f"{sym}: {'PASS' if v['passed'] else 'FAIL ' + ', '.join(v.get('failed', ['missing']))}"
        )
        t = triaged.get(sym)
        if t and not v["passed"]:
            print(f"  regression: {t['regression']}; shared with reference: {t['shared']}")
    if "extensivity" in verdict:
        print(f"extensivity: {'PASS' if verdict['extensivity']['passed'] else 'FAIL'}")
    for name, g in verdict.get("hot_frames", {}).items():
        print(f"{name}: {'PASS' if g['passed'] else 'FAIL ' + ', '.join(g['failed'])}")
    print("QUALIFIED" if verdict["passed"] else "NOT QUALIFIED")
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
