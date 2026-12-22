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

"""Qualification gate for an MLIP: physics verdict, extensivity, held-out errors, model hash.

    # after mlip_physics_eval.py --reference benchmarks/refractory_physics/pbe.yaml (all six
    # elements) and hydragnn_extensivity_gate.py (one report per element, with --test-split),
    # all with the same --mlip-config:
    python scripts/diagnostics/mlip_qualify.py run --mlip-config mlip.yaml \\
        --physics eval.json --extensivity gate-W.json:W gate-Ta.json:Ta ... --out qualification.json

    # in every stage that uses the model (exit 1 unless the record passed for this exact model):
    python scripts/diagnostics/mlip_qualify.py verify --mlip-config mlip.yaml \\
        --record qualification.json

Every report must carry the ``model_sha256`` of this model and its settings, else exit 2 without
a record. The record holds each check, the thresholds used and the SHA-256 of the model files. Exit
status: 0 passed, 1 failed (or record missing, failed, or made for another model), 2 usage.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import yaml

from matsim_agents.backends.mlip import gate
from matsim_agents.backends.mlip.config import load_mlip_config

PHYSICS_THRESHOLDS = Path(__file__).resolve().parents[2] / "benchmarks/refractory_physics/gate.yaml"
DEFAULT_THRESHOLDS = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "refractory_physics"
    / "gate_thresholds.yaml"
)


def _load_physics_gate():
    spec = importlib.util.spec_from_file_location(
        "mlip_qualification_gate", Path(__file__).with_name("mlip_qualification_gate.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_of_model(report: dict, path, identity: dict) -> bool:
    if report.get("model_sha256") == identity["model_sha256"]:
        return True
    print(
        f"{path}: not an evaluation of this model and settings; rerun it with this config",
        file=sys.stderr,
    )
    return False


def _run(args) -> int:
    thresholds = yaml.safe_load(args.thresholds.read_text())
    cfg = load_mlip_config(args.mlip_config)
    try:
        identity = gate.model_hash(cfg)
    except (ValueError, gate.GateError) as exc:
        print(f"FAIL: model cannot be pinned: {exc}", file=sys.stderr)
        return 1
    qual = _load_physics_gate()
    phys_thr = yaml.safe_load(args.physics_thresholds.read_text())
    physics = json.loads(args.physics.read_text())
    if not _is_of_model(physics, args.physics, identity):
        return 2
    verdict = qual.qualify(physics, phys_thr, None, args.element)
    if args.hot_frames:
        if not verdict["crystals"]:
            print(f"{args.physics}: no crystals; hot frames do not replace them", file=sys.stderr)
            return 2
        hot = json.loads(args.hot_frames.read_text())
        if not _is_of_model(hot, args.hot_frames, identity):
            return 2
        qual.add_hot_checks(verdict, hot, phys_thr)
        if not verdict["hot_frames"]:
            print(f"{args.hot_frames}: no groups", file=sys.stderr)
            return 2
    checks = gate.from_verdict(verdict)
    thresholds = {**thresholds, "physics": phys_thr}
    sources = {"physics": str(args.physics)}
    if args.hot_frames:
        sources["hot_frames"] = str(args.hot_frames)
    for spec in args.extensivity:
        path, _, element = spec.rpartition(":")
        if not path or not element:
            print(f"--extensivity wants FILE:ELEMENT, got {spec!r}", file=sys.stderr)
            return 2
        report = json.loads(Path(path).read_text())
        if not _is_of_model(report, path, identity):
            return 2
        checks += gate.evaluate_extensivity(report, thresholds, element)
        sources[f"extensivity:{element}"] = path
    missing = [el for el in verdict["crystals"] if f"extensivity:{el}" not in sources]
    for el in missing:
        checks.append(gate.Check("extensivity report supplied", el, None, "present", False))
    record = gate.build_record(checks, identity, thresholds, sources)
    if args.reference_physics:
        ref = json.loads(args.reference_physics.read_text())
        record["reference"] = qual.compare_reference(verdict, ref, phys_thr, args.element)
        record["inputs"]["reference_physics"] = str(args.reference_physics)
    gate.write_record(record, args.out)
    v = record["verdict"]
    for c in checks:
        if not c.passed:
            tag = "info" if c.informational else "FAIL"
            print(f"  {tag}: {c.name} [{c.element}] value={c.value} limit {c.limit}")
    print(
        f"{'PASSED' if v['passed'] else 'FAILED'}: {v['n_checks'] - v['n_failed']}/{v['n_checks']} "
        f"checks; model {identity['model_sha256'][:12]}; record {args.out}"
    )
    return 0 if v["passed"] else 1


def _verify(args) -> int:
    try:
        rec = gate.verify_record(args.record, load_mlip_config(args.mlip_config))
    except (gate.GateError, ValueError) as exc:
        print(f"MODEL NOT QUALIFIED: {exc}", file=sys.stderr)
        return 1
    print(f"model {rec['model_sha256'][:12]} qualified ({rec['verdict']['n_checks']} checks)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mlip-config", required=True, type=Path)
    r.add_argument("--physics", required=True, type=Path)
    r.add_argument("--extensivity", nargs="+", default=[], metavar="FILE:ELEMENT")
    r.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    r.add_argument("--physics-thresholds", type=Path, default=PHYSICS_THRESHOLDS)
    r.add_argument("--reference-physics", type=Path, default=None, help="base-model eval")
    r.add_argument("--hot-frames", type=Path, default=None, help="mlip_hot_eval.py report")
    r.add_argument("--element", action="append", default=None, help="required crystal")
    r.add_argument("--out", required=True, type=Path)
    v = sub.add_parser("verify")
    v.add_argument("--mlip-config", required=True, type=Path)
    v.add_argument("--record", required=True, type=Path)
    args = ap.parse_args(argv)
    return _run(args) if args.cmd == "run" else _verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
