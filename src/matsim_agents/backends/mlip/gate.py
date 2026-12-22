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

"""Pass/fail qualification gate for an MLIP, and the record that stages must check.

The gate does not run the model. It takes the numbers produced by
``scripts/diagnostics/mlip_qualification_gate.py`` (physics verdict against PBE) and
``scripts/diagnostics/hydragnn_extensivity_gate.py`` (extensivity, held-out errors), applies
the held-out thresholds of a YAML file, and writes a record holding every check and the identity of
the model it was measured on: a SHA-256 over the contents of every model file plus the model
identifier. A stage that uses the model calls :func:`verify_record`, which fails unless the
record passed *and* names the model about to be used. A model whose files cannot be pinned
(checkpoint chosen at load time) is refused, as nothing could tie the record to it.

A check whose reference is missing is a failure, never a pass. A check listed under
``informational`` for an element is reported but does not decide the verdict (for example
Cr elastic constants, whose DFT reference is antiferromagnetic while the model is not).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matsim_agents.core.hashing import sha256_file, sha256_json

SCHEMA = "matsim-agents/mlip-gate/1"


class GateError(RuntimeError):
    """The model is not qualified, or the record does not belong to it."""


@dataclass(frozen=True)
class Check:
    name: str
    element: str | None
    value: float | bool | None
    limit: str
    passed: bool
    informational: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "element": self.element,
            "value": self.value,
            "limit": self.limit,
            "passed": self.passed,
            "informational": self.informational,
        }


def model_hash(cfg: Any) -> dict[str, Any]:
    """Identity of the model behind an MLIP config: file contents plus identifier."""
    files = cfg.model_files()  # raises ValueError when the files are chosen at load time
    if not files:
        raise GateError("the model has no local files to hash; a released name cannot be pinned")
    missing = [str(p) for p in files if not Path(p).is_file()]
    if missing:
        raise GateError(f"model files missing: {missing}")
    digests = {str(p): sha256_file(p) for p in files}
    identifier = cfg.model_identifier()
    return {
        "model_sha256": sha256_json({"identifier": identifier, "files": sorted(digests.values())}),
        "model_identifier": identifier,
        "files": digests,
    }


def report_model_sha256(cfg: Any) -> str | None:
    """``model_sha256`` for an evaluation report; None when the model has no local files to hash."""
    try:
        return model_hash(cfg)["model_sha256"]
    except (ValueError, GateError):
        return None


def from_verdict(verdict: dict) -> list[Check]:
    """Checks from the verdict of ``scripts/diagnostics/mlip_qualification_gate.py``.

    That script owns the physics limits (``benchmarks/refractory_physics/gate.yaml``); this
    module only adds the model identity, the held-out errors and the record that stages verify.
    """
    out: list[Check] = []
    for el, res in {**verdict.get("crystals", {}), **verdict.get("hot_frames", {})}.items():
        for row in res.get("checks", []):
            val = row.get("value")
            out.append(
                Check(
                    row["check"],
                    el,
                    val if isinstance(val, (bool, int, float)) or val is None else str(val),
                    str(row.get("limit")),
                    bool(row["passed"]),
                )
            )
    return out


def evaluate_extensivity(report: dict, thresholds: dict, element: str) -> list[Check]:
    """Checks on a ``hydragnn_extensivity_gate.py`` report: extensivity and held-out errors."""
    gate = report.get("gate", {})
    model = report.get("model", {})
    test = model.get("test") or {}
    t = thresholds["held_out"]
    out = [
        Check(
            "extensive (E/atom vs cell size)",
            element,
            gate.get("extensive"),
            "spread within tolerance",
            gate.get("extensive") is True,
        ),
        Check(
            "zero force on perfect lattice",
            element,
            gate.get("zero_forces"),
            "|F| within tolerance",
            gate.get("zero_forces") is True,
        ),
    ]
    for key, limit_key in (
        ("energy_per_atom_mae_after_mean_shift", "energy_mae_eV_per_atom"),
        ("force_mae", "force_mae_eV_per_A"),
    ):
        v = test.get(key)
        lim = t[limit_key]
        out.append(Check(f"held-out {key}", element, v, f"<= {lim:g}", v is not None and v <= lim))
    return out


def decide(checks: list[Check]) -> dict[str, Any]:
    failed = [c for c in checks if not c.passed and not c.informational]
    return {
        "passed": not failed and any(not c.informational for c in checks),
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": [f"{c.name}" + (f" [{c.element}]" if c.element else "") for c in failed],
    }


def build_record(
    checks: list[Check], identity: dict[str, Any], thresholds: dict, sources: dict[str, str]
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        **identity,
        "thresholds_sha256": sha256_json(thresholds),
        "thresholds": thresholds,
        "inputs": sources,
        "verdict": decide(checks),
        "checks": [c.as_dict() for c in checks],
    }


def write_record(record: dict[str, Any], path: str | Path) -> None:
    from matsim_agents.core.fileio import atomic_write_text

    atomic_write_text(Path(path), json.dumps(record, indent=2, default=str) + "\n")


def verify_record(path: str | Path, cfg: Any) -> dict[str, Any]:
    """Return the record if it passed for exactly this model, else raise :class:`GateError`."""
    p = Path(path)
    if not p.is_file():
        raise GateError(f"no qualification record at {p}; run the qualify stage first")
    record = json.loads(p.read_text())
    if record.get("schema") != SCHEMA:
        raise GateError(f"{p}: not a {SCHEMA} record")
    if not record.get("verdict", {}).get("passed"):
        raise GateError(f"{p}: the model FAILED qualification: {record['verdict'].get('failed')}")
    try:
        have = model_hash(cfg)["model_sha256"]
    except ValueError as exc:
        raise GateError(f"model cannot be identified: {exc}") from exc
    if have != record.get("model_sha256"):
        raise GateError(
            f"{p} was made for model {str(record.get('model_sha256'))[:12]}, "
            f"not {have[:12]}; requalify"
        )
    return record
