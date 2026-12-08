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

"""Prepare QE calculations through a stable entry point and return a manifest of them.

``matsim-agents dft prepare campaign`` and ``... prepare kconv`` use this module. They write
exactly the inputs that the existing paths write (``prepare_campaign`` and
``scripts/qe_kpoint_convergence.py prepare``) and describe the result in a JSON manifest that an
external launcher reads instead of walking the output directory or importing engine internals.

The manifest lists, per calculation: its directory (relative to ``output_dir``), the ``pw.in``
path and sha256, its ``workload.json`` path, its kind (``scf``, ``k-convergence`` or ``neb``)
and status. Provenance carries the overlay's applied overrides and environment substitutions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from matsim_agents.backends.dft.qe_sidecars import (
    INPUT_FILE,
    WORKLOAD_FILE,
    engine_commit,
    engine_version,
)
from matsim_agents.core.application import load_application
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.workflows import full_supercell_campaign as fsc
from matsim_agents.workflows.campaign_overlay import OverlaidCampaign, load_campaign
from matsim_agents.workflows.qe_kpoint_prepare import prepare_kpoint_convergence

PREPARED_MANIFEST_FILE = "prepared_manifest.json"
PREPARED_MANIFEST_SCHEMA_VERSION = 1
KIND_SCF = "scf"
KIND_KCONV = "k-convergence"
KIND_NEB = "neb"
_WORKFLOW = "full_supercell_campaign"


def resolve_workflow_config(
    application: str | os.PathLike[str] | None, workflow_config: str | os.PathLike[str] | None
) -> Path:
    """The campaign file named by exactly one of *application* and *workflow_config*."""
    if (application is None) == (workflow_config is None):
        raise ValueError("give exactly one of --application and --workflow-config")
    if workflow_config is not None:
        return Path(workflow_config)
    app = load_application(application)
    if app.workflow != _WORKFLOW:
        raise ValueError(
            f"application {app.name!r} uses workflow {app.workflow!r}; "
            f"only {_WORKFLOW!r} can be prepared here"
        )
    path = app.resolve(app.workflow_config)
    if path is None:
        raise ValueError(f"application {app.name!r} has no workflow_config")
    return path


def _calculation(output_dir: Path, calc_id: str, kind: str, calc_dir: Path, **extra: Any):
    pw_in = calc_dir / INPUT_FILE
    workload = calc_dir / WORKLOAD_FILE
    relative = calc_dir.relative_to(output_dir)
    return {
        "calc_id": calc_id,
        "kind": kind,
        "calc_dir": str(relative),
        "pw_in": str(relative / INPUT_FILE) if pw_in.is_file() else None,
        "pw_in_sha256": sha256_file(pw_in) if pw_in.is_file() else None,
        "workload_json": str(relative / WORKLOAD_FILE) if workload.is_file() else None,
        **extra,
    }


def _manifest(
    verb: str,
    overlaid: OverlaidCampaign,
    config_path: Path,
    output_dir: Path,
    commit: str | None,
    calculations: list[dict[str, Any]],
) -> dict[str, Any]:
    cfg = overlaid.campaign
    return {
        "schema_version": PREPARED_MANIFEST_SCHEMA_VERSION,
        "verb": verb,
        "engine_version": engine_version(),
        "engine_commit": commit,
        "campaign_id": cfg.campaign_id,
        "scf_profile": cfg.qe.scf_profile,
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "output_dir": str(output_dir),
        "provenance": overlaid.provenance,
        "calculations": calculations,
    }


def _write(manifest: dict[str, Any], output_dir: Path) -> None:
    atomic_write_text(
        output_dir / PREPARED_MANIFEST_FILE, json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def prepare_campaign_calculations(
    config_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    set_values: tuple[str, ...] | list[str] = (),
    scf_profile: str | None = None,
    git_revision: str | None = None,
) -> dict[str, Any]:
    """Write the full-supercell campaign inputs under *output_dir* and return the manifest."""
    config_path = Path(config_path)
    out = Path(output_dir).resolve()
    overlaid = load_campaign(config_path, set_values=set_values, scf_profile=scf_profile)
    commit = git_revision if git_revision is not None else engine_commit()
    entries = fsc.prepare_campaign(
        overlaid.campaign,
        out,
        git_revision=commit or "unknown",
        overrides=overlaid.overrides,
    )
    calculations = [
        _calculation(
            out,
            entry["calc_id"],
            KIND_NEB if entry["kind"] == "neb" else KIND_SCF,
            Path(entry["output_dir"]),
            status=entry["status"],
            atoms=entry["qe_atoms"],
        )
        for entry in entries
    ]
    manifest = _manifest("prepare campaign", overlaid, config_path, out, commit, calculations)
    manifest["campaign_manifest"] = fsc.MANIFEST_FILE
    _write(manifest, out)
    return manifest


def prepare_kconv_calculations(
    config_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    set_values: tuple[str, ...] | list[str] = (),
    scf_profile: str | None = None,
) -> dict[str, Any]:
    """Write the k-mesh convergence inputs under *output_dir* and return the manifest."""
    config_path = Path(config_path)
    out = Path(output_dir).resolve()
    overlaid = load_campaign(config_path, set_values=set_values, scf_profile=scf_profile)
    scan = prepare_kpoint_convergence(overlaid.campaign, out, overrides=overlaid.overrides)
    calculations = [
        _calculation(
            out,
            case,
            KIND_KCONV,
            out / case,
            status="PREPARED",
            atoms=scan["natoms"],
            mesh=info["mesh"],
            equivalent_full_cell_mesh=info["equivalent_full_cell_mesh"],
        )
        for case, info in scan["cases"].items()
    ]
    manifest = _manifest("prepare kconv", overlaid, config_path, out, engine_commit(), calculations)
    manifest["scan_manifest"] = "manifest.json"
    _write(manifest, out)
    return manifest


def blocked_calculations(manifest: dict[str, Any]) -> list[str]:
    """Calculation ids that are ``INPUT_BLOCKED`` or ``RESOURCE_BLOCKED``."""
    return [
        c["calc_id"]
        for c in manifest["calculations"]
        if str(c["status"]).startswith(("INPUT_BLOCKED", "RESOURCE_BLOCKED"))
    ]


__all__ = [
    "PREPARED_MANIFEST_FILE",
    "blocked_calculations",
    "prepare_campaign_calculations",
    "prepare_kconv_calculations",
    "resolve_workflow_config",
]
