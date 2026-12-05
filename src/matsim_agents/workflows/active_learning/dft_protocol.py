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

"""Scientific DFT identities shared by label and elemental-reference workflows."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from matsim_agents.backends.dft.config import DFTConfig, QEBackendConfig, VASPConfig
from matsim_agents.backends.dft.qe_relax import resolve_pseudopotentials
from matsim_agents.backends.dft.vasp_io import resolve_potcar_paths
from matsim_agents.core.hashing import sha256_file
from matsim_agents.execution.placement import ProcessLaunch


def path_identity(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    if path.is_file():
        return {"name": path.name, "sha256": sha256_file(path)}
    if path.is_dir():
        digest = hashlib.sha256()
        for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
            digest.update(str(item.relative_to(path)).encode("utf-8"))
            digest.update(hashlib.sha256(item.read_bytes()).digest())
        return {"name": path.name, "sha256": digest.hexdigest()}
    return {"name": path.name, "missing": True}


def scientific_dft_payload(cfg: DFTConfig, elements: set[str]) -> dict[str, Any]:
    block: VASPConfig | QEBackendConfig
    if cfg.backend == "vasp":
        assert cfg.vasp is not None
        block = cfg.vasp
        spinor = (
            {}
            if block.vasp_ncl_bin is None
            else {"spinor_executable": path_identity(block.vasp_ncl_bin)}
        )
        return {
            **spinor,
            "backend": "vasp",
            "executable": path_identity(block.vasp_bin),
            "incar_template": path_identity(block.incar_template),
            "kpoints_template": path_identity(block.kpoints_template),
            "potcars": {
                element: path_identity(path)
                for element, path in zip(
                    sorted(elements),
                    resolve_potcar_paths(sorted(elements), block.potcar_dir),
                    strict=True,
                )
            },
            "extra_incar": block.extra_incar,
        }
    assert cfg.qe is not None
    block = cfg.qe
    pseudopotentials = block.pseudopotentials or resolve_pseudopotentials(
        sorted(elements), str(block.pseudo_dir)
    )
    payload = {
        "backend": "qe",
        "executable": path_identity(block.pw_bin),
        "pseudopotential_files": {
            element: path_identity(block.pseudo_dir / filename)
            for element, filename in sorted(pseudopotentials.items())
            if element in elements
        },
        "pw_template": path_identity(block.pw_template),
        "pseudo_manifest": path_identity(block.pseudo_manifest),
        "functional": block.functional,
        "cutoff_override_reason": block.cutoff_override_reason,
        "ecutwfc_ry": block.ecutwfc_ry,
        "ecutrho_ry": block.ecutrho_ry,
        "kpts": block.kpts,
        "koffset": block.koffset,
        "occupations": block.occupations,
        "smearing": block.smearing,
        "degauss_ry": block.degauss_ry,
        "pseudopotentials": block.pseudopotentials,
        "extra_control": block.extra_control,
        "extra_system": block.extra_system,
        "extra_electrons": block.extra_electrons,
    }
    if block.hubbard_u_eV:
        payload["hubbard_projector"] = block.hubbard_projector
        payload["hubbard_u_eV"] = {
            element: value
            for element, value in sorted(block.hubbard_u_eV.items())
            if element in elements
        }
        payload["hubbard_manifold"] = {
            element: value
            for element, value in sorted(block.hubbard_manifold.items())
            if element in elements
        }
    return payload


def dft_method_signature(cfg: DFTConfig, elements: set[str]) -> str:
    payload = json.dumps(
        scientific_dft_payload(cfg, elements), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{cfg.backend}-{hashlib.sha256(payload).hexdigest()[:16]}"


def dft_execution_signature(cfg: DFTConfig, launch: ProcessLaunch) -> str:
    """Identify the launcher, rank layout, and resolved wrapper settings.

    Host names are excluded so cached results stay valid across allocations
    with the same per-calculation layout.
    """
    if cfg.backend == "vasp":
        assert cfg.vasp is not None
        block: VASPConfig | QEBackendConfig = cfg.vasp
        wrapper = cfg.vasp.vasp_wrapper
    else:
        assert cfg.qe is not None
        block = cfg.qe
        wrapper = cfg.qe.pw_wrapper
    resolved_defaults = {}
    if wrapper.is_file():
        text = wrapper.read_text()
        for name, default in re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}", text):
            if name in {
                "MATSIM_ASSIGNED_NODES",
                "MATSIM_DEVICES_PER_NODE",
                "MATSIM_DEVICE_MASK",
                "MATSIM_NODE_DEVICES",
            }:
                continue
            resolved_defaults[name] = os.environ.get(name) or default
    payload: dict[str, Any] = {
        "schema_version": 2,
        "backend": cfg.backend,
        "wrapper": path_identity(wrapper),
        "nodes": launch.node_count,
        "ranks_per_node": launch.ranks_per_node,
        "threads_per_rank": launch.threads_per_rank,
        "devices_per_node": len(launch.devices),
        "timeout_sec": block.timeout_sec,
        "resolved_wrapper_defaults": resolved_defaults,
    }
    if cfg.backend == "vasp":
        assert cfg.vasp is not None
        setup = cfg.vasp.vasp_env_setup or os.environ.get("VASP_ENV_SETUP")
        if setup is not None:
            payload["runtime_setup"] = path_identity(Path(setup))
        expected = cfg.vasp.vasp_expected_sha256 or os.environ.get("VASP_EXPECTED_SHA256")
        if expected is not None:
            payload["expected_executable_sha256"] = expected
        if cfg.vasp.vasp_ncl_bin is not None:
            payload["spinor_executable"] = path_identity(cfg.vasp.vasp_ncl_bin)
        if cfg.vasp.vasp_ncl_expected_sha256 is not None:
            payload["expected_spinor_executable_sha256"] = cfg.vasp.vasp_ncl_expected_sha256
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
