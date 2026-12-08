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

"""Prepare the k-point convergence inputs of the qe-1024 campaign on a smaller random-alloy cell.

One SCF input per mesh is written. The meshes are chosen so the k-spacing equals that of the
full 8x8x8 cell at 2x2x2 / 3x3x3 / 4x4x4 (the mesh scales with L_full / L_test). The test cell
is 4x4x4 (128 atoms). ``scripts/qe_kpoint_convergence.py prepare`` and
``matsim-agents dft prepare kconv`` both call :func:`prepare_kpoint_convergence`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from matsim_agents.backends.dft.pseudo_validation import load_manifest
from matsim_agents.backends.dft.qe_relax import QESettings, write_pw_input
from matsim_agents.backends.dft.qe_scf_profiles import scf_settings_kwargs
from matsim_agents.backends.dft.qe_sidecars import write_workload
from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy
from matsim_agents.workflows.full_supercell_campaign import FullSupercellCampaign

TEST_REPEATS = 4
FULL_MESHES = (2, 3, 4)


def math_prod(values) -> int:
    return int(np.prod(values))


def scan_meshes(cfg: FullSupercellCampaign) -> dict[int, int]:
    full = cfg.parent_supercell.conventional_repeats[0]
    return {m: m * full // TEST_REPEATS for m in FULL_MESHES}


def prepare_kpoint_convergence(
    cfg: FullSupercellCampaign,
    out: Path,
    *,
    overrides: Sequence[Mapping[str, Any]] | None = None,
) -> dict:
    """Write the k-mesh scan inputs of *cfg* under *out* and return the scan manifest.

    *overrides* (the overlay's applied-override records) is written to each ``workload.json``
    and changes no input.
    """
    parent = cfg.parent_supercell
    scale = math_prod(parent.conventional_repeats) // TEST_REPEATS**3
    counts = {k: v // scale for k, v in parent.composition.items()}
    if sum(counts.values()) != 2 * TEST_REPEATS**3 or any(
        v * scale != parent.composition[k] for k, v in counts.items()
    ):
        raise ValueError(f"composition is not divisible by {scale}: {counts}")
    atoms = generate_alloy(
        AlloySpec(
            counts=counts,
            repeats=(TEST_REPEATS,) * 3,
            lattice_parameter=parent.lattice_parameter,
            ordering="random",
            seed=parent.seed,
        )
    )
    q = cfg.qe
    pseudo_manifest = load_manifest(q.pseudo_manifest) if q.pseudo_manifest else None
    meshes = scan_meshes(cfg)
    scf_kwargs = scf_settings_kwargs(q.scf_profile, q.mixing_beta)
    manifest = {
        "natoms": len(atoms),
        "composition": counts,
        "hubbard_u_eV": {
            symbol: value for symbol, value in q.hubbard_u_eV.items() if symbol in counts
        },
        "hubbard_manifold": {
            symbol: value for symbol, value in q.hubbard_manifold.items() if symbol in counts
        },
        "hubbard_projector": q.hubbard_projector,
        "cases": {},
    }
    if q.scf_profile != "default":
        manifest["scf_profile"] = q.scf_profile
    for full_mesh, mesh in meshes.items():
        d = out / f"k{mesh}"
        d.mkdir(parents=True, exist_ok=True)
        settings = QESettings(
            pseudo_dir=q.pseudo_dir,
            calculation="scf",
            ecutwfc_ry=q.ecutwfc_ry,
            ecutrho_ry=q.ecutrho_ry,
            occupations="smearing",
            smearing=q.smearing,
            degauss_ry=q.degauss_ry,
            kpts=(mesh, mesh, mesh),
            conv_thr_ry=q.conv_thr_ry,
            hubbard_u_eV={
                symbol: value for symbol, value in q.hubbard_u_eV.items() if symbol in counts
            },
            hubbard_manifold={
                symbol: value for symbol, value in q.hubbard_manifold.items() if symbol in counts
            },
            hubbard_projector=q.hubbard_projector,
            pseudopotentials=dict(q.pseudopotentials),
            pseudo_manifest=pseudo_manifest,
            **scf_kwargs,
        )
        write_pw_input(atoms, settings, str(d / "pw.in"), prefix=f"k{mesh}", outdir="./tmp")
        write_workload(d, calc_id=f"k{mesh}", overrides=overrides)
        manifest["cases"][f"k{mesh}"] = {"mesh": mesh, "equivalent_full_cell_mesh": full_mesh}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


__all__ = ["FULL_MESHES", "TEST_REPEATS", "prepare_kpoint_convergence", "scan_meshes"]
