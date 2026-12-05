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

"""Add DFT frames from another code to a pretraining-label (OMat24 subset) fine-tune.

A ``node_sum`` model trained on an OMat24 subset learns the label ``E_VASP - sum_i c_Z``
(:mod:`.hydragnn_adios_subset`). Frames computed with another DFT code (for example
Quantum ESPRESSO) have total energies on another scale: the PAW datasets differ, so the
energies differ by an approximately constant amount per atom of each element. Forces and
stress are absolute and need no conversion.

* :func:`fit_code_offsets` fits ``delta_Z`` from *anchor* frames, i.e. frames of the subset
  recomputed with the other code: ``E_other - E_VASP = sum_Z n_Z delta_Z + residual``.
  The record keeps the residuals, which measure how far the two codes differ beyond a
  per-element constant.
* :func:`load_supplement_frames` converts each supplement frame to the subset label
  ``E_other - sum_i (delta_Z + c_Z)`` and copies the subset's charge/spin conditioning.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase import Atoms

OFFSETS_SCHEMA = "matsim-agents/dft-code-offsets/v1"
ANCHOR_ENERGY_KEY = "anchor_dft_total_energy"
ANCHOR_FAMILY = "anchor"


def _total_energy(atoms: Atoms) -> float:
    if atoms.calc is None:
        raise ValueError("supplement frame has no attached single-point energy")
    return float(atoms.get_potential_energy())


def fit_code_offsets(anchors: list[Atoms], *, code: str) -> dict:
    """Least-squares per-element offsets ``delta_Z`` (eV/atom) from anchor frames."""
    if not anchors:
        raise ValueError("no anchor frames")
    elements = sorted({s for a in anchors for s in a.get_chemical_symbols()})
    counts = np.array([[a.get_chemical_symbols().count(e) for e in elements] for a in anchors])
    if np.linalg.matrix_rank(counts) < len(elements):
        raise ValueError(f"anchor compositions do not determine an offset for each of {elements}")
    diff = np.array([_total_energy(a) - float(a.info[ANCHOR_ENERGY_KEY]) for a in anchors])
    delta, *_ = np.linalg.lstsq(counts.astype(float), diff, rcond=None)
    resid = (diff - counts @ delta) / counts.sum(axis=1)
    return {
        "schema": OFFSETS_SCHEMA,
        "code": code,
        "definition": "E_code - E_VASP = sum_Z n_Z delta_Z (eV)",
        "delta_eV_per_atom": dict(zip(elements, map(float, delta), strict=True)),
        "n_anchors": len(anchors),
        "residual_meV_per_atom": {
            "rms": float(np.sqrt(np.mean(resid**2)) * 1e3),
            "max_abs": float(np.max(np.abs(resid)) * 1e3),
            "per_anchor": [
                {"formula": a.get_chemical_formula(), "meV_per_atom": float(r * 1e3)}
                for a, r in zip(anchors, resid, strict=True)
            ],
        },
    }


def load_offsets(path: str | Path) -> dict:
    record = json.loads(Path(path).read_text())
    if record.get("schema") != OFFSETS_SCHEMA:
        raise ValueError(f"{path} is not a {OFFSETS_SCHEMA} record")
    return record


def load_supplement_frames(
    paths: list[str | Path],
    offsets: dict,
    linear_fit_eV_per_atom: dict[str, float],
    conditioning: tuple[float, float],
    *,
    repeat: int = 1,
) -> list[Atoms]:
    """Supplement frames on the subset label; anchors (used for the offsets) are left out."""
    from ase.io import read

    if repeat < 1:
        raise ValueError(f"repeat must be >= 1; got {repeat}")
    delta = offsets["delta_eV_per_atom"]
    out = []
    for path in paths:
        for a in read(path, index=":", format="extxyz"):
            if a.info.get("family") == ANCHOR_FAMILY:
                continue
            symbols = a.get_chemical_symbols()
            missing = sorted(
                {s for s in symbols if s not in delta or s not in linear_fit_eV_per_atom}
            )
            if missing:
                raise ValueError(f"{path}: no offset or subset coefficient for {missing}")
            if not a.pbc.all():
                raise ValueError(f"{path}: supplement frames must be periodic")
            total = _total_energy(a)
            frame = Atoms(a.numbers, positions=a.positions, cell=a.cell, pbc=True)
            frame.arrays["forces"] = np.asarray(a.get_forces(apply_constraint=False), dtype=float)
            frame.info["stress"] = np.asarray(a.get_stress(voigt=True), dtype=float)
            frame.info["energy"] = total - sum(
                delta[s] + linear_fit_eV_per_atom[s] for s in symbols
            )
            frame.info["dft_total_energy"] = total
            frame.info["charge"], frame.info["spin"] = conditioning
            frame.info["supplement_source"] = str(Path(path).name)
            for key in ("frame_id", "family"):
                if key in a.info:
                    frame.info[key] = a.info[key]
            out.append(frame)
    if not out:
        raise ValueError(f"no supplement frames in {[str(p) for p in paths]}")
    return [f.copy() for _ in range(repeat) for f in out]
