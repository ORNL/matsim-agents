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

"""Extract an element subset of a HydraGNN pretraining ADIOS dataset as extxyz.

HydraGNN's preprocessed datasets (for example ``OMat24-v2.bp``) store, per split
(``trainset``, ``valset``, ``testset``), the concatenated per-atom and per-graph
arrays of every structure with ``variable_offset``/``variable_count`` indices.
This module keeps the structures whose atoms all belong to a given element set,
on the dataset's own labels:

* ``energy`` -- the pretraining label of the whole cell, ``E_VASP - sum_i c_{Z_i}``
  with ``c`` the dataset's ``energy_linear_regression_coeff`` (index ``Z - 1``);
* ``forces`` -- the DFT forces in eV/A;
* ``charge``/``spin`` -- the ``graph_attr`` the model was conditioned on.

Each frame also records the raw DFT total (``dft_total_energy``) and its source
index. The relation between label, total and coefficients is checked for every
frame. ``subset-manifest.json`` binds the extxyz files (by hash) to the source
dataset, the element set and the label convention.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols

from matsim_agents.core.energy_conventions import HYDRAGNN_PRETRAINING_LABEL
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file
from matsim_agents.execution.locking import exclusive_lock

log = logging.getLogger(__name__)

SUBSET_MANIFEST = "subset-manifest.json"
SPLITS = ("trainset", "valset", "testset")
COEFF_ATTRIBUTE = "energy_linear_regression_coeff"
# Largest allowed |label - (E_DFT - sum c_Z)|; the arrays are stored in float32.
LABEL_TOLERANCE_EV = 0.05


def _element_numbers(elements: Iterable[str]) -> list[int]:
    numbers = []
    for symbol in elements:
        if symbol not in atomic_numbers:
            raise ValueError(f"unknown element symbol {symbol!r}")
        numbers.append(atomic_numbers[symbol])
    if not numbers:
        raise ValueError("give at least one element")
    return sorted(set(numbers))


def _read_1d(reader, name: str, start: int, count: int) -> np.ndarray:
    return np.asarray(reader.read(name, start=[start], count=[count]))


def _read_rows(reader, name: str, start: int, count: int, width: int) -> np.ndarray:
    if width == 0:
        return _read_1d(reader, name, start, count)
    return np.asarray(reader.read(name, start=[start, 0], count=[count, width]))


def _shape(reader, name: str) -> list[int]:
    shape = reader.available_variables()[name]["Shape"]
    return [int(v) for v in str(shape).replace(" ", "").split(",") if v]


def select_frames(
    reader, split: str, allowed: Sequence[int], *, chunk_graphs: int = 2_000_000
) -> np.ndarray:
    """Indices of the ``split`` structures whose atoms all have atomic numbers in ``allowed``."""
    name = f"{split}/atomic_numbers"
    ngraphs = _shape(reader, f"{name}/variable_count")[0]
    allowed_arr = np.asarray(sorted(allowed), dtype=np.int64)
    selected = []
    for g0 in range(0, ngraphs, chunk_graphs):
        n = min(chunk_graphs, ngraphs - g0)
        counts = _read_1d(reader, f"{name}/variable_count", g0, n).astype(np.int64)
        offsets = _read_1d(reader, f"{name}/variable_offset", g0, n).astype(np.int64)
        a0 = int(offsets[0])
        a1 = int(offsets[-1] + counts[-1])
        z = np.rint(_read_rows(reader, name, a0, a1 - a0, 1).ravel()).astype(np.int64)
        ok = np.isin(z, allowed_arr).astype(np.int64)
        csum = np.concatenate([[0], np.cumsum(ok)])
        local = offsets - a0
        keep = (csum[local + counts] - csum[local]) == counts
        selected.append(np.nonzero(keep)[0] + g0)
        log.info("%s: scanned %d/%d graphs, kept %d", split, g0 + n, ngraphs, int(keep.sum()))
    return np.concatenate(selected) if selected else np.zeros(0, dtype=np.int64)


def _frame_slice(reader, split: str, var: str, index: int) -> tuple[int, int]:
    offset = int(_read_1d(reader, f"{split}/{var}/variable_offset", index, 1)[0])
    count = int(_read_1d(reader, f"{split}/{var}/variable_count", index, 1)[0])
    return offset, count


def _read_var(reader, split: str, var: str, index: int) -> np.ndarray:
    name = f"{split}/{var}"
    offset, count = _frame_slice(reader, split, var, index)
    shape = _shape(reader, name)
    if len(shape) == 1:
        return _read_1d(reader, name, offset, count)
    if var == "edge_index":
        raise ValueError("edge_index is not extracted")
    return _read_rows(reader, name, offset, count, shape[1])


def read_frame(reader, split: str, index: int, coeffs: np.ndarray) -> Atoms:
    """One structure of ``split`` as ``Atoms`` with its label, forces and conditioning."""
    z = np.rint(_read_var(reader, split, "atomic_numbers", index).ravel()).astype(np.int64)
    natoms = len(z)
    pos = _read_var(reader, split, "pos", index).reshape(natoms, 3).astype(np.float64)
    forces = _read_var(reader, split, "forces", index).reshape(natoms, 3).astype(np.float64)
    cell = _read_var(reader, split, "cell", index).reshape(3, 3).astype(np.float64)
    pbc = _read_var(reader, split, "pbc", index).ravel().astype(bool)
    label = float(_read_var(reader, split, "energy", index).ravel()[0])
    per_atom = float(_read_var(reader, split, "energy_per_atom", index).ravel()[0])
    graph_attr = _read_var(reader, split, "graph_attr", index).ravel().astype(np.float64)
    if pbc.shape != (3,) or graph_attr.shape != (2,):
        raise ValueError(
            f"{split}[{index}]: unexpected pbc {pbc.shape} or graph_attr {graph_attr.shape}"
        )
    total = per_atom * natoms
    fit = float(np.sum(coeffs[z - 1]))
    # ``NaN > tolerance`` is false, so non-finite values must be refused before the check.
    for name, value in (
        ("label", label),
        ("total energy", total),
        ("baseline sum c_Z", fit),
        ("forces", forces),
        ("positions", pos),
        ("cell", cell),
        ("graph_attr", graph_attr),
    ):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{split}[{index}]: non-finite {name}")
    deviation = abs(label - (total - fit))
    if deviation > LABEL_TOLERANCE_EV:
        raise ValueError(
            f"{split}[{index}]: label {label:.6f} != E_DFT - sum c_Z = {total - fit:.6f} "
            f"(off by {deviation:.4f} eV)"
        )
    atoms = Atoms(numbers=z, positions=pos, cell=cell, pbc=pbc)
    atoms.arrays["forces"] = forces
    atoms.info.update(
        {
            "energy": label,
            "dft_total_energy": total,
            "charge": float(graph_attr[0]),
            "spin": float(graph_attr[1]),
            "source_split": split,
            "source_index": int(index),
            "label_deviation": deviation,
        }
    )
    return atoms


def _write_extxyz(frames: list[Atoms], path: Path) -> None:
    from ase.io import write

    tmp = path.with_suffix(path.suffix + ".tmp")
    # Labels go in ``info``/``arrays`` (not a calculator) so they are written verbatim.
    write(tmp, frames, format="extxyz", write_results=False)
    tmp.replace(path)


def extract_subset(
    bp_path: str | Path,
    output_dir: str | Path,
    *,
    elements: Iterable[str],
    splits: Sequence[str] = SPLITS,
) -> Path:
    """Write ``<split>.extxyz`` and ``subset-manifest.json`` for structures of only ``elements``."""
    import adios2

    bp_path = Path(bp_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    allowed = _element_numbers(elements)
    bad = sorted(set(splits) - set(SPLITS))
    if bad:
        raise ValueError(f"unknown splits {bad}; choose from {SPLITS}")
    summary: dict[str, Any] = {}
    with adios2.FileReader(str(bp_path)) as reader:
        coeffs = np.asarray(reader.read_attribute(COEFF_ATTRIBUTE), dtype=np.float64)
        if coeffs.shape != (len(chemical_symbols) - 1,):
            raise ValueError(
                f"{COEFF_ATTRIBUTE} has shape {coeffs.shape}; expected one per element"
            )
        dataset_name = reader.read_attribute_string("dataset_name")
        for split in splits:
            indices = select_frames(reader, split, allowed)
            frames = [read_frame(reader, split, int(i), coeffs) for i in indices]
            path = output_dir / f"{split}.extxyz"
            _write_extxyz(frames, path)
            conditioning = sorted({(a.info["charge"], a.info["spin"]) for a in frames})
            summary[split] = {
                "file": path.name,
                "sha256": sha256_file(path),
                "n_frames": len(frames),
                "n_atoms": int(sum(len(a) for a in frames)),
                "natoms_range": [min(map(len, frames)), max(map(len, frames))] if frames else [],
                "graph_attr_charge_spin": [list(c) for c in conditioning],
                "max_label_deviation_eV": max(
                    (a.info["label_deviation"] for a in frames), default=0.0
                ),
            }
            log.info("%s: wrote %d frames to %s", split, len(frames), path)
    manifest = {
        "schema_version": 1,
        "energy_label": HYDRAGNN_PRETRAINING_LABEL,
        "energy_label_definition": "E_DFT_total - sum_i c[Z_i - 1] (whole cell, eV)",
        "source_dataset": str(bp_path),
        "source_dataset_name": list(dataset_name)
        if isinstance(dataset_name, (list, tuple))
        else dataset_name,
        "elements": [chemical_symbols[z] for z in allowed],
        "linear_fit_eV_per_atom": {chemical_symbols[z]: float(coeffs[z - 1]) for z in allowed},
        "splits": summary,
    }
    atomic_write_text(output_dir / SUBSET_MANIFEST, json.dumps(manifest, indent=2) + "\n")
    return output_dir / SUBSET_MANIFEST


def ensure_subset(
    bp_path: str | Path,
    output_dir: str | Path,
    *,
    elements: Iterable[str],
    splits: Sequence[str] = SPLITS,
    lock_timeout_s: float | None = None,
) -> Path:
    """The manifest of ``output_dir``'s subset, extracting it first if it is not there yet.

    Jobs sharing ``output_dir`` take turns: the check and the whole extraction happen under one
    lock, so a second job waits and then reuses the first one's subset instead of writing the
    same temporary files. An existing subset of another dataset, element set or split list is
    refused rather than silently reused.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    manifest_path = output_dir / SUBSET_MANIFEST
    with exclusive_lock(output_dir / ".extract.lock", timeout=lock_timeout_s):
        if not manifest_path.is_file():
            return extract_subset(bp_path, output_dir, elements=elements, splits=splits)
        manifest = json.loads(manifest_path.read_text())
        wanted = {
            "source_dataset": str(Path(bp_path).expanduser().resolve()),
            "elements": sorted(chemical_symbols[z] for z in _element_numbers(elements)),
            "splits": sorted(splits),
        }
        found = {
            "source_dataset": manifest.get("source_dataset"),
            "elements": sorted(manifest.get("elements", [])),
            "splits": sorted(manifest.get("splits", {})),
        }
        if found != wanted:
            raise ValueError(
                f"{manifest_path} holds a different subset ({found}, requested {wanted}); "
                "choose another output directory"
            )
        log.info("reusing the subset in %s", output_dir)
        return manifest_path


def load_subset_split(dataset_path: str | Path) -> tuple[list[Atoms], dict]:
    """Read one extracted split, verified against its ``subset-manifest.json``."""
    from ase.io import read

    path = Path(dataset_path).expanduser().resolve()
    manifest_path = path.parent / SUBSET_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{path} has no {SUBSET_MANIFEST}; pretraining-label datasets come from "
            "hydragnn_adios_subset"
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("energy_label") != HYDRAGNN_PRETRAINING_LABEL:
        raise ValueError(f"{manifest_path} does not declare {HYDRAGNN_PRETRAINING_LABEL}")
    entry = next((e for e in manifest["splits"].values() if e["file"] == path.name), None)
    if entry is None:
        raise ValueError(f"{path.name} is not listed in {manifest_path}")
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{path} does not match the hash in {manifest_path}")
    frames = read(path, index=":", format="extxyz")
    return list(frames), manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, help="HydraGNN ADIOS dataset (.bp).")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--elements", nargs="+", required=True, help="Element symbols to keep.")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=None,
        help="Seconds to wait for another job extracting into this directory (default: no limit).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    manifest = ensure_subset(
        args.dataset,
        args.output_dir,
        elements=args.elements,
        splits=args.splits,
        lock_timeout_s=args.lock_timeout,
    )
    print(manifest)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
