#!/usr/bin/env python
"""Write the small cells for the MLIP training-label convergence scan (lux_mlip_labels.yaml).

Each element (bcc W, Ta, Mo, V, Cr; hcp Hf) gets the frame types in the near-equilibrium
training set, at 2 or 16 atoms:

- ``<el>_bulk``: the 2-atom cell at the PBE lattice constant.
- ``<el>_comp``: 2% linear compression. The difference from bulk is the E(V) term behind B.
- ``<el>_shear``: a 2% symmetric shear strain. The difference from bulk is the term behind
  C44 (or C44/C66 for hcp), and the stress the shear produces is a label.
- ``<el>_rattle``: a 2x2x2 supercell (16 atoms), with 1% linear strain and 0.05 A rattling,
  to test forces.

``alloy``: a 16-atom random bcc cell of all six elements, rattled. Its formation energy
relative to the six bulk cells tests energy differences across species.

    python build_label_cells.py <out_dir>

The geometry is deterministic (seed 7).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import write

BCC = {"W": 3.184, "Ta": 3.319, "Mo": 3.163, "V": 2.997, "Cr": 2.846}
HCP = {"Hf": (3.2027, 1.5814)}
ALLOY = ["W"] * 4 + ["Ta"] * 3 + ["Mo"] * 3 + ["V"] * 2 + ["Cr"] * 2 + ["Hf"] * 2
ALLOY_A = 3.15  # composition-weighted bcc lattice constant (Hf is taken as bcc 3.55 A)


def _cell(symbol: str) -> Atoms:
    if symbol in BCC:
        return bulk(symbol, "bcc", a=BCC[symbol], cubic=True)
    a, c_over_a = HCP[symbol]
    return bulk(symbol, "hcp", a=a, c=a * c_over_a)


def _strained(atoms: Atoms, strain: np.ndarray) -> Atoms:
    out = atoms.copy()
    out.set_cell(atoms.cell.array @ (np.eye(3) + strain), scale_atoms=True)
    return out


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    shear = np.zeros((3, 3))
    shear[0, 1] = shear[1, 0] = 0.01  # engineering shear strain 0.02
    for symbol in [*BCC, *HCP]:
        base = _cell(symbol)
        write(out / f"{symbol}_bulk.extxyz", base)
        write(out / f"{symbol}_comp.extxyz", _strained(base, -0.02 * np.eye(3)))
        write(out / f"{symbol}_shear.extxyz", _strained(base, shear))
        rattled = _strained(base, 0.01 * np.eye(3)).repeat((2, 2, 2))
        rattled.positions += rng.normal(0.0, 0.05, rattled.positions.shape)
        write(out / f"{symbol}_rattle.extxyz", rattled)
    alloy = bulk("W", "bcc", a=ALLOY_A, cubic=True).repeat((2, 2, 2))
    alloy.set_chemical_symbols(list(rng.permutation(ALLOY)))
    alloy.positions += rng.normal(0.0, 0.05, alloy.positions.shape)
    write(out / "alloy.extxyz", alloy)
    print(f"wrote {len(list(out.glob('*.extxyz')))} cells to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
