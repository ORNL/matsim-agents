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

"""Committee disagreement as an out-of-distribution flag for MLIP runs.

Several independently trained variants evaluate the same configuration. Where they disagree
(per-atom force spread, energy-per-atom spread) the prediction is not trustworthy, whatever
any single member says. This module only measures and flags; it never repairs a trajectory.
The thresholds are inputs, to be set from the spread on held-out data, not defaults to trust.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Disagreement:
    energy_std_per_atom: float  # eV/atom, std of E/N over members
    force_std_max: float  # eV/A, largest per-atom |std of the force vector| over members
    force_std_mean: float
    flagged: bool
    reasons: tuple[str, ...]


def disagreement(
    calculators: Sequence,
    atoms,
    *,
    energy_tol_eV_per_atom: float,
    force_tol_eV_per_A: float,
) -> Disagreement:
    """Spread of two or more members on ``atoms``, and whether it exceeds the tolerances."""
    if len(calculators) < 2:
        raise ValueError("a committee needs at least two members")
    energies, forces = [], []
    for calc in calculators:
        a = atoms.copy()
        a.calc = calc
        energies.append(a.get_potential_energy() / len(a))
        forces.append(a.get_forces())
    e_std = float(np.std(energies, ddof=1))
    f = np.asarray(forces)  # members, atoms, 3
    # per-atom magnitude of the force-vector spread
    per_atom = np.sqrt(np.sum(np.var(f, axis=0, ddof=1), axis=-1))
    if not (np.isfinite(e_std) and np.isfinite(per_atom).all()):
        return Disagreement(e_std, float("nan"), float("nan"), True, ("non-finite member output",))
    reasons = []
    if e_std > energy_tol_eV_per_atom:
        reasons.append(f"energy spread {e_std:.4g} > {energy_tol_eV_per_atom:g} eV/atom")
    if per_atom.max() > force_tol_eV_per_A:
        reasons.append(f"force spread {per_atom.max():.4g} > {force_tol_eV_per_A:g} eV/A")
    return Disagreement(
        e_std, float(per_atom.max()), float(per_atom.mean()), bool(reasons), tuple(reasons)
    )


def scan(
    calculators: Sequence,
    frames: Sequence,
    *,
    energy_tol_eV_per_atom: float,
    force_tol_eV_per_A: float,
) -> list[Disagreement]:
    return [
        disagreement(
            calculators,
            f,
            energy_tol_eV_per_atom=energy_tol_eV_per_atom,
            force_tol_eV_per_A=force_tol_eV_per_A,
        )
        for f in frames
    ]
