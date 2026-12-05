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

"""DFT magnetic-moment labels on ASE frames, and model probes evaluated at them.

A labelled frame carries its DFT site moments (Bohr magnetons) as ``magmoms``: in its
calculator's results (how ASE reads an extxyz ``magmoms`` column) or as a per-atom array.
They are collinear ``(N,)`` or vector ``(N, 3)``.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms


def dft_moments(atoms: Atoms) -> np.ndarray | None:
    """The frame's DFT ``magmoms`` (calculator results first), or ``None`` without any."""
    results = getattr(getattr(atoms, "calc", None), "results", None) or {}
    if "magmoms" in results:
        raw = results["magmoms"]
    elif "magmoms" in atoms.arrays:
        raw = atoms.arrays["magmoms"]
    else:
        return None
    return validated_moments(raw, len(atoms))


def validated_moments(raw, n_atoms: int) -> np.ndarray:
    """``raw`` as a float array, refused unless finite with shape ``(N,)`` or ``(N, 3)``."""
    moments = np.array(raw, dtype=float)
    if moments.shape not in {(n_atoms,), (n_atoms, 3)} or not np.isfinite(moments).all():
        raise ValueError(
            f"DFT magmoms must be finite with shape ({n_atoms},) or ({n_atoms}, 3); "
            f"got shape {moments.shape}"
            + ("" if np.isfinite(moments).all() else " with nonfinite values")
        )
    return moments


def evaluation_probe(atoms: Atoms) -> Atoms:
    """A calculator-free copy to score a model against ``atoms``' DFT labels.

    Its requested moments (``initial_magmoms``) are the DFT moments the frame was labelled
    with. Any other starting moments are dropped, so a magnetic model never evaluates a
    stale state and refuses a frame that has no DFT moments.
    """
    moments = dft_moments(atoms)
    probe = atoms.copy()
    probe.calc = None
    probe.arrays.pop("initial_magmoms", None)
    if moments is not None:
        probe.set_initial_magnetic_moments(moments)
    return probe


__all__ = ["dft_moments", "evaluation_probe", "validated_moments"]
