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

"""Backend-agnostic DFT labelling abstraction for the AL loop.

For active learning we only need a single-point energy + forces + (optionally)
stress per candidate structure. Both VASP and Quantum ESPRESSO can deliver
that; the differences are entirely in input-deck format, pseudopotential
handling, and launcher invocation. This module defines the small Protocol
that lets the loop dispatch jobs without caring which code is underneath.

Energy reference warning
------------------------
VASP PAW totals and QE pseudopotential totals are NOT directly comparable.
Each ``DFTResult`` records the backend name in ``backend`` so that downstream
dataset writers can tag frames; never train one HydraGNN model on a mixed
VASP+QE dataset without an explicit per-backend energy offset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ase import Atoms

from matsim_agents.execution.placement import ProcessLaunch
from matsim_agents.execution.qe_layout import QELayout

# --------------------------------------------------------------------------- #
# Result + job spec                                                           #
# --------------------------------------------------------------------------- #


@dataclass
class DFTResult:
    """Outcome of one single-point DFT calculation, regardless of backend."""

    backend: str  # "vasp" | "qe"
    work_dir: str
    return_code: int
    converged: bool
    energy_eV: float | None
    forces_eV_per_A: Any | None  # numpy array, shape (N, 3)
    stress_eV_per_A3: Any | None  # numpy array, shape (3, 3) or (6,)
    n_atoms: int | None
    wall_time_sec: float | None
    final_atoms: Atoms | None
    # Collinear per-atom moments (muB, numpy (N,)) in input order: zeros for a spin-unpolarized
    # run, ``None`` when the run printed none the backend can read (failed, non-collinear, or a
    # backend that does not parse them). A magnetic MLIP refuses frames without them.
    magmoms_muB: Any | None
    notes: str | None = None
    # Per-atom moment vectors (muB, numpy (N, 3), Cartesian) in input order for a noncollinear or
    # spin-orbit run; ``None`` for collinear runs and when the run printed none.
    magmom_vectors_muB: Any | None = None
    # Why the SCF mixing fallback ran (qe_scf_fallback), with the mixing it used; ``None`` when
    # the result comes from the input's own mixing.
    scf_fallback: str | None = None


@dataclass
class DFTJobSpec:
    """One DFT job to run."""

    job_id: str
    atoms: Atoms
    work_dir: str
    extra: dict[str, str] | None = None  # backend-specific per-job overrides
    launch: ProcessLaunch | None = None  # hosts, ranks, and devices from the dft pool
    magnetic_config: Any | None = None  # MagneticConfiguration; None keeps the NM/default path
    layout: QELayout | None = None  # size-aware pools and nodes chosen for this job, if any

    def require_launch(self) -> ProcessLaunch:
        if self.launch is None:
            raise ValueError(
                f"DFT job {self.job_id!r} has no launch; DFT runs take their nodes, ranks, "
                "and devices from the dft pool of a resources: plan"
            )
        return self.launch


# --------------------------------------------------------------------------- #
# Backend Protocol                                                            #
# --------------------------------------------------------------------------- #


@runtime_checkable
class DFTBackend(Protocol):
    """Minimal interface every DFT backend must implement.

    Implementations should be cheap to construct (no GPU init, no MPI) so the
    loop can build them once per iteration on the login/launcher rank.
    """

    name: str
    timeout_sec: int

    def run_one(self, spec: DFTJobSpec) -> DFTResult:
        """Prepare inputs, exec the wrapper script, parse outputs."""
        ...


# --------------------------------------------------------------------------- #
# Factory                                                                     #
# --------------------------------------------------------------------------- #


def make_backend(dft_cfg) -> DFTBackend:
    """Build the right backend object from a ``DFTConfig``.

    Imported lazily so this module stays free of backend-specific deps.
    """
    backend_name = dft_cfg.backend
    if backend_name == "vasp":
        from matsim_agents.backends.dft.vasp import VASPBackend

        if dft_cfg.vasp is None:
            raise ValueError("dft.backend='vasp' requires a dft.vasp block.")
        return VASPBackend(dft_cfg.vasp)
    if backend_name == "qe":
        from matsim_agents.backends.dft.qe import QEBackend

        if dft_cfg.qe is None:
            raise ValueError("dft.backend='qe' requires a dft.qe block.")
        return QEBackend(dft_cfg.qe)
    raise ValueError(f"Unknown DFT backend: {backend_name!r} (expected 'vasp' or 'qe').")
