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

"""Rerun a spin-polarized ``pw.x`` SCF that did not settle with a more stable density mixing.

When it applies, to a spin-polarized run only:
- the SCF reached ``electron_maxstep`` (``convergence NOT achieved``), or
- a ferromagnetic start collapsed (:mod:`matsim_agents.backends.dft.qe_fm_collapse`; the
  watched run is stopped through its EXIT file, so pw.x writes its density first).

Round 0 (2026-12-06) showed both:
- FM starts in Cr-rich cells lose their moment (bcc Cr has no stable FM state) and, in rattled
  or disordered cells, wander among nearly degenerate weak-moment states until 300 iterations;
- AFM starts whose order decays slowly (e.g. |m| 27 -> 14 muB/cell over 300 iterations) with
  the accuracy stalled near 5e-7 Ry.

What it does: the run is relaunched once with ``mixing_mode`` (default ``local-TF``, Thomas-Fermi
screening with a local density, meant for inhomogeneous systems such as these alloys; QE
``INPUT_PW``), a smaller ``mixing_beta`` and optionally more iterations, starting from the charge
and magnetization density the last launch saved. Nothing else in the input changes, and the run
must reach the same ``conv_thr``: mixing changes the path to an SCF solution, not the solution's
accuracy. The converged result is a label like any other, with ``DFTResult.scf_fallback``
recording why and how. A collapsed FM start gives its collapsed state, which the moment-size
head needs (an FM order in that environment does not survive).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from matsim_agents.backends.dft import qe_fm_collapse
from matsim_agents.backends.dft.qe_checkpoint import set_keys

PHASE = "scf_fallback"
NOT_CONVERGED = "convergence NOT achieved"


class SCFFallbackConfig(BaseModel):
    """The mixing of the fallback launch (see the module docstring)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    mixing_mode: Literal["plain", "TF", "local-TF"] = "local-TF"
    mixing_beta: float = Field(0.1, gt=0, le=1, allow_inf_nan=False)
    electron_maxstep: int | None = Field(
        None, ge=1, description="Iterations of the fallback (unset: those of the input)."
    )
    reuse_density: bool = True


def applies_to(magnetic_config: Any | None) -> bool:
    """True for a spin-polarized run."""
    return magnetic_config is not None and bool(getattr(magnetic_config, "spin_polarized", False))


def trigger(
    text: str,
    magnetic_config: Any | None,
    fm_cfg: qe_fm_collapse.FMCollapseConfig,
) -> str | None:
    """Why the output ``text`` of a spin-polarized run calls for the fallback, or None."""
    if not applies_to(magnetic_config):
        return None
    if fm_cfg.enabled and qe_fm_collapse.is_ferromagnetic_start(magnetic_config):
        found = qe_fm_collapse.find_collapse(text, fm_cfg)
        if found is not None:
            return found.note(fm_cfg)
    if NOT_CONVERGED in text:
        return "SCF did not converge within electron_maxstep"
    return None


def entries(cfg: SCFFallbackConfig) -> dict[str, str]:
    """The ``&ELECTRONS`` keys the fallback sets, as pw.x input values."""
    out = {"mixing_mode": f"'{cfg.mixing_mode}'", "mixing_beta": repr(float(cfg.mixing_beta))}
    if cfg.electron_maxstep is not None:
        out["electron_maxstep"] = str(cfg.electron_maxstep)
    return out


def apply(text: str, cfg: SCFFallbackConfig) -> str:
    """``text`` (a rendered pw.x input) with the fallback mixing in ``&ELECTRONS``."""
    return set_keys(text, "electrons", entries(cfg))


def describe(cfg: SCFFallbackConfig, reason: str) -> str:
    """One line for ``DFTResult.scf_fallback`` and the notes."""
    how = ", ".join(f"{k}={v}" for k, v in entries(cfg).items())
    start = "the saved density" if cfg.reuse_density else "scratch"
    return f"{PHASE} ({how}, from {start}): {reason}"


__all__ = [
    "NOT_CONVERGED",
    "PHASE",
    "SCFFallbackConfig",
    "applies_to",
    "apply",
    "describe",
    "entries",
    "trigger",
]
