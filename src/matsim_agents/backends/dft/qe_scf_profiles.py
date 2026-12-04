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

"""Named Quantum ESPRESSO SCF-solver profiles.

A profile bundles the *solver-stability* knobs of the ``&ELECTRONS`` namelist
(``mixing_beta``, ``mixing_ndim``, ``electron_maxstep``) under a reviewed name, so a
deployment can select them by name from the campaign config (``qe.scf_profile``) instead of
rewriting generated ``pw.in`` files. A profile never touches the physics or the
pseudopotential set (cutoffs, k-points, smearing, functional, species, magnetism).

Selecting no profile (or ``default``) changes nothing: the generated input is byte-identical
to what the generator wrote before profiles existed. Unknown names raise ``ValueError``.

Built-in profiles
-----------------
``default``
    No overrides: ``mixing_beta`` comes from the config (``qe.mixing_beta``), ``mixing_ndim`` is
    left to the pw.x default (8), ``electron_maxstep`` stays at the writer default (200).

``hard-metal-conservative``
    ``mixing_beta = 0.1``, ``mixing_ndim = 12``, ``electron_maxstep = 150``.

    Rationale: large (128-1,025 atom) metallic alloy cells with a magnetic element (Cr
    starting magnetization) and Mo/V/Ta/Hf/W semicore PAW on the OLCF Lux GPU pw.x build.
    Broyden mixing with the usual beta 0.2-0.3 diverged or stalled there; a smaller beta (0.1)
    with a longer Broyden history (12 instead of 8) converged the 128-atom W-Ta-Cr-V-Hf-Mo test
    cell (k4: 42 SCF iterations, k6: 41) and is the AI4Science Studio Lux W-alloy default.
    These are solver-stability settings, not physics: the converged energy is set by the
    convergence threshold, not by the mixing path.

    NOTE for review: ``electron_maxstep = 150`` is LOWER than the writer default of 200. The
    successful runs needed about 42 iterations so 150 is not limiting there, but if a harder
    cell is cut off at 150 iterations the limit may be raised (e.g. to 200); the value is kept
    at 150 here so that the profile reproduces the settings those runs used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_PROFILE = "default"


@dataclass(frozen=True)
class SCFProfile:
    name: str
    description: str
    mixing_beta: float | None = None
    extra_electrons: dict[str, Any] = field(default_factory=dict)

    def effective_mixing_beta(self, configured: float) -> float:
        """The profile's beta if it sets one, otherwise the configured value."""
        return configured if self.mixing_beta is None else self.mixing_beta

    def is_default(self) -> bool:
        return self.mixing_beta is None and not self.extra_electrons


SCF_PROFILES: dict[str, SCFProfile] = {
    DEFAULT_PROFILE: SCFProfile(DEFAULT_PROFILE, "No solver overrides (byte-identical output)."),
    "hard-metal-conservative": SCFProfile(
        "hard-metal-conservative",
        "Slow Broyden mixing for large magnetic metallic alloys on the Lux GPU pw.x: "
        "mixing_beta 0.1, mixing_ndim 12, electron_maxstep 150.",
        mixing_beta=0.1,
        extra_electrons={"mixing_ndim": 12, "electron_maxstep": 150},
    ),
}


def get_scf_profile(name: str | None) -> SCFProfile:
    """Look up a profile by name (``None`` means ``default``); unknown names fail loudly."""
    key = DEFAULT_PROFILE if name is None else name
    try:
        return SCF_PROFILES[key]
    except KeyError:
        raise ValueError(
            f"unknown scf_profile {name!r}; known profiles: {', '.join(sorted(SCF_PROFILES))}"
        ) from None


def scf_settings_kwargs(name: str | None, configured_mixing_beta: float) -> dict[str, Any]:
    """``QESettings`` keyword arguments for ``name``: ``mixing_beta`` and ``extra_electrons``."""
    profile = get_scf_profile(name)
    kwargs: dict[str, Any] = {"mixing_beta": profile.effective_mixing_beta(configured_mixing_beta)}
    if profile.extra_electrons:
        kwargs["extra_electrons"] = dict(profile.extra_electrons)
    return kwargs
