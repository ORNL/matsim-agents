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

"""DFT+U (Hubbard) input for ``pw.x`` / ``neb.x``: the ``HUBBARD`` card.

The values (element, manifold, U) always come from configuration. The card needs
Quantum ESPRESSO 7.1 or later; older versions use ``Hubbard_U`` in ``&SYSTEM``, which is
refused here so a deck never mixes the two forms.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

# QE's force implementation supports these projectors for all force-producing callers.
HUBBARD_PROJECTORS: tuple[str, ...] = ("atomic", "ortho-atomic")
_LEGACY_KEYS = ("hubbard_u", "hubbard_j0", "hubbard_alpha", "hubbard_beta", "lda_plus_u")


def validate_hubbard(
    u_ev: Mapping[str, float],
    manifold: Mapping[str, str],
    projector: str,
    species: Iterable[str],
) -> None:
    """Refuse an inconsistent Hubbard specification (a guard, not physics)."""
    if u_ev and projector not in HUBBARD_PROJECTORS:
        raise ValueError(
            f"hubbard_projector must be one of {HUBBARD_PROJECTORS}, got {projector!r}"
        )
    present = set(species)
    for element, value in u_ev.items():
        if element not in present:
            raise ValueError(f"hubbard_u_eV for element {element!r} absent from the structure")
        if not (math.isfinite(value) and value >= 0.0):
            raise ValueError(f"hubbard_u_eV[{element!r}] must be a finite value >= 0 (eV)")
        orbital = manifold.get(element, "")
        if not isinstance(orbital, str) or not re.fullmatch(r"[1-9][0-9]*[spdfg]", orbital):
            raise ValueError(
                f"hubbard_manifold needs an orbital for {element!r} (for example '3d')"
            )
    extra = sorted(set(manifold) - set(u_ev))
    if extra:
        raise ValueError(f"hubbard_manifold lists elements without hubbard_u_eV: {extra}")


def reject_legacy_keys(extra_system: Mapping[str, object], where: str) -> None:
    """Hubbard parameters are managed here; they may not be injected through ``extra_system``."""
    bad = sorted(
        key
        for key in extra_system
        if any(key.lower().startswith(legacy) for legacy in _LEGACY_KEYS)
    )
    if bad:
        raise ValueError(f"{where} cannot set Hubbard parameters {bad}; use hubbard_u_eV")


def hubbard_card(
    u_ev: Mapping[str, float],
    manifold: Mapping[str, str],
    projector: str,
    types: Iterable[tuple[str, str]],
) -> list[str]:
    """Lines of the ``HUBBARD`` card; ``types`` are ``(qe_label, element)`` pairs.

    Every QE type of an element with a U gets the same U, so magnetic types of one element
    stay equivalent. No card is written when ``u_ev`` is empty.
    """
    if not u_ev:
        return []
    lines = [f"HUBBARD {{{projector}}}"]
    for label, element in types:
        if element in u_ev:
            lines.append(f"  U {label}-{manifold[element]} {float(u_ev[element])!r}")
    return lines
