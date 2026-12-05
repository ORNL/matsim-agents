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

"""Computed modes into harmonic transition-state theory.

:mod:`matsim_agents.science.kinetics.harmonic_tst` takes the real modes of the minimum and the
N-1 real modes of the saddle. This module checks that two mode analyses actually form such a
pair (a minimum with no imaginary mode, a first-order saddle with exactly one, the same active
region and the same treatment of translations) before handing their frequencies over.
"""

from __future__ import annotations

from collections.abc import Sequence

from matsim_agents.science.kinetics.contracts import TransitionEvent, TransitionRate
from matsim_agents.science.kinetics.harmonic_tst import (
    HarmonicRate,
    harmonic_event_rate,
    harmonic_tst_rate,
)
from matsim_agents.science.kinetics.rates import Require
from matsim_agents.science.phonons.force_constants import ForceConstants
from matsim_agents.science.phonons.modes import ModeAnalysis, StationaryKind


class ModePairError(ValueError):
    """The minimum and saddle analyses cannot be combined into a TST prefactor."""


def transition_modes(
    minimum: ModeAnalysis,
    saddle: ModeAnalysis,
    *,
    minimum_fc: ForceConstants | None = None,
    saddle_fc: ForceConstants | None = None,
) -> tuple[list[float], list[float]]:
    """``(minimum real modes, saddle real modes)`` after checking they form a valid pair.

    Passing the force constants also checks that both used the same active atoms and species.
    """
    if minimum.kind != StationaryKind.MINIMUM:
        raise ModePairError(
            f"the minimum has {minimum.n_imaginary} imaginary mode(s): not a local minimum"
        )
    if saddle.kind != StationaryKind.SADDLE:
        raise ModePairError(
            f"the saddle has {saddle.n_imaginary} imaginary mode(s), not exactly one"
        )
    if minimum.translations_removed != saddle.translations_removed:
        raise ModePairError("translations were removed from one analysis but not the other")
    if minimum.n_soft_imaginary or saddle.n_soft_imaginary:
        raise ModePairError(
            "soft imaginary modes were dropped as noise; tighten the force constants (smaller "
            "residual force, ASR) so every mode is accounted for"
        )
    for label, analysis in (("minimum", minimum), ("saddle", saddle)):
        if analysis.problems:
            # Residual forces, failed force calculations or a displacement-dependent Hessian:
            # the classification above may hold while the frequencies are not trustworthy.
            raise ModePairError(
                f"the {label} mode analysis has problems: " + "; ".join(analysis.problems)
            )
    if minimum_fc is not None and saddle_fc is not None:
        if minimum_fc.active_atoms != saddle_fc.active_atoms:
            raise ModePairError("minimum and saddle used different active atoms")
        if minimum_fc.symbols != saddle_fc.symbols:
            raise ModePairError("minimum and saddle active regions have different species")
    nmin, nsad = len(minimum.real_frequencies_hz), len(saddle.real_frequencies_hz)
    if nsad != nmin - 1:
        raise ModePairError(f"{nmin} minimum modes and {nsad} saddle modes: expected N and N-1")
    return list(minimum.real_frequencies_hz), list(saddle.real_frequencies_hz)


def computed_tst_rate(
    barrier_eV: float,
    minimum: ModeAnalysis,
    saddle: ModeAnalysis,
    temperature_K: float,
    *,
    multiplicity: int = 1,
    barrier_sigma_eV: float | None = None,
) -> HarmonicRate:
    """Harmonic TST rate with frequencies from computed mode analyses."""
    nu_min, nu_sad = transition_modes(minimum, saddle)
    return harmonic_tst_rate(
        barrier_eV,
        nu_min,
        nu_sad,
        temperature_K,
        multiplicity=multiplicity,
        barrier_sigma_eV=barrier_sigma_eV,
    )


def computed_event_rates(
    event: TransitionEvent,
    minimum: ModeAnalysis,
    saddle: ModeAnalysis,
    temperatures_K: Sequence[float],
    *,
    require: Require = "qualified",
    barrier_sigma_eV: float | None = None,
) -> list[tuple[TransitionRate, HarmonicRate]]:
    """Event rates over temperatures, with the provenance of the computed modes noted."""
    nu_min, nu_sad = transition_modes(minimum, saddle)
    out = []
    for t in temperatures_K:
        rate, harmonic = harmonic_event_rate(
            event, nu_min, nu_sad, t, require=require, barrier_sigma_eV=barrier_sigma_eV
        )
        notes = (*rate.assumptions, *minimum.limitations)
        out.append((rate.model_copy(update={"assumptions": tuple(dict.fromkeys(notes))}), harmonic))
    return out


__all__ = [
    "ModePairError",
    "computed_event_rates",
    "computed_tst_rate",
    "transition_modes",
]
