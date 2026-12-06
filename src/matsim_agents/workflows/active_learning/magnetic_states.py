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

"""Expand selected candidates into one DFT label per collinear magnetic state.

See :class:`~matsim_agents.workflows.active_learning.config.ALMagnetismConfig`. Each state
candidate carries its ``magnetic_config`` (written into the DFT input) and the same moments
as ``initial_magmoms``, so a magnetic surrogate evaluates it at the requested state.

Disordered local moments (``dlm_patterns``): seeded random collinear signs on the magnetic
sites, half up and half down, at the survey moment sizes (Steneteg, Alling and Abrikosov,
Phys. Rev. B 85, 144404 (2012)). The patterns of one geometry are distinct and depend only on
``survey.seed`` and the candidate id, so a resumed iteration draws the same ones.

A frame of disordered-local-moment MD (``md.dlm_spin_flip_fs``) is labelled first in the
sign pattern it was sampled at (``md-dlm``), with the survey's QE starting magnetizations,
then in the requested states like any other geometry.

Two QE starts (``second_start_qe_magnetization``, 0.30 in the W-alloy protocol): each
spin-polarized state is also run from that |starting_magnetization| with the same signs;
:func:`keep_lower_energy_starts` keeps the lower-energy converged run of each pair as the label.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np

from matsim_agents.core.seeding import stream_seed
from matsim_agents.science.magnetism import generators as gen
from matsim_agents.science.magnetism.config import MagneticConfiguration
from matsim_agents.science.magnetism.survey import _with_polarization, survey_configurations
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.config import ALMagnetismConfig

log = logging.getLogger(__name__)

_START_GROUP = "magnetic_start_group"
_SECOND_START_SUFFIX = "-start2"


def _md_dlm_state(
    atoms, candidate: Candidate, cfg: ALMagnetismConfig
) -> MagneticConfiguration | None:
    """The collinear sign pattern a DLM-MD frame was sampled at, with QE polarizations."""
    if candidate.metadata.get("dlm_spin_flip_fs") is None:
        return None
    moments = np.asarray(atoms.get_initial_magnetic_moments(), dtype=float)
    if moments.ndim != 1:
        raise ValueError(f"{candidate.candidate_id}: DLM-MD moments must be collinear")
    ids = atoms.get_array("atom_id")
    by_id = {
        int(atom_id): float(m)
        for atom_id, symbol, m in zip(ids, atoms.get_chemical_symbols(), moments, strict=True)
        if symbol in cfg.survey.elements and abs(m) > 0
    }
    if len(by_id) < 2:
        return None
    config = gen.custom_collinear(atoms, candidate.candidate_id, by_id)
    config = config.model_copy(update={"generation_method": "md_dlm_spin_flip"})
    return _with_polarization(config, cfg.survey)


def _second_start(config: MagneticConfiguration, magnetization: float) -> MagneticConfiguration:
    """The same state started from ``magnetization`` (same signs) on every moment site."""
    assert config.qe_starting_magnetization is not None
    polarization = tuple(
        float(np.sign(p)) * magnetization for p in config.qe_starting_magnetization
    )
    return MagneticConfiguration.model_validate(
        {**config.model_dump(), "qe_starting_magnetization": polarization}
    )


def expand_magnetic_states(candidates: list[Candidate], cfg: ALMagnetismConfig) -> list[Candidate]:
    """One candidate per requested state that the geometry admits, in ``cfg.states`` order."""
    expanded: list[Candidate] = []
    for candidate in candidates:
        if candidate.magnetic_config is not None:
            raise ValueError(
                f"candidate {candidate.candidate_id!r} already has a magnetic configuration"
            )
        atoms = candidate.atoms.copy()
        atoms.calc = None
        if "atom_id" not in atoms.arrays:
            atoms.arrays["atom_id"] = np.arange(len(atoms), dtype=np.int64)
        surveyed = survey_configurations(
            atoms,
            candidate.candidate_id,
            cfg.survey,
            nn_cutoff_A=cfg.nn_cutoff_A,
            omit_impossible_antiferromagnetic=True,
        )
        by_mode = {config.mode: config for config in surveyed if config.mode != "custom_collinear"}
        alternatives = [config for config in surveyed if config.mode == "custom_collinear"]
        missing = [mode for mode in cfg.states if mode not in by_mode]
        enumeration_limit = cfg.survey.alternative_states
        magnetic_site_count = sum(
            symbol in cfg.survey.elements for symbol in atoms.get_chemical_symbols()
        )
        enumeration_complete = (
            True
            if magnetic_site_count == 0
            else enumeration_limit > 0
            and bool(alternatives)
            and alternatives[0].provenance.get("enumeration_complete") is True
        )
        if missing:
            log.info("candidate %s has no %s state", candidate.candidate_id, ", ".join(missing))

        selected: list[tuple[MagneticConfiguration, str]] = []
        selected_moments: list[np.ndarray] = []
        md_dlm = _md_dlm_state(atoms, candidate, cfg)
        if md_dlm is not None:
            selected.append((md_dlm, f"{candidate.candidate_id}-md-dlm"))
            selected_moments.append(md_dlm.moments_for_atoms(atoms))
        for mode in cfg.states:
            config = by_mode.get(mode)
            if config is not None:
                selected.append((config, f"{candidate.candidate_id}-{mode}"))
                selected_moments.append(
                    config.moments_for_atoms(atoms)
                    if config.spin_polarized
                    else np.zeros(len(atoms))
                )
        labeled_alternatives = 0
        for config in alternatives:
            moments = config.moments_for_atoms(atoms)
            if any(np.allclose(moments, existing, atol=1e-9) for existing in selected_moments):
                continue
            selected.append(
                (config, f"{candidate.candidate_id}-alternative-{config.fingerprint()[:12]}")
            )
            selected_moments.append(moments)
            labeled_alternatives += 1

        labeled_dlm = 0
        if cfg.dlm_patterns and magnetic_site_count >= 2:
            magnitudes = {s: start.moment_muB for s, start in cfg.survey.elements.items()}
            for config in gen.seeded_collinear_alternatives(
                atoms,
                candidate.candidate_id,
                magnitudes,
                n=cfg.dlm_patterns,
                seed=stream_seed(cfg.survey.seed, "dlm", candidate.candidate_id),
            ):
                moments = config.moments_for_atoms(atoms)
                if any(np.allclose(moments, existing, atol=1e-9) for existing in selected_moments):
                    continue  # e.g. the AFM order of a small cell
                config = _with_polarization(config, cfg.survey)
                selected.append(
                    (config, f"{candidate.candidate_id}-dlm-{config.fingerprint()[:12]}")
                )
                selected_moments.append(moments)
                labeled_dlm += 1
            if labeled_dlm < cfg.dlm_patterns:
                log.info(
                    "candidate %s: %d of %d DLM patterns are distinct from its other states",
                    candidate.candidate_id,
                    labeled_dlm,
                    cfg.dlm_patterns,
                )

        starts: list[tuple[MagneticConfiguration, str, str]] = []
        for config, expanded_id in selected:
            starts.append((config, expanded_id, expanded_id))
            magnetization = cfg.second_start_qe_magnetization
            if magnetization is None or not config.spin_polarized:
                continue
            twin = _second_start(config, magnetization)
            if twin.qe_starting_magnetization != config.qe_starting_magnetization:
                starts.append((twin, expanded_id + _SECOND_START_SUFFIX, expanded_id))

        for config, expanded_id, start_group in starts:
            state_atoms = atoms.copy()
            moments = (
                config.moments_for_atoms(state_atoms)
                if config.spin_polarized
                else np.zeros(len(state_atoms))
            )
            state_atoms.arrays.pop("initial_magmoms", None)  # e.g. (N, 3) seed moments
            state_atoms.set_initial_magnetic_moments(moments)
            expanded.append(
                dataclasses.replace(
                    candidate,
                    candidate_id=expanded_id,
                    atoms=state_atoms,
                    magnetic_config=config,
                    metadata={
                        **candidate.metadata,
                        "magnetic_state": config.mode,
                        "magnetic_parent_candidate_id": candidate.candidate_id,
                        "magnetic_states_unavailable": missing,
                        "magnetic_alternative_state_limit": enumeration_limit,
                        "magnetic_alternative_states_labeled": labeled_alternatives,
                        "magnetic_enumeration_complete": enumeration_complete,
                        "magnetic_dlm": config.generation_method
                        in ("seeded_random_collinear", "md_dlm_spin_flip"),
                        "magnetic_md_dlm_pattern": config.generation_method == "md_dlm_spin_flip",
                        _START_GROUP: start_group,
                        "magnetic_start_qe_magnetization": (
                            max(abs(p) for p in config.qe_starting_magnetization)
                            if config.spin_polarized and config.qe_starting_magnetization
                            else None
                        ),
                        "magnetic_dlm_patterns_requested": cfg.dlm_patterns,
                        "magnetic_dlm_patterns_labeled": labeled_dlm,
                    },
                )
            )
    return expanded


def keep_lower_energy_starts(frames: list, selected: list[Candidate]) -> list:
    """Keep, of each state run from two QE starts, the lower-energy converged frame.

    ``frames`` are labelled frames (``source_work_dir`` named by candidate id, ``energy_eV``).
    A state without a second start passes unchanged; if only one start converged, it is the
    label. The kept frame records the energy of every converged start
    (``magnetic_start_energies_eV``) and which one it is (``magnetic_start_kept``).
    """
    by_id = {c.candidate_id: c for c in selected}

    def group_of(frame) -> str | None:
        candidate = by_id.get(Path(frame.source_work_dir).name)
        group = None if candidate is None else candidate.metadata.get(_START_GROUP)
        return group if group is not None and group + _SECOND_START_SUFFIX in by_id else None

    members: dict[str, list] = {}
    for frame in frames:
        group = group_of(frame)
        if group is not None:
            members.setdefault(group, []).append(frame)
    best = {group: min(fs, key=lambda f: f.energy_eV) for group, fs in members.items()}
    kept = []
    for frame in frames:
        group = group_of(frame)
        if group is None:
            kept.append(frame)
        elif frame is best[group]:
            frame.atoms.info["magnetic_start_energies_eV"] = {
                Path(f.source_work_dir).name: float(f.energy_eV) for f in members[group]
            }
            frame.atoms.info["magnetic_start_kept"] = Path(frame.source_work_dir).name
            kept.append(frame)
    return kept


def fit_states_to_budget(expanded: list[Candidate], remaining: int | None) -> list[Candidate]:
    """Keep whole geometries' state groups, in selection order, within ``remaining`` labels.

    The states of one geometry are labelled together or not at all. A geometry whose
    states do not fit is skipped (a later, smaller group may still fit); the result is empty
    when none fits. ``remaining=None`` means no DFT cap.
    """
    if remaining is None:
        return expanded
    groups: dict[str, list[Candidate]] = {}
    for candidate in expanded:
        groups.setdefault(candidate.metadata["magnetic_parent_candidate_id"], []).append(candidate)
    kept: list[Candidate] = []
    for parent, states in groups.items():
        if len(kept) + len(states) <= remaining:
            kept.extend(states)
        else:
            log.info(
                "geometry %s needs %d magnetic-state labels; %d of the DFT budget remain",
                parent,
                len(states),
                remaining - len(kept),
            )
    return kept


__all__ = ["expand_magnetic_states", "fit_states_to_budget", "keep_lower_energy_starts"]
