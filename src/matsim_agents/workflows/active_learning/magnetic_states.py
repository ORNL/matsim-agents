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
from matsim_agents.science.magnetism.config import ZERO_TOLERANCE, MagneticConfiguration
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
    symbols = atoms.get_chemical_symbols()
    unsurveyed = sorted(
        {s for s, m in zip(symbols, moments, strict=True) if abs(m) > ZERO_TOLERANCE}
        - set(cfg.survey.elements)
    )
    if unsurveyed:
        raise ValueError(
            f"{candidate.candidate_id}: the DLM-MD frame carries moments on {unsurveyed}, "
            "which have no QE start; add them to magnetism.survey.elements"
        )
    ids = atoms.get_array("atom_id")
    by_id = {
        int(atom_id): float(m)
        for atom_id, m in zip(ids, moments, strict=True)
        if abs(m) > ZERO_TOLERANCE
    }
    if len(by_id) < 2:
        return None
    config = gen.custom_collinear(atoms, candidate.candidate_id, by_id)
    config = config.model_copy(update={"generation_method": "md_dlm_spin_flip"})
    return _with_polarization(config, cfg.survey)


def _start_key(config: MagneticConfiguration, atoms) -> tuple:
    """What QE is started from: no spin, or the per-site starting polarizations."""
    if not config.spin_polarized:
        return ("nonmagnetic",)
    if config.qe_starting_magnetization is None:
        values = config.moments_for_atoms(atoms)
    else:
        values = config.polarizations_for_atoms(atoms)
    return tuple(np.round(np.asarray(values, dtype=float), 9).tolist())


class _StartSet:
    """The labels of one geometry, one per distinct QE start.

    A state whose per-site starting polarizations (:func:`_start_key`) match an earlier one is
    not run again; its id joins that label's tags instead.
    """

    def __init__(self, atoms) -> None:
        self.atoms = atoms
        self.selected: list[tuple[MagneticConfiguration, str]] = []
        self.tags: list[list[str]] = []
        self._keys: list[tuple] = []

    def add(self, config: MagneticConfiguration, expanded_id: str, *, first: bool = False) -> bool:
        key = _start_key(config, self.atoms)
        if key in self._keys:
            self.tags[self._keys.index(key)].append(expanded_id)
            return False
        at = 0 if first else len(self.selected)
        self.selected.insert(at, (config, expanded_id))
        self.tags.insert(at, [expanded_id])
        self._keys.insert(at, key)
        return True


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

        states = _StartSet(atoms)
        add = states.add

        for mode in cfg.states:
            config = by_mode.get(mode)
            if config is not None:
                add(config, f"{candidate.candidate_id}-{mode}")
        labeled_alternatives = 0
        for config in alternatives:
            labeled_alternatives += add(
                config, f"{candidate.candidate_id}-alternative-{config.fingerprint()[:12]}"
            )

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
                config = _with_polarization(config, cfg.survey)
                # e.g. the AFM order of a small cell is not labelled twice
                labeled_dlm += add(
                    config, f"{candidate.candidate_id}-dlm-{config.fingerprint()[:12]}"
                )
            if labeled_dlm < cfg.dlm_patterns:
                log.info(
                    "candidate %s: %d of %d DLM patterns are distinct from its other states",
                    candidate.candidate_id,
                    labeled_dlm,
                    cfg.dlm_patterns,
                )
        md_dlm = _md_dlm_state(atoms, candidate, cfg)
        if md_dlm is not None:
            add(md_dlm, f"{candidate.candidate_id}-md-dlm", first=True)
        selected = states.selected
        tags_of = {
            expanded_id: t for (_, expanded_id), t in zip(selected, states.tags, strict=True)
        }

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
                        "magnetic_md_dlm_pattern": any(
                            t.endswith("-md-dlm") for t in tags_of[start_group]
                        ),
                        "magnetic_state_tags": tags_of[start_group],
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


def _usable(frame) -> bool:
    """A converged run is a usable label only with a finite energy, finite (N, 3) forces and,
    when it recorded moments, one finite moment per site."""
    n = len(frame.atoms)
    if frame.energy_eV is None or not np.isfinite(frame.energy_eV):
        return False
    forces = None if frame.forces_eV_per_A is None else np.asarray(frame.forces_eV_per_A, float)
    if forces is None or forces.shape != (n, 3) or not np.isfinite(forces).all():
        return False
    moments = getattr(frame, "magmoms_muB", None)
    if moments is not None:
        m = np.asarray(moments, dtype=float)
        if m.shape != (n,) or not np.isfinite(m).all():
            return False
    return True


def keep_lower_energy_starts(frames: list, selected: list[Candidate]) -> list:
    """Keep, of each state run from two QE starts, the lower-energy usable frame.

    ``frames`` are labelled frames (``source_work_dir`` named by candidate id). Only usable
    runs (:func:`_usable`: finite energy and forces, complete site moments) compete; if neither
    start is usable the first start's frame passes on to the dataset checks unchanged. A state
    without a second start passes unchanged. The kept frame records every finite converged
    energy (``magnetic_start_energies_eV``) and which start it is (``magnetic_start_kept``).
    """
    by_id = {c.candidate_id: c for c in selected}

    def name(frame) -> str:
        return Path(frame.source_work_dir).name

    def group_of(frame) -> str | None:
        candidate = by_id.get(name(frame))
        group = None if candidate is None else candidate.metadata.get(_START_GROUP)
        return group if group is not None and group + _SECOND_START_SUFFIX in by_id else None

    members: dict[str, list] = {}
    for frame in frames:
        group = group_of(frame)
        if group is not None:
            members.setdefault(group, []).append(frame)
    best = {}
    for group, fs in members.items():
        usable = [f for f in fs if _usable(f)]
        best[group] = (
            min(usable, key=lambda f: f.energy_eV)
            if usable
            else next((f for f in fs if name(f) == group), fs[0])
        )
    kept = []
    for frame in frames:
        group = group_of(frame)
        if group is None:
            kept.append(frame)
        elif frame is best[group]:
            frame.atoms.info["magnetic_start_energies_eV"] = {
                name(f): float(f.energy_eV)
                for f in members[group]
                if f.energy_eV is not None and np.isfinite(f.energy_eV)
            }
            frame.atoms.info["magnetic_start_kept"] = name(frame)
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
