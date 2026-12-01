"""Expand selected candidates into one DFT label per collinear magnetic state.

See :class:`~matsim_agents.workflows.active_learning.config.ALMagnetismConfig`. Each state
candidate carries its ``magnetic_config`` (written into the DFT input) and the same moments
as ``initial_magmoms``, so a magnetic surrogate evaluates it at the requested state.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np

from matsim_agents.science.magnetism.survey import survey_configurations
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.config import ALMagnetismConfig

log = logging.getLogger(__name__)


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
        by_mode = {
            config.mode: config
            for config in survey_configurations(
                atoms,
                candidate.candidate_id,
                cfg.survey,
                nn_cutoff_A=cfg.nn_cutoff_A,
                omit_impossible_antiferromagnetic=True,
            )
        }
        missing = [mode for mode in cfg.states if mode not in by_mode]
        if missing:
            log.info("candidate %s has no %s state", candidate.candidate_id, ", ".join(missing))
        for mode in cfg.states:
            config = by_mode.get(mode)
            if config is None:
                continue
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
                    candidate_id=f"{candidate.candidate_id}-{mode}",
                    atoms=state_atoms,
                    magnetic_config=config,
                    metadata={
                        **candidate.metadata,
                        "magnetic_state": mode,
                        "magnetic_parent_candidate_id": candidate.candidate_id,
                        "magnetic_states_unavailable": missing,
                    },
                )
            )
    return expanded


__all__ = ["expand_magnetic_states"]
