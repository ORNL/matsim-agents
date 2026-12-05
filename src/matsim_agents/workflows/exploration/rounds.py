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

"""One checkpointed execution path for single- and multi-round exploration.

An uncommitted attempt can run again after interruption. Committed attempts,
including backend failures and nonconvergence, are never retried implicitly.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from matsim_agents.backends.mlip.relaxation import CalculatorCache, relax_with_mlip
from matsim_agents.core.seeding import stream_seed
from matsim_agents.execution.locking import LockTimeoutError, exclusive_lock
from matsim_agents.execution.run_directory import ScientificRunDirectory
from matsim_agents.science.structures.screening import select_diverse_candidates
from matsim_agents.science.structures.seed_structures import generate_seed_action
from matsim_agents.workflows.exploration.checkpoint import (
    Attempt,
    Round,
    RoundState,
    _remember,
    _selection_references,
    _state,
    create_run,
    validate_resume,
)
from matsim_agents.workflows.exploration.config import ExplorationConfig
from matsim_agents.workflows.exploration.reporting import (
    ExplorationSummary,
    _write_ranking,
    summarize_rounds,
    write_exploration_report,
)

log = logging.getLogger(__name__)


@contextmanager
def _exploration_lock(run: ScientificRunDirectory) -> Iterator[None]:
    try:
        with exclusive_lock(run.path / ".exploration.lock", timeout=0):
            yield
    except LockTimeoutError as exc:
        raise ValueError("This exploration is already running in another process") from exc


def run_rounds(
    cfg: ExplorationConfig | None,
    *,
    run_directory: str | Path | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ExplorationSummary:
    """Run/resume bounded rounds. One lock covers generation, attempts, and ranking."""
    if run_directory is None:
        if cfg is None:
            raise ValueError("A configuration is required for a new run")
        run = create_run(cfg)
    else:
        run = ScientificRunDirectory.open(run_directory)

    with _exploration_lock(run):
        state = _state(run)
        cfg = state.config
        if on_progress is not None:
            on_progress(f"Run directory: {run.path}")
        validate_resume(run, state)
        if state.complete:
            return summarize_rounds(run)
        state.error = None
        run.write_json("rounds-state.json", state)
        cache = CalculatorCache(capacity=1)
        previous_loads = state.calculator_loads
        try:
            for index in range(cfg.iterations):
                folder = run.path / f"round-{index + 1:04d}"
                if index == len(state.rounds):
                    state.rounds.append(_generate_round(state, index, folder))
                    run.write_json("rounds-state.json", state)
                round_ = state.rounds[index]
                if round_.complete:
                    continue
                _execute_round(run, state, index, cache, previous_loads, on_progress)
                round_.complete = True
                run.write_json("rounds-state.json", state)
                run.append_event("round_finished", {"round": index + 1})
                _write_ranking(run, state)
            _write_ranking(run, state)
            _remember(state, [str(run.path / "cumulative-ranking.json")])
            state.complete = True
        except BaseException as exc:
            # Only publish the last atomically committed work, not partial
            # hashes/results left in memory by an interrupted checkpoint.
            state = _state(run)
            state.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            original_error = sys.exc_info()[1]
            try:
                state.calculator_loads = previous_loads + cache.loads
                run.write_json("rounds-state.json", state)
                summary = summarize_rounds(run)
                run.write_json("exploration-summary.json", summary)
                write_exploration_report(run, summary)
            except OSError as persistence_error:
                if original_error is None:
                    raise
                original_error.add_note(
                    f"Could not persist final evidence/report: {persistence_error}"
                )
                log.exception(
                    "Could not persist final exploration evidence; preserving original failure"
                )
        return summarize_rounds(run)


def round_seed(seed: int, index: int) -> int:
    """Generator seed of round *index*: the configured seed, then the round's own stream.

    Deriving later rounds as ``seed + index`` would make a run started at
    ``seed + 1`` replay this run's second round.
    """
    return seed if index == 0 else stream_seed(seed, "round", index)


def _generate_round(state: RoundState, index: int, folder: Path) -> Round:
    cfg = state.config
    action = cfg.generation_action().model_copy(
        update={
            "action_id": f"round-{index + 1:04d}",
            "random_seed": round_seed(cfg.generation.random_seed, index),
        }
    )
    candidates = [
        candidate.model_copy(
            update={"structure_path": str(Path(candidate.structure_path).resolve())}
        )
        for candidate in generate_seed_action(action, str(folder / "seeds"))
    ]
    _remember(state, [candidate.structure_path for candidate in candidates])
    selection = (
        select_diverse_candidates(
            [candidate.structure_path for candidate in candidates],
            _selection_references(state.rounds, cfg.relaxation.fmax),
            formula=cfg.formula,
            budget=cfg.max_relaxations,
        )
        if cfg.selection == "diverse"
        else None
    )
    return Round(candidates=candidates, selection=selection)


def _execute_round(
    run: ScientificRunDirectory,
    state: RoundState,
    index: int,
    cache: CalculatorCache,
    previous_loads: int,
    on_progress: Callable[[str], None] | None,
) -> None:
    cfg = state.config
    round_ = state.rounds[index]
    folder = run.path / f"round-{index + 1:04d}"
    selected = (
        round_.selection.selected
        if round_.selection is not None
        else list(range(min(cfg.max_relaxations, len(round_.candidates))))
    )
    if on_progress is not None:
        on_progress(
            f"Round {index + 1}/{cfg.iterations}: "
            f"{len(round_.attempts)} attempts already checkpointed"
        )
        if round_.selection is not None:
            on_progress(
                f"Round {index + 1}: {len(selected)} selected; "
                f"{sum(d.disposition == 'duplicate' for d in round_.selection.decisions)} "
                "duplicates skipped"
            )
    for candidate_index in selected[len(round_.attempts) :]:
        candidate = round_.candidates[candidate_index]
        request = cfg.relaxation_request(
            candidate.structure_path, str(folder / f"attempt-{candidate_index:04d}")
        )
        try:
            result = relax_with_mlip(request, calculators=cache)
        except Exception as exc:
            log.exception("Round %s candidate %s failed", index + 1, candidate_index)
            attempt = Attempt(candidate=candidate_index, error=f"{type(exc).__name__}: {exc}")
        else:
            _remember(
                state,
                [result.optimized_structure_path, result.trajectory_path, result.log_csv_path],
            )
            attempt = Attempt(candidate=candidate_index, result=result)
        round_.attempts.append(attempt)
        state.calculator_loads = previous_loads + cache.loads
        run.write_json("rounds-state.json", state)
        if on_progress is not None:
            reason = attempt.result.termination_reason if attempt.result else attempt.error
            on_progress(f"Round {index + 1}, attempt {candidate_index + 1}: {reason}")
