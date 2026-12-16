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

"""Shared execution of configured MD and NEB sampling strategies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from matsim_agents.backends.mlip.config import MLIPConfig
from matsim_agents.core.seeding import stream_seed
from matsim_agents.workflows.active_learning.candidates import Candidate
from matsim_agents.workflows.active_learning.config import (
    AcquisitionConfig,
    MDSamplingStrategy,
    NebSamplingConfig,
    NEBSamplingStrategy,
    SamplingStrategy,
)
from matsim_agents.workflows.active_learning.md_sampler import sample_md_candidates
from matsim_agents.workflows.active_learning.neb_sampler import (
    NebSamplingOutcome,
    NebSamplingTask,
)


def archive_candidates(candidates: Sequence[Candidate], root: Path, iteration: int) -> Path:
    """Export returned sampling candidates without overwriting any earlier export."""
    import json

    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    from matsim_agents.core.fileio import atomic_write_text
    from matsim_agents.core.hashing import sha256_file

    parent = root / "scientific-output" / f"iteration_{iteration:04d}"
    parent.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        destination = parent / f"sampling-{index:04d}"
        try:
            destination.mkdir()
            break
        except FileExistsError:
            index += 1
    frames, records = [], []
    for frame_index, candidate in enumerate(candidates):
        atoms = candidate.atoms.copy()
        atoms.calc = None
        atoms.info.update(
            candidate_id=candidate.candidate_id,
            workflow_iteration=iteration,
            sampling_method=candidate.sampling_method,
            label_source="mlip_prediction",
        )
        results = {}
        if candidate.predicted_energy_eV is not None:
            results["energy"] = candidate.predicted_energy_eV
        if candidate.predicted_forces_eV_per_A is not None:
            results["forces"] = candidate.predicted_forces_eV_per_A
        if candidate.predicted_stress_eV_per_A3 is not None:
            results["stress"] = candidate.predicted_stress_eV_per_A3
        if candidate.predicted_magmoms_muB is not None:
            results["magmoms"] = candidate.predicted_magmoms_muB
        if candidate.model_id is not None:
            atoms.info["model_id"] = candidate.model_id
        if results:
            atoms.calc = SinglePointCalculator(atoms, **results)
        frames.append(atoms)
        records.append(
            {
                "frame_index": frame_index,
                "candidate_id": candidate.candidate_id,
                "model_id": candidate.model_id,
                "seed_path": candidate.seed_path,
                "md_step": candidate.md_step,
                "sampling_run_id": candidate.sampling_run_id,
                "geometry_fingerprint": candidate.geometry_fingerprint,
                "properties": sorted(results),
                "provenance": candidate.provenance,
                "metadata": candidate.metadata,
            }
        )
    structure_path = destination / "structures.extxyz"
    if frames:
        write(structure_path, frames, format="extxyz")
    else:
        atomic_write_text(structure_path, "")
    manifest = {
        "schema": "matsim-sampling-output/1",
        "iteration": iteration,
        "structures": structure_path.name,
        "sha256": sha256_file(structure_path),
        "frame_count": len(frames),
        "label_source": "mlip_prediction",
        "units": {
            "positions": "angstrom",
            "energy": "eV",
            "forces": "eV/angstrom",
            "stress": "eV/angstrom^3 (ASE: positive tension)",
            "magmoms": "muB",
        },
        "frames": records,
    }
    atomic_write_text(destination / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return destination


@dataclass(frozen=True)
class SampledNebPathway:
    strategy_index: int
    parameters: NebSamplingConfig
    directory: Path
    outcome: NebSamplingOutcome


@dataclass(frozen=True)
class SamplingBatch:
    candidates: list[Candidate]
    neb_pathways: list[SampledNebPathway]
    scientific_output_manifest: Path | None = None


def sample_strategies(
    strategies: Sequence[SamplingStrategy],
    primary_calculator,
    out_dir: str | Path,
    *,
    random_seed: int,
    iteration: int,
    seed_paths_by_strategy: Mapping[int, list] | None,
    mlip_config: MLIPConfig,
    acquisition: AcquisitionConfig | None,
    ensemble_calculators=(),
    md_pool_factory: Callable | None = None,
    md_sampler: Callable | None = None,
) -> SamplingBatch:
    """Run methods through their existing samplers and return the shared candidates."""
    root = Path(out_dir)
    md_strategy_count = sum(isinstance(strategy, MDSamplingStrategy) for strategy in strategies)
    neb_strategy_count = sum(isinstance(strategy, NEBSamplingStrategy) for strategy in strategies)
    candidates_by_strategy: dict[int, list[Candidate]] = {}
    pathways_by_strategy: dict[int, SampledNebPathway] = {}
    neb_requests: list[tuple[int, NebSamplingConfig, Path]] = []
    enable_dropout = acquisition is not None and acquisition.strategy in {
        "mc_dropout",
        "ensemble_then_dropout",
    }
    uncertainty_mode = None
    if acquisition is not None:
        if acquisition.strategy in {"ensemble", "ensemble_then_dropout"}:
            uncertainty_mode = "ensemble"
        elif acquisition.strategy == "mc_dropout":
            uncertainty_mode = "mc_dropout"

    pool_context = nullcontext(None) if md_pool_factory is None else md_pool_factory()
    with pool_context as pool:
        for strategy_index, strategy in enumerate(strategies):
            if isinstance(strategy, MDSamplingStrategy):
                md_dir = root / "md"
                if md_strategy_count > 1:
                    md_dir /= f"strategy-{strategy_index:03d}"
                md_candidates = (md_sampler or sample_md_candidates)(
                    strategy.parameters,
                    primary_calculator,
                    md_dir,
                    seed_paths=(
                        None
                        if seed_paths_by_strategy is None
                        else seed_paths_by_strategy.get(strategy_index)
                    ),
                    random_seed=stream_seed(random_seed, "md", iteration, strategy_index),
                    mlip_pool=pool,
                    mlip_cfg=mlip_config,
                    enable_mc_dropout=enable_dropout,
                )
                if md_strategy_count > 1:
                    prefix = f"strategy-{strategy_index:03d}"
                    for candidate in md_candidates:
                        candidate.candidate_id = f"{prefix}_{candidate.candidate_id}"
                        if candidate.sampling_run_id is not None:
                            candidate.sampling_run_id = f"{prefix}/{candidate.sampling_run_id}"
                        candidate.atoms.info.update(
                            candidate_id=candidate.candidate_id,
                            sampling_method=candidate.sampling_method,
                            sampling_strategy_index=strategy_index,
                        )
                        if candidate.sampling_run_id is not None:
                            candidate.atoms.info["sampling_run_id"] = candidate.sampling_run_id
                for candidate in md_candidates:
                    candidate.provenance["sampling_strategy_index"] = strategy_index
                candidates_by_strategy[strategy_index] = md_candidates
            elif isinstance(strategy, NEBSamplingStrategy):
                neb_dir = root / "neb"
                if neb_strategy_count > 1:
                    neb_dir /= f"strategy-{strategy_index:03d}"
                neb_requests.append((strategy_index, strategy.parameters, neb_dir))
            else:
                raise TypeError(f"unsupported sampling strategy {type(strategy).__name__}")

        if len(neb_requests) > 1 and pool is not None and getattr(pool, "uses_workers", False):
            from matsim_agents.workflows.active_learning.neb_sampler import (
                sample_neb_candidates_parallel,
            )

            tasks = [
                NebSamplingTask(
                    config_json=parameters.model_dump_json(),
                    mlip_config_json=mlip_config.model_dump_json(),
                    out_dir=str(directory),
                    transition_label=(
                        parameters.transition_id
                        or (
                            parameters.transition.transition_id
                            if parameters.transition is not None
                            else f"{parameters.initial_path.stem}-to-{parameters.final_path.stem}"
                        )
                    ),
                    iteration=iteration,
                    model_id=mlip_config.model_identifier(),
                    enable_mc_dropout=enable_dropout,
                    uncertainty_mode=uncertainty_mode,
                    dropout_passes=0 if acquisition is None else acquisition.mc_dropout_passes,
                    dropout_probability=0.1 if acquisition is None else acquisition.mc_dropout_p,
                    uncertainty_seed=stream_seed(
                        random_seed, "neb-pathway-uq", iteration, strategy_index
                    ),
                )
                for strategy_index, parameters, directory in neb_requests
            ]
            outcomes = sample_neb_candidates_parallel(tasks, pool)
            for (strategy_index, parameters, directory), outcome in zip(
                neb_requests, outcomes, strict=True
            ):
                pathways_by_strategy[strategy_index] = SampledNebPathway(
                    strategy_index=strategy_index,
                    parameters=parameters,
                    directory=directory,
                    outcome=outcome,
                )
                candidates_by_strategy[strategy_index] = outcome.candidates
        else:
            from matsim_agents.workflows.active_learning.neb_sampler import sample_neb_candidates

            for strategy_index, parameters, directory in neb_requests:
                outcome = sample_neb_candidates(
                    parameters,
                    primary_calculator,
                    directory,
                    iteration=iteration,
                    model_id=mlip_config.model_identifier(),
                    mlip_config=mlip_config,
                    uncertainty_calculators=ensemble_calculators,
                    uncertainty_mode=uncertainty_mode,
                    dropout_passes=0 if acquisition is None else acquisition.mc_dropout_passes,
                    dropout_probability=0.1 if acquisition is None else acquisition.mc_dropout_p,
                    uncertainty_seed=stream_seed(
                        random_seed, "neb-pathway-uq", iteration, strategy_index
                    ),
                )
                pathways_by_strategy[strategy_index] = SampledNebPathway(
                    strategy_index=strategy_index,
                    parameters=parameters,
                    directory=directory,
                    outcome=outcome,
                )
                candidates_by_strategy[strategy_index] = outcome.candidates

    candidates = [
        candidate
        for strategy_index in range(len(strategies))
        for candidate in candidates_by_strategy.get(strategy_index, [])
    ]
    pathways = [
        pathways_by_strategy[strategy_index] for strategy_index in sorted(pathways_by_strategy)
    ]
    archive_root = root.parent if root.name == f"iteration_{iteration:04d}" else root
    archive = archive_candidates(candidates, archive_root, iteration)
    return SamplingBatch(
        candidates=candidates,
        neb_pathways=pathways,
        scientific_output_manifest=archive / "manifest.json",
    )


__all__ = ["SampledNebPathway", "SamplingBatch", "sample_strategies"]
