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

"""Backend-agnostic concurrent DFT dispatcher inside Slurm or PBS allocations.

Dispatches single-point jobs through any :class:`DFTBackend`. Each backend is
responsible for: (a) preparing its own work_dir contents, (b) launching its own
``srun`` step via its wrapper script, (c) parsing its outputs back into a
:class:`DFTResult`. This module only owns concurrency, timeouts, and exception
capture.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path

from matsim_agents.backends.dft.base import (
    DFTBackend,
    DFTJobSpec,
    DFTResult,
)
from matsim_agents.execution.placement import PoolPlacement, ProcessLaunch


def _failed(backend: DFTBackend, spec: DFTJobSpec, notes: str) -> DFTResult:
    return DFTResult(
        backend=backend.name,
        work_dir=spec.work_dir,
        return_code=-1,
        converged=False,
        energy_eV=None,
        forces_eV_per_A=None,
        stress_eV_per_A3=None,
        n_atoms=len(spec.atoms),
        wall_time_sec=None,
        final_atoms=None,
        magmoms_muB=None,
        notes=notes,
    )


def _run_sized(
    specs: list[DFTJobSpec],
    backend: DFTBackend,
    pool: PoolPlacement,
    on_complete: Callable[[DFTJobSpec, DFTResult], None] | None,
) -> list[DFTResult]:
    """Size each job from its k-points (``pool.qe_layout``) and run it on that many nodes.

    Jobs lease whole nodes of the pool, so several can run side by side while their node
    counts fit; a queued job starts as soon as its nodes are free, in submission order with
    smaller jobs filling nodes a larger one cannot use yet. A job that cannot be laid out
    within ``max_nodes`` (or whose input cannot be prepared) fails with the reason.
    """
    from matsim_agents.execution.node_leases import NodeLeases
    from matsim_agents.execution.qe_layout import LayoutError, choose

    spec_layout = pool.qe_layout
    geometry = pool.geometry
    if spec_layout is None or geometry is None:
        raise ValueError(f"pool {pool.name!r} has no qe_layout")
    if not hasattr(backend, "kpoints_for"):
        raise ValueError(f"a size-aware DFT layout needs a QE backend, not {backend.name!r}")
    hosts = pool.hosts
    if spec_layout.max_nodes > len(hosts):
        raise ValueError(
            f"pool {pool.name!r} qe_layout.max_nodes={spec_layout.max_nodes} exceeds its "
            f"{len(hosts)} node(s)"
        )
    device_memory = spec_layout.device_memory_gb or geometry.device_memory_gb
    if device_memory is None:
        raise ValueError("qe_layout needs device_memory_gb (set it or use a preset that has it)")
    devices_per_node = len(pool.launches[0].devices)
    leases = NodeLeases(hosts)
    callback_lock = threading.Lock()

    def finish(spec: DFTJobSpec, result: DFTResult) -> DFTResult:
        if on_complete is not None:
            with callback_lock:
                on_complete(spec, result)
        return result

    def run(spec: DFTJobSpec, taken: tuple[str, ...]) -> DFTResult:
        try:
            spec.launch = pool.launch_on(taken, spec.layout.ranks_per_node)
            result = backend.run_one(spec)
        except Exception as exc:  # noqa: BLE001
            result = _failed(backend, spec, f"Python-level exception: {exc!r}")
        finally:
            leases.give_back(taken)
        return finish(spec, result)

    results: list[DFTResult] = []
    queued: list[DFTJobSpec] = []
    for spec in specs:
        try:
            count = backend.kpoints_for(spec)  # type: ignore[attr-defined]
            spec.layout = choose(
                count,
                n_atoms=len(spec.atoms),
                spec=spec_layout,
                devices_per_node=devices_per_node,
                device_memory_gb=device_memory,
            )
        except (LayoutError, ValueError) as exc:
            results.append(finish(spec, _failed(backend, spec, f"no size-aware layout: {exc}")))
        except Exception as exc:  # noqa: BLE001
            results.append(finish(spec, _failed(backend, spec, f"Python-level exception: {exc!r}")))
        else:
            queued.append(spec)

    limit = max(1, min(len(hosts), pool.max_concurrent or len(hosts)))
    with ThreadPoolExecutor(max_workers=limit) as executor:
        running: set = set()
        while queued or running:
            for spec in list(queued):
                if len(running) >= limit:
                    break
                taken = leases.try_take(spec.layout.nodes)
                if taken is not None:
                    queued.remove(spec)
                    running.add(executor.submit(run, spec, taken))
            done, running = wait(running, return_when=FIRST_COMPLETED)
            results.extend(future.result() for future in done)
    return results


def run_dft_batch(
    specs: Iterable[DFTJobSpec],
    backend: DFTBackend,
    pool: PoolPlacement,
    on_complete: Callable[[DFTJobSpec, DFTResult], None] | None = None,
) -> list[DFTResult]:
    """Run DFT jobs concurrently on the disjoint job groups of the ``dft`` pool.

    ``on_complete(spec, result)`` runs as soon as each job finishes, serialized
    across partitions, so callers can checkpoint finished work. With a
    ``qe_layout`` on the pool, each job gets the nodes and pools its k-points need.
    """
    specs_list = list(specs)
    if not specs_list:
        return []
    if not pool.launches:
        raise ValueError(f"pool {pool.name!r} has no DFT launches")

    for s in specs_list:
        Path(s.work_dir).mkdir(parents=True, exist_ok=True)

    if pool.qe_layout is not None:
        return _run_sized(specs_list, backend, pool, on_complete)

    groups = pool.launches
    nworkers = max(1, min(pool.max_concurrent or len(groups), len(groups), len(specs_list)))

    queues = [specs_list[index::nworkers] for index in range(nworkers)]
    callback_lock = threading.Lock()

    def run_partition(
        launch: ProcessLaunch, queue: list[DFTJobSpec]
    ) -> list[tuple[DFTJobSpec, DFTResult]]:
        completed: list[tuple[DFTJobSpec, DFTResult]] = []
        # A partition processes its queue serially, so a node group can never
        # be reused while its previous scheduler step is still running.
        for spec in queue:
            spec.launch = launch
            try:
                result = backend.run_one(spec)
            except Exception as exc:  # noqa: BLE001
                result = _failed(backend, spec, f"Python-level exception: {exc!r}")
            completed.append((spec, result))
            if on_complete is not None:
                with callback_lock:
                    on_complete(spec, result)
        return completed

    results: list[DFTResult] = []
    with ThreadPoolExecutor(max_workers=nworkers) as pool:
        futures = [
            pool.submit(run_partition, groups[index], queue) for index, queue in enumerate(queues)
        ]
        for future in as_completed(futures):
            results.extend(result for _, result in future.result())

    return results
