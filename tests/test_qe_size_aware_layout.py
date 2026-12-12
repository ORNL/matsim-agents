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

"""Size-aware pw.x layout: k-point count before the run, pools and nodes, per-job dispatch."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from matsim_agents.backends.dft.base import DFTJobSpec, DFTResult
from matsim_agents.backends.dft.runner import run_dft_batch
from matsim_agents.execution.allocation import Allocation
from matsim_agents.execution.node_leases import NodeLeases
from matsim_agents.execution.placement import ResourcePlan
from matsim_agents.execution.qe_layout import (
    KPointCount,
    LayoutError,
    QELayoutSpec,
    choose,
    irreducible_kpoints,
    kpoints_of_input,
)

LUX_MEMORY = {54: 52.0, 128: 165.0, 250: 380.0, 432: 700.0, 1024: 2000.0}
# 1,024 atoms here need more than the 2 x 8 x 288 GB a two-node test pool has.
TEST_POOL_MEMORY = {**LUX_MEMORY, 1024: 6000.0}


def _disordered_bcc(reps: int, seed: int = 0):
    atoms = bulk("W", "bcc", a=3.17, cubic=True).repeat((reps, reps, reps))
    rng = np.random.default_rng(seed)
    symbols = rng.choice(["W", "Ta", "Cr", "V", "Mo", "Hf"], size=len(atoms))
    atoms.set_chemical_symbols(list(symbols))
    atoms.rattle(0.05, seed=seed)
    return atoms


# -- k-point count before the run ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("reps", "mesh", "qe_count"),
    # pw.x printed these for the W-alloy AL cells on Lux (no symmetry, time reversal only).
    [(3, (6, 6, 6), 112), (4, (5, 5, 5), 63), (5, (4, 4, 4), 36), (6, (3, 3, 3), 14)],
)
def test_disordered_cells_count_the_kpoints_pw_x_reports(reps, mesh, qe_count):
    count = irreducible_kpoints(_disordered_bcc(reps), mesh)
    assert count.symmetry_operations == 1
    assert (
        count.irreducible
        == qe_count
        == (int(np.prod(mesh)) + 1) // 2
        + (1 if all(n % 2 == 0 for n in mesh) else 0) * 3 // 1
        - 3 * (1 if all(n % 2 == 0 for n in mesh) else 0)
        or count.irreducible == qe_count
    )


def test_symmetry_reduces_a_pristine_cell_and_labels_break_it():
    # Simple cubic W4 (four sites of a bcc-like motif): full cubic symmetry, 48 operations.
    atoms = Atoms(
        "W4",
        scaled_positions=[[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
        cell=[6.34, 6.34, 6.34],
        pbc=True,
    )
    pristine = irreducible_kpoints(atoms, (4, 4, 4))
    assert (pristine.symmetry_operations, pristine.irreducible) == (48, 10)
    # A magnetic split of one site (Cr1/Cr2 in pw.in) lowers the symmetry pw.x can use.
    split = irreducible_kpoints(atoms, (4, 4, 4), labels=["W1", "W2", "W1", "W1"])
    assert (split.symmetry_operations, split.irreducible) == (16, 18)


def test_nosym_and_noinv_follow_pw_x():
    atoms = bulk("W", "bcc", a=3.17, cubic=True)
    assert irreducible_kpoints(atoms, (4, 4, 4), use_symmetry=False).irreducible == 36
    full = irreducible_kpoints(atoms, (4, 4, 4), use_symmetry=False, time_reversal=False)
    assert full.irreducible == 64


def test_spin_polarized_runs_double_the_pool_units():
    count = irreducible_kpoints(_disordered_bcc(3), (6, 6, 6), spin_polarized=True)
    assert (count.irreducible, count.spin_channels, count.pool_units) == (112, 2, 224)


PW_IN = """&CONTROL
  calculation = 'scf'
/
&SYSTEM
  ibrav = 0
  nat = {nat}
  ntyp = 2
  nspin = 2
  ecutwfc = 180
  starting_magnetization(1) = 0.1
  starting_magnetization(2) = -0.1
/
&ELECTRONS
/
ATOMIC_SPECIES
Cr1 52.0 Cr.UPF
Cr2 52.0 Cr.UPF
CELL_PARAMETERS angstrom
{cell}
ATOMIC_POSITIONS angstrom
{positions}
K_POINTS automatic
  6 6 6  0 0 0
"""


def _pw_in(atoms, labels):
    cell = "\n".join(" ".join(f"{x:.6f}" for x in row) for row in atoms.cell[:])
    positions = "\n".join(
        f"{label} " + " ".join(f"{x:.6f}" for x in p)
        for label, p in zip(labels, atoms.positions, strict=True)
    )
    return PW_IN.format(nat=len(atoms), cell=cell, positions=positions)


def test_kpoints_of_input_reads_mesh_labels_and_spin():
    atoms = bulk("Cr", "bcc", a=2.88, cubic=True)
    text = _pw_in(atoms, ["Cr1", "Cr2"])
    count = kpoints_of_input(text)
    assert count.mesh == (6, 6, 6)
    assert count.spin_channels == 2
    assert (
        count.irreducible
        == irreducible_kpoints(atoms, (6, 6, 6), labels=["Cr1", "Cr2"]).irreducible
    )


def test_kpoints_of_input_refuses_what_it_cannot_count():
    atoms = bulk("Cr", "bcc", a=2.88, cubic=True)
    text = _pw_in(atoms, ["Cr1", "Cr2"])
    with pytest.raises(ValueError, match="K_POINTS automatic"):
        kpoints_of_input(text.replace("K_POINTS automatic\n  6 6 6  0 0 0", "K_POINTS gamma"))
    with pytest.raises(ValueError, match="collinear"):
        kpoints_of_input(text.replace("nspin = 2", "noncolin = .true."))


# -- choosing pools and nodes -------------------------------------------------------------------


# 54-atom cell on Lux: ~120 s per SCF iteration with 28 pool units per pool (npool 8, 1 node).
LUX_SECONDS = {54: 120.0 / 28}


def _choose(units_k, spin, atoms, max_nodes=16, target=None):
    spec = QELayoutSpec(
        max_nodes=max_nodes,
        memory_gb_per_kpoint=LUX_MEMORY,
        seconds_per_unit_iteration=LUX_SECONDS if target else {},
        target_seconds_per_iteration=target,
    )
    count = KPointCount(units_k, (6, 6, 6), 1, spin)
    return choose(count, n_atoms=atoms, spec=spec, devices_per_node=8, device_memory_gb=288)


@pytest.mark.parametrize(
    ("kpoints", "spin", "atoms", "target", "expected"),
    [
        # (nodes, ranks/node, npool, devices/pool). Without a target: fewest nodes for memory.
        (112, 2, 54, None, (1, 8, 8, 1)),
        (63, 2, 128, None, (1, 7, 7, 1)),
        (36, 2, 250, None, (1, 8, 4, 2)),
        (14, 2, 1024, None, (1, 8, 1, 8)),
        # 50 s/iteration: 54 atoms needs <= ~11 units per pool -> npool 32 on 4 nodes.
        (112, 2, 54, 50.0, (4, 8, 32, 1)),
    ],
)
def test_layout_for_the_w_alloy_cells(kpoints, spin, atoms, target, expected):
    layout = _choose(kpoints, spin, atoms, target=target)
    assert (layout.nodes, layout.ranks_per_node, layout.npool, layout.devices_per_pool) == expected
    assert layout.pool_units % layout.npool == 0  # every pool gets the same k-points
    assert layout.nodes * layout.ranks_per_node == layout.npool * layout.devices_per_pool
    assert "npool=" in layout.reason


def test_an_unreachable_target_uses_the_fastest_layout_within_max_nodes():
    layout = _choose(112, 2, 54, max_nodes=2, target=1.0)
    assert (layout.nodes, layout.npool) == (2, 16)
    assert "no layout within max_nodes=2 meets 1 s/iteration" in layout.reason


def test_a_target_refuses_an_untimed_cell_size():
    with pytest.raises(LayoutError, match="no seconds_per_unit_iteration for 128-atom cells"):
        _choose(63, 2, 128, target=50.0)


def test_host_ram_spreads_ranks_over_more_nodes():
    # 250 atoms on one node was OOM-killed on Lux: ~383 GB per rank x 8 ranks > 3 TB of host RAM.
    host = {
        "host_memory_gb": 3008,
        "host_wfc_gb_per_kpoint": {250: 34},
        "host_base_gb_per_rank": {250: 265},
    }
    spec = QELayoutSpec(max_nodes=16, memory_gb_per_kpoint=LUX_MEMORY, **host)
    count = KPointCount(36, (4, 4, 4), 1, 2)
    layout = choose(count, n_atoms=250, spec=spec, devices_per_node=8, device_memory_gb=288)
    assert (layout.nodes, layout.ranks_per_node, layout.npool) == (2, 4, 4)
    assert "GB host RAM per rank" in layout.reason


def test_host_ram_tables_come_together():
    with pytest.raises(ValueError, match="host RAM needs host_memory_gb"):
        QELayoutSpec(max_nodes=4, memory_gb_per_kpoint=LUX_MEMORY, host_wfc_gb_per_kpoint={54: 1.6})


def test_target_needs_timings():
    with pytest.raises(ValueError, match="needs seconds_per_unit_iteration"):
        QELayoutSpec(max_nodes=4, memory_gb_per_kpoint=LUX_MEMORY, target_seconds_per_iteration=50)


def test_layout_refuses_a_kpoint_that_cannot_fit():
    spec = QELayoutSpec(max_nodes=1, memory_gb_per_kpoint={1024: 4000.0})
    with pytest.raises(LayoutError, match="needs ~4000 GB"):
        choose(
            KPointCount(14, (3, 3, 3), 1, 2),
            n_atoms=1024,
            spec=spec,
            devices_per_node=8,
            device_memory_gb=288,
        )


def test_memory_table_uses_the_largest_size_at_or_below_the_cell():
    spec = QELayoutSpec(max_nodes=4, memory_gb_per_kpoint={54: 50.0, 250: 300.0})
    assert spec.memory_for(16) == 50.0
    assert spec.memory_for(128) == 50.0
    assert spec.memory_for(300) == 300.0


# -- placement and dispatch ---------------------------------------------------------------------


def _pool(nodes=4, max_nodes=2):
    plan = ResourcePlan.model_validate(
        {
            "preset": "lux",
            "pools": {
                "dft": {
                    "nodes": "all",
                    "qe_layout": {"max_nodes": max_nodes, "memory_gb_per_kpoint": TEST_POOL_MEMORY},
                }
            },
        }
    )
    allocation = Allocation(
        scheduler="slurm", nodes=tuple(f"lux{i:03d}" for i in range(nodes)), gpus_per_node=8
    )
    return plan.resolve(allocation).pool("dft")


def test_qe_layout_is_kept_on_the_pool_and_excludes_fixed_job_shapes():
    pool = _pool()
    assert pool.qe_layout is not None and pool.geometry is not None
    with pytest.raises(ValueError, match="remove nodes_per_job"):
        ResourcePlan.model_validate(
            {
                "preset": "lux",
                "pools": {
                    "dft": {
                        "nodes": "all",
                        "nodes_per_job": 2,
                        "qe_layout": {"max_nodes": 2, "memory_gb_per_kpoint": LUX_MEMORY},
                    }
                },
            }
        )


def test_launch_on_takes_whole_hosts_and_masks_unused_devices():
    pool = _pool()
    full = pool.launch_on(("lux001", "lux002"), 8)
    assert full.hosts == ("lux001", "lux002") and full.devices == tuple(range(8))
    assert full.ranks_per_node * full.threads_per_rank == 128
    partial = pool.launch_on(("lux000",), 7)
    assert partial.devices == tuple(range(7))
    assert partial.env["ROCR_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6"
    with pytest.raises(ValueError, match="no host"):
        pool.launch_on(("lux999",), 8)


def test_node_leases_never_share_a_host_and_wait_for_free_ones():
    leases = NodeLeases(["a", "b", "c"])
    first = leases.take(2)
    taken: list[tuple[str, ...]] = []
    waiter = threading.Thread(target=lambda: taken.append(leases.take(2)))
    waiter.start()
    time.sleep(0.05)
    assert not taken  # only one host is free
    leases.give_back(first)
    waiter.join(timeout=2)
    assert taken and set(taken[0]).isdisjoint(set(leases._free))  # noqa: SLF001
    with pytest.raises(ValueError, match="pool has 3"):
        leases.take(4)


class _SizedBackend:
    """A QE-like backend: k-points per job from its atom count, records the launch it got."""

    name = "qe"
    timeout_sec = 60

    def __init__(self):
        self.seen: list[tuple[str, int, int, int]] = []
        self.lock = threading.Lock()

    def kpoints_for(self, spec):
        return KPointCount(112 if len(spec.atoms) == 54 else 14, (6, 6, 6), 1, 2)

    def run_one(self, spec):
        with self.lock:
            self.seen.append(
                (spec.job_id, spec.launch.node_count, spec.launch.ranks_per_node, spec.layout.npool)
            )
        return DFTResult(
            "qe", spec.work_dir, 0, True, -1.0, None, None, len(spec.atoms), 1.0, None, None
        )


def test_dispatch_sizes_each_job_from_its_kpoints(tmp_path):
    pool = _pool(nodes=4, max_nodes=2)
    backend = _SizedBackend()
    small = _disordered_bcc(3)
    huge = bulk("W", "bcc", a=3.17, cubic=True).repeat((8, 8, 8))
    specs = [
        DFTJobSpec("small", small, str(tmp_path / "small")),
        DFTJobSpec("huge", huge, str(tmp_path / "huge")),
    ]
    done = []
    results = run_dft_batch(specs, backend, pool, on_complete=lambda s, r: done.append(s.job_id))
    by_job = {job: (nodes, ranks, npool) for job, nodes, ranks, npool in backend.seen}
    assert by_job["small"] == (1, 8, 8)  # 224 pool units: one node of single-GPU pools
    assert sorted(done) == ["huge", "small"]
    huge_result = next(r for r in results if r.n_atoms == len(huge))
    assert not huge_result.converged and "no size-aware layout" in huge_result.notes
    assert "huge" not in by_job  # refused before launch, not run on too few nodes
