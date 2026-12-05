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

from deployments.common.qe_gpu_telemetry import has_gpu_activity, telemetry_command, validate


def test_frontier_activity_requires_nonzero_utilization_or_memory():
    idle = "GPU[0] : GPU use (%): 0\nGPU[0] : GPU Memory Allocated (VRAM%): 0\n"
    active = "GPU[0] : GPU use (%): 7\nGPU[0] : GPU Memory Allocated (VRAM%): 2\n"

    assert not has_gpu_activity("frontier", idle)
    assert has_gpu_activity("frontier", active)


def test_lux_samples_rocm_smi_and_requires_nonzero_activity(monkeypatch):
    monkeypatch.delenv("MATSIM_ASSIGNED_NODES", raising=False)
    monkeypatch.delenv("SLURM_JOB_NUM_NODES", raising=False)
    # Output format of rocm-smi on Lux (MI355X), which separates fields with tabs.
    idle = "GPU[0]\t\t: GPU use (%): 0\nGPU[0]\t\t: GPU Memory Allocated (VRAM%): 0\n"
    active = "GPU[0]\t\t: GPU use (%): 27\nGPU[0]\t\t: GPU Memory Allocated (VRAM%): 0\n"

    assert telemetry_command("lux")[0] == "rocm-smi"
    assert not has_gpu_activity("lux", idle)
    assert has_gpu_activity("lux", active)

    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    multi_node = telemetry_command("lux")
    assert multi_node[0] == "srun"
    assert "--mem=0" in multi_node
    assert "--mem=0" not in telemetry_command("frontier")


def test_perlmutter_activity_requires_nonzero_utilization_or_memory():
    idle = "2026/12/02 12:00:00, 0, 0, 0, 0\n"
    active = "2026/12/02 12:00:01, 0, 12, 4, 256\n"

    assert not has_gpu_activity("perlmutter", idle)
    assert has_gpu_activity("perlmutter", active)


def test_assigned_nodes_and_devices_scope_telemetry(monkeypatch):
    monkeypatch.setenv("MATSIM_ASSIGNED_NODES", "nid001,nid002")
    monkeypatch.setenv("MATSIM_DEVICE_MASK", "2,3")

    command = telemetry_command("frontier")

    assert command[:10] == [
        "srun",
        "--overlap",
        "--nodes",
        "2",
        "--ntasks",
        "2",
        "--ntasks-per-node=1",
        "--nodelist",
        "nid001,nid002",
        "--label",
    ]


def test_multi_node_telemetry_samples_one_task_per_node(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "4")

    command = telemetry_command("frontier")

    assert command[:8] == [
        "srun",
        "--overlap",
        "--nodes",
        "4",
        "--ntasks",
        "4",
        "--ntasks-per-node=1",
        "--label",
    ]
    assert command[8] == "rocm-smi"


def test_activity_on_gpus_that_qe_does_not_use_is_rejected(tmp_path, capsys):
    header = "scope=assigned_hosts=;device_mask=\nqe_gpus_per_node=1\n"
    busy = "GPU[0]\t\t: GPU use (%): 29\n"
    idle_other = "GPU[1]\t\t: GPU use (%): 0\n"

    # The job holds two GPUs on the node but QE runs on one: the busy GPU may not be QE's.
    shared = tmp_path / "shared.log"
    shared.write_text(header + "sample=t1\n" + busy + idle_other)
    assert validate("lux", shared) == 1
    assert "cannot be attributed" in capsys.readouterr().err

    own = tmp_path / "own.log"
    own.write_text(header + "sample=t1\n" + busy + "sample=t2\n" + busy)
    assert validate("lux", own) == 0

    # One GPU per node on two nodes is within the limit ("srun --label" prefixes the task).
    two_nodes = tmp_path / "two-nodes.log"
    two_nodes.write_text(header + "sample=t1\n0: " + busy + "1: GPU[0]\t\t: GPU use (%): 0\n")
    assert validate("lux", two_nodes) == 0

    # Without the launcher's declaration the previous behaviour is kept.
    undeclared = tmp_path / "undeclared.log"
    undeclared.write_text("scope=assigned_hosts=;device_mask=\nsample=t1\n" + busy + idle_other)
    assert validate("lux", undeclared) == 0
