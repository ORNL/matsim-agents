from deployments.common.qe_gpu_telemetry import has_gpu_activity, telemetry_command


def test_frontier_activity_requires_nonzero_utilization_or_memory():
    idle = "GPU[0] : GPU use (%): 0\nGPU[0] : GPU Memory Allocated (VRAM%): 0\n"
    active = "GPU[0] : GPU use (%): 7\nGPU[0] : GPU Memory Allocated (VRAM%): 2\n"

    assert not has_gpu_activity("frontier", idle)
    assert has_gpu_activity("frontier", active)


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
