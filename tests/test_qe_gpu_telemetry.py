from deployments.common.qe_gpu_telemetry import has_gpu_activity, telemetry_command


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
