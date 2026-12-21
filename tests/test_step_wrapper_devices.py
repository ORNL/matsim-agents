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

"""Slurm step wrappers keep the placement's exact GPUs (srun is stubbed)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRAPPERS = {
    "perlmutter-qe": ("deployments/perlmutter/launchers/_qe-step-perlmutter.sh", "CUDA"),
    "perlmutter-vasp": ("deployments/perlmutter/launchers/_vasp-step-perlmutter.sh", "CUDA"),
    "frontier-qe": ("deployments/frontier/launchers/_qe-step-frontier.sh", "ROCR"),
    "frontier-vasp": ("deployments/frontier/launchers/_vasp-step-frontier.sh", "ROCR"),
    "lux-qe": ("deployments/lux/launchers/_qe-step-lux.sh", "ROCR"),
}


def _run(tmp_path, script, mask, devices_per_node, node_devices="4"):
    """Run the srun-building tail of a wrapper with stub srun/module tooling."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    record = tmp_path / "srun.args"
    (bin_dir / "srun").write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > {record}\n')
    (bin_dir / "srun").chmod(0o755)
    text = (ROOT / script).read_text()
    tail = text[text.index("# Slurm picks which GPUs") :]
    prelude = (
        "set -euo pipefail\n"
        "NODE_ARGS=(); NNODES=1; TOTAL_RANKS=3; THREADS_PER_RANK=16\n"
        f"GPUS_PER_NODE={devices_per_node}; PW_BIN=pw.x; INPUT=pw.in; "
        "INPUT_NAME=pw.in; VASP_BIN=vasp_std\n"
    )
    stub = tmp_path / "wrapper-tail.sh"
    stub.write_text(prelude + tail)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "MATSIM_DEVICE_MASK": mask,
        "MATSIM_NODE_DEVICES": node_devices,
    }
    subprocess.run(["bash", str(stub)], env=env, check=True, capture_output=True, text=True)
    return record.read_text().splitlines()


@pytest.mark.parametrize("name", sorted(WRAPPERS))
def test_subset_placement_takes_the_node_and_masks_inside_the_step(tmp_path, name):
    script, vendor = WRAPPERS[name]
    args = _run(tmp_path, script, "1,2,3", "3")
    assert "--gpus-per-node=4" in args and "--gpu-bind=none" in args
    # Other pools may hold the node's other GPUs, so the step overlaps them.
    assert "--overlap" in args and "--exclusive" not in args
    if name == "lux-qe":
        assert "MATSIM_DEVICE_MASK=1,2,3" in args
        return
    assert f"{vendor}_VISIBLE_DEVICES=1,2,3" in args
    assert args.index(f"{vendor}_VISIBLE_DEVICES=1,2,3") < len(args) - 1


def test_lux_qe_gives_each_rank_its_own_placed_device(tmp_path):
    args = _run(tmp_path, WRAPPERS["lux-qe"][0], "4,6", "2", node_devices="8")
    selector = args[args.index("-c", args.index("bash")) + 1]
    seen = []
    for local_id in range(4):
        out = subprocess.run(
            ["bash", "-c", selector, "_", "bash", "-c", "echo $ROCR_VISIBLE_DEVICES"],
            env={**os.environ, "MATSIM_DEVICE_MASK": "4,6", "SLURM_LOCALID": str(local_id)},
            check=True,
            capture_output=True,
            text=True,
        )
        seen.append(out.stdout.strip())
    assert seen == ["4", "6", "4", "6"]


@pytest.mark.parametrize("name", sorted(WRAPPERS))
def test_whole_node_placement_keeps_slurm_binding(tmp_path, name):
    script, vendor = WRAPPERS[name]
    args = _run(tmp_path, script, "0,1,2,3", "4")
    assert "--gpus-per-node=4" in args and "--gpu-bind=closest" in args
    assert "--exclusive" in args and "--overlap" not in args
    assert not any(arg.startswith(f"{vendor}_VISIBLE_DEVICES") for arg in args)


@pytest.mark.parametrize("name", ["frontier-qe", "lux-qe", "perlmutter-qe"])
@pytest.mark.parametrize("npool", ["8", None])
def test_qe_npool_reaches_pw_only_when_set(tmp_path, monkeypatch, name, npool):
    if npool is None:
        monkeypatch.delenv("QE_NPOOL", raising=False)
    else:
        monkeypatch.setenv("QE_NPOOL", npool)
    args = _run(tmp_path, WRAPPERS[name][0], "0,1,2,3", "4")
    tail = args[args.index("pw.x") :]
    assert tail == (["pw.x", "-in", "pw.in", "-nk", "8"] if npool else ["pw.x", "-in", "pw.in"])


@pytest.mark.parametrize("name", ["lux-qe"])
def test_lux_qe_wrapper_uses_input_basename(name):
    script, _ = WRAPPERS[name]
    text = (ROOT / script).read_text()
    assert 'INPUT_NAME="$(basename "${INPUT}")"' in text
    assert '"${PW_BIN}" -in "${INPUT_NAME}"' in text


AURORA = {
    "aurora-qe": "deployments/aurora/launchers/_qe-step-aurora.sh",
    "aurora-vasp": "deployments/aurora/launchers/_vasp-step-aurora.sh",
}


def _run_aurora(tmp_path, script, mask, ranks_per_node, threads=8):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    record = tmp_path / "mpiexec.args"
    (bin_dir / "mpiexec").write_text(
        f'#!/bin/bash\nprintf "%s\\n" "$@" "ZE=${{ZE_AFFINITY_MASK:-unset}}" > {record}\n'
    )
    (bin_dir / "mpiexec").chmod(0o755)
    text = (ROOT / script).read_text()
    tail = text[text.index("# Each rank owns") :]
    stub = tmp_path / "wrapper-tail.sh"
    stub.write_text(
        "set -euo pipefail\n"
        f"HOSTS=x1; RANKS_PER_NODE={ranks_per_node}; TOTAL_RANKS={ranks_per_node}\n"
        f"THREADS_PER_RANK={threads}; PW_BIN=pw.x; INPUT=pw.in; VASP_BIN=vasp_std\n" + tail
    )
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "MATSIM_DEVICE_MASK": mask,
        "MATSIM_DEVICES_PER_NODE": str(len(mask.split(","))),
        "MATSIM_NODE_DEVICES": "12",
        "ZE_AFFINITY_MASK": mask,
    }
    subprocess.run(["bash", str(stub)], env=env, check=True, capture_output=True, text=True)
    return record.read_text().splitlines()


@pytest.mark.parametrize("name", sorted(AURORA))
def test_aurora_steps_bind_rank_cores_and_placed_tiles(tmp_path, name):
    args = _run_aurora(tmp_path, AURORA[name], "4,5", ranks_per_node=4)
    assert "--depth=8" in args and "--cpu-bind=depth" in args
    assert "--gpu-bind=list:4:5:4:5" in args
    assert args[-1] == "ZE=unset"  # mpiexec sets each rank's mask from --gpu-bind


@pytest.mark.parametrize("npool", ["6", None])
def test_aurora_qe_npool_reaches_pw_only_when_set(tmp_path, monkeypatch, npool):
    if npool is None:
        monkeypatch.delenv("QE_NPOOL", raising=False)
    else:
        monkeypatch.setenv("QE_NPOOL", npool)
    args = _run_aurora(tmp_path, AURORA["aurora-qe"], "0,1", ranks_per_node=2)
    tail = args[args.index("pw.x") : -1]
    assert tail == (["pw.x", "-in", "pw.in", "-nk", "6"] if npool else ["pw.x", "-in", "pw.in"])


@pytest.mark.parametrize("name", sorted(AURORA))
def test_aurora_whole_node_steps_bind_one_tile_per_rank(tmp_path, name):
    mask = ",".join(str(index) for index in range(12))
    args = _run_aurora(tmp_path, AURORA[name], mask, ranks_per_node=12, threads=1)
    assert "--gpu-bind=list:0:1:2:3:4:5:6:7:8:9:10:11" in args and "--depth=1" in args
    assert not any("closest" in arg for arg in args)


def _run_aurora_vllm(tmp_path, in_step):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    record = tmp_path / "calls"
    for tool in ("mpiexec", "python"):
        (bin_dir / tool).write_text(
            f'#!/bin/bash\nprintf "{tool} %s\\n" "$*" >> {record}\n'
            f'printf "{tool} PMI_RANK=%s\\n" "${{PMI_RANK:-unset}}" >> {record}\n'
        )
        (bin_dir / tool).chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "ZE_AFFINITY_MASK": "0,1",
        "PMI_RANK": "0",
        "PBS_JOBID": "1",
    }
    if in_step:
        env["MATSIM_SERVER_IN_STEP"] = "1"
    script = ROOT / "deployments/aurora/launchers/vllm-server-aurora.sh"
    subprocess.run(
        ["bash", str(script), "/models/m", "--port", "8000"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return record.read_text().splitlines()


def test_aurora_vllm_launcher_starts_its_own_mpiexec_step(tmp_path):
    calls = _run_aurora_vllm(tmp_path, in_step=False)
    assert calls[0].startswith("mpiexec --hosts ")
    assert "-n 1 --ppn 1 env -u PMI_RANK" in calls[0]


def test_aurora_vllm_launcher_runs_directly_inside_an_existing_step(tmp_path):
    calls = _run_aurora_vllm(tmp_path, in_step=True)
    assert not any(call.startswith("mpiexec") for call in calls)
    assert calls[0].startswith("python ") and "--model /models/m" in calls[0]
    assert calls[1] == "python PMI_RANK=unset"
