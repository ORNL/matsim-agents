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

"""Sample and validate GPU activity around a QE test invocation."""

import argparse
import csv
import io
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Platforms whose GPUs are sampled with rocm-smi.
ROCM_PLATFORMS = ("frontier", "lux")


def telemetry_command(platform):
    if platform in ROCM_PLATFORMS:
        command = ["rocm-smi", "--showuse", "--showmemuse"]
    elif platform == "perlmutter":
        command = [
            "nvidia-smi",
            "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used",
            "--format=csv,noheader,nounits",
        ]
    else:
        raise ValueError(f"unsupported GPU telemetry platform: {platform}")

    assigned_nodes = tuple(
        node.strip()
        for node in os.environ.get("MATSIM_ASSIGNED_NODES", "").split(",")
        if node.strip()
    )
    node_count = len(assigned_nodes) if assigned_nodes else int(
        os.environ.get("SLURM_JOB_NUM_NODES", "1")
    )
    if node_count > 1:
        scoped = [
            "srun",
            "--overlap",
            "--nodes",
            str(node_count),
            "--ntasks",
            str(node_count),
            "--ntasks-per-node=1",
        ]
        if assigned_nodes:
            scoped.extend(("--nodelist", ",".join(assigned_nodes)))
        if platform == "lux":
            # Lux batch jobs export SLURM_MEM_PER_CPU; the QE step already holds that memory.
            scoped.append("--mem=0")
        scoped.append("--label")
        return [*scoped, *command]
    return command


def _number(value):
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", value)
    return None if match is None else float(match.group())


def has_gpu_activity(platform, output):
    """Return true only when utilization or device-memory use is nonzero."""
    if platform in ROCM_PLATFORMS:
        patterns = (
            r"GPU use \(%\):\s*([\d.]+)",
            r"GPU Memory Read/Write Activity \(%\):\s*([\d.]+)",
            r"GPU Memory Allocated \(VRAM%\):\s*([\d.]+)",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, output, re.IGNORECASE):
                value = _number(match.group(1))
                if value is not None and value > 0:
                    return True
        return False

    if platform == "perlmutter":
        for row in csv.reader(io.StringIO(output), skipinitialspace=True):
            if len(row) < 5:
                continue
            values = (_number(row[2]), _number(row[3]), _number(row[4]))
            if any(value is not None and value > 0 for value in values):
                return True
        return False

    raise ValueError(f"unsupported GPU telemetry platform: {platform}")


def max_gpus_per_node(output):
    """Return the most GPUs that rocm-smi listed for one node in one sample."""
    listed = {}
    sample_index = 0
    for line in output.splitlines():
        if line.startswith("sample="):
            sample_index += 1
            continue
        # Multi-node samples carry the "srun --label" task prefix, e.g. "1: GPU[0] ...".
        match = re.match(r"(?:(\d+):\s*)?GPU\[(\d+)\]", line)
        if match:
            listed.setdefault((sample_index, match.group(1)), set()).add(match.group(2))
    return max((len(gpus) for gpus in listed.values()), default=0)


def sample(platform, output, interval_seconds):
    command = telemetry_command(platform)
    output.parent.mkdir(parents=True, exist_ok=True)
    stopping = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    sampler_env = os.environ.copy()
    device_mask = os.environ.get("MATSIM_DEVICE_MASK", "")
    if device_mask:
        if platform in ROCM_PLATFORMS:
            sampler_env["ROCR_VISIBLE_DEVICES"] = device_mask
        elif platform == "perlmutter":
            sampler_env["CUDA_VISIBLE_DEVICES"] = device_mask

    try:
        with output.open("a", encoding="utf-8") as log:
            log.write(
                "scope="
                f"assigned_hosts={os.environ.get('MATSIM_ASSIGNED_NODES', '')};"
                f"device_mask={device_mask}\n"
            )
            # Set by launchers on shared nodes: how many GPUs per node the QE step runs on.
            qe_gpus_per_node = os.environ.get("MATSIM_QE_GPUS_PER_NODE", "")
            if qe_gpus_per_node.isdigit():
                log.write(f"qe_gpus_per_node={qe_gpus_per_node}\n")
            log.flush()
            while not stopping:
                started = time.monotonic()
                result = subprocess.run(
                    command,
                    check=False,
                    env=sampler_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=20,
                )
                # timezone.utc rather than datetime.UTC: Lux compute nodes provide Python 3.9.
                log.write(f"sample={datetime.now(timezone.utc).isoformat()}\n")
                log.write(result.stdout)
                log.flush()
                if result.returncode:
                    return result.returncode
                remaining = interval_seconds - (time.monotonic() - started)
                if not stopping and remaining > 0:
                    time.sleep(remaining)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"GPU telemetry sampler failed: {error}", file=sys.stderr)
        return 2
    return 0


def validate(platform, output):
    try:
        text = output.read_text(encoding="utf-8")
    except OSError as error:
        print(f"GPU telemetry log is unavailable: {error}", file=sys.stderr)
        return 2
    scope = re.search(r"^scope=assigned_hosts=([^;]*);device_mask=([^\n]*)$", text, re.MULTILINE)
    if scope:
        assigned_hosts = tuple(
            host.strip()
            for host in scope.group(1).split(",")
            if host.strip()
        )
        if assigned_hosts and not any(host in text for host in assigned_hosts):
            print(
                "FAIL: telemetry output does not identify the assigned hosts; see " f"{output}",
                file=sys.stderr,
            )
            return 1
    qe_gpus = re.search(r"^qe_gpus_per_node=(\d+)$", text, re.MULTILINE)
    if qe_gpus and platform in ROCM_PLATFORMS:
        listed = max_gpus_per_node(text)
        if listed > int(qe_gpus.group(1)):
            # Activity on a GPU that QE does not run on must not count as QE's.
            print(
                f"FAIL: telemetry lists {listed} GPUs on a node but QE runs on "
                f"{qe_gpus.group(1)}; activity cannot be attributed to QE; see {output}",
                file=sys.stderr,
            )
            return 1
    if has_gpu_activity(platform, text):
        print(f"PASS: nonzero GPU activity recorded in {output}")
        return 0
    print(
        f"FAIL: no nonzero GPU utilization or device-memory activity recorded; see {output}",
        file=sys.stderr,
    )
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action")
    for action in ("sample", "validate"):
        command = commands.add_parser(action)
        command.add_argument(
            "--platform", choices=(*ROCM_PLATFORMS, "perlmutter"), required=True
        )
        command.add_argument("--output", type=Path, required=True)
        if action == "sample":
            command.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.action is None:
        parser.error("an action is required")
    if args.action == "sample":
        if args.interval <= 0:
            parser.error("--interval must be positive")
        return sample(args.platform, args.output, args.interval)
    return validate(args.platform, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
