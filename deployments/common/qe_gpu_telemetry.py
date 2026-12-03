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


def telemetry_command(platform):
    if platform == "frontier":
        command = ["rocm-smi", "--showuse", "--showmemuse"]
    elif platform == "perlmutter":
        command = [
            "nvidia-smi",
            "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used",
            "--format=csv,noheader,nounits",
        ]
    else:
        raise ValueError(f"unsupported GPU telemetry platform: {platform}")

    node_count = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
    if node_count > 1:
        return [
            "srun",
            "--overlap",
            "--nodes",
            str(node_count),
            "--ntasks",
            str(node_count),
            "--ntasks-per-node=1",
            "--label",
            *command,
        ]
    return command


def _number(value):
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", value)
    return None if match is None else float(match.group())


def has_gpu_activity(platform, output):
    """Return true only when utilization or device-memory use is nonzero."""
    if platform == "frontier":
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


def sample(platform, output, interval_seconds):
    command = telemetry_command(platform)
    output.parent.mkdir(parents=True, exist_ok=True)
    stopping = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        with output.open("a", encoding="utf-8") as log:
            while not stopping:
                started = time.monotonic()
                result = subprocess.run(
                    command,
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    timeout=20,
                )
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
        command.add_argument("--platform", choices=("frontier", "perlmutter"), required=True)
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
