#!/usr/bin/env python3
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

"""Static portability checks for machine deployment assets."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENTS = ROOT / "deployments"
BENCHMARKS = ROOT / "benchmarks"

MOVED_PATH = re.compile(
    r"scripts/(?:advanced|setup|launchers|smoke-tests|download)/(?:frontier|aurora|perlmutter)"
)
EMBEDDED_ACCOUNT = re.compile(r"^#(?:SBATCH|PBS) -A\s+(?!<)", re.MULTILINE)
ABSOLUTE_SCHEDULER_LOG = re.compile(r"^#SBATCH -[oe]\s+/", re.MULTILINE)
SITE_PROJECT_PATH = re.compile(r"/(?:lustre/orion|lus/flare|global/cfs)/")
NONEXISTENT_MAIN_MODULE = re.compile(r"python(?:3)?\s+-m\s+matsim_agents\.main\b")
REMOVED_MLIP_OPTION = re.compile(
    r"--(?:logdir|checkpoint|hydragnn-branch-mlp-checkpoint|mlp-checkpoint|mlp-device"
    r"|mlp-precision|inference-head|hydragnn-inference-head|mlip-backend|uma-model-name"
    r"|uma-task|mace-family|mace-model|mace-head)(?![\w-])"
)
# GNU-coreutils-only path resolution; the scripts also run locally under BSD tools.
# Resolve directories with `CDPATH= cd -P -- DIR && pwd -P`.
GNU_ONLY_PATH_RESOLUTION = re.compile(r"\brealpath\s+(?:-[a-zA-Z]*[em][a-zA-Z]*|--canonicalize)\b")
SHELL_SUFFIXES = {".sh", ".pbs"}
BENCHMARK_SHELL_SUFFIXES = SHELL_SUFFIXES | {".sbatch"}

FACILITIES = ("frontier", "aurora", "perlmutter")
SHARED_JOB_CONTRACTS = {
    "job-single-relaxation-{facility}.sh": "deployments/common/run-mlip-relaxation.sh",
    "job-active-learning-uq-{facility}.sh": "deployments/common/run-active-learning.sh",
}


def _validate_shell(path: Path) -> list[str]:
    errors = []
    rel = path.relative_to(ROOT)
    text = path.read_text(encoding="utf-8")
    if match := GNU_ONLY_PATH_RESOLUTION.search(text):
        line = text.count("\n", 0, match.start()) + 1
        errors.append(
            f"{rel}:{line}: GNU-only {match.group(0)!r}; resolve directories with "
            "`CDPATH= cd -P -- DIR && pwd -P`"
        )
    result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, check=False)
    if result.returncode:
        errors.append(f"{rel}: bash -n failed: {result.stderr.strip()}")
    return errors


def validate() -> list[str]:
    errors: list[str] = []
    for path in sorted(BENCHMARKS.rglob("*")):
        if path.is_file() and path.suffix in BENCHMARK_SHELL_SUFFIXES:
            errors.extend(_validate_shell(path))
    for path in sorted(DEPLOYMENTS.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in SHELL_SUFFIXES:
            errors.extend(_validate_shell(path))
        if path.suffix not in {".sh", ".py", ".md", ".yaml", ".json"}:
            continue
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT)
        for label, pattern in (
            ("stale pre-migration path", MOVED_PATH),
            ("embedded scheduler account", EMBEDDED_ACCOUNT),
            ("absolute scheduler log path", ABSOLUTE_SCHEDULER_LOG),
            ("embedded site/project path", SITE_PROJECT_PATH),
        ):
            if match := pattern.search(text):
                line = text.count("\n", 0, match.start()) + 1
                errors.append(f"{rel}:{line}: {label}: {match.group(0)!r}")

        if "matsim-agents " in text and (match := REMOVED_MLIP_OPTION.search(text)):
            line = text.count("\n", 0, match.start()) + 1
            errors.append(
                f"{rel}:{line}: removed matsim-agents MLIP option {match.group(0)}; "
                "select the model with --mlip-config FILE (a YAML with an mlip: block)"
            )

        if match := NONEXISTENT_MAIN_MODULE.search(text):
            errors.append(f"{rel}: references nonexistent Python module: {match.group(0)!r}")

    for facility in FACILITIES:
        for pattern, shared_runner in SHARED_JOB_CONTRACTS.items():
            name = pattern.format(facility=facility)
            path = DEPLOYMENTS / facility / "jobs" / name
            if not path.is_file():
                errors.append(f"missing cross-facility workflow job: {path.relative_to(ROOT)}")
                continue
            text = path.read_text(encoding="utf-8")
            if shared_runner not in text:
                errors.append(
                    f"{path.relative_to(ROOT)}: must delegate to shared runner {shared_runner}"
                )
    return errors


def main() -> int:
    errors = validate()
    if errors:
        print("Deployment validation failed:", file=sys.stderr)
        print("\n".join(f"  - {error}" for error in errors), file=sys.stderr)
        return 1
    print("Deployment validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
