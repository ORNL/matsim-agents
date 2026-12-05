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

"""Slurm COMPLETED is not QE success: launchers must surface a failing pw.x.

These tests run the real launcher script with a stub ``srun``, ``module`` and ``pw.x``.
They verify launcher control flow only; no Quantum ESPRESSO run takes place.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FRONTIER = ROOT / "deployments" / "frontier"
KCONV = FRONTIER / "campaigns" / "qe-1024" / "qe_kconv_job.sbatch"
PINNED = [
    FRONTIER / "launchers" / "_qe-step-frontier.sh",
    FRONTIER / "launchers" / "run-pw-gpu-frontier.sh",
    FRONTIER / "jobs" / "job-qe-gpu-smoke-frontier.sh",
    FRONTIER / "campaigns" / "qe-1024" / "qe_1024_job.sbatch",
    KCONV,
]


def _exe(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _run_kconv(tmp_path: Path, pw_body: str) -> subprocess.CompletedProcess:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _exe(bindir / "srun", '#!/bin/bash\nwhile [[ "$1" == -* ]]; do shift; done\nexec "$@"\n')
    pw = _exe(tmp_path / "pw.x", "#!/bin/bash\n" + pw_body)
    for mesh in (4, 6, 8):
        d = tmp_path / "kconv" / f"k{mesh}"
        d.mkdir(parents=True)
        (d / "pw.in").write_text("&control\n/\n")
    # `module` is a shell function on the real system; export a no-op one here.
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "PW_BIN": str(pw),
        "KCONV_DIR": str(tmp_path / "kconv"),
        "SLURM_JOB_NUM_NODES": "1",
        "BASH_FUNC_module%%": "() { :; }",
    }
    return subprocess.run(
        ["bash", str(KCONV)], env=env, capture_output=True, text=True, timeout=60, check=False
    )


def test_segfaulting_pw_makes_the_job_fail(tmp_path):
    result = _run_kconv(tmp_path, 'echo "     FFT dimensions"\nkill -SEGV $$\n')
    assert result.returncode != 0
    assert result.stderr.count("FAILED exit 139") == 3
    assert "OK exit" not in result.stdout


def test_exit_zero_without_a_converged_scf_is_still_a_failure(tmp_path):
    result = _run_kconv(tmp_path, 'echo "starting"\nexit 0\n')
    assert result.returncode != 0
    assert "FAILED exit 0" in result.stderr


def test_converged_pw_with_job_done_succeeds(tmp_path):
    body = 'echo "     convergence has been achieved in   9 iterations"\necho "     JOB DONE."\n'
    result = _run_kconv(tmp_path, body)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("OK exit 0") == 3


def test_frontier_convergence_allocation_matches_launcher_gpu_request():
    config = yaml.safe_load(
        (ROOT / "examples/qe_convergence/frontier_point_defects.yaml").read_text()
    )
    launcher = (FRONTIER / "launchers/run-pw-gpu-frontier.sh").read_text()
    requested = [int(value) for value in re.findall(r"--gpus-per-node=(\d+)", launcher)]
    assert requested
    assert min(config["resources"]["gpus"], config["resources"]["retry_gpus"]) >= max(requested)


def test_frontier_qe_step_exports_repo_before_changing_directory():
    text = (FRONTIER / "launchers" / "_qe-step-frontier.sh").read_text()
    repo_line = text.index('REPO="${REPO:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"')
    cd_line = text.index('cd "${WORK_DIR}"')
    assert repo_line < cd_line
    assert "export REPO" in text


@pytest.mark.parametrize("script", PINNED, ids=lambda p: p.name)
def test_launcher_pins_the_build_toolchain(script):
    text = script.read_text()
    loads = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("module load")]
    assert "rocm/7.2.0" in text
    assert "cpe/24.11" not in text and "Core/25.03" not in text and "rocm/6.2.4" not in text
    assert any("PrgEnv-cray" in ln for ln in loads)
