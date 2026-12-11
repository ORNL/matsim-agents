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

"""Lux local-LLM path: model download, vLLM ROCm build, and the managed-vllm launcher."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
LUX = ROOT / "deployments" / "lux"
LAUNCHER = LUX / "launchers" / "vllm-server-lux.sh"


def _text(relative: str) -> str:
    return (LUX / relative).read_text(encoding="utf-8")


def test_lux_vllm_environment_follows_the_frontier_recipe_on_gfx950() -> None:
    install = _text("setup/install-vllm-rocm72-lux.sh")
    assert 'VENV="${VLLM_VENV_PATH:-$REPO/.venv-vllm}"' in install
    assert '"${BASE_VENV}/bin/python" -m venv "${VENV}"' in install
    assert '"torch==2.14.0" "torchvision==0.29.0"' in install
    assert "triton-rocm==3.8.0" in install
    assert 'VLLM_REF="${VLLM_REF:-v0.35.0}"' in install
    assert "codeload.github.com/ROCm/triton/tar.gz/${TRITON_KERNELS_REF}" in install
    assert 'SLURM_ACCOUNT="${SLURM_ACCOUNT:?' in install
    assert 'sbatch -A "$SLURM_ACCOUNT"' in install
    assert "build-vllm-rocm72-lux.sh" in install

    build = _text("setup/build-vllm-rocm72-lux.sh")
    assert 'VENV="${VLLM_VENV_PATH:-$REPO/.venv-vllm}"' in build
    assert "export PYTORCH_ROCM_ARCH=gfx950" in build
    assert "module load rocm/7.2.4 gcc/14.4.0" in build

    prebuild = _text("setup/prebuild-tvm-ffi-lux.sh")
    assert 'VENV="${VLLM_VENV_PATH:-$REPO/.venv-vllm}"' in prebuild
    assert "--build-with-rocm" in prebuild

    launcher = LAUNCHER.read_text(encoding="utf-8")
    assert 'VENV="${MATSIM_VLLM_VENV:-$REPO/.venv-vllm}"' in launcher
    assert "PYTORCH_ROCM_ARCH=gfx950" in launcher
    assert "require_tvm_ffi_artifact" in launcher


def _git(repo: Path, *args: str) -> str:
    # Override any user-level signing so the fixture repo builds the same everywhere.
    config = ["-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
    config += ["-c", "user.name=t", "-c", "user.email=t@t"]
    return subprocess.run(
        ["git", "-C", str(repo), *config, *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _vllm_checkout_guard(tmp_path: Path, ref: str) -> subprocess.CompletedProcess:
    install = _text("setup/install-vllm-rocm72-lux.sh")
    start = install.index('VLLM_REF="${VLLM_REF:-')
    guard = install[start : install.index("\nfi\n", start) + 4]
    src = tmp_path / "vllm"
    src.mkdir()
    _git(src, "init", "-q")
    for tag in ("v0.34.0", "v0.35.0"):
        _git(src, "commit", "-q", "--allow-empty", "-m", tag)
        _git(src, "tag", tag)
    _git(src, "checkout", "-q", "v0.34.0")
    script = tmp_path / "guard.sh"
    script.write_text("set -euo pipefail\n" + guard)
    env = {**os.environ, "VLLM_SRC": str(src), "VLLM_REF": ref}
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)


def test_lux_installer_refuses_a_vllm_checkout_at_another_ref(tmp_path: Path) -> None:
    stale = _vllm_checkout_guard(tmp_path, "v0.35.0")
    assert stale.returncode != 0
    assert "not v0.35.0" in stale.stderr


def test_lux_installer_reuses_a_vllm_checkout_at_the_requested_ref(tmp_path: Path) -> None:
    same = _vllm_checkout_guard(tmp_path, "v0.34.0")
    assert same.returncode == 0, same.stderr


def test_lux_downloaders_run_on_login_nodes() -> None:
    # Lux compute nodes have no outbound network: a batch download job would fail.
    for name in ("download-models-lux.sh", "download-open-models-lux.sh"):
        text = _text(f"download/{name}")
        assert "#SBATCH" not in text, name
        assert '"$HF" download "$model_id" --local-dir "$dest"' in text, name
        assert "pip install" not in text, name


def test_lux_downloaders_carry_the_fall_2026_open_weight_models() -> None:
    ungated = (
        "mistralai/Mistral-Large-4-1T-A52B",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "moonshotai/Kimi-K3.1-Pro",
        "zai-org/GLM-5.3",
        "zai-org/GLM-5.3-Flash",
        "Qwen/Qwen3.8-27B",
        "google/gemma-4-31B-it",
    )
    open_set = _text("download/download-open-models-lux.sh")
    full_set = _text("download/download-models-lux.sh")
    for model in ungated:
        assert f'"{model}"' in open_set and f'"{model}"' in full_set, model
    # Muse Spark Open is gated on Hugging Face, so only the gated-capable script lists it.
    assert '"meta-models/Muse-Spark-Open-816B-A42B"' in full_set
    assert "meta-models/" not in open_set


def test_lux_vllm_smoke_test_serves_a_local_model_offline() -> None:
    smoke = _text("smoke-tests/smoke-vllm-singlenode-lux.sh")
    assert 'VENV="${MATSIM_VLLM_VENV:-$REPO/.venv-vllm}"' in smoke
    assert "HF_HUB_OFFLINE=1" in smoke
    assert "require_tvm_ffi_artifact" in smoke
    assert "PYTORCH_ROCM_ARCH=gfx950" in smoke
    assert "/v1/chat/completions" in smoke


@pytest.mark.parametrize(
    ("answer", "passes"),
    [
        ("391", True),
        ("So, 17 multiplied by 23 equals 391.", True),
        ("+391", True),
        ("1391", False),
        ("3910", False),
        ("-391", False),
        ("0.391", False),
        ("391.5", False),
        ("17*23 = 391, not 400", False),
        ("", False),
    ],
)
def test_lux_vllm_smoke_test_accepts_only_the_right_number(
    tmp_path: Path, answer: str, passes: bool
) -> None:
    smoke = _text("smoke-tests/smoke-vllm-singlenode-lux.sh")
    start = smoke.index("python - \"$RUN_DIR/reply.json\" <<'PY'\n")
    start = smoke.index("\n", start) + 1
    check = tmp_path / "check.py"
    check.write_text(smoke[start : smoke.index("\nPY\n", start)])
    reply = tmp_path / "reply.json"
    reply.write_text(json.dumps({"choices": [{"message": {"content": answer}}]}))
    run = subprocess.run([sys.executable, str(check), str(reply)], capture_output=True)
    assert (run.returncode == 0) is passes


def test_lux_llm_check_layout_uses_the_lux_preset_and_launcher() -> None:
    layout = yaml.safe_load(_text("resources/llm-check.yaml"))
    assert layout["resources"]["preset"] == "lux"
    (server,) = layout["resources"]["pools"]["llm"]["servers"]
    assert server["kind"] == "managed-vllm"
    assert server["launcher"][-1].endswith("/deployments/lux/launchers/vllm-server-lux.sh")

    job = _text("jobs/job-llm-check-lux.sh")
    assert "FACILITY=lux" in job
    assert "unset MATSIM_RUN_PORTABILITY" in job
    assert "deployments/lux/resources/llm-check.yaml" in job
    # A pinned worktree has no .venv: the client env comes from MATSIM_PY, as in the other Lux jobs.
    assert 'PY="${MATSIM_PY:-${REPO}/.venv/bin/python}"' in job
    assert 'source activate "${VENV}"' in job and 'export PATH="${VENV}/bin:${PATH}"' in job


def _run_launcher(tmp_path: Path, **env: str) -> list[str]:
    repo = tmp_path / "repo"
    venv = repo / ".venv-vllm"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "activate").write_text("")
    (venv / "bin" / "vllm").write_text("#!/bin/sh\n")
    (venv / "bin" / "vllm").chmod(0o755)
    setup = repo / "deployments" / "frontier" / "setup"
    setup.mkdir(parents=True)
    (setup / "tvm-ffi-artifact.sh").write_text("require_tvm_ffi_artifact() { :; }\n")
    stubs = tmp_path / "bin"
    stubs.mkdir()
    log = tmp_path / "calls"
    for tool in ("srun", "hostname"):
        body = 'echo "$0 $*" >> "$CALLS"' if tool == "srun" else "echo lux042"
        (stubs / tool).write_text(f"#!/bin/sh\n{body}\n")
        (stubs / tool).chmod(0o755)
    profile = tmp_path / "profile"
    profile.write_text("module() { :; }\n")
    script = LAUNCHER.read_text(encoding="utf-8").replace("/sw/lux/init/profile", str(profile))
    patched = tmp_path / "vllm-server-lux.sh"
    patched.write_text(script)
    run_env = {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "USER": "tester",
        "PROJECT_ROOT": str(repo),
        "CALLS": str(log),
        **env,
    }
    subprocess.run(["bash", str(patched), "/models/m", "--port", "8000"], env=run_env, check=True)
    return log.read_text().split()


def test_lux_launcher_binds_sixteen_cores_per_placed_gpu(tmp_path: Path) -> None:
    call = _run_launcher(tmp_path, ROCR_VISIBLE_DEVICES="0,1,2,3", SLURM_GPUS_ON_NODE="8")
    assert call[call.index("-c") + 1] == "64"
    assert "--gpus-per-node=8" in call
    assert "HIP_VISIBLE_DEVICES=0,1,2,3" in call
    assert "-u" in call and call[call.index("-u") + 1] == "ROCR_VISIBLE_DEVICES"
    assert call[-4:] == ["serve", "/models/m", "--port", "8000"]
