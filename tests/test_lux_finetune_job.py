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
"""The Lux HydraGNN fine-tune job builds the right trainer command per variant.

No GPU and no scheduler: the site setup lines (module stack, hydragnn-env.sh) and srun are
stubbed, and the job runs in a copy of the repository layout it needs.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JOB = REPO / "deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh"


def _data(d: Path, moment_head=True) -> Path:
    (d / "references").mkdir(parents=True)
    for f in (
        "train.extxyz",
        "references/manifest.json",
        "physics-reference.yaml",
        "eval-crystals.txt",
    ):
        (d / f).write_text("")
    (d / "summary.json").write_text(json.dumps({"moment_head": moment_head}))
    return d


def _run(
    tmp: Path, env: dict, *, evals: list | None = None
) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
    repo = tmp / "repo"
    (repo / "deployments/lux/jobs").mkdir(parents=True)
    (repo / "deployments/common").mkdir(parents=True)
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("")
    text = JOB.read_text()
    # Stub the site setup (not available off Lux); everything after it is the real job.
    text = re.sub(r"^source /sw/lux/init/profile$", ":", text, flags=re.M)
    text = re.sub(r"^module .*$", ":", text, flags=re.M)
    (repo / "deployments/lux/jobs/job.sh").write_text(text)
    (repo / "deployments/common/hydragnn-env.sh").write_text(
        "hydragnn_export_pythonpath() { :; }\n"
    )
    (repo / ".venv/bin/python").write_text("#!/bin/sh\nexit 0\n")
    calls = tmp / "calls.jsonl"
    bindir = tmp / "bin"
    bindir.mkdir()
    (bindir / "srun").write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        f"open({str(calls)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    for f in (repo / ".venv/bin/python", bindir / "srun"):
        f.chmod(0o755)
    full = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "PROJECT_ROOT": str(repo),
        "FT_INIT": str(tmp / "init"),
        "FT_OUT": str(tmp / "out"),
        "FT_MAGNETIC_ELEMENTS": "Cr",
        "FT_SKIP_EVAL": "1",
        **env,
    }
    r = subprocess.run(
        ["bash", str(repo / "deployments/lux/jobs/job.sh")],
        env=full,
        capture_output=True,
        text=True,
        cwd=repo,
    )
    cmds = [json.loads(x) for x in calls.read_text().splitlines()] if calls.is_file() else []
    if evals is not None:
        evals.extend(c for c in cmds if "mlip_physics_eval" in " ".join(c))
    return r, [c for c in cmds if "finetune_hydragnn_newhead" in " ".join(c)]


def _arg(cmd: list[str], flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_loss_weights_pass_through_only_when_set(tmp_path):
    data = _data(tmp_path / "data")
    r, cmds = _run(tmp_path, {"FT_DATA": str(data), "FT_VARIANTS": "mag:1.0:2"})
    assert r.returncode == 0, r.stderr
    assert len(cmds) == 1 and "--energy-weight" not in cmds[0] and "--warmup-frac" not in cmds[0]
    r, cmds = _run(
        tmp_path / "b",
        {
            "FT_DATA": str(_data(tmp_path / "b" / "data")),
            "FT_VARIANTS": "mag:1.0:2",
            "FT_ENERGY_WEIGHT": "2.0",
            "FT_FORCE_WEIGHT": "0.5",
            "FT_WARMUP_FRAC": "0.1",
        },
    )
    assert r.returncode == 0, r.stderr
    assert (
        _arg(cmds[0], "--energy-weight"),
        _arg(cmds[0], "--force-weight"),
        _arg(cmds[0], "--warmup-frac"),
    ) == ("2.0", "0.5", "0.1")


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_per_variant_env_gives_each_variant_its_own_data_seed_and_settings(tmp_path):
    shared = _data(tmp_path / "shared")
    envs = tmp_path / "envs"
    envs.mkdir()
    for i, lr in ((0, "3e-5"), (1, "1e-5")):
        d = _data(tmp_path / f"member-{i}")
        (envs / f"m{i}.env").write_text(
            f"export FT_DATA={d}\nexport FT_SEED={i}\nexport FT_LR={lr}\n"
            + ("export FT_ENERGY_WEIGHT=3.0\n" if i == 1 else "")
        )
    r, cmds = _run(
        tmp_path,
        {
            "FT_DATA": str(shared),
            "FT_VARIANTS": "m0:1.0:2 m1:1.0:2",
            "FT_VARIANT_ENV_DIR": str(envs),
        },
    )
    assert r.returncode == 0, r.stderr
    by_out = {Path(_arg(c, "--output-dir")).name: c for c in cmds}
    assert set(by_out) == {"model-m0", "model-m1"}
    m0, m1 = by_out["model-m0"], by_out["model-m1"]
    assert _arg(m0, "--dataset") == str(tmp_path / "member-0" / "train.extxyz")
    assert _arg(m1, "--dataset") == str(tmp_path / "member-1" / "train.extxyz")
    assert (_arg(m0, "--seed"), _arg(m0, "--lr"), _arg(m1, "--seed"), _arg(m1, "--lr")) == (
        "0",
        "3e-5",
        "1",
        "1e-5",
    )
    assert (
        "--energy-weight" not in m0 and _arg(m1, "--energy-weight") == "3.0"
    )  # settings never leak across variants


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_per_variant_data_is_checked_before_training(tmp_path):
    envs = tmp_path / "envs"
    envs.mkdir()
    bad = _data(tmp_path / "member-0", moment_head=False)
    (envs / "m0.env").write_text(f"export FT_DATA={bad}\n")
    r, cmds = _run(
        tmp_path,
        {
            "FT_DATA": str(_data(tmp_path / "shared")),
            "FT_VARIANTS": "m0:1.0:2",
            "FT_VARIANT_ENV_DIR": str(envs),
        },
    )
    assert r.returncode == 2 and "moment-head" in r.stderr and not cmds
    (envs / "m0.env").unlink()
    r, _ = _run(
        tmp_path / "c",
        {
            "FT_DATA": str(_data(tmp_path / "c" / "shared")),
            "FT_VARIANTS": "m0:1.0:2",
            "FT_VARIANT_ENV_DIR": str(envs),
        },
    )
    assert r.returncode == 2 and "m0.env" in r.stderr


def _member(tmp: Path, i: int, crystal: str) -> Path:
    d = _data(tmp / f"member-{i}")
    (d / "eval-crystals.txt").write_text(crystal + "\n")
    return d


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_evaluation_uses_each_variants_own_crystals_and_reference(tmp_path):
    shared = _data(tmp_path / "shared")
    (shared / "eval-crystals.txt").write_text("shared-crystal\n")
    envs = tmp_path / "envs"
    envs.mkdir()
    for i in (0, 1):
        d = _member(tmp_path, i, f"crystal-{i}")
        (envs / f"m{i}.env").write_text(f"export FT_DATA={d}\n")
    evals: list = []
    r, cmds = _run(
        tmp_path,
        {
            "FT_DATA": str(shared),
            "FT_VARIANTS": "m0:1.0:2 m1:1.0:2",
            "FT_VARIANT_ENV_DIR": str(envs),
            "FT_SKIP_EVAL": "0",
        },
        evals=evals,
    )
    assert r.returncode == 0, r.stderr
    assert len(cmds) == 2 and len(evals) == 2
    for i in (0, 1):
        ev = next(c for c in evals if f"eval-m{i}" in " ".join(c))
        refs = [ev[k + 1] for k, x in enumerate(ev) if x == "--reference"]
        assert str(tmp_path / f"member-{i}" / "physics-reference.yaml") in refs
        assert _arg(ev, "--crystal") == f"crystal-{i}"
        assert "shared-crystal" not in ev


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_missing_variant_reference_is_refused_before_training_unless_eval_is_skipped(tmp_path):
    envs = tmp_path / "envs"
    envs.mkdir()
    d = _member(tmp_path, 0, "c")
    (d / "physics-reference.yaml").unlink()
    (envs / "m0.env").write_text(f"export FT_DATA={d}\n")
    base = {
        "FT_DATA": str(_data(tmp_path / "shared")),
        "FT_VARIANTS": "m0:1.0:2",
        "FT_VARIANT_ENV_DIR": str(envs),
    }
    r, cmds = _run(tmp_path, {**base, "FT_SKIP_EVAL": "0"})
    assert r.returncode == 2 and "physics-reference.yaml" in r.stderr and not cmds
    r, cmds = _run(tmp_path / "skip", {**base, "FT_DATA": str(_data(tmp_path / "skip" / "shared"))})
    assert r.returncode == 0, (
        r.stderr
    )  # FT_SKIP_EVAL=1 (the _run default): the reference is not needed
    assert len(cmds) == 1


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_restart_skips_finished_variants_and_reruns_interrupted_ones(tmp_path):
    data = _data(tmp_path / "data")
    out = tmp_path / "out"
    (out / "model-done").mkdir(parents=True)
    (out / "model-done" / "ft_model.pk").write_text("")
    (out / "model-half").mkdir(parents=True)
    (out / "model-half" / "ft_model.pk").write_text("")
    (out / "model-half" / "train-checkpoint.pt").write_text("")
    r, cmds = _run(
        tmp_path, {"FT_DATA": str(data), "FT_VARIANTS": "done:1.0:2 half:1.0:2 new:1.0:2"}
    )
    assert r.returncode == 0, r.stderr
    trained = {Path(_arg(c, "--output-dir")).name for c in cmds}
    assert trained == {"model-half", "model-new"}
    assert "skipping training" in (out / "train-done.log").read_text()
    assert "resuming from" in (out / "train-half.log").read_text()


def test_job_requeues_on_the_walltime_signal():
    text = JOB.read_text()
    assert "#SBATCH --signal=B:USR1@300" in text and "#SBATCH --requeue" in text
    assert "trap on_walltime USR1" in text and "scontrol requeue" in text
