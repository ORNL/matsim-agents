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

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from benchmarks.portability.active_learning_scientific_debate import (
    execute_active_learning_scientific_debate,
)

_AL_CONFIG_YAML = """
random_seed: 0
mlip:
  backend: uma
  model_name: uma-s-1p1
md:
  seed_source:
    kind: paths
    paths:
      - /tmp/seed.vasp
acquisition:
  strategy: random
  n_select: 2
dft:
  backend: qe
  qe:
    pw_bin: /tmp/pw.x
    pw_wrapper: /tmp/wrapper.sh
    pseudo_dir: /tmp/pseudo
trainer:
  enabled: false
loop:
  n_iterations: 1
  out_dir: ${MATSIM_AL_OUT_DIR}
resources:
  geometry: {vendor: cpu, devices_per_node: 0, cores_per_node: 1}
  pools:
    dft: {nodes: all}
"""


class _FakeModel:
    def __init__(self, model: str):
        self.model = model
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        mlip_evidence = self.model.endswith("model-0")
        status = "supported_by_mlip" if mlip_evidence else "supported_by_dft"
        evidence_id = (
            "al-iteration-0000-mlip-sampling"
            if mlip_evidence
            else "al-iteration-0000-dft-frame-0001"
        )
        return SimpleNamespace(
            content=json.dumps(
                {
                    "response": f"{self.model} scientific argument {self.calls}",
                    "scientific_hypotheses": [
                        {
                            "id": "silicon-active-learning-claim",
                            "claim": "The sampled Si configurations may be physically reasonable.",
                            "prediction": (
                                "DFT-labeled candidates will have plausible energies and forces."
                            ),
                            "status": status,
                            "reason": (
                                "The cited evidence is explicitly scoped to its measurement source."
                            ),
                            "evidence_ids": [evidence_id],
                        }
                    ],
                }
            )
        )


def _catalog(tmp_path, count=2):
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": f"model-{index}",
                    "model": f"org/model-{index}",
                    "base_url_env": f"MODEL_{index}_URL",
                }
                for index in range(count)
            ]
        )
    )
    return path


def _models_root(tmp_path, *indices):
    root = tmp_path / "models"
    for index in indices:
        (root / f"model-{index}").mkdir(parents=True)
    return root


def _fake_al_runner(cfg) -> None:
    """Stand in for the real MD+DFT loop: write the same artifacts it would."""
    out_dir = Path(cfg.loop.out_dir)
    iteration_dir = out_dir / "iteration_0000"
    iteration_dir.mkdir(parents=True)
    state = {
        "iteration": 0,
        "status": "complete",
        "n_candidates": 4,
        "n_selected": 2,
        "n_dft_converged": 2,
        "n_dft_failed": 0,
        "dft_backend": "qe",
        "score_min": 0.01,
        "score_max": 0.05,
        "score_mean": 0.03,
    }
    (iteration_dir / "state.json").write_text(json.dumps(state))

    frames = []
    for index in range(2):
        atoms = Atoms("Si2", positions=[[0, 0, 0], [1.36, 1.36, 1.36]], cell=[5.43] * 3, pbc=True)
        atoms.info["dft_backend"] = "qe"
        atoms.info["source_work_dir"] = f"candidate-{index}"
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=-10.5 - index,
            forces=np.array([[0.01, 0.0, 0.0], [-0.01, 0.0, 0.0]]),
        )
        frames.append(atoms)
    write(out_dir / "dataset.extxyz", frames)


def test_active_learning_evidence_reaches_every_debate_participant(tmp_path):
    catalog = _catalog(tmp_path)
    models = {}

    def factory(*, provider, model, base_url, max_tokens):
        assert provider == "vllm"
        models[model] = _FakeModel(model)
        return models[model]

    al_config = tmp_path / "al.yaml"
    al_config.write_text(_AL_CONFIG_YAML)

    result = execute_active_learning_scientific_debate(
        output=tmp_path / "output",
        al_config=al_config,
        rounds=2,
        catalog=catalog,
        models_root=_models_root(tmp_path, 0, 1),
        environment={f"MODEL_{index}_URL": f"http://node:{8000 + index}/v1" for index in range(2)},
        model_factory=factory,
        al_runner=_fake_al_runner,
    )

    assert result["status"] == "passed"
    assert result["active_learning"]["state"]["n_dft_converged"] == 2
    assert "candidate-0" in result["active_learning"]["evidence"]
    assert "candidate-1" in result["active_learning"]["evidence"]
    assert result["active_learning"]["mlip_evidence_ids"] == ["al-iteration-0000-mlip-sampling"]
    assert result["active_learning"]["dft_evidence_ids"] == [
        "al-iteration-0000-dft-frame-0001",
        "al-iteration-0000-dft-frame-0002",
    ]
    assert "Evidence ID al-iteration-0000-dft-frame-0001" in result["active_learning"]["evidence"]
    assert result["debate"]["status"] == "passed"
    assert result["debate"]["mlip_evidence_ids"] == ["al-iteration-0000-mlip-sampling"]
    assert result["debate"]["dft_evidence_ids"] == [
        "al-iteration-0000-dft-frame-0001",
        "al-iteration-0000-dft-frame-0002",
    ]
    assert result["debate"]["turn_count"] == 4
    assert all(model.calls == 3 for model in models.values())

    assert Path(result["debate"]["contributions_path"]).is_file()
    contributions = Path(result["debate"]["contributions_path"]).read_text()
    assert "supported_by_dft" in contributions
    assert "al-iteration-0000-dft-frame-0001" in contributions
    assert "supported_by_mlip" in contributions
    assert "al-iteration-0000-mlip-sampling" in contributions

    result_path = tmp_path / "output" / "active_learning_scientific_debate_result.json"
    assert json.loads(result_path.read_text())["status"] == "passed"
