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

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from ase.build import bulk
from ase.io import write


def test_deployment_assets_are_portable() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "diagnostics" / "validate_deployments.py"
    spec = importlib.util.spec_from_file_location("validate_deployments", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.validate() == []


@pytest.mark.parametrize(
    ("command", "portable"),
    [
        ('X="$(realpath -e "$1")"', False),
        ('X="$(realpath -m "$1")"', False),
        ('X="$(realpath --canonicalize-existing "$1")"', False),
        ('X="$(CDPATH= cd -P -- "$1" && pwd -P)"', True),
        ('X="$(realpath -- "$1")"', True),
    ],
)
def test_deployment_shell_avoids_gnu_only_path_resolution(tmp_path, command, portable) -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "diagnostics" / "validate_deployments.py"
    spec = importlib.util.spec_from_file_location("validate_deployments_portability", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    job = tmp_path / "job.pbs"
    job.write_text(f"#!/bin/bash\nset -e\n{command}\n")
    module.ROOT = tmp_path
    errors = module._validate_shell(job)
    assert (errors == []) is portable, errors


def test_frozen_batch_manifest_paths_are_repository_relative() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "deployments/aurora/jobs/e4-first-batch/submit_batch.py"
    spec = importlib.util.spec_from_file_location("submit_batch", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for batch, directory, manifest_name in (
        ("e3-round1-bcc", "e3-round1-bcc-01", "batch-manifest.json"),
        ("e4-first-batch", "e4-first-batch-01", "batch-manifest.json"),
        (
            "e4-first-batch",
            "e4-first-batch-01-hydragnn",
            "batch-manifest-hydragnn.json",
        ),
    ):
        manifest_path = root / f"deployments/aurora/jobs/{batch}/{manifest_name}"
        manifest = json.loads(manifest_path.read_text())
        for case in manifest["cases"]:
            assert not Path(case["pbs_script"]).is_absolute()
            assert module.resolve_repo_path(case["pbs_script"], "PBS script").is_file()
            assert not Path(case["case_dir"]).is_absolute()
            assert module.resolve_case_dir(case, manifest) == (
                root.parent / directory / "inputs" / case["calculation_id"]
            )
            assert all(
                not Path(component["source"]).is_absolute() for component in case["paw_components"]
            )


def test_batch_case_dir_rejects_symlink_escape(tmp_path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "deployments/aurora/jobs/e4-first-batch/submit_batch.py"
    spec = importlib.util.spec_from_file_location("submit_batch", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    repository = tmp_path / "matsim-agents"
    repository.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    batch_root = repository.parent / "e3-round1-bcc-01"
    batch_root.mkdir()
    (batch_root / "inputs").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(module, "REPO", repository)
    case = {
        "calculation_id": "E3-R1-BCC-0394",
        "case_dir": "../e3-round1-bcc-01/inputs/E3-R1-BCC-0394",
    }

    with pytest.raises(SystemExit, match="escapes its batch root"):
        module.resolve_case_dir(case, {"batch_id": "E3-round1-bcc-01"})


def test_mistral_tokenizer_preparation_rejects_source_as_overlay(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "deployments/aurora/setup/prepare_mistral_tokenizer.py"
    spec = importlib.util.spec_from_file_location("prepare_mistral_tokenizer", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path / "snapshot"
    model.mkdir()
    config = '{"tokenizer_class":"LlamaTokenizer","chat_template":"template"}\n'
    (model / "tokenizer_config.json").write_text(config)
    (model / "tokenizer.json").write_text("tokenizer\n")
    (model / "special_tokens_map.json").write_text("{}\n")

    with pytest.raises(ValueError, match="must differ"):
        module.prepare_tokenizer(model, model.resolve())

    assert (model / "tokenizer_config.json").read_text() == config
    assert (model / "tokenizer.json").read_text() == "tokenizer\n"
    assert not (model / "chat_template.jinja").exists()


def test_aurora_engineering_jobs_disable_scientific_portability_and_record_e1_failures() -> None:
    root = Path(__file__).resolve().parents[1]
    llm_check = (root / "deployments/aurora/jobs/job-llm-check-aurora.sh").read_text()
    assert "unset MATSIM_RUN_PORTABILITY" in llm_check

    e1 = (root / "deployments/aurora/jobs/job-e1-development-aurora.sh").read_text()
    assert "trap finalize_job EXIT" in e1
    assert e1.index("trap finalize_job EXIT") < e1.index("matsim-agents resources serve")
    assert '"job_script_status": int(os.environ["JOB_STATUS"])' in e1


def test_qwen_e1_runner_enables_xpu_graph_and_uses_graph_resource_plans() -> None:
    root = Path(__file__).resolve().parents[1]
    runner = (root / "deployments/aurora/jobs/job-e1-qwen3-235b-aurora.sh").read_text()

    assert "export VLLM_XPU_ENABLE_XPU_GRAPH=1" in runner
    assert "--enforce-eager" in runner
    assert "qwen3-235b-instruct-xpu-graph.yaml" in runner
    assert "qwen3-235b-thinking-xpu-graph.yaml" in runner

    for model in ("instruct", "thinking"):
        resources = yaml.safe_load(
            (root / f"deployments/aurora/resources/qwen3-235b-{model}-xpu-graph.yaml").read_text()
        )
        server = resources["resources"]["pools"]["llm"]["servers"][0]
        assert server["tensor_parallel_size"] == 8
        assert "--enforce-eager" not in server["extra_args"]
        graph_config_index = server["extra_args"].index("--compilation-config")
        graph_config = json.loads(server["extra_args"][graph_config_index + 1])
        assert graph_config["cudagraph_mode"] == "PIECEWISE"


def test_qwen_e1_runner_rejects_eager_resource_override(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    runner = root / "deployments/aurora/jobs/job-e1-qwen3-235b-aurora.sh"
    resources = tmp_path / "eager.yaml"
    resources.write_text("extra_args: [--enforce-eager]\n")
    env = {
        **os.environ,
        "PROJECT_ROOT": str(root),
        "E1_MODEL_KEY": "qwen3-235b-instruct-2507",
        "E1_MANIFEST": str(root / "README.md"),
        "MATSIM_RESOURCES": str(resources),
    }

    result = subprocess.run(["bash", str(runner)], env=env, capture_output=True, text=True)

    assert result.returncode == 2
    assert "cannot use an eager-mode resource plan" in result.stderr


def test_qwen_e1_runner_rejects_full_graph_resource_override(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    runner = root / "deployments/aurora/jobs/job-e1-qwen3-235b-aurora.sh"
    resources = tmp_path / "full-graph.yaml"
    resources.write_text(
        'extra_args: [--compilation-config, \'{"cudagraph_mode":"FULL_AND_PIECEWISE"}\']\n'
    )
    env = {
        **os.environ,
        "PROJECT_ROOT": str(root),
        "E1_MODEL_KEY": "qwen3-235b-instruct-2507",
        "E1_MANIFEST": str(root / "README.md"),
        "MATSIM_RESOURCES": str(resources),
    }

    result = subprocess.run(["bash", str(runner)], env=env, capture_output=True, text=True)

    assert result.returncode == 2
    assert "require PIECEWISE XPU Graphs" in result.stderr


@pytest.mark.parametrize(
    "case",
    [
        "al_zn_formate.yaml",
        "al_phosphorene.yaml",
        "al_lifepo4.yaml",
        "al_hea_fcc_cantor.yaml",
        "al_hea_bcc.yaml",
        "al_cu_bht_2d.yaml",
    ],
)
def test_perlmutter_hydragnn_examples_pass_declared_checkout(case) -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "examples/paper_cases" / case).read_text())
    assert config["mlip"]["backend"] == "hydragnn"
    assert config["mlip"]["hydragnn_root"] == "${HYDRAGNN_DIR}"


@pytest.mark.parametrize(
    "case",
    [
        "examples/active_learning/al_config.example.yaml",
        "examples/active_learning/al_config.prompt.example.yaml",
        "examples/paper_cases/al_hea_bcc_frontier.yaml",
        "examples/paper_cases/al_lifepo4_frontier.yaml",
        "examples/paper_cases/al_phosphorene_frontier.yaml",
    ],
)
def test_frontier_newhead_examples_pass_finetuning_checkout(case) -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / case).read_text())
    assert config["mlip"]["backend"] == "hydragnn"
    assert config["mlip"]["ft_repo"] == "${HYDRAGNN_FT_REPO}"
    assert "/lustre/orion/" in config["vars"]["HYDRAGNN_FT_REPO"]


def test_perlmutter_campaign_imports_current_checkout() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (
        root / "deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-perlmutter.sh"
    )
    content = script.read_text(encoding="utf-8")

    source_path_export = 'export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"'
    assert source_path_export in content
    assert content.index(source_path_export) < content.index("source '$CAMPAIGN_VENV/bin/activate'")
    assert '  uma) CAMPAIGN_VENV_DEFAULT="$REPO/.venv-uma" ;;' in content
    assert '  mace) CAMPAIGN_VENV_DEFAULT="$REPO/.venv-mace" ;;' in content

    standalone = root / "deployments/perlmutter/jobs/campaign_formula_discovery.py"
    standalone_content = standalone.read_text(encoding="utf-8")
    assert 'SOURCE_ROOT = ROOT / "src"' in standalone_content
    assert "sys.path.insert(0, str(SOURCE_ROOT))" in standalone_content


def test_perlmutter_multinode_server_extends_raylet_startup_wait() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "deployments/perlmutter/jobs/job-serve-multinode-perlmutter.sh"
    content = script.read_text(encoding="utf-8")

    assert "RAY_raylet_start_wait_time_s=${RAY_raylet_start_wait_time_s:-300}" in content


def test_vasp_campaign_preserves_explicit_method_signature() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (
        root
        / "deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-vasp-perlmutter.sh"
    )
    content = script.read_text(encoding="utf-8")

    assert (
        'MATSIM_CAMPAIGN_DFT_METHOD_SIGNATURE="${MATSIM_CAMPAIGN_DFT_METHOD_SIGNATURE:-'
        "vasp-6.6.1-pbe64-encut520-kspacing0.25-o2-triplet-v1}" in content
    )
    assert '"$MATSIM_VASP_BIN" != "$DEFAULT_VASP_BIN"' in content
    assert '"$MATSIM_VASP_POTCAR_DIR" != "$DEFAULT_VASP_POTCAR_DIR"' in content
    assert "custom VASP binary or POTCAR directory requires" in content


def test_vasp_campaign_requires_signature_for_custom_inputs(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    script = (
        root
        / "deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-vasp-perlmutter.sh"
    )
    environment = os.environ.copy()
    environment.update(
        PROJECT_ROOT=str(tmp_path),
        MATSIM_VASP_BIN=str(tmp_path / "custom-vasp"),
        MATSIM_VASP_POTCAR_DIR=str(tmp_path / "custom-potcars"),
    )
    environment.pop("MATSIM_CAMPAIGN_DFT_METHOD_SIGNATURE", None)

    result = subprocess.run(
        ["bash", str(script)],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "custom VASP binary or POTCAR directory requires" in result.stderr


def test_perlmutter_campaign_exposes_adaptive_acquisition_controls() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (
        root / "deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-perlmutter.sh"
    )
    content = script.read_text(encoding="utf-8")

    assert (
        '--acquisition-mode \\"\\${MATSIM_CAMPAIGN_ACQUISITION_MODE:-insertion-order}\\"' in content
    )
    assert '--lambda-initial \\"\\${MATSIM_CAMPAIGN_LAMBDA_INITIAL:-0.5}\\"' in content
    assert '--maximum-per-relaxed-family \\"\\${MATSIM_CAMPAIGN_MAX_PER_FAMILY:-1}\\"' in content
    assert (
        '--reserved-dft-per-formula \\"\\${MATSIM_CAMPAIGN_RESERVED_DFT_PER_FORMULA:-0}\\"'
        in content
    )
    assert "\\${MATSIM_CAMPAIGN_STOPPING_ARGS:-}" in content
    assert "\\${MATSIM_CAMPAIGN_FINAL_REVIEW_ARGS:-}" in content
    assert (
        "--degeneracy-tolerance-ev-per-atom "
        '\\"\\${MATSIM_CAMPAIGN_DEGENERACY_TOLERANCE_EV_PER_ATOM:-0.01}\\"' in content
    )
    assert "--expand-unary-polymorphs" in content
    assert '--unary-random "${MATSIM_CAMPAIGN_UNARY_RANDOM:-50}"' in content
    assert '--surrogate-minimum-unique-unary "${MATSIM_CAMPAIGN_MIN_UNIQUE_UNARY:-2}"' in content


def test_perlmutter_campaign_supports_debate_only_and_mlip_only_modes() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (
        root / "deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-perlmutter.sh"
    )
    content = script.read_text(encoding="utf-8")

    discovery_call = content.index("campaign_formula_discovery.py")
    debate_exit = content.index(
        'if [[ "$CAMPAIGN_MODE" == "debate-only" || "$CAMPAIGN_MODE" == "single-llm-once" ]]',
        discovery_call,
    )
    execution_call = content.index("campaign_execute.py")
    assert discovery_call < debate_exit < execution_call
    assert '[[ "$CAMPAIGN_MODE" == "single-llm-once" ]] && EXPECTED_NODES=1' in content
    assert "single-llm-once) LAYOUT=campaign-panel-single.yaml ;;" in content
    assert "debate-only) LAYOUT=campaign-panel-debate.yaml ;;" in content
    assert 'resources serve "$RESOURCES"' in content
    assert content.index('resources serve "$RESOURCES"') < discovery_call
    assert "DISCOVERY_ARGS+=(--single-call)" in content
    assert (
        '[[ "$CAMPAIGN_MODE" == "debate-only" || "$CAMPAIGN_MODE" == '
        '"single-llm-once" ]]' in content
    )
    assert (
        'EXECUTION_ARGS=(--execution-mode "$CAMPAIGN_MODE" ${MLIP_ARGS[@]+"${MLIP_ARGS[@]}"})'
        in content
    )
    assert 'MLIP_ARGS=(--mlip-config "$MLIP_CONFIG")' in content
    assert 'campaign_mlip_backend "$REPO" "$PYTHON" "${MLIP_CONFIG:-$AL_CONFIG}"' in content
    assert '[[ "$CAMPAIGN_MODE" == "dft" ]] && EXECUTION_ARGS+=(--approve-dft)' in content
    assert '[[ "$CAMPAIGN_MODE" == "dft" && "${MATSIM_CAMPAIGN_DFT_REFINE:-1}"' in content
    assert '[[ "$CAMPAIGN_MODE" == "dft" && "${MATSIM_CAMPAIGN_RETRAIN:-0}"' in content

    executor_path = root / "deployments/perlmutter/jobs/campaign_execute.py"
    spec = importlib.util.spec_from_file_location("campaign_execute_deployment", executor_path)
    assert spec is not None and spec.loader is not None
    executor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(executor)
    assert executor.WorkflowStatus.FAILED == "failed"


def test_reference_preparation_deduplicates_unary_polymorphs(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "deployments/perlmutter/jobs/prepare_nb_ta_o_references.py"
    spec = importlib.util.spec_from_file_location("prepare_nb_ta_o_references", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    bcc = tmp_path / "bcc.extxyz"
    bcc_copy = tmp_path / "bcc-copy.extxyz"
    fcc = tmp_path / "fcc.extxyz"
    write(bcc, bulk("Nb", "bcc", a=3.3))
    write(bcc_copy, bulk("Nb", "bcc", a=3.3))
    write(fcc, bulk("Nb", "fcc", a=3.3))
    phases = {
        "Nb-bcc": {"formula": "Nb", "path": str(bcc)},
        "Nb-bcc-copy": {"formula": "Nb", "path": str(bcc_copy)},
        "Nb-fcc": {"formula": "Nb", "path": str(fcc)},
    }

    retained, duplicates = module._deduplicate_unary_phases(phases)

    assert list(retained) == ["Nb-bcc", "Nb-fcc"]
    assert duplicates == ["Nb-bcc-copy"]


def test_reference_preparation_merges_curated_before_generated_unary_dedup(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    script = root / "deployments/perlmutter/jobs/prepare_nb_ta_o_references.py"
    spec = importlib.util.spec_from_file_location("prepare_curated_references", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    curated_structure = tmp_path / "curated-nb.extxyz"
    write(curated_structure, bulk("Nb", "bcc", a=3.3))
    curated_manifest = tmp_path / "curated.json"
    curated_manifest.write_text(
        json.dumps(
            {
                "phases": {
                    "curated-Nb": {
                        "formula": "Nb",
                        "path": curated_structure.name,
                        "settings": {"custom": "retained"},
                    }
                }
            }
        )
    )
    monkeypatch.setattr(
        module,
        "generate_seeds",
        lambda composition, *_args, **_kwargs: (
            [
                SimpleNamespace(
                    source="prototype",
                    structure_path=str(curated_structure),
                    candidate_id="copy",
                    prototype_id="bcc",
                    space_group=229,
                    random_seed=None,
                )
            ]
            if composition.formula == "Nb"
            else []
        ),
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--output-dir",
            str(output),
            "--competing-formulas",
            "--expand-unary-polymorphs",
            "--curated-manifest",
            str(curated_manifest),
        ],
    )
    assert module.main() == 0
    result = json.loads((output / "reference_structures.json").read_text())
    assert list(result["phases"])[0] == "curated-Nb"
    assert result["phases"]["curated-Nb"]["settings"] == {"custom": "retained"}
    assert set(result["generation"]["duplicate_unary_phases_removed"]) == {"Nb", "Nb-aflow-0000"}


def test_perlmutter_campaign_requires_held_out_validation_for_promotion() -> None:
    root = Path(__file__).resolve().parents[1]
    job = (
        root / "deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-perlmutter.sh"
    ).read_text(encoding="utf-8")
    executor = (root / "deployments/perlmutter/jobs/campaign_execute.py").read_text(
        encoding="utf-8"
    )

    assert "MATSIM_CAMPAIGN_PROMOTION_VALIDATION_FRACTION" in job
    assert "--promotion-validation-set" in job
    assert "--promotion-max-energy-mae" in job
    assert "--promotion-max-force-mae" in job
    assert "--promotion-max-relative-regression" not in job
    assert "MATSIM_CAMPAIGN_PROMOTION_MIN_RELATIVE_IMPROVEMENT:-0.05" in job
    assert "--promotion-min-relative-improvement" in job
    assert "promotion_min_relative_improvement=args.promotion_min_relative_improvement" in executor
    assert "--promotion-validation-fraction" in executor
    assert "args.promotion_validation_fraction <= 0" in executor
    phase_policy = executor.split("phase_policy = PhaseExplorationPolicy(", 1)[1].split(
        "formula_runner =", 1
    )[0]
    assert "promote_model=args.promote_model" in phase_policy
    assert "promotion_approved=args.approve_model_promotion" in phase_policy


@pytest.mark.parametrize(
    "manifest",
    [
        {"phases": {"Nb": "/tmp/Nb.extxyz"}},
        {"schema_version": 2, "phases": {"Nb": "/tmp/Nb.extxyz"}},
        {
            "schema_version": 2,
            "phases": {"Nb": {"formula": "Nb", "path": "/tmp/Nb.extxyz"}},
        },
        {
            "schema_version": 2,
            "phases": {
                "Nb": {
                    "phase_id": "Nb",
                    "formula": "Nb",
                    "path": "/tmp/Nb.extxyz",
                    "legacy": True,
                }
            },
        },
    ],
)
def test_campaign_executor_rejects_legacy_or_invalid_reference_manifests(
    tmp_path, monkeypatch, manifest
) -> None:
    import json
    from types import SimpleNamespace

    from matsim_agents.workflows.active_learning.config import ALConfig
    from matsim_agents.workflows.multi_formula.state import CampaignState

    root = Path(__file__).resolve().parents[1]
    executor_path = root / "deployments/perlmutter/jobs/campaign_execute.py"
    spec = importlib.util.spec_from_file_location("campaign_execute_manifest_test", executor_path)
    assert spec and spec.loader
    executor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(executor)

    campaign_state = tmp_path / "campaign.json"
    campaign_state.touch()
    al_config = tmp_path / "al.yaml"
    al_config.touch()
    reference_manifest = tmp_path / "references.json"
    reference_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        CampaignState,
        "load",
        lambda _path: SimpleNamespace(budget=SimpleNamespace(), reference_energies=None),
    )
    monkeypatch.setattr(
        ALConfig,
        "from_yaml",
        lambda _path, **_kwargs: SimpleNamespace(
            dft=SimpleNamespace(backend="qe"),
            trainer=SimpleNamespace(
                validation_reference_set=None,
                training_references=None,
            ),
        ),
    )

    with pytest.raises(SystemExit) as error:
        executor.main(
            [
                "--campaign-state",
                str(campaign_state),
                "--al-config",
                str(al_config),
                "--model",
                "reviewer",
                "openai",
                "model",
                "",
                "--approve-dft",
                "--dft-reference-structures",
                str(reference_manifest),
                "--dft-method-signature",
                "qe-test-v1",
            ]
        )
    assert error.value.code == 2


def test_bounded_campaign_settings_cover_all_scientific_stages(monkeypatch) -> None:
    from matsim_agents.workflows.active_learning.config import ALConfig

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PROJECT_ROOT", str(root))
    config = ALConfig.from_yaml(
        root / "deployments/perlmutter/jobs/config/campaign-nb-ta-o-uma-qe-bounded.yaml"
    )
    assert config.acquisition.strategy == "mc_dropout"
    assert config.acquisition.n_select == 10
    assert config.trainer.validation_fraction == 0.2
    assert config.dft.qe.ecutwfc_ry == 80
    assert config.dft.qe.ecutrho_ry == 640
    script = (root / "deployments/perlmutter/jobs/submit-nb-ta-o-combined-bounded.sh").read_text()
    for setting in (
        "MATSIM_CAMPAIGN_MODE=dft",
        "MATSIM_CAMPAIGN_MAX_DFT=64",
        "MATSIM_CAMPAIGN_MAX_CANDIDATES=3",
        "MATSIM_CAMPAIGN_RETRAIN=1",
        "MATSIM_CAMPAIGN_PROMOTE_MODEL=1",
        "MATSIM_CAMPAIGN_PROMOTION_VALIDATION_FRACTION=0.2",
        "MATSIM_CAMPAIGN_PROMOTION_MIN_EVALUATED_FRAMES=2",
        "MATSIM_CAMPAIGN_CONTINUE_ON_PROMOTION_REJECTION=1",
        "MATSIM_CAMPAIGN_DFT_REFINE=1",
        "MATSIM_CAMPAIGN_DFT_REFINE_CANDIDATES=2",
        "MATSIM_CAMPAIGN_SURROGATE_HULL=1",
        "configure_uma_model_artifacts",
        "-N 16 -t 06:00:00",
    ):
        assert setting in script


@pytest.mark.parametrize(
    ("mode", "backend", "mlip", "refine", "workflow"),
    [
        ("dft", "qe", "uma", "1", "7llm-uma-al-qe-hull"),
        ("dft", "vasp", "mace", "1", "7llm-mace-al-vasp-hull"),
        ("dft", "qe", "hydragnn", "0", "7llm-hydragnn-al-qe"),
        ("mlip-only", "qe", "mace", "0", "7llm-mace-screen"),
        ("mlip-only", "qe", "uma", "0", "7llm-uma-screen"),
        ("mlip-only", "qe", "hydragnn", "0", "7llm-hydragnn-screen"),
        ("debate-only", "qe", "", "0", "7llm-debate"),
        ("single-llm-once", "qe", "", "0", "1llm-debate"),
    ],
)
def test_campaign_descriptive_run_naming(tmp_path, mode, backend, mlip, refine, workflow):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "test",
        ],
        check=True,
        capture_output=True,
    )
    sha = subprocess.check_output(
        ["git", "-C", str(tmp_path), "rev-parse", "--short=7", "HEAD"], text=True
    ).strip()
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("MATSIM_CAMPAIGN_") or key.startswith("GIT_"):
            del env[key]
    env["MATSIM_CAMPAIGN_DFT_REFINE"] = refine
    env["MATSIM_CAMPAIGN_RUN_TAG"] = "obsolete-custom-tag"
    command = (
        'source "$1"; configure_campaign_run_name "$2" "$3" "$4" "$5"; '
        'printf "%s--j12345|%s" "$MATSIM_CAMPAIGN_RUN_TAG" '
        '"$MATSIM_CAMPAIGN_SOURCE_DIRTY"'
    )
    args = [
        "bash",
        "-eu",
        "-c",
        command,
        "test",
        str(root / "deployments/perlmutter/setup/campaign-naming.sh"),
        str(tmp_path),
        mode,
        backend,
        mlip,
    ]
    assert subprocess.check_output(args, env=env, text=True) == (
        f"nb-ta-o--{workflow}--{sha}--j12345|0"
    )
    (tmp_path / "untracked.txt").touch()
    assert subprocess.check_output(args, env=env, text=True).endswith("--j12345|1")

    env["MATSIM_CAMPAIGN_SOURCE_REVISION"] = subprocess.check_output(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True
    ).strip()
    env["MATSIM_CAMPAIGN_SOURCE_DIRTY"] = "0"
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "later",
        ],
        check=True,
        capture_output=True,
    )
    assert subprocess.check_output(args, env=env, text=True) == (
        f"nb-ta-o--{workflow}--{sha}--j12345|0"
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ("campaign-nb-ta-o-uma-qe.yaml", "uma"),
        ("campaign-nb-ta-o-uma-vasp.yaml", "uma"),
        ("campaign-nb-ta-o-mace-omat-qe.yaml", "mace"),
        ("campaign-nb-ta-o-hydragnn-qe.yaml", "hydragnn"),
    ],
)
def test_campaign_run_name_uses_the_configured_mlip_backend(config, expected):
    import sys

    root = Path(__file__).resolve().parents[1]
    command = 'source "$1"; campaign_mlip_backend "$2" "$3" "$4"'
    output = subprocess.check_output(
        [
            "bash",
            "-eu",
            "-c",
            command,
            "test",
            str(root / "deployments/perlmutter/setup/campaign-naming.sh"),
            str(root),
            sys.executable,
            str(root / "deployments/perlmutter/jobs/config" / config),
        ],
        env={
            **os.environ,
            "PROJECT_ROOT": str(root),
            "HYDRAGNN_BEST6_LOGDIR": "/weights/BEST6",  # exported by hydragnn-env.sh
        },
        text=True,
    )
    assert output.strip() == expected


@pytest.mark.parametrize("mode", ["dft", "mlip-only"])
def test_campaign_run_name_requires_the_mlip_backend(tmp_path, mode):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    result = subprocess.run(
        [
            "bash",
            "-u",
            "-c",
            'source "$1"; configure_campaign_run_name "$2" "$3" qe',
            "test",
            str(root / "deployments/perlmutter/setup/campaign-naming.sh"),
            str(tmp_path),
            mode,
        ],
        env={
            **{key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
            "MATSIM_CAMPAIGN_SOURCE_REVISION": "0" * 40,
            "MATSIM_CAMPAIGN_SOURCE_DIRTY": "0",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0


def test_campaign_execution_has_only_backend_agnostic_modes():
    root = Path(__file__).resolve().parents[1]
    executor_path = root / "deployments/perlmutter/jobs/campaign_execute.py"
    spec = importlib.util.spec_from_file_location("campaign_execute_modes", executor_path)
    assert spec is not None and spec.loader is not None
    executor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(executor)
    with pytest.raises(SystemExit):
        executor.main(
            [
                "--campaign-state",
                "missing.json",
                "--al-config",
                "missing.yaml",
                "--model",
                "a",
                "vllm",
                "m",
                "http://localhost",
                "--execution-mode",
                "uma-only",
            ]
        )
    script = (
        root / "deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-perlmutter.sh"
    ).read_text()
    assert "uma-only" not in script


def test_campaign_launcher_uses_new_names_without_legacy_branch():
    root = Path(__file__).resolve().parents[1]
    job = (
        root / "deployments/perlmutter/jobs/job-campaign-formula-discovery-all-models-perlmutter.sh"
    ).read_text()
    assert 'RUN_NAME="${CAMPAIGN_RUN_TAG}--j${SLURM_JOB_ID}"' in job
    assert "MATSIM_CAMPAIGN_RUN_NAMING" not in job
    assert 'source "$REPO/deployments/perlmutter/setup/campaign-naming.sh"' in job
    assert '>"$OUTPUT/run_identity.txt"' in job.replace(" > ", ">")


def _module_source(root: Path, module: str) -> Path | None:
    base = root / "src" / Path(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _top_level_names(path: Path) -> set[str]:
    import ast

    names: set[str] = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def test_shell_embedded_matsim_imports_resolve() -> None:
    """Python embedded in launchers/scripts must use existing matsim_agents paths."""
    import re

    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.run(
        ["git", "ls-files", "deployments", "scripts"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    from_re = re.compile(r"from\s+(matsim_agents(?:\.\w+)*)\s+import\s+(\([^)]*\)|[^\n#]+)")
    module_re = re.compile(r"(?:-m|^\s*import)\s+(matsim_agents(?:\.\w+)+)", re.M)
    problems = []
    for name in tracked:
        if not name.endswith(".sh"):
            continue
        text = (root / name).read_text(errors="ignore")
        for match in module_re.finditer(text):
            if _module_source(root, match.group(1)) is None:
                problems.append(f"{name}: no module {match.group(1)}")
        for match in from_re.finditer(text):
            module = match.group(1)
            source = _module_source(root, module)
            if source is None:
                problems.append(f"{name}: no module {module}")
                continue
            defined = _top_level_names(source)
            for item in match.group(2).strip("()").replace("\n", ",").split(","):
                symbol = item.split(" as ")[0].strip()
                if not symbol or symbol == "*":
                    continue
                if symbol not in defined and _module_source(root, f"{module}.{symbol}") is None:
                    problems.append(f"{name}: {module} has no {symbol}")
    assert problems == []


def test_benchmark_batch_scripts_are_syntax_checked(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "diagnostics" / "validate_deployments.py"
    spec = importlib.util.spec_from_file_location("validate_deployments_benchmarks", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "benchmarks" / "x").mkdir(parents=True)
    (tmp_path / "benchmarks" / "x" / "job.sbatch").write_text("#!/bin/bash\nif then\n")
    module.ROOT = tmp_path
    module.BENCHMARKS = tmp_path / "benchmarks"
    module.DEPLOYMENTS = tmp_path / "deployments"
    errors = module.validate()
    assert any("job.sbatch: bash -n failed" in error for error in errors), errors
