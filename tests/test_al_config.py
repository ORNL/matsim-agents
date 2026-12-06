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

"""Unit tests for the active-learning configuration loader.

Covers:
* `ALConfig.from_yaml` end-to-end round-trip on a minimal valid config.
* Variable substitution: `${VAR}`, `${VAR:-default}`, `${VAR:?msg}`,
  the inline `vars:` block, env-overrides-vars precedence, and
  iterative resolution of nested references.
* Validators: `dft.backend` requires the matching sub-block;
  `acquisition.strategy='ensemble'` requires `mlip.ensemble_models`.
* The removed top-level `hydragnn:`/`vasp:` and `md.seed_structures:` layout is rejected.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest
import yaml
from pydantic import ValidationError

from matsim_agents.backends.dft.config import DFTConfig, QEBackendConfig
from matsim_agents.execution.allocation import Allocation
from matsim_agents.workflows.active_learning import ALConfig
from matsim_agents.workflows.active_learning.labelling import _dft_method_signature


@pytest.fixture
def nb2o5_qe_mace_example(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    inputs = {
        "MACE_CHECKPOINT": "initial.model",
        "ELEMENTAL_REFERENCE_MANIFEST": "references.json",
        "NB2O5_QE_VALIDATION_SET": "heldout.extxyz",
    }
    for variable, filename in inputs.items():
        path = tmp_path / filename
        path.touch()
        monkeypatch.setenv(variable, str(path))
    for variable, value in {
        "PROJ_ROOT": str(root),
        "PW_BIN": str(tmp_path / "pw.x"),
        "PSEUDO_DIR": str(tmp_path),
        "NB_UPF": "Nb.UPF",
        "O_UPF": "O.UPF",
        "NB2O5_PROMOTION_APPROVED": "true",
        "NB2O5_AL_RUN_DIR": str(tmp_path / "run"),
    }.items():
        monkeypatch.setenv(variable, value)
    return root / "examples/active_learning/nb2o5_qe_mace.yaml"


def test_nb2o5_qe_mace_example_config(nb2o5_qe_mace_example):
    """Schema/placement only: fixture files are not scientific DFT evidence."""
    cfg = ALConfig.from_yaml(nb2o5_qe_mace_example)
    assert cfg.mlip.backend == "mace"
    assert cfg.mlip.family == "checkpoint"
    assert cfg.md.seed_source.compositions == ["Nb2O5"]
    assert cfg.random_seed == 20261113
    assert cfg.dft.backend == "qe"
    assert cfg.dft.qe.pseudopotentials == {"Nb": "Nb.UPF", "O": "O.UPF"}
    assert cfg.dft.qe.extra_control == {"tstress": True, "tprnfor": True}
    assert cfg.trainer.enabled and cfg.trainer.promote_model
    assert cfg.trainer.promotion_approved
    assert cfg.trainer.finetune_mode == "lora"
    assert cfg.trainer.start_from == "incumbent"
    assert cfg.trainer.validation_fraction == 0
    assert cfg.trainer.validation_set.is_file()
    assert cfg.trainer.validation_reference_set.is_file()
    assert cfg.mlip.fine_tuner_module == "matsim_agents.backends.mlip.training.finetune_mace"
    assert cfg.trainer.train_launcher is None
    assert cfg.loop.n_iterations == 3
    assert cfg.acquisition.n_select * cfg.loop.n_iterations == cfg.loop.max_dft_calculations == 12
    placement = cfg.resources.resolve(
        Allocation(scheduler="slurm", nodes=("example-node",), gpus_per_node=4)
    )
    for pool in ("mlip", "dft", "training"):
        assert placement.pool(pool).device_count == 1
        assert placement.pool(pool).hosts == ["example-node"]
    assert placement.shares_devices("mlip", ["dft", "training"])
    assert placement.shares_devices("training", ["dft"])


@pytest.mark.parametrize(
    ("variable", "reason"),
    [
        ("MACE_CHECKPOINT", "MACE_CHECKPOINT"),
        ("ELEMENTAL_REFERENCE_MANIFEST", "provide DFT-labelled elemental JSON manifest"),
        ("NB2O5_QE_VALIDATION_SET", "NB2O5_QE_VALIDATION_SET"),
        ("NB2O5_PROMOTION_APPROVED", "NB2O5_PROMOTION_APPROVED"),
    ],
)
def test_nb2o5_qe_mace_example_requires_inputs(
    nb2o5_qe_mace_example, monkeypatch, variable, reason
):
    monkeypatch.delenv(variable)
    with pytest.raises(ValueError, match=reason):
        ALConfig.from_yaml(nb2o5_qe_mace_example)


def test_nb2o5_qe_mace_example_requires_promotion_approval(nb2o5_qe_mace_example, monkeypatch):
    monkeypatch.setenv("NB2O5_PROMOTION_APPROVED", "false")
    with pytest.raises(ValidationError, match="promotion_approved=True"):
        ALConfig.from_yaml(nb2o5_qe_mace_example)


def _write(tmp_path: Path, name: str, body: str) -> Path:
    p = tmp_path / name
    p.write_text(dedent(body))
    return p


def _minimal_yaml(
    *,
    backend: str = "vasp",
    strategy: str = "random",
    ensemble_models: str = "",
    seeds_block: str = "      - __SEED_PATH__",
) -> str:
    """Return a syntactically valid AL config YAML body.

    Uses ``${...}`` placeholders for env-resolved paths and a literal
    ``__SEED_PATH__`` sentinel for the on-disk seed file (so callers can
    swap it in via ``str.replace()`` without colliding with f-string /
    .format() escaping of ``${...}``).
    """
    ensemble = ""
    if ensemble_models:
        ensemble = "  ensemble_models:\n" + "".join(
            f"  {line}\n" for line in ensemble_models.splitlines()
        )

    return (
        "random_seed: 0\n"
        "mlip:\n"
        "  backend: hydragnn\n"
        "  logdir: ${LOGDIR}\n"
        f"{ensemble}"
        "md:\n"
        "  seed_source:\n"
        "    kind: paths\n"
        "    paths:\n"
        f"{seeds_block}\n"
        "  n_steps: 50\n"
        "acquisition:\n"
        f"  strategy: {strategy}\n"
        "  n_select: 4\n"
        "dft:\n"
        f"  backend: {backend}\n"
        "  vasp:\n"
        "    vasp_bin: ${VASP_BIN}\n"
        "    vasp_wrapper: ${VASP_WRAPPER}\n"
        "    incar_template: ${INCAR}\n"
        "    potcar_dir: ${POTCAR_DIR}\n"
        "trainer:\n"
        "  enabled: false\n"
        "loop:\n"
        "  n_iterations: 1\n"
        "  out_dir: ${OUT_DIR}\n"
        f"{RESOURCES_YAML}"
    )


RESOURCES_YAML = (
    "resources:\n"
    "  preset: perlmutter-gpu\n"
    "  pools:\n"
    "    dft: {nodes: all, share_with: [training]}\n"
    "    training: {share_with: [dft]}\n"
)


# --------------------------------------------------------------------------- #
# Helpers shared by tests                                                     #
# --------------------------------------------------------------------------- #


@pytest.fixture
def required_paths(tmp_path: Path) -> dict[str, str]:
    """A set of stub files / dirs that satisfy pydantic Path validation."""
    seed = tmp_path / "seed.vasp"
    seed.write_text("dummy POSCAR\n")
    vasp_bin = tmp_path / "vasp_std"
    vasp_bin.write_text("#!/bin/bash\n")
    wrapper = tmp_path / "wrap.sh"
    wrapper.write_text("#!/bin/bash\n")
    incar = tmp_path / "INCAR.template"
    incar.write_text("ENCUT = 520\n")
    potcar_dir = tmp_path / "potcars"
    potcar_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    return {
        "LOGDIR": str(tmp_path / "logdir"),
        "VASP_BIN": str(vasp_bin),
        "VASP_WRAPPER": str(wrapper),
        "INCAR": str(incar),
        "POTCAR_DIR": str(potcar_dir),
        "OUT_DIR": str(out_dir),
        "seed_path": str(seed),
    }


# --------------------------------------------------------------------------- #
# Round-trip                                                                  #
# --------------------------------------------------------------------------- #


def test_from_yaml_minimal_round_trip(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    cfg_path = _write(tmp_path, "al.yaml", body)

    for k, v in required_paths.items():
        if k != "seed_path":
            monkeypatch.setenv(k, v)

    cfg = ALConfig.from_yaml(cfg_path)

    assert cfg.dft.backend == "vasp"
    assert cfg.dft.vasp is not None
    assert str(cfg.dft.vasp.vasp_bin) == required_paths["VASP_BIN"]
    assert str(cfg.mlip.logdir) == required_paths["LOGDIR"]
    assert cfg.acquisition.strategy == "random"
    assert cfg.md.seed_source.kind == "paths"
    assert len(cfg.md.seed_source.paths) == 1
    assert cfg.loop.n_iterations == 1


PROMOTION_EXAMPLES = [
    path
    for directory in ("active_learning", "paper_cases")
    for path in sorted(
        (Path(__file__).resolve().parents[1] / "examples" / directory).glob("*.yaml")
    )
    if yaml.safe_load(path.read_text()).get("trainer", {}).get("promote_model")
]


@pytest.mark.parametrize("example", PROMOTION_EXAMPLES, ids=lambda path: path.name)
def test_promotion_examples_require_elemental_manifest(
    example, tmp_path, required_paths, monkeypatch, elemental_manifest
):
    trainer = yaml.safe_load(example.read_text())["trainer"]
    assert trainer["validation_reference_set"] == (
        "${ELEMENTAL_REFERENCE_MANIFEST:?provide DFT-labelled elemental JSON manifest}"
    )
    assert trainer.get("validation_fraction", 0) > 0 or trainer.get("validation_set")
    trainer.pop("train_launcher", None)
    if "validation_set" in trainer:
        validation = tmp_path / "heldout.extxyz"
        validation.touch()
        trainer["validation_set"] = str(validation)
    monkeypatch.setenv("NB2O5_PROMOTION_APPROVED", "true")
    monkeypatch.setenv("E3_QE_PROMOTION_APPROVED", "true")
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    config_path = _write(
        tmp_path, "promotion.yaml", body + yaml.safe_dump({"trainer": trainer}, width=1000)
    )
    for name, value in required_paths.items():
        if name != "seed_path":
            monkeypatch.setenv(name, value)
    monkeypatch.delenv("ELEMENTAL_REFERENCE_MANIFEST", raising=False)
    with pytest.raises(ValueError, match="provide DFT-labelled elemental JSON manifest"):
        ALConfig.from_yaml(config_path)
    manifest = elemental_manifest({"Si": -1.0})
    monkeypatch.setenv("ELEMENTAL_REFERENCE_MANIFEST", str(manifest))
    cfg = ALConfig.from_yaml(config_path)
    assert cfg.trainer.validation_reference_set == manifest
    assert cfg.trainer.promote_model


def test_hydragnn_al_examples_use_native_single_process_finetuner():
    examples = [
        path
        for directory in ("active_learning", "paper_cases")
        for path in sorted(
            (Path(__file__).resolve().parents[1] / "examples" / directory).glob("*.yaml")
        )
        if yaml.safe_load(path.read_text()).get("trainer", {}).get("enabled") not in (None, False)
        and yaml.safe_load(path.read_text()).get("mlip", {}).get("backend") == "hydragnn"
    ]

    assert examples
    repo_root = Path(__file__).resolve().parents[1]
    for example in examples:
        config = yaml.safe_load(example.read_text())
        trainer = config["trainer"]
        # The fine-tuning recipe belongs to the mlip block, not the trainer.
        assert config["mlip"]["fine_tuner"] == "finetune_hydragnn_newhead", example
        assert "train_script" not in trainer, example
        assert "nodes_for_train" not in trainer and "ranks_per_node" not in trainer, example
        training = config["resources"]["pools"]["training"]
        assert training["nodes"] == 1 and training["devices"] == 1, example
        launcher = config.get("vars", {}).get("TRAIN_LAUNCHER", trainer["train_launcher"])
        launcher_path = Path(launcher.replace("${PROJ_ROOT}", str(repo_root)))
        assert launcher_path.is_file(), example


# --------------------------------------------------------------------------- #
# Variable substitution                                                       #
# --------------------------------------------------------------------------- #


def test_default_syntax_used_when_env_unset(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`${VAR:-default}` falls back when env is unset."""
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    # Replace ${OUT_DIR} with the default-syntax form
    body = body.replace("${OUT_DIR}", "${OUT_DIR:-" + required_paths["OUT_DIR"] + "}")
    cfg_path = _write(tmp_path, "al.yaml", body)

    monkeypatch.delenv("OUT_DIR", raising=False)
    for k, v in required_paths.items():
        if k not in ("seed_path", "OUT_DIR"):
            monkeypatch.setenv(k, v)

    cfg = ALConfig.from_yaml(cfg_path)
    assert str(cfg.loop.out_dir) == required_paths["OUT_DIR"]


def test_required_syntax_raises_when_unset(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`${VAR}` (no modifier) must raise if unset."""
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    cfg_path = _write(tmp_path, "al.yaml", body)

    monkeypatch.delenv("OUT_DIR", raising=False)
    for k, v in required_paths.items():
        if k not in ("seed_path", "OUT_DIR"):
            monkeypatch.setenv(k, v)

    with pytest.raises(ValueError, match=r"undefined variable \$\{OUT_DIR\}"):
        ALConfig.from_yaml(cfg_path)


def test_error_syntax_raises_with_message(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`${VAR:?msg}` raises with the user-supplied message."""
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    body = body.replace("${OUT_DIR}", "${OUT_DIR:?please set OUT_DIR}")
    cfg_path = _write(tmp_path, "al.yaml", body)

    monkeypatch.delenv("OUT_DIR", raising=False)
    for k, v in required_paths.items():
        if k not in ("seed_path", "OUT_DIR"):
            monkeypatch.setenv(k, v)

    with pytest.raises(ValueError, match=r"please set OUT_DIR"):
        ALConfig.from_yaml(cfg_path)


def test_inline_vars_block_and_iterative_resolution(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`vars:` block is consumed before validation and resolves nested refs."""
    # Force the vars block to define VASP_BIN as ${PROJ_ROOT}/vasp_std so we
    # confirm iterative substitution works.
    proj_root = tmp_path
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    body = (
        f"vars:\n"
        f"  PROJ_ROOT: {proj_root}\n"
        f"  VASP_BIN: ${{PROJ_ROOT}}/vasp_std\n"
        f"  VASP_WRAPPER: ${{PROJ_ROOT}}/wrap.sh\n"
        f"  INCAR: ${{PROJ_ROOT}}/INCAR.template\n"
        f"  POTCAR_DIR: ${{PROJ_ROOT}}/potcars\n"
        f"  OUT_DIR: ${{PROJ_ROOT}}/out\n"
        f"  LOGDIR: ${{PROJ_ROOT}}/logdir\n"
    ) + body
    cfg_path = _write(tmp_path, "al.yaml", body)

    # Make sure no env var leaks in.
    for k in ("PROJ_ROOT", "VASP_BIN", "OUT_DIR", "LOGDIR"):
        monkeypatch.delenv(k, raising=False)

    cfg = ALConfig.from_yaml(cfg_path)
    assert str(cfg.dft.vasp.vasp_bin) == str(proj_root / "vasp_std")
    assert str(cfg.loop.out_dir) == str(proj_root / "out")
    # `vars` itself must NOT appear in the parsed model.
    assert "vars" not in cfg.model_dump()


def test_env_overrides_vars_block(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """os.environ takes precedence over the inline `vars:` defaults."""
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    body = ("vars:\n  OUT_DIR: /this/should/be/overridden\n") + body
    cfg_path = _write(tmp_path, "al.yaml", body)

    for k, v in required_paths.items():
        if k != "seed_path":
            monkeypatch.setenv(k, v)

    cfg = ALConfig.from_yaml(cfg_path)
    assert str(cfg.loop.out_dir) == required_paths["OUT_DIR"]


# --------------------------------------------------------------------------- #
# Validators                                                                  #
# --------------------------------------------------------------------------- #


def test_qe_backend_requires_qe_block(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting `dft.backend: qe` without a `dft.qe:` block must fail."""
    body = _minimal_yaml(backend="qe").replace("__SEED_PATH__", required_paths["seed_path"])
    cfg_path = _write(tmp_path, "al.yaml", body)

    for k, v in required_paths.items():
        if k != "seed_path":
            monkeypatch.setenv(k, v)

    with pytest.raises(ValueError, match=r"dft\.backend='qe' requires a dft\.qe block"):
        ALConfig.from_yaml(cfg_path)


def test_ensemble_strategy_requires_ensemble_models(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`acquisition.strategy='ensemble'` without ensemble_models must fail."""
    body = _minimal_yaml(strategy="ensemble").replace("__SEED_PATH__", required_paths["seed_path"])
    cfg_path = _write(tmp_path, "al.yaml", body)

    for k, v in required_paths.items():
        if k != "seed_path":
            monkeypatch.setenv(k, v)

    with pytest.raises(ValueError, match=r"ensemble"):
        ALConfig.from_yaml(cfg_path)

    member = str(tmp_path / "member-logdir")
    body = _minimal_yaml(strategy="ensemble", ensemble_models=f"- {member}").replace(
        "__SEED_PATH__", required_paths["seed_path"]
    )
    cfg = ALConfig.from_yaml(_write(tmp_path, "al-ensemble.yaml", body))
    assert cfg.mlip.ensemble_models == [member]


def test_dft_method_signature_excludes_operational_settings(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    cfg_path = _write(tmp_path, "al.yaml", body)
    for key, value in required_paths.items():
        if key != "seed_path":
            monkeypatch.setenv(key, value)
    cfg = ALConfig.from_yaml(cfg_path)
    potcar_dir = Path(required_paths["POTCAR_DIR"])
    for element in ("Nb", "O"):
        element_dir = potcar_dir / element
        element_dir.mkdir()
        (element_dir / "POTCAR").write_text(element)
    operational_change = cfg.model_copy(deep=True)
    assert operational_change.dft.vasp is not None
    operational_change.dft.vasp.vasp_wrapper = tmp_path / "relocated-wrapper.sh"
    operational_change.dft.vasp.timeout_sec = 99
    operational_change.resources.pools["dft"].ranks_per_device = 2
    operational_change.resources.pools["dft"].max_concurrent = 3

    elements = {"Nb", "O"}
    assert _dft_method_signature(operational_change, elements) == _dft_method_signature(
        cfg, elements
    )

    scientific_change = cfg.model_copy(deep=True)
    assert scientific_change.dft.vasp is not None
    scientific_change.dft.vasp.extra_incar["ENCUT"] = "700"

    assert _dft_method_signature(scientific_change, elements) != _dft_method_signature(
        cfg, elements
    )


def test_dft_method_signature_hashes_only_selected_potcars(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    cfg_path = _write(tmp_path, "al.yaml", body)
    for key, value in required_paths.items():
        if key != "seed_path":
            monkeypatch.setenv(key, value)
    cfg = ALConfig.from_yaml(cfg_path)
    potcar_dir = Path(required_paths["POTCAR_DIR"])
    for element in ("Nb", "O", "Ta"):
        element_dir = potcar_dir / element
        element_dir.mkdir()
        (element_dir / "POTCAR").write_text(element)

    original = _dft_method_signature(cfg, {"Nb", "O"})
    (potcar_dir / "Ta" / "POTCAR").write_text("changed unrelated potential")
    assert _dft_method_signature(cfg, {"Nb", "O"}) == original

    (potcar_dir / "Nb" / "POTCAR").write_text("changed selected potential")
    assert _dft_method_signature(cfg, {"Nb", "O"}) != original


def test_dft_method_signature_includes_backend_executable_identity(
    tmp_path: Path,
    required_paths: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    cfg_path = _write(tmp_path, "al.yaml", body)
    for key, value in required_paths.items():
        if key != "seed_path":
            monkeypatch.setenv(key, value)
    cfg = ALConfig.from_yaml(cfg_path)
    potcar_dir = Path(required_paths["POTCAR_DIR"])
    for element in ("Nb", "O"):
        element_dir = potcar_dir / element
        element_dir.mkdir()
        (element_dir / "POTCAR").write_text(element)

    vasp_signature = _dft_method_signature(cfg, {"Nb", "O"})
    Path(required_paths["VASP_BIN"]).write_text("#!/bin/bash\n# different build\n")
    assert _dft_method_signature(cfg, {"Nb", "O"}) != vasp_signature

    qe_executable = tmp_path / "pw.x"
    qe_executable.write_text("QE build one")
    pseudo_dir = tmp_path / "qe-pseudo"
    pseudo_dir.mkdir()
    for element in ("Nb", "O"):
        (pseudo_dir / f"{element}.upf").write_text(element)
    qe = QEBackendConfig(
        pw_bin=qe_executable,
        pw_wrapper=Path(required_paths["VASP_WRAPPER"]),
        pseudo_dir=pseudo_dir,
        pseudopotentials={"Nb": "Nb.upf", "O": "O.upf"},
    )
    qe_cfg = cfg.model_copy(update={"dft": DFTConfig(backend="qe", qe=qe)})

    qe_signature = _dft_method_signature(qe_cfg, {"Nb", "O"})
    qe_executable.write_text("QE build two")
    assert _dft_method_signature(qe_cfg, {"Nb", "O"}) != qe_signature


def test_qe_hubbard_settings_flow_to_inputs_and_method_identity(tmp_path: Path) -> None:
    from ase import Atoms

    from matsim_agents.backends.dft.qe import QEBackend
    from matsim_agents.workflows.active_learning.dft_protocol import dft_method_signature

    base = {
        "pw_bin": tmp_path / "pw.x",
        "pw_wrapper": tmp_path / "wrapper",
        "pseudo_dir": tmp_path,
        "pseudopotentials": {"Fe": "Fe.upf", "O": "O.upf"},
        "ecutwfc_ry": 40,
        "ecutrho_ry": 320,
        "kpts": (1, 1, 1),
        "occupations": "fixed",
    }
    qe = QEBackendConfig(**base, hubbard_u_eV={"Fe": 4.0}, hubbard_manifold={"Fe": "3d"})
    settings = QEBackend(qe)._settings_for(Atoms("O"))
    assert settings.hubbard_u_eV == {}
    settings = QEBackend(qe)._settings_for(Atoms("FeO"))
    assert settings.hubbard_u_eV == {"Fe": 4.0}
    dft = DFTConfig(backend="qe", qe=qe)
    different = DFTConfig(
        backend="qe",
        qe=QEBackendConfig(**base, hubbard_u_eV={"Fe": 5.0}, hubbard_manifold={"Fe": "3d"}),
    )
    assert dft_method_signature(dft, {"Fe"}) != dft_method_signature(different, {"Fe"})
    assert dft_method_signature(dft, {"O"}) == dft_method_signature(different, {"O"})
    with pytest.raises(ValueError, match="pw_template"):
        QEBackendConfig(
            **base,
            pw_template=tmp_path / "pw.in",
            hubbard_u_eV={"Fe": 4.0},
            hubbard_manifold={"Fe": "3d"},
        )


# --------------------------------------------------------------------------- #
# Removed pre-multi-backend layout                                            #
# --------------------------------------------------------------------------- #


def test_top_level_hydragnn_vasp_and_seed_structures_are_rejected(
    tmp_path: Path,
    required_paths: dict[str, str],
) -> None:
    """The old top-level `hydragnn:`/`vasp:` and `md.seed_structures` layout is rejected."""
    body = dedent(
        """\
        hydragnn:
          logdir: {LOGDIR}
        md:
          seed_structures:
            - {seed_path}
        acquisition:
          strategy: random
          n_select: 4
        vasp:
          vasp_bin: {VASP_BIN}
          vasp_wrapper: {VASP_WRAPPER}
          incar_template: {INCAR}
          potcar_dir: {POTCAR_DIR}
        trainer:
          enabled: false
        loop:
          n_iterations: 1
          out_dir: {OUT_DIR}
        """
    ).format(**required_paths)
    cfg_path = _write(tmp_path, "al.yaml", body)

    with pytest.raises(ValidationError) as excinfo:
        ALConfig.from_yaml(cfg_path)
    missing = {error["loc"] for error in excinfo.value.errors() if error["type"] == "missing"}
    assert {("mlip",), ("dft",), ("md", "seed_source")} <= missing


def test_dlm_spin_flips_need_magnetism(tmp_path, required_paths, monkeypatch):
    body = _minimal_yaml().replace("__SEED_PATH__", required_paths["seed_path"])
    body = body.replace("  n_steps: 50\n", "  n_steps: 50\n  dlm_spin_flip_fs: 5.0\n")
    for k, v in required_paths.items():
        if k != "seed_path":
            monkeypatch.setenv(k, v)
    with pytest.raises(ValidationError, match="dlm_spin_flip_fs needs magnetism"):
        ALConfig.from_yaml(_write(tmp_path, "al.yaml", body))
