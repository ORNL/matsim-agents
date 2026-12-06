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

import sys
from types import ModuleType, SimpleNamespace

import pytest

from matsim_agents.backends.mlip.calculator import build_ensemble, build_mace_calculator
from matsim_agents.backends.mlip.config import HydraGNNConfig, MACEConfig, UMAConfig
from matsim_agents.backends.mlip.relaxation import RelaxStructureInput, relax_with_mlip
from matsim_agents.science.structures.seed_structures import PhaseCandidate, SeedGenerationAction
from matsim_agents.workflows.exploration.composition import explore_composition
from matsim_agents.workflows.multi_formula.formula_execution import _exploration_kwargs


@pytest.fixture
def fake_mace(monkeypatch):
    calls: dict[str, dict] = {}
    calculators = ModuleType("mace.calculators")

    def loader(name):
        def load(**kwargs):
            calls[name] = kwargs
            return SimpleNamespace(models=[])

        return load

    calculators.MACECalculator = loader("checkpoint")
    for name in ("mace_mp", "mace_off", "mace_omol", "mace_polar", "mace_anicc"):
        setattr(calculators, name, loader(name))
    mace = ModuleType("mace")
    mace.calculators = calculators
    monkeypatch.setitem(sys.modules, "mace", mace)
    monkeypatch.setitem(sys.modules, "mace.calculators", calculators)
    return calls


@pytest.mark.parametrize("family", ["mace_mp", "mace_off", "mace_omol", "checkpoint"])
def test_mace_ensemble_builds_primary_and_family_or_checkpoint_members(
    tmp_path, monkeypatch, family
):
    primary = tmp_path / "primary.model"
    primary.touch()
    checkpoint = tmp_path / "member.model"
    checkpoint.touch()
    names = [str(checkpoint)] if family == "checkpoint" else ["large", str(checkpoint)]
    cfg = MACEConfig(
        family=family,
        model=str(primary) if family == "checkpoint" else "small",
        device="cpu",
        precision="fp64",
        dispersion=family == "mace_mp",
        ensemble_models=names,
    )
    calls = []

    def build(member, *, enable_mc_dropout=False):
        calls.append((member, enable_mc_dropout))
        return len(calls)

    monkeypatch.setattr("matsim_agents.backends.mlip.calculator.build_mace_calculator", build)
    assert build_ensemble(cfg, enable_mc_dropout=True) == list(range(1, len(names) + 2))
    assert calls[0][0] == cfg
    assert all(
        enabled and member.device == "cpu" and member.precision == "fp64"
        for member, enabled in calls
    )
    assert calls[-1][0].family == "checkpoint"
    assert calls[-1][0].model == str(checkpoint)
    assert not calls[-1][0].dispersion
    if family != "checkpoint":
        assert calls[1][0].family == family
        assert calls[1][0].model == "large"
        assert calls[1][0].dispersion == cfg.dispersion
    assert cfg.family == family


def test_mace_checkpoint_ensemble_rejects_missing_member(tmp_path, monkeypatch):
    primary = tmp_path / "primary.model"
    primary.touch()
    cfg = MACEConfig(family="checkpoint", model=str(primary), ensemble_models=["missing.model"])
    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.build_mace_calculator",
        lambda *args, **kwargs: object(),
    )
    with pytest.raises(ValueError, match="existing file"):
        build_ensemble(cfg)


def test_mace_ensemble_dispatches_actual_adapters(tmp_path, fake_mace):
    checkpoint = tmp_path / "member.model"
    checkpoint.touch()
    cfg = {
        "backend": "mace",
        "family": "mace_mp",
        "model": "small",
        "device": "cpu",
        "precision": "fp64",
        "ensemble_models": [str(checkpoint)],
    }
    assert len(build_ensemble(cfg)) == 2
    assert fake_mace["mace_mp"]["model"] == "small"
    assert fake_mace["checkpoint"]["model_paths"] == [str(checkpoint)]
    assert fake_mace["checkpoint"]["device"] == "cpu"
    assert fake_mace["checkpoint"]["default_dtype"] == "float64"


@pytest.mark.parametrize(
    ("family", "model", "loader", "model_key"),
    [
        ("mace_mp", "medium-omat-0", "mace_mp", "model"),
        ("mace_off", "large", "mace_off", "model"),
        ("mace_omol", "extra_large", "mace_omol", "model"),
        ("mace_polar", "polar-1-l", "mace_polar", "model"),
        ("mace_anicc", "default", "mace_anicc", "model_path"),
    ],
)
def test_mace_foundation_family_dispatch(fake_mace, family, model, loader, model_key):
    build_mace_calculator(MACEConfig(family=family, model=model, device="cpu"))

    assert loader in fake_mace
    expected_model = None if family == "mace_anicc" else model
    assert fake_mace[loader][model_key] == expected_model


def test_mace_checkpoint_dispatch(fake_mace, tmp_path):
    checkpoint = tmp_path / "fine-tuned.model"
    checkpoint.touch()

    build_mace_calculator(MACEConfig(family="checkpoint", model=str(checkpoint), device="cpu"))

    assert fake_mace["checkpoint"]["model_paths"] == [str(checkpoint)]


def test_mace_family_defaults_and_validation():
    assert MACEConfig(family="mace_omol").model == "extra_large"
    assert MACEConfig(family="mace_polar").model == "polar-1-m"
    assert MACEConfig(family="mace_anicc").model == "default"
    with pytest.raises(ValueError, match="dispersion is supported only"):
        MACEConfig(family="mace_off", dispersion=True)
    with pytest.raises(ValueError, match="ANI-CC loader does not support precision='fp32'"):
        MACEConfig(family="mace_anicc", precision="fp32")


@pytest.mark.parametrize("backend", ["hydragnn", "uma", "mace"])
def test_model_configs_forward_xpu_through_relaxation_schema(tmp_path, backend):
    models = {
        "hydragnn": HydraGNNConfig(logdir=tmp_path, device="xpu"),
        "uma": UMAConfig(device="xpu"),
        "mace": MACEConfig(device="xpu"),
    }
    cfg = SimpleNamespace(mlip=models[backend])
    values = _exploration_kwargs(cfg, {}, generation_seed=0)
    request = RelaxStructureInput(structure_path="structure.cif", mlip=values["mlip"])
    assert request.mlip.device == "xpu"
    assert request.mlip.backend == backend


def test_campaign_forwards_mace_selection():
    mace = MACEConfig(
        family="mace_mp",
        model="medium-omat-0",
        device="cpu",
        precision="fp64",
        dispersion=True,
    )
    cfg = SimpleNamespace(mlip=mace)

    values = _exploration_kwargs(cfg, {"output_dir": "out"}, generation_seed=0)

    assert values == {"mlip": mace, "output_dir": "out", "random_seed": 0}


def test_relaxation_input_accepts_mace():
    args = RelaxStructureInput(
        structure_path="structure.cif",
        mlip={"backend": "mace", "family": "mace_polar", "model": "polar-1-s"},
    )

    assert isinstance(args.mlip, MACEConfig)
    assert args.mlip.family == "mace_polar"
    assert args.mlip.model == "polar-1-s"


def test_direct_mace_relaxation_preserves_default_precision(tmp_path, monkeypatch):
    captured = {}

    def capture_config(config, **kwargs):
        captured["precision"] = config.precision
        raise RuntimeError("captured")

    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.build_mace_calculator", capture_config
    )

    with pytest.raises(RuntimeError, match="captured"):
        relax_with_mlip(
            RelaxStructureInput(
                structure_path=str(tmp_path / "structure.extxyz"),
                output_dir=str(tmp_path),
                mlip={"backend": "mace"},
            )
        )

    assert captured["precision"] is None


def test_exploration_wrapper_forwards_mace_selection(tmp_path, monkeypatch):
    seed = tmp_path / "seed.extxyz"
    seed.touch()
    candidate = PhaseCandidate(
        formula="Nb",
        source="prototype",
        structure_path=str(seed),
        prototype_id="A_cI2_229_a",
    )
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seeds",
        lambda *args, **kwargs: [candidate],
    )
    captured = {}

    def relax(request):
        captured.update(request.model_dump())
        raise RuntimeError("stop after capturing request")

    explore_composition(
        "Nb",
        output_dir=str(tmp_path),
        mlip=MACEConfig(family="mace_mp", model="medium-omat-0", dispersion=True),
        relax_fn=relax,
        random_seed=0,
    )

    assert captured["mlip"]["backend"] == "mace"
    assert captured["mlip"]["family"] == "mace_mp"
    assert captured["mlip"]["model"] == "medium-omat-0"
    assert captured["mlip"]["dispersion"] is True


def test_exploration_wrapper_runs_strategy_generation_action(tmp_path, monkeypatch):
    seed = tmp_path / "seed.extxyz"
    seed.touch()
    candidate = PhaseCandidate(
        formula="ClNa",
        source="prototype",
        structure_path=str(seed),
        prototype_id="AB_cF8_225_a_b",
    )
    action = SeedGenerationAction(
        action_id="round-2-fu4",
        formula="NaCl",
        formula_units=4,
        max_aflow_candidates=3,
        pyxtal_count=2,
        random_seed=29,
    )
    generation_call = {}
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seed_action",
        lambda requested_action, output_dir: (
            generation_call.update(action=requested_action, output_dir=output_dir) or [candidate]
        ),
    )
    relaxation_calls = []

    def fail_relaxation(request):
        relaxation_calls.append(request)
        raise RuntimeError("expected test failure")

    result = explore_composition(
        "NaCl",
        output_dir=str(tmp_path),
        mlip=MACEConfig(family="mace_mp", model="medium-omat-0"),
        generation_action=action,
        random_seed=None,
        relax_fn=fail_relaxation,
    )

    assert generation_call["action"] == action
    assert generation_call["output_dir"].endswith("seeds/round-2-fu4")
    assert relaxation_calls[0].output_dir.endswith("relaxed/round-2-fu4")
    assert relaxation_calls[0].mlip.model == "medium-omat-0"
    assert result.failures


def test_exploration_reports_ranking_failure_after_convergence(
    tmp_path, monkeypatch, fake_relaxation_result
):
    seed = tmp_path / "seed.extxyz"
    seed.touch()
    candidate = PhaseCandidate(
        formula="Si",
        source="prototype",
        structure_path=str(seed),
        prototype_id="A_cI2_229_a",
    )
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seeds",
        lambda *args, **kwargs: [candidate],
    )
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.score_stability",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("ranking failed")),
    )

    result = explore_composition(
        "Si",
        output_dir=str(tmp_path),
        mlip=MACEConfig(),
        relax_fn=lambda request: fake_relaxation_result,
        random_seed=0,
    )

    assert result.outcome_class == "ranking_failure"
    assert result.ranking_failure == "ranking failed"


def test_exploration_reports_non_convergence_when_residual_force_is_ineligible(
    tmp_path, monkeypatch, fake_relaxation_result
):
    seed = tmp_path / "seed.extxyz"
    seed.touch()
    candidate = PhaseCandidate(
        formula="Si",
        source="prototype",
        structure_path=str(seed),
        prototype_id="A_cI2_229_a",
    )
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.generate_seeds",
        lambda *args, **kwargs: [candidate],
    )
    monkeypatch.setattr(
        "matsim_agents.workflows.exploration.composition.score_stability",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("no converged candidates satisfy the force tolerance for ranking")
        ),
    )
    fake_relaxation_result.converged = True
    fake_relaxation_result.final_max_force_eV_per_A = 0.06

    result = explore_composition(
        "Si",
        output_dir=str(tmp_path),
        mlip=MACEConfig(),
        relax_fn=lambda request: fake_relaxation_result,
        random_seed=0,
    )

    assert result.outcome_class == "relaxation_non_convergence"
