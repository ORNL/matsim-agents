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

"""Integration test: run one iteration of the AL loop with everything mocked.

The point is to exercise the *plumbing* of `run_active_learning` end-to-end
without needing HydraGNN, VASP, or QE. We monkey-patch:

* the HydraGNN calculator factory  → a tiny constant-force calculator
* the seed resolver                → returns a single seed file
* the MD candidate sampler         → returns a deterministic list
* the DFT backend factory          → an in-process backend that fabricates
                                      a converged `DFTResult` per spec
* the trainer                      → a no-op that returns the same logdir

After one iteration we assert that:
* `state.json` was written with `status="complete"`
* `dataset.extxyz` exists and has at least one frame
* individual DFT attempt directories were created
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write

from matsim_agents.backends.dft.base import DFTJobSpec, DFTResult
from matsim_agents.backends.dft.config import DFTConfig, VASPConfig
from matsim_agents.backends.mlip.config import HydraGNNConfig, MACEConfig, UMAConfig
from matsim_agents.data.governance import (
    DatasetValidationSummary,
    structure_identity,
    write_dataset_manifest,
)
from matsim_agents.execution.placement import ResourcePlan
from matsim_agents.workflows.active_learning import labelling as al_labelling
from matsim_agents.workflows.active_learning import promotion as al_promotion
from matsim_agents.workflows.active_learning import surrogate as al_surrogate
from matsim_agents.workflows.active_learning import trainer as trainer_mod
from matsim_agents.workflows.active_learning import training as al_training
from matsim_agents.workflows.active_learning.config import (
    AcquisitionConfig,
    ALConfig,
    LoopConfig,
    MDConfig,
    SamplingConfig,
    SeedSourceConfig,
    TrainerConfig,
)
from matsim_agents.workflows.active_learning.evaluate import (
    PromotionDecision,
    _apply_model_override,
)
from matsim_agents.workflows.active_learning.md_sampler import Candidate


def _campaign_elemental_manifest(cfg, elemental_manifest):
    from matsim_agents.workflows.active_learning.labelling import _dft_method_signature

    path = elemental_manifest({"Si": -1.0})
    manifest = json.loads(path.read_text())
    manifest["backend"] = cfg.dft.backend
    manifest["method_signature"] = _dft_method_signature(cfg, {"Si"})
    path.write_text(json.dumps(manifest))
    return path


def test_missing_elemental_manifest_fails_before_training(tmp_path):
    from matsim_agents.workflows.active_learning.loop import run_active_learning

    cfg = _make_cfg(tmp_path)
    cfg.trainer.enabled = True
    cfg.trainer.compare_after_training = True
    cfg.trainer.validation_fraction = 0.2
    with pytest.raises(ValueError, match="requires trainer.training_references"):
        run_active_learning(cfg)
    assert not (Path(cfg.loop.out_dir) / "iteration_0").exists()


@pytest.mark.parametrize("manifest_kind", ["missing", "invalid"])
def test_disabled_trainer_ignores_comparison_preflight(tmp_path, monkeypatch, manifest_kind):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.trainer.compare_after_training = True
    cfg.trainer.validation_fraction = 0.2
    cfg.acquisition.n_select = 3
    if manifest_kind == "invalid":
        reference = tmp_path / "invalid.json"
        reference.write_text("{}")
        cfg.trainer.validation_reference_set = reference
        validation = tmp_path / "held-out.extxyz"
        validation.touch()
        cfg.trainer.validation_set = validation

    _patch_runtime(loop_mod, monkeypatch)

    def unexpected_comparison(*_args, **_kwargs):
        pytest.fail("disabled training must not train or compare a candidate")

    monkeypatch.setattr(trainer_mod, "retrain_hydragnn", unexpected_comparison)
    monkeypatch.setattr(al_promotion, "evaluate_promotion_candidate", unexpected_comparison)
    incumbent = cfg.mlip.logdir
    loop_mod.run_active_learning(cfg)
    state = json.loads((cfg.loop.out_dir / "iteration_0000/state.json").read_text())
    assert state["status"] == "complete"
    assert state["n_training_frames"] == 2
    assert state["n_validation_frames"] == 1
    assert state["candidate_model_path"] is None
    assert state["model_comparison"] is None
    assert not state["model_promoted"]
    assert cfg.mlip.logdir == incumbent


@pytest.mark.parametrize("fails", [False, True])
def test_iteration_assessment_is_required_before_final_commit(tmp_path, monkeypatch, fails):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    _patch_runtime(loop_mod, monkeypatch)
    calls = []

    def assess(config, iteration, directory, state):
        calls.append(iteration)
        assert state.status == "complete"
        assert state.n_dft_converged > 0
        if fails:
            raise ValueError("missing scientific hypotheses")

    if fails:
        with pytest.raises(ValueError, match="missing scientific hypotheses"):
            loop_mod.run_active_learning(cfg, iteration_assessor=assess)
    else:
        loop_mod.run_active_learning(cfg, iteration_assessor=assess)
    state = json.loads((cfg.loop.out_dir / "iteration_0000/state.json").read_text())
    assert calls == [0]
    assert state["status"] == ("failed" if fails else "complete")


# --------------------------------------------------------------------------- #
# Stubs                                                                       #
# --------------------------------------------------------------------------- #


@dataclass
class _ConstantForceCalc:
    forces: np.ndarray

    def calculate(self, atoms=None, properties=None, system_changes=None) -> None:
        self.results = {"forces": self.forces, "energy": -1.0}

    implemented_properties = ["forces", "energy"]


class _FakeDFTBackend:
    """Minimal DFTBackend Protocol implementation that fabricates a result."""

    name = "vasp"
    timeout_sec = 60

    def run_one(self, spec: DFTJobSpec) -> DFTResult:
        Path(spec.work_dir).mkdir(parents=True, exist_ok=True)
        for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR", "vasprun.xml"):
            (Path(spec.work_dir) / name).write_text(f"synthetic {name}")
        n = len(spec.atoms)
        return DFTResult(
            backend=self.name,
            work_dir=spec.work_dir,
            return_code=0,
            converged=True,
            energy_eV=-1.234 * n,
            forces_eV_per_A=np.zeros((n, 3)),
            stress_eV_per_A3=None,
            n_atoms=n,
            wall_time_sec=0.01,
            final_atoms=spec.atoms.copy(),
            magmoms_muB=None,
            notes=None,
        )


def _make_cfg(tmp_path: Path) -> ALConfig:
    """Build a synthetic but pydantic-valid ALConfig (paths exist as stubs)."""
    seed = tmp_path / "seed.vasp"
    ase_write(
        seed,
        Atoms("Si2", positions=[[0, 0, 0], [1.36, 1.36, 1.36]], cell=[5.43] * 3, pbc=True),
        format="vasp",
    )
    vasp_bin = tmp_path / "vasp_std"
    vasp_bin.write_text("#!/bin/bash\n")
    wrapper = tmp_path / "wrap.sh"
    wrapper.write_text("#!/bin/bash\n")
    incar = tmp_path / "INCAR.template"
    incar.write_text("ENCUT = 520\n")
    potcar_dir = tmp_path / "potcars"
    potcar_dir.mkdir()
    si_potcar_dir = potcar_dir / "Si"
    si_potcar_dir.mkdir()
    (si_potcar_dir / "POTCAR").write_text("Si test potential")
    logdir = tmp_path / "logdir"
    logdir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    return ALConfig(
        random_seed=0,
        mlip=HydraGNNConfig(logdir=logdir),
        md=MDConfig(
            seed_source=SeedSourceConfig(kind="paths", paths=[seed]),
            n_steps=1,
        ),
        acquisition=AcquisitionConfig(
            strategy="random",
            n_select=2,
            diversity_filter=False,
        ),
        dft=DFTConfig(
            backend="vasp",
            vasp=VASPConfig(
                vasp_bin=vasp_bin,
                vasp_wrapper=wrapper,
                incar_template=incar,
                potcar_dir=potcar_dir,
            ),
        ),
        trainer=TrainerConfig(enabled=False),
        loop=LoopConfig(n_iterations=1, out_dir=out_dir, resume=False),
        resources=ResourcePlan.model_validate(CPU_RESOURCES),
    )


# One CPU-only node regardless of the test host; tests enable training later.
CPU_RESOURCES = {
    "geometry": {"vendor": "cpu", "devices_per_node": 0, "cores_per_node": 1},
    "pools": {
        "dft": {"nodes": "all", "share_with": ["training"]},
        "training": {"share_with": ["dft"]},
    },
}


# --------------------------------------------------------------------------- #
# The test                                                                    #
# --------------------------------------------------------------------------- #


def _make_candidate(idx: int) -> Candidate:
    atoms = Atoms(
        symbols=["Si", "Si"],
        positions=[[0.0, 0.0, 0.0], [1.357 + 0.01 * idx, 1.357, 1.357]],
        cell=[5.43, 5.43, 5.43],
        pbc=True,
    )
    return Candidate(
        candidate_id=f"cand_{idx:03d}",
        atoms=atoms,
        seed_path=f"/dummy-{idx}.vasp",
        md_step=idx,
    )


def _patch_runtime(
    loop_mod,
    monkeypatch: pytest.MonkeyPatch,
    *,
    trained_model: Path | None = None,
    promotion_decision: PromotionDecision | None = None,
) -> None:
    monkeypatch.setattr(
        al_surrogate,
        "make_mlip_calculator",
        lambda mlip_cfg, **kw: _ConstantForceCalc(forces=np.zeros((2, 3))),
    )
    monkeypatch.setattr(al_surrogate, "build_ensemble", lambda hcfg: [])
    monkeypatch.setattr(
        loop_mod,
        "resolve_seed_structures",
        lambda src, out_dir, **_: [Path(path) for path in src.paths],
    )
    monkeypatch.setattr(
        loop_mod,
        "sample_md_candidates",
        lambda md_cfg, calc, out_dir, seed_paths=None, **_: [_make_candidate(i) for i in range(3)],
    )
    monkeypatch.setattr(al_labelling, "make_backend", lambda dft_cfg: _FakeDFTBackend())
    monkeypatch.setattr(
        trainer_mod,
        "retrain_hydragnn",
        lambda tcfg, hcfg, dataset_path, iteration, out_logdir, **kw: trained_model or hcfg.logdir,
    )
    if promotion_decision is not None:
        monkeypatch.setattr(
            al_promotion,
            "evaluate_promotion_candidate",
            lambda *args, **kwargs: promotion_decision,
        )


def test_one_iteration_dryrun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)

    # Patch the heavy components inside `loop` (where they are imported).
    import matsim_agents.workflows.active_learning.loop as loop_mod

    _patch_runtime(loop_mod, monkeypatch)

    # Run one iteration end-to-end.
    loop_mod.run_active_learning(cfg)

    # ─── Assertions ────────────────────────────────────────────────────────
    out_dir = Path(cfg.loop.out_dir)
    iter_dir = out_dir / "iteration_0000"
    state_file = iter_dir / "state.json"

    assert state_file.is_file(), "Iteration state file was not written"
    import json

    state: dict[str, Any] = json.loads(state_file.read_text())
    assert state["status"] == "complete"
    assert state["iteration"] == 0
    assert state["n_candidates"] == 3
    # n_select=2 with random strategy on 3 candidates -> exactly 2 selected.
    assert state["n_selected"] == 2
    assert len(state["selected_candidate_ids"]) == 2
    assert state["candidate_uncertainty"] == {}
    assert all(0.0 <= score <= 1.0 for score in state["candidate_uncertainty"].values())
    assert state["n_dft_converged"] == 2
    assert state["n_dft_failed"] == 0
    assert state["dft_backend"] == "vasp"

    # Dataset file written and non-empty.
    dataset = out_dir / "dataset.extxyz"
    assert dataset.is_file()
    assert dataset.stat().st_size > 0
    # Each label records its trajectory and MD step for grouped dataset splits.
    for frame in ase_read(dataset, index=":"):
        assert frame.info["trajectory_id"] == f"iteration-0000/dummy-{frame.info['time_index']}"
        assert frame.info["config_id"] == f"iteration-0000/{frame.info['candidate_id']}"
        assert frame.info["time_index"] in {0, 1, 2}
        assert frame.info["al_iteration"] == 0
        assert frame.info["temperature_K"] == cfg.md.temperature_K
        assert frame.info["dft_attempt_id"] == Path(frame.info["source_work_dir"]).parent.name

    # Per-candidate DFT work dirs exist.
    attempts = list((out_dir / "dft_attempts").iterdir())
    assert len(attempts) == 2
    assert all(
        json.loads((path / "attempt.json").read_text())["status"] == "converged"
        for path in attempts
    )


def test_neb_only_iteration_uses_shared_dft_and_dataset_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matsim_agents.workflows.active_learning.loop as loop_mod
    import matsim_agents.workflows.active_learning.neb_sampler as neb_sampler

    cfg = _make_cfg(tmp_path)
    initial = Atoms("Si2", positions=[[0, 0, 0], [1.357, 1.357, 1.357]], cell=[5.43] * 3, pbc=True)
    initial.set_array("atom_id", np.array([0, 1]))
    final = initial.copy()
    final.positions[0, 0] += 0.1
    initial_path, final_path = tmp_path / "initial.extxyz", tmp_path / "final.extxyz"
    ase_write(initial_path, initial)
    ase_write(final_path, final)
    cfg = cfg.model_copy(
        update={
            "md": None,
            "sampling": SamplingConfig(
                strategies=[
                    {
                        "method": "neb",
                        "parameters": {
                            "initial_path": initial_path,
                            "final_path": final_path,
                            "min_distance_A": 0.5,
                        },
                    }
                ]
            ),
        }
    )
    _patch_runtime(loop_mod, monkeypatch)

    def fake_neb(config, calculator, out_dir, **kwargs):
        candidates = []
        for index in range(1, 4):
            candidate_atoms = initial.copy()
            candidate_atoms.positions[0, 0] += 0.02 * index
            candidate_atoms.info.update(sampling_method="neb", image_index=index)
            candidates.append(
                Candidate(
                    candidate_id=f"hop-image-{index}",
                    atoms=candidate_atoms,
                    sampling_method="neb",
                    parent_id="initial",
                    sampling_run_id="hop",
                    provenance={"transition_id": "hop"},
                    metadata={"image_index": index},
                )
            )
        from matsim_agents.science.neb.contracts import NebResult

        return neb_sampler.NebSamplingOutcome(
            candidates=candidates,
            result=NebResult(state="unconverged", method_id="mock", n_images=5),
            images=(),
        )

    monkeypatch.setattr(neb_sampler, "sample_neb_candidates", fake_neb)
    loop_mod.run_active_learning(cfg)

    state = json.loads((cfg.loop.out_dir / "iteration_0000/state.json").read_text())
    frames = ase_read(cfg.loop.out_dir / "dataset.extxyz", index=":")
    assert state["n_candidates"] == 3
    assert len(frames) == state["n_dft_converged"]
    assert all(frame.info["sampling_method"] == "neb" for frame in frames)
    assert all(
        "image_index" in frame.info and "time_index" not in frame.info for frame in frames
    ), [
        (frame.info.get("candidate_id"), "image_index" in frame.info, "time_index" in frame.info)
        for frame in frames
    ]


@pytest.mark.parametrize(("force_error", "triggered"), [(0.0, False), (0.125, False), (0.5, True)])
def test_external_sampler_and_measured_error_gate(
    tmp_path, monkeypatch, elemental_manifest, force_error, triggered
):
    import weakref

    from ase.calculators.calculator import Calculator, all_changes

    import matsim_agents.workflows.active_learning.loop as loop_mod

    class AuditCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": -1.0, "forces": np.full((len(atoms), 3), force_error)}

    cfg = _make_cfg(tmp_path)
    cfg.trainer.enabled = True
    cfg.trainer.force_error_trigger_eV_per_A = 0.125
    cfg.trainer.validation_reference_set = _campaign_elemental_manifest(cfg, elemental_manifest)
    _patch_runtime(loop_mod, monkeypatch)
    calculators = []

    def make_calculator(*args, **kwargs):
        calculator = AuditCalc()
        calculators.append(weakref.ref(calculator))
        return calculator

    monkeypatch.setattr(al_surrogate, "make_mlip_calculator", make_calculator)
    original_init = loop_mod._SurrogateModels.__init__

    def shared_device_models(self, placement, *, keep):
        original_init(self, placement, keep=False)

    monkeypatch.setattr(loop_mod._SurrogateModels, "__init__", shared_device_models)

    class ParsedDFTBackend(_FakeDFTBackend):
        def run_one(self, spec):
            assert calculators and all(ref() is None for ref in calculators)
            result = super().run_one(spec)
            result.final_atoms.info.clear()
            return result

    monkeypatch.setattr(al_labelling, "make_backend", lambda *a: ParsedDFTBackend())

    def no_md(*args, **kwargs):
        pytest.fail("An external sampler must bypass both MD seeds and MD integration")

    monkeypatch.setattr(loop_mod, "resolve_seed_structures", no_md)
    monkeypatch.setattr(loop_mod, "sample_md_candidates", no_md)
    trained = []

    def train(*args, **kwargs):
        trained.append(True)
        return cfg.mlip.logdir

    monkeypatch.setattr(trainer_mod, "retrain_hydragnn", train)

    def sampler(config, iteration, directory, calculator):
        assert config is cfg and iteration == 0
        candidates = [_make_candidate(i) for i in range(3)]
        for candidate in candidates:
            candidate.atoms.info["sampling_method"] = "e3_geometry_optimization"
        return candidates

    loop_mod.run_active_learning(cfg, candidate_sampler=sampler)
    state = json.loads((cfg.loop.out_dir / "iteration_0000/state.json").read_text())
    assert state["status"] == "complete"
    assert state["accuracy_triggered"] is triggered
    assert bool(trained) is triggered
    assert state["training_status"] == ("completed" if triggered else "not_triggered")
    assert len(state["dft_force_errors_eV_per_A"]) == 2
    assert all(
        value == pytest.approx(force_error) for value in state["dft_force_errors_eV_per_A"].values()
    )
    frames = ase_read(cfg.loop.out_dir / "dataset.extxyz", index=":")
    assert len(frames) == 2
    assert all("temperature_K" not in frame.info for frame in frames)


def test_loop_records_cumulative_label_scope_for_training_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.trainer.validation_fraction = 0.5
    oxygen_potcar_dir = cfg.dft.vasp.potcar_dir / "O"
    oxygen_potcar_dir.mkdir()
    (oxygen_potcar_dir / "POTCAR").write_text("O test potential")

    import matsim_agents.workflows.active_learning.loop as loop_mod

    _patch_runtime(loop_mod, monkeypatch)
    oxygen = Candidate(
        candidate_id="oxygen",
        atoms=Atoms("O2", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]),
        seed_path="/dummy.vasp",
        md_step=1,
    )
    monkeypatch.setattr(
        loop_mod,
        "sample_md_candidates",
        lambda *_args, **_kwargs: [_make_candidate(0), oxygen],
    )

    loop_mod.run_active_learning(cfg)

    dataset = Path(cfg.loop.out_dir) / "dataset.extxyz"
    validation = Path(cfg.loop.out_dir) / "validation.extxyz"
    training_elements = {
        symbol for frame in ase_read(dataset, index=":") for symbol in frame.get_chemical_symbols()
    }
    expected_scope = {"Si", "O"}
    assert training_elements < expected_scope
    for path in (dataset, validation):
        manifest = json.loads(path.with_suffix(".extxyz.manifest.json").read_text())
        assert manifest["method_signature_elements"] == sorted(expected_scope)


def test_dft_calculation_cap_truncates_selected_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.loop.max_dft_calculations = 1
    import matsim_agents.workflows.active_learning.loop as loop_mod

    _patch_runtime(loop_mod, monkeypatch)
    loop_mod.run_active_learning(cfg)

    import json

    state = json.loads((cfg.loop.out_dir / "iteration_0000" / "state.json").read_text())
    assert state["n_selected"] == 1
    assert state["n_dft_converged"] == 1
    assert state["n_dft_failed"] == 0


def test_nonempty_unsigned_dataset_cannot_be_appended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = True
    (cfg.loop.out_dir / "random-seed.json").write_text(json.dumps({"random_seed": cfg.random_seed}))
    dataset_path = cfg.loop.out_dir / "dataset.extxyz"
    atoms = _make_candidate(0).atoms
    atoms.info["energy"] = -1.0
    atoms.new_array("forces", np.zeros((len(atoms), 3)))
    ase_write(dataset_path, atoms, format="extxyz")
    manifest_path = write_dataset_manifest(
        dataset_path,
        dft_backend="vasp",
        energy_reference="vasp:native_total_energy",
        validation=DatasetValidationSummary(accepted=1),
    )

    import matsim_agents.workflows.active_learning.loop as loop_mod

    _patch_runtime(loop_mod, monkeypatch)

    with pytest.raises(ValueError, match="non-empty dataset without a DFT method signature"):
        loop_mod.run_active_learning(cfg)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["method_signature"] is None
    assert len(ase_read(dataset_path, index=":")) == 1


def test_held_out_frames_are_excluded_from_later_training_iterations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.loop.n_iterations = 2
    cfg.acquisition.n_select = 4
    cfg.trainer.validation_fraction = 0.25
    cfg.random_seed = 2

    import matsim_agents.workflows.active_learning.loop as loop_mod

    _patch_runtime(loop_mod, monkeypatch)
    calls = 0
    held_out_id = None

    def sample_candidates(md_cfg, calc, out_dir, seed_paths=None, **_):
        nonlocal calls, held_out_id
        calls += 1
        if calls == 1:
            return [_make_candidate(index) for index in range(3)]

        validation_path = Path(out_dir).parent.parent / "validation.extxyz"
        held_out_atoms = ase_read(validation_path, index=0)
        held_out_id = structure_identity(held_out_atoms)
        replay = Candidate(
            candidate_id="held-out-replay",
            atoms=held_out_atoms,
            seed_path="/dummy.vasp",
            md_step=10,
        )
        return [replay, _make_candidate(10), _make_candidate(11), _make_candidate(12)]

    monkeypatch.setattr(loop_mod, "sample_md_candidates", sample_candidates)

    loop_mod.run_active_learning(cfg)

    dataset = ase_read(cfg.loop.out_dir / "dataset.extxyz", index=":")
    validation = ase_read(cfg.loop.out_dir / "validation.extxyz", index=":")
    validation_ids = {structure_identity(atoms) for atoms in validation}
    training_ids = {structure_identity(atoms) for atoms in dataset}

    assert calls == 2
    assert len(validation) == 2
    assert len(dataset) == 4
    assert held_out_id is not None
    assert held_out_id in validation_ids
    assert held_out_id not in training_ids
    assert validation_ids.isdisjoint(training_ids)
    states = [
        __import__("json").loads(
            (cfg.loop.out_dir / f"iteration_{index:04d}" / "state.json").read_text()
        )
        for index in range(2)
    ]
    assert states[1]["n_training_frames"] + states[1]["n_validation_frames"] == 3


@pytest.mark.parametrize("defect", ["missing", "backend", "signature", "hash"])
def test_promotion_preflights_validation_method_before_campaign_work(
    tmp_path, monkeypatch, elemental_manifest, dataset_method_sidecar, defect
):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    validation_set = tmp_path / "held-out.extxyz"
    validation_set.touch()
    reference = _campaign_elemental_manifest(cfg, elemental_manifest)
    cfg.trainer = TrainerConfig(
        enabled=True,
        promote_model=True,
        promotion_approved=True,
        validation_set=validation_set,
        validation_reference_set=reference,
    )
    if defect != "missing":
        sidecar = dataset_method_sidecar(validation_set, reference)
        metadata = json.loads(sidecar.read_text())
        key = {"backend": "dft_backend", "signature": "method_signature", "hash": "sha256"}[defect]
        metadata[key] = "incorrect"
        sidecar.write_text(json.dumps(metadata))

    def unexpected_md(*_args, **_kwargs):
        pytest.fail("invalid validation provenance must fail before campaign work")

    monkeypatch.setattr(loop_mod, "sample_md_candidates", unexpected_md)
    with pytest.raises(ValueError, match="dataset sidecar|different DFT methods|hash"):
        loop_mod.run_active_learning(cfg)
    assert list(cfg.loop.out_dir.iterdir()) == []


@pytest.mark.parametrize("approved", [True, False])
def test_promotion_decision_controls_model_activation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved: bool,
    elemental_manifest,
    dataset_method_sidecar,
) -> None:
    cfg = _make_cfg(tmp_path)
    validation_set = tmp_path / "held-out.extxyz"
    from ase.calculators.singlepoint import SinglePointCalculator

    frame = Atoms("Si", positions=[[0, 0, 0]], cell=[6, 6, 6], pbc=True)
    frame.calc = SinglePointCalculator(frame, energy=-1.234, forces=np.zeros((1, 3)))
    ase_write(validation_set, frame)
    cfg.trainer = TrainerConfig(
        enabled=True,
        promote_model=True,
        promotion_approved=True,
        validation_set=validation_set,
        validation_reference_set=_campaign_elemental_manifest(cfg, elemental_manifest),
    )
    dataset_method_sidecar(validation_set, cfg.trainer.validation_reference_set)
    incumbent = cfg.mlip.logdir
    cfg.mlip.checkpoint = "incumbent.pk"
    trained_model = tmp_path / "candidate-model"
    trained_model.mkdir()
    decision = PromotionDecision(
        approved=approved,
        reasons=[] if approved else ["held-out force MAE regressed"],
        candidate_metrics={"force_mae_eV_per_A": 0.1},
        incumbent_metrics={"force_mae_eV_per_A": 0.08},
    )

    import matsim_agents.workflows.active_learning.loop as loop_mod

    _patch_runtime(
        loop_mod,
        monkeypatch,
        trained_model=trained_model,
        promotion_decision=decision,
    )
    loop_mod.run_active_learning(cfg)

    import json

    state = json.loads((cfg.loop.out_dir / "iteration_0000" / "state.json").read_text())
    assert state["model_promoted"] is approved
    assert state["promotion_validation"]["approved"] is approved
    expected_model = trained_model if approved else incumbent
    assert cfg.mlip.logdir == expected_model
    assert cfg.mlip.checkpoint == (None if approved else "incumbent.pk")


@pytest.mark.parametrize("start_from", ["incumbent", "foundation"])
def test_retraining_starts_from_the_configured_start_point(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_from: str,
    elemental_manifest,
    dataset_method_sidecar,
) -> None:
    cfg = _make_cfg(tmp_path)
    validation_set = tmp_path / "held-out.extxyz"
    from ase.calculators.singlepoint import SinglePointCalculator

    frame = Atoms("Si", positions=[[0, 0, 0]], cell=[6, 6, 6], pbc=True)
    frame.calc = SinglePointCalculator(frame, energy=-1.234, forces=np.zeros((1, 3)))
    ase_write(validation_set, frame)
    cfg.trainer = TrainerConfig(
        enabled=True,
        promote_model=True,
        promotion_approved=True,
        validation_set=validation_set,
        validation_reference_set=_campaign_elemental_manifest(cfg, elemental_manifest),
        start_from=start_from,
    )
    dataset_method_sidecar(validation_set, cfg.trainer.validation_reference_set)
    cfg.loop.n_iterations = 2
    foundation = cfg.mlip.logdir
    trained_model = tmp_path / "candidate-model"
    trained_model.mkdir()

    import matsim_agents.workflows.active_learning.loop as loop_mod

    _patch_runtime(
        loop_mod,
        monkeypatch,
        promotion_decision=PromotionDecision(
            approved=True, reasons=[], candidate_metrics={}, incumbent_metrics={}
        ),
    )
    bases = []

    def retrain(tcfg, hcfg, **kwargs):
        bases.append(hcfg.logdir)
        return trained_model

    monkeypatch.setattr(trainer_mod, "retrain_hydragnn", retrain)
    loop_mod.run_active_learning(cfg)
    # The first candidate is promoted; the second retrain starts from it or again
    # from the configured model.
    assert bases == [foundation, trained_model if start_from == "incumbent" else foundation]


@pytest.mark.parametrize("reference_defect", [None, "coverage", "backend", "signature"])
def test_holdout_split_compares_candidate_without_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    elemental_manifest,
    reference_defect,
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.acquisition.n_select = 3
    cfg.trainer = TrainerConfig(
        enabled=True,
        validation_fraction=0.2,
        compare_after_training=True,
        validation_reference_set=_campaign_elemental_manifest(cfg, elemental_manifest),
    )
    trained_model = tmp_path / "candidate-model"
    trained_model.mkdir()
    decision = PromotionDecision(
        approved=True,
        reasons=[],
        candidate_metrics={"force_mae_eV_per_A": 0.05},
        incumbent_metrics={"force_mae_eV_per_A": 0.1},
    )

    import matsim_agents.workflows.active_learning.loop as loop_mod

    _patch_runtime(
        loop_mod,
        monkeypatch,
        trained_model=trained_model,
        promotion_decision=decision,
    )
    if reference_defect is not None:
        reference_path = cfg.trainer.validation_reference_set
        manifest = json.loads(reference_path.read_text())
        if reference_defect == "coverage":
            manifest["references"] = json.loads(elemental_manifest({"H": -1.0}).read_text())[
                "references"
            ]
        elif reference_defect == "backend":
            manifest["backend"] = "qe"
        else:
            manifest["method_signature"] = "different-dft"
        reference_path.write_text(json.dumps(manifest))
        training_calls = []
        monkeypatch.setattr(
            trainer_mod,
            "retrain_hydragnn",
            lambda *_args, **_kwargs: training_calls.append(True),
        )
        with pytest.raises(ValueError, match="coverage|do not cover|different DFT methods"):
            loop_mod.run_active_learning(cfg)
        assert training_calls == []
        state_path = cfg.loop.out_dir / "iteration_0000/state.json"
        if reference_defect == "coverage":
            # Seed-element coverage is checked before the first iteration starts.
            assert not state_path.exists()
            return
        state = json.loads(state_path.read_text())
        assert state["status"] == "failed"
        assert not state["model_promoted"]
        return
    loop_mod.run_active_learning(cfg)

    state = json.loads((cfg.loop.out_dir / "iteration_0000" / "state.json").read_text())
    assert state["n_training_frames"] == 2
    assert state["n_validation_frames"] == 1
    assert state["model_comparison"] == asdict(decision)
    assert state["promotion_validation"] is None
    assert state["model_promoted"] is False


def test_hydragnn_candidate_override_discovers_checkpoint_in_new_logdir(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.mlip.checkpoint = "incumbent.pk"
    candidate = tmp_path / "candidate-model"
    candidate.mkdir()

    _apply_model_override(cfg, str(candidate))

    assert cfg.mlip.logdir == candidate
    assert cfg.mlip.checkpoint is None


@pytest.mark.parametrize("backend", ["hydragnn", "uma", "mace"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_small_batches_accumulate_fixed_partitions_before_training(
    tmp_path, monkeypatch, elemental_manifest, backend, batch_size
):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    if backend == "uma":
        cfg.mlip = UMAConfig()
    elif backend == "mace":
        cfg.mlip = MACEConfig()
    cfg.acquisition.n_select = batch_size
    cfg.trainer = TrainerConfig(
        enabled=True,
        validation_fraction=0.2,
        compare_after_training=True,
        promote_model=True,
        promotion_approved=True,
        validation_reference_set=_campaign_elemental_manifest(cfg, elemental_manifest),
    )
    decision = PromotionDecision(
        approved=True,
        reasons=[],
        candidate_metrics={},
        incumbent_metrics={},
    )
    _patch_runtime(loop_mod, monkeypatch, promotion_decision=decision)
    trained = tmp_path / "trained"
    trained.mkdir()
    training_calls = []

    def train(*_args, dataset_path, iteration, **_kwargs):
        identities = {structure_identity(frame) for frame in ase_read(dataset_path, index=":")}
        training_calls.append((iteration, identities))
        return trained

    monkeypatch.setattr(trainer_mod, f"retrain_{backend}", train)
    previous_train = set()
    previous_validation = set()
    for iteration in range(4):
        cfg.loop.n_iterations = iteration + 1
        cfg.loop.resume = iteration > 0
        candidate_start = min(iteration, 2) * 10
        monkeypatch.setattr(
            loop_mod,
            "sample_md_candidates",
            lambda *_args, start=candidate_start, **_kwargs: [
                _make_candidate(index) for index in range(start, start + batch_size)
            ],
        )
        loop_mod.run_active_learning(cfg)
        dataset = cfg.loop.out_dir / "dataset.extxyz"
        validation = cfg.loop.out_dir / "validation.extxyz"
        train_ids = (
            {structure_identity(frame) for frame in ase_read(dataset, index=":")}
            if dataset.exists()
            else set()
        )
        validation_ids = {structure_identity(frame) for frame in ase_read(validation, index=":")}
        for path, role in ((dataset, "training_pool"), (validation, "validation")):
            if path.exists():
                metadata = json.loads(path.with_suffix(".extxyz.manifest.json").read_text())
                assert metadata["split_role"] == role
        assert previous_train <= train_ids
        assert previous_validation <= validation_ids
        assert train_ids.isdisjoint(validation_ids)
        assert len(train_ids) + len(validation_ids) == min(iteration + 1, 3) * batch_size
        state = json.loads((cfg.loop.out_dir / f"iteration_{iteration:04d}/state.json").read_text())
        assert state["n_training_frames_total"] == len(train_ids)
        assert state["n_validation_frames_total"] == len(validation_ids)
        if len(train_ids) < 2:
            assert state["training_status"] == "deferred"
            assert state["training_deferred_reasons"]
            assert state["candidate_model_path"] is None
            assert state["model_comparison"] is None
            assert not state["model_promoted"]
            assert training_calls == []
        else:
            assert state["training_status"] == "completed"
            assert state["model_promoted"]
            assert training_calls[-1] == (iteration, train_ids)
        previous_train, previous_validation = train_ids, validation_ids


def test_cumulative_split_never_moves_existing_frames():
    from matsim_agents.workflows.active_learning.training import _split_training_validation_frames

    assert _split_training_validation_frames(
        [],
        validation_fraction=0.2,
        seed=0,
        existing_training_count=1,
        existing_validation_count=1,
    ) == ([], [])
    training, validation = _split_training_validation_frames(
        ["new"],
        validation_fraction=0.2,
        seed=0,
        existing_training_count=1,
        existing_validation_count=1,
    )
    assert training == ["new"]
    assert validation == []
    training, validation = _split_training_validation_frames(
        ["new"],
        validation_fraction=0.9,
        seed=0,
        existing_training_count=20,
        existing_validation_count=0,
    )
    assert training == []
    assert validation == ["new"]


def test_holdout_split_keeps_each_trajectory_in_one_partition():
    from types import SimpleNamespace

    from matsim_agents.workflows.active_learning.training import _split_training_validation_frames

    frames = [
        SimpleNamespace(atoms=SimpleNamespace(info={"trajectory_id": f"t{index // 3}"}))
        for index in range(12)
    ]
    for seed in range(20):
        training, validation = _split_training_validation_frames(
            frames,
            validation_fraction=0.25,
            seed=seed,
            existing_training_count=0,
            existing_validation_count=0,
        )
        assert len(validation) == 3
        assert len(training) == 9
        assert {f.atoms.info["trajectory_id"] for f in training}.isdisjoint(
            {f.atoms.info["trajectory_id"] for f in validation}
        )
    # A trajectory larger than the remaining target waits for later iterations.
    training, validation = _split_training_validation_frames(
        frames[:3],
        validation_fraction=0.25,
        seed=0,
        existing_training_count=0,
        existing_validation_count=0,
    )
    assert (len(training), len(validation)) == (3, 0)


def test_retried_iteration_keeps_trajectories_on_their_persisted_side(tmp_path):
    from types import SimpleNamespace

    from ase import Atoms
    from ase.io import read, write

    from matsim_agents.workflows.active_learning.training import (
        _split_training_validation_frames,
        _trajectory_ids,
    )

    # A failed iteration appended two t0 frames to training and one t1 frame to
    # validation before its directory was removed; the retry reuses both IDs.
    persisted = {}
    for name, ids in (("train", ["t0", "t0"]), ("val", ["t1"])):
        atoms = [Atoms("H", info={"trajectory_id": tid}) for tid in ids]
        write(tmp_path / f"{name}.extxyz", atoms)
        persisted[name] = read(tmp_path / f"{name}.extxyz", index=":")
    new = [
        SimpleNamespace(atoms=SimpleNamespace(info={"trajectory_id": tid}))
        for tid in ("t0", "t1", "t2", "t2")
    ]
    for seed in range(20):
        training, validation = _split_training_validation_frames(
            new,
            validation_fraction=0.25,
            seed=seed,
            existing_training_count=2,
            existing_validation_count=1,
            existing_training_trajectories=_trajectory_ids(persisted["train"]),
            existing_validation_trajectories=_trajectory_ids(persisted["val"]),
        )
        assert [f.atoms.info["trajectory_id"] for f in training] == ["t0", "t2", "t2"]
        assert [f.atoms.info["trajectory_id"] for f in validation] == ["t1"]


def test_resuming_a_framewise_split_requires_repartitioning(
    tmp_path, monkeypatch, elemental_manifest
):
    from ase.io import read

    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.trainer = TrainerConfig(
        enabled=False,
        validation_fraction=0.5,
        validation_reference_set=_campaign_elemental_manifest(cfg, elemental_manifest),
    )
    _patch_runtime(loop_mod, monkeypatch)
    # The legacy framewise splitter put frames of one trajectory on both sides.
    split = al_training._split_training_validation_frames
    monkeypatch.setattr(
        al_training,
        "_split_training_validation_frames",
        lambda frames, **_kwargs: (frames[:-1], frames[-1:]),
    )
    one_trajectory = [_make_candidate(i) for i in range(3)]
    for candidate in one_trajectory:
        candidate.seed_path = "/dummy.vasp"
    monkeypatch.setattr(loop_mod, "sample_md_candidates", lambda *_a, **_k: one_trajectory)
    loop_mod.run_active_learning(cfg)
    training, validation = (
        read(cfg.loop.out_dir / name, index=":") for name in ("dataset.extxyz", "validation.extxyz")
    )
    assert al_training._trajectory_ids(training) & al_training._trajectory_ids(validation)
    monkeypatch.setattr(al_training, "_split_training_validation_frames", split)
    cfg.loop.resume = True
    cfg.loop.n_iterations = 2
    monkeypatch.setattr(
        loop_mod,
        "sample_md_candidates",
        lambda *_args, **_kwargs: [_make_candidate(i) for i in range(10, 13)],
    )
    with pytest.raises(ValueError, match="share trajectories.*repartition"):
        loop_mod.run_active_learning(cfg)


@pytest.mark.parametrize("held_out_moments", [None, [1.0, -1.0]])
def test_external_validation_frames_never_enter_training(
    tmp_path, monkeypatch, elemental_manifest, dataset_method_sidecar, held_out_moments
):
    # A held-out label in another magnetic state is not a duplicate of the new label,
    # but its geometry must still stay out of training.
    from ase.calculators.singlepoint import SinglePointCalculator

    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.acquisition.n_select = 3
    validation_set = tmp_path / "held-out.extxyz"
    held_out = _make_candidate(1).atoms.copy()
    held_out.calc = SinglePointCalculator(
        held_out, energy=-1.0, forces=np.zeros((2, 3)), magmoms=held_out_moments
    )
    ase_write(validation_set, held_out)
    cfg.trainer = TrainerConfig(
        enabled=False,
        validation_set=validation_set,
        validation_reference_set=_campaign_elemental_manifest(cfg, elemental_manifest),
    )
    dataset_method_sidecar(validation_set, cfg.trainer.validation_reference_set)
    _patch_runtime(loop_mod, monkeypatch)
    loop_mod.run_active_learning(cfg)
    training_ids = {
        structure_identity(atoms)
        for atoms in ase_read(cfg.loop.out_dir / "dataset.extxyz", index=":")
    }
    assert structure_identity(held_out) not in training_ids
    assert len(training_ids) == 2


@pytest.mark.parametrize("promote", [False, True])
@pytest.mark.parametrize("resume_defect", [None, "missing", "hash", "signature"])
@pytest.mark.parametrize("batch_size", [2, 3])
def test_fraction_holdout_real_evaluation_and_resume(
    tmp_path, monkeypatch, elemental_manifest, promote, resume_defect, batch_size
):
    from ase.calculators.calculator import Calculator, all_changes

    import matsim_agents.backends.mlip.calculator as calculator_mod
    import matsim_agents.workflows.active_learning.loop as loop_mod
    from matsim_agents.core.energy_references import validate_dataset_reference_method

    class ConstantCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": -float(len(atoms)), "forces": np.zeros((len(atoms), 3))}

    cfg = _make_cfg(tmp_path)
    cfg.acquisition.n_select = batch_size
    reference_path = _campaign_elemental_manifest(cfg, elemental_manifest)
    cfg.trainer = TrainerConfig(
        enabled=True,
        validation_fraction=0.2,
        compare_after_training=True,
        promote_model=promote,
        promotion_approved=promote,
        validation_reference_set=reference_path,
        promotion_min_evaluated_frames=1,
        promotion_max_energy_mae_eV_per_atom=1.0,
    )
    trained_model = tmp_path / "candidate-model"
    trained_model.mkdir()
    _patch_runtime(loop_mod, monkeypatch, trained_model=trained_model)
    monkeypatch.setattr(calculator_mod, "make_mlip_calculator", lambda _cfg: ConstantCalculator())
    reference = json.loads(reference_path.read_text())
    old_validation_id = None
    for iteration in range(2):
        if iteration:
            cfg.loop.resume = True
            cfg.loop.n_iterations = iteration + 1
            monkeypatch.setattr(
                loop_mod,
                "sample_md_candidates",
                lambda *_args, **_kwargs: [_make_candidate(i) for i in range(10, 13)],
            )
        loop_mod.run_active_learning(cfg)
        state = json.loads((cfg.loop.out_dir / f"iteration_{iteration:04d}/state.json").read_text())
        if iteration == 0 and batch_size == 2:
            assert state["training_status"] == "deferred"
            assert state["model_comparison"] is None
            assert not state["model_promoted"]
        else:
            assert not state["model_comparison"]["approved"]
            assert any("must improve" in reason for reason in state["model_comparison"]["reasons"])
            assert not state["model_promoted"]
            assert state["new_logdir"] is None
        validation_path = cfg.loop.out_dir / "validation.extxyz"
        validate_dataset_reference_method(
            validation_path,
            reference_backend=reference["backend"],
            reference_method_signature=reference["method_signature"],
            require_sidecar=True,
        )
        metadata = json.loads(validation_path.with_suffix(".extxyz.manifest.json").read_text())
        assert metadata["parent_dataset_id"] == old_validation_id
        if iteration == 1:
            assert metadata["dataset_id"] == old_validation_id
            assert state["n_validation_frames"] == 0
        old_validation_id = metadata["dataset_id"]
        assert len(ase_read(validation_path, index=":")) == 1
    if resume_defect is not None:
        sidecar = validation_path.with_suffix(".extxyz.manifest.json")
        if resume_defect == "missing":
            sidecar.unlink()
        else:
            metadata = json.loads(sidecar.read_text())
            key = "sha256" if resume_defect == "hash" else "method_signature"
            metadata[key] = "incorrect"
            sidecar.write_text(json.dumps(metadata))
        original_data = validation_path.read_bytes()
        cfg.loop.n_iterations = 3
        with pytest.raises(ValueError, match="dataset sidecar|hash|different DFT methods"):
            loop_mod.run_active_learning(cfg)
        assert validation_path.read_bytes() == original_data
        failed_state = json.loads((cfg.loop.out_dir / "iteration_0002/state.json").read_text())
        assert failed_state["status"] == "failed"
        assert failed_state["model_promoted"] is False


def test_resume_retains_last_promoted_logdir_after_rejected_candidate(tmp_path: Path) -> None:
    import json

    from matsim_agents.workflows.active_learning.resume import _scan_resume

    promoted = tmp_path / "promoted-model"
    promoted.mkdir()
    for iteration, new_logdir in ((0, str(promoted)), (1, None)):
        iteration_dir = tmp_path / f"iteration_{iteration:04d}"
        iteration_dir.mkdir()
        (iteration_dir / "state.json").write_text(
            json.dumps(
                {
                    "iteration": iteration,
                    "status": "complete",
                    "new_logdir": new_logdir,
                }
            )
        )

    assert _scan_resume(tmp_path) == (2, promoted)


@pytest.mark.parametrize("backend", ["hydragnn", "uma", "mace"])
def test_resume_applies_last_promoted_model_for_all_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    import json

    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    promoted = tmp_path / ("promoted.model" if backend == "mace" else f"promoted-{backend}")
    if backend == "mace":
        promoted.touch()
        cfg.mlip = MACEConfig()
    else:
        promoted.mkdir()
        if backend == "uma":
            cfg.mlip = UMAConfig()
        else:
            cfg.mlip.checkpoint = "incumbent.pk"
    cfg.loop.resume = True
    (cfg.loop.out_dir / "random-seed.json").write_text(json.dumps({"random_seed": cfg.random_seed}))
    iteration_dir = cfg.loop.out_dir / "iteration_0000"
    iteration_dir.mkdir()
    (iteration_dir / "state.json").write_text(
        json.dumps(
            {
                "iteration": 0,
                "status": "complete",
                "new_logdir": str(promoted),
            }
        )
    )
    monkeypatch.setattr(loop_mod, "resolve_seed_structures", lambda *args, **_: [])

    loop_mod.run_active_learning(cfg)

    assert cfg.mlip.backend == backend
    if backend == "mace":
        assert cfg.mlip.family == "checkpoint"
        assert cfg.mlip.model == str(promoted)
    elif backend == "uma":
        assert cfg.mlip.model_name == str(promoted)
    else:
        assert cfg.mlip.logdir == promoted
        assert cfg.mlip.checkpoint is None


def test_benchmark_sets_give_a_learning_curve_after_each_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    elemental_manifest,
    dataset_method_sidecar,
) -> None:
    import matsim_agents.workflows.active_learning.loop as loop_mod
    from matsim_agents.workflows.active_learning.config import BenchmarkSet
    from matsim_agents.workflows.active_learning.eval_report import learning_curve
    from matsim_agents.workflows.active_learning.evaluate import EvalMetrics

    cfg = _make_cfg(tmp_path)
    cfg.loop.n_iterations = 2
    reference = _campaign_elemental_manifest(cfg, elemental_manifest)
    cfg.trainer = TrainerConfig(enabled=False, validation_reference_set=reference)
    benchmark = tmp_path / "benchmark.extxyz"
    frame = Atoms("Si2", positions=[[0, 0, 0], [2.0, 0, 0]], cell=[6, 6, 6], pbc=True)
    frame.info["energy"] = -2.0
    frame.arrays["forces"] = np.zeros((2, 3))
    ase_write(benchmark, frame)
    dataset_method_sidecar(benchmark, reference)
    cfg.loop.benchmark_sets = [BenchmarkSet(name="frozen", dataset=benchmark)]
    _patch_runtime(loop_mod, monkeypatch)
    scored = []

    def fake_evaluate(mlip_cfg, frames, **kwargs):
        scored.append(kwargs["test_set_label"])
        values = dict.fromkeys(
            [
                "energy_mae_eV",
                "energy_rmse_eV",
                "energy_mae_eV_per_atom",
                "energy_rmse_eV_per_atom",
                "energy_mean_offset_eV_per_atom",
                "force_mae_eV_per_A",
                "force_rmse_eV_per_A",
            ],
            0.1,
        )
        return (
            EvalMetrics(
                backend="hydragnn",
                model_path=kwargs["model_path"],
                iteration=kwargs["iteration"],
                test_set=kwargs["test_set_label"],
                n_frames_total=1,
                n_frames_evaluated=1,
                n_energy_frames_evaluated=1,
                n_force_frames_evaluated=1,
                n_atoms_total=2,
                **values,
            ),
            {},
        )

    monkeypatch.setattr(al_promotion, "evaluate_frames", fake_evaluate)
    loop_mod.run_active_learning(cfg)
    assert scored == [str(benchmark)] * 2
    rows = learning_curve(cfg.loop.out_dir)
    assert [row["iteration"] for row in rows] == [0, 1]
    assert rows[0]["n_dft_labels_total"] < rows[1]["n_dft_labels_total"]
    assert rows[1]["force_mae_eV_per_A"] == 0.1 and rows[0]["benchmark"] == "frozen"


def test_benchmark_sets_need_elemental_references(tmp_path: Path) -> None:
    from matsim_agents.workflows.active_learning.config import BenchmarkSet

    cfg = _make_cfg(tmp_path)
    benchmark = tmp_path / "benchmark.extxyz"
    benchmark.write_text("")
    data = cfg.model_dump()
    data["loop"]["benchmark_sets"] = [BenchmarkSet(name="frozen", dataset=benchmark)]
    with pytest.raises(ValueError, match="need elemental DFT references"):
        ALConfig.model_validate(data)


def test_resume_rejects_a_different_root_seed_before_writing_seed_structures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = True
    (cfg.loop.out_dir / "random-seed.json").write_text(json.dumps({"random_seed": 1}))
    cfg.random_seed = 2
    resolved = []
    monkeypatch.setattr(loop_mod, "resolve_seed_structures", lambda *a, **k: resolved.append(1))

    with pytest.raises(ValueError, match="started with random_seed 1"):
        loop_mod.run_active_learning(cfg)
    assert resolved == []


def test_resume_rejects_legacy_iterations_without_a_recorded_seed(tmp_path: Path) -> None:
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = True
    iteration_dir = cfg.loop.out_dir / "iteration_0000"
    iteration_dir.mkdir()
    (iteration_dir / "state.json").write_text(json.dumps({"status": "complete", "iteration": 0}))

    with pytest.raises(ValueError, match="without a recorded random_seed"):
        loop_mod.run_active_learning(cfg)
    assert not (cfg.loop.out_dir / "random-seed.json").exists()


def test_resume_rejects_unseeded_partial_iterations_before_recording_a_seed(
    tmp_path: Path,
) -> None:
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = True
    (cfg.loop.out_dir / "iteration_0000").mkdir()  # partial: no state.json

    with pytest.raises(ValueError, match="without a recorded random_seed"):
        loop_mod.run_active_learning(cfg)
    assert not (cfg.loop.out_dir / "random-seed.json").exists()


def test_fresh_run_rejects_an_existing_run_directory(tmp_path: Path) -> None:
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = False
    (cfg.loop.out_dir / "random-seed.json").write_text(json.dumps({"random_seed": 5}))

    with pytest.raises(ValueError, match="already holds a run"):
        loop_mod.run_active_learning(cfg)
    assert json.loads((cfg.loop.out_dir / "random-seed.json").read_text()) == {"random_seed": 5}


def test_resumed_iteration_reuses_saved_dft_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = True
    _patch_runtime(loop_mod, monkeypatch)
    calls: list[str] = []

    class _CountingBackend(_FakeDFTBackend):
        def run_one(self, spec: DFTJobSpec) -> DFTResult:
            calls.append(spec.job_id)
            return super().run_one(spec)

    monkeypatch.setattr(al_labelling, "make_backend", lambda dft_cfg: _CountingBackend())
    append = loop_mod._append_labelled_frames

    def interrupted(*args, **kwargs):
        raise RuntimeError("node failure after DFT")

    monkeypatch.setattr(loop_mod, "_append_labelled_frames", interrupted)
    with pytest.raises(RuntimeError, match="node failure"):
        loop_mod.run_active_learning(cfg)
    assert len(calls) == 2
    attempts = list((cfg.loop.out_dir / "dft_attempts").iterdir())
    assert len(attempts) == 2
    for attempt in attempts:
        (attempt / "sentinel").write_text("original output")

    monkeypatch.setattr(loop_mod, "_append_labelled_frames", append)
    loop_mod.run_active_learning(cfg)

    state = json.loads((cfg.loop.out_dir / "iteration_0000" / "state.json").read_text())
    assert state["status"] == "complete"
    assert state["n_dft_reused"] == 2 and state["n_dft_converged"] == 2
    assert len(calls) == 2, "saved DFT labels were recomputed"
    assert len(ase_read(cfg.loop.out_dir / "dataset.extxyz", index=":")) == 2
    assert all((attempt / "sentinel").read_text() == "original output" for attempt in attempts)
    assert {
        frame.info["candidate_id"]
        for frame in ase_read(cfg.loop.out_dir / "dataset.extxyz", index=":")
    } == set(calls)


@pytest.mark.parametrize(
    ("has_kpoints", "change_kpoints", "expected_reused"),
    [(False, False, 2), (False, True, 1), (True, True, 1)],
)
def test_vasp_kspacing_attempt_cache_tracks_kpoints_presence(
    tmp_path, monkeypatch, has_kpoints, change_kpoints, expected_reused
):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = True
    _patch_runtime(loop_mod, monkeypatch)

    class KspacingBackend(_FakeDFTBackend):
        def run_one(self, spec):
            result = super().run_one(spec)
            work = Path(spec.work_dir)
            (work / "INCAR").write_text("KSPACING = 0.3\n")
            if not has_kpoints:
                (work / "KPOINTS").unlink()
            return result

    monkeypatch.setattr(al_labelling, "make_backend", lambda _: KspacingBackend())
    append = loop_mod._append_labelled_frames

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted after DFT")

    monkeypatch.setattr(loop_mod, "_append_labelled_frames", interrupt)
    with pytest.raises(RuntimeError, match="interrupted after DFT"):
        loop_mod.run_active_learning(cfg)
    attempts = list((cfg.loop.out_dir / "dft_attempts").iterdir())
    assert len(attempts) == 2
    record = json.loads((attempts[0] / "attempt.json").read_text())
    assert record["status"] == "converged"
    assert ("KPOINTS" in record["artifact_sha256"]) == has_kpoints
    if change_kpoints:
        kpoints = attempts[0] / record["identity"] / "KPOINTS"
        if has_kpoints:
            kpoints.unlink()
        else:
            kpoints.write_text("changed sampling")

    monkeypatch.setattr(loop_mod, "_append_labelled_frames", append)
    loop_mod.run_active_learning(cfg)
    state = json.loads((cfg.loop.out_dir / "iteration_0000" / "state.json").read_text())
    assert state["n_dft_reused"] == expected_reused
    assert len(list((cfg.loop.out_dir / "dft_attempts").iterdir())) == 4 - expected_reused


def test_failed_attempt_is_retained_and_retry_gets_new_id(tmp_path, monkeypatch):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = True
    cfg.loop.fail_fast = True
    _patch_runtime(loop_mod, monkeypatch)
    seen = []

    class FlakyBackend(_FakeDFTBackend):
        def run_one(self, spec):
            result = super().run_one(spec)
            path = Path(spec.work_dir)
            (path / "output.txt").write_text(f"attempt {len(seen)}")
            seen.append(path)
            if len(seen) == 1:
                result.converged = False
                result.return_code = 1
            return result

    monkeypatch.setattr(al_labelling, "make_backend", lambda _: FlakyBackend())
    with pytest.raises(RuntimeError, match="jobs failed"):
        loop_mod.run_active_learning(cfg)
    failed = seen[0]
    assert json.loads((failed.parent / "attempt.json").read_text())["status"] == "failed"
    loop_mod.run_active_learning(cfg)
    assert len(seen) == 3
    assert seen[-1] != failed
    assert (failed / "output.txt").read_text() == "attempt 0"
    assert json.loads((seen[-1].parent / "attempt.json").read_text())["status"] == "converged"
    assert (failed.parent / "structure.json").is_file()


def test_same_candidate_ids_in_different_rounds_have_distinct_attempts(tmp_path, monkeypatch):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.n_iterations = 2
    _patch_runtime(loop_mod, monkeypatch)
    loop_mod.run_active_learning(
        cfg, candidate_sampler=lambda *_: [_make_candidate(i) for i in range(2)]
    )
    attempts = list((cfg.loop.out_dir / "dft_attempts").iterdir())
    records = [json.loads((attempt / "attempt.json").read_text()) for attempt in attempts]
    assert len(attempts) == 4
    assert len({record["attempt_id"] for record in records}) == 4
    assert {record["iteration"] for record in records} == {0, 1}
    assert len({record["identity"] for record in records}) == 2


def test_changed_cached_output_forces_new_attempt(tmp_path, monkeypatch):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    cfg.loop.resume = True
    _patch_runtime(loop_mod, monkeypatch)
    append = loop_mod._append_labelled_frames

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(loop_mod, "_append_labelled_frames", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        loop_mod.run_active_learning(cfg)
    attempts = list((cfg.loop.out_dir / "dft_attempts").iterdir())
    record = json.loads((attempts[0] / "attempt.json").read_text())
    (attempts[0] / record["identity"] / "vasprun.xml").write_text("changed")
    monkeypatch.setattr(loop_mod, "_append_labelled_frames", append)
    loop_mod.run_active_learning(cfg)
    assert len(list((cfg.loop.out_dir / "dft_attempts").iterdir())) == 3
    state = json.loads((cfg.loop.out_dir / "iteration_0000/state.json").read_text())
    assert state["n_dft_reused"] == 1


def test_resume_refuses_to_delete_dft_outside_archive(tmp_path):
    from matsim_agents.workflows.active_learning.resume import _scan_resume

    old_work = tmp_path / "iteration_0000" / "dft" / "candidate"
    old_work.mkdir(parents=True)
    (old_work / "pw.out").write_text("preserve")
    with pytest.raises(ValueError, match="outside the attempt archive"):
        _scan_resume(tmp_path)
    assert (old_work / "pw.out").read_text() == "preserve"


def test_duplicate_candidate_ids_are_rejected_before_dft(tmp_path, monkeypatch):
    import matsim_agents.workflows.active_learning.loop as loop_mod

    cfg = _make_cfg(tmp_path)
    _patch_runtime(loop_mod, monkeypatch)
    duplicate = _make_candidate(0)
    with pytest.raises(ValueError, match="unique within an iteration"):
        loop_mod.run_active_learning(cfg, candidate_sampler=lambda *_: [duplicate, duplicate])
    assert not (cfg.loop.out_dir / "dft_attempts").exists()


def test_attempt_id_collision_cannot_overwrite_existing_work(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from matsim_agents.workflows.active_learning import dft_attempts

    existing = tmp_path / "dft_attempts" / "existing"
    existing.mkdir(parents=True)
    (existing / "output").write_text("preserved")
    identifiers = iter([SimpleNamespace(hex="existing"), SimpleNamespace(hex="new")])
    monkeypatch.setattr(dft_attempts, "uuid4", lambda: next(identifiers))
    attempt = dft_attempts.create_attempt(tmp_path, iteration=0, kind="single_point", identity="c")
    assert attempt.name == "new"
    assert (existing / "output").read_text() == "preserved"


def test_interrupted_attempt_initialization_does_not_block_restart(tmp_path, monkeypatch):
    from matsim_agents.workflows.active_learning import dft_attempts

    def interrupt(directory, record):
        (directory / "partial").write_text("preserved")
        assert dft_attempts.read_attempts(tmp_path, kind="single_point") == []
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(dft_attempts, "write_attempt", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            dft_attempts.create_attempt(
                tmp_path, iteration=0, kind="single_point", identity="first"
            )
    assert dft_attempts.read_attempts(tmp_path, kind="single_point") == []
    assert len(list((tmp_path / ".dft_attempt_staging").glob("*/partial"))) == 1
    attempt = dft_attempts.create_attempt(
        tmp_path, iteration=0, kind="single_point", identity="second"
    )
    [record] = dft_attempts.read_attempts(tmp_path, kind="single_point")
    assert record["attempt_id"] == attempt.name and record["identity"] == "second"


@pytest.mark.parametrize("candidate_id", ["", ".", "..", "../other", "x/y"])
def test_candidate_ids_cannot_escape_attempt_directory(candidate_id):
    candidate = _make_candidate(0)
    candidate.candidate_id = candidate_id
    with pytest.raises(ValueError, match="single path components"):
        al_labelling._validate_candidate_ids([candidate])


def test_saved_dft_label_is_not_reused_for_a_different_geometry(tmp_path: Path) -> None:

    cfg = _make_cfg(tmp_path)
    ledger = tmp_path / "labels.jsonl"
    spec = DFTJobSpec(
        job_id="cand_000", atoms=_make_candidate(0).atoms, work_dir=str(tmp_path / "x")
    )
    al_labelling._save_dft_label(
        ledger, al_labelling._dft_label_key(cfg, spec), _FakeDFTBackend().run_one(spec)
    )
    with ledger.open("a") as handle:
        handle.write('{"key": "truncated')
    moved = DFTJobSpec(job_id="cand_000", atoms=_make_candidate(1).atoms, work_dir="x")

    labels = al_labelling._load_dft_labels(ledger)
    assert list(labels) == [al_labelling._dft_label_key(cfg, spec)]
    assert al_labelling._dft_label_key(cfg, moved) not in labels


def test_dft_label_without_moments_is_not_reused(tmp_path: Path, caplog) -> None:
    import dataclasses

    from ase.io.jsonio import encode

    cfg = _make_cfg(tmp_path)
    ledger = tmp_path / "labels.jsonl"
    spec = DFTJobSpec(
        job_id="cand_000", atoms=_make_candidate(0).atoms, work_dir=str(tmp_path / "x")
    )
    old = dataclasses.asdict(_FakeDFTBackend().run_one(spec))
    del old["magmoms_muB"]
    key = al_labelling._dft_label_key(cfg, spec)
    ledger.write_text(encode({"key": key, "result": old}) + "\n")

    assert al_labelling._load_dft_labels(ledger) == {}
    assert "predates recorded per-atom moments" in caplog.text


def _run_magnetic_loop(tmp_path: Path, monkeypatch, max_dft_calculations=None):
    from dataclasses import replace

    import matsim_agents.workflows.active_learning.loop as loop_mod
    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.science.magnetism.survey import ElementStart, MagneticSurvey
    from matsim_agents.workflows.active_learning.config import ALMagnetismConfig

    # The integration CI job does not put the repo root on sys.path.
    spec = importlib.util.spec_from_file_location(
        "synthetic_upf", Path(__file__).resolve().parents[1] / "synthetic_upf.py"
    )
    synthetic_upf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synthetic_upf)
    write_synthetic_upf = synthetic_upf.write_synthetic_upf

    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    write_synthetic_upf(pseudo, "Si.upf", "Si")
    for name in ("pw.x", "wrap.sh"):
        (tmp_path / name).write_text("synthetic")
    base = _make_cfg(tmp_path)
    cfg = base.model_copy(
        update={
            "dft": DFTConfig(
                backend="qe",
                qe=QEBackendConfig(
                    pw_bin=tmp_path / "pw.x",
                    pw_wrapper=tmp_path / "wrap.sh",
                    pseudo_dir=pseudo,
                    pseudopotentials={"Si": "Si.upf"},
                ),
            ),
            "magnetism": ALMagnetismConfig(
                survey=MagneticSurvey(
                    elements={"Si": ElementStart(moment_muB=1.0, qe_starting_magnetization=0.2)}
                ),
                states=["nonmagnetic", "ferromagnetic", "antiferromagnetic"],
                nn_cutoff_A=2.6,
            ),
        }
    )
    ALConfig.model_validate(cfg.model_dump())  # the combination is valid
    with pytest.raises(ValueError, match="dft.backend='qe'"):
        ALConfig.model_validate({**cfg.model_dump(), "dft": base.dft.model_dump()})

    class FakeQE(_FakeDFTBackend):
        name = "qe"

        def run_one(self, spec: DFTJobSpec) -> DFTResult:
            result = super().run_one(spec)
            for name in ("pw.in", "pw.out"):
                (Path(spec.work_dir) / name).write_text(f"synthetic {name}")
            moments = spec.atoms.get_initial_magnetic_moments() * 0.8
            shift = {"nonmagnetic": 0.0, "ferromagnetic": -0.1, "antiferromagnetic": -0.2}
            return replace(
                result,
                backend="qe",
                energy_eV=result.energy_eV + shift[spec.magnetic_config.mode],
                magmoms_muB=moments,
            )

    _patch_runtime(loop_mod, monkeypatch)
    monkeypatch.setattr(al_labelling, "make_backend", lambda dft_cfg: FakeQE())
    cfg.loop.max_dft_calculations = max_dft_calculations
    loop_mod.run_active_learning(cfg)
    return cfg, json.loads((cfg.loop.out_dir / "iteration_0000" / "state.json").read_text())


@pytest.mark.parametrize(("cap", "n_labels"), [(4, 3), (5, 3), (2, 0)])
def test_magnetic_states_are_trimmed_to_the_dft_budget_by_whole_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap, n_labels
) -> None:
    # Two selected geometries with three states each; only whole geometries are labelled.
    cfg, state = _run_magnetic_loop(tmp_path, monkeypatch, max_dft_calculations=cap)
    assert state["n_selected"] == len(state["selected_candidate_ids"]) == n_labels
    if n_labels:
        frames = ase_read(cfg.loop.out_dir / "dataset.extxyz", index=":")
        assert len(frames) == n_labels
        assert len({frame.info["magnetic_parent_candidate_id"] for frame in frames}) == 1
    else:
        assert state["status"] == "complete"
        assert "fit the remaining DFT budget" in state["notes"]
        assert not (cfg.loop.out_dir / "dataset.extxyz").exists()
        assert not (cfg.loop.out_dir / "iteration_0001").exists()


def test_magnetism_labels_every_state_with_its_dft_moments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, state = _run_magnetic_loop(tmp_path, monkeypatch)
    assert state["n_selected"] == 6 and state["n_dft_converged"] == 6
    frames = ase_read(cfg.loop.out_dir / "dataset.extxyz", index=":")
    assert len(frames) == 6  # the three states of one geometry are distinct labels
    by_id = {frame.info["candidate_id"]: frame for frame in frames}
    for candidate_id, frame in by_id.items():
        moments = frame.calc.results["magmoms"]  # ASE reads extxyz magmoms as a result
        if candidate_id.endswith("-nonmagnetic"):
            np.testing.assert_array_equal(moments, 0.0)
        elif candidate_id.endswith("-ferromagnetic"):
            np.testing.assert_allclose(moments, [0.8, 0.8])
        else:
            np.testing.assert_allclose(sorted(moments), [-0.8, 0.8])
