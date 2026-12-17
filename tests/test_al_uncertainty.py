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

"""Unit tests for the active-learning uncertainty / acquisition module.

These tests use synthetic ASE Atoms + tiny mock "calculator" objects that
return canned forces, so they run in milliseconds and do not require
HydraGNN or a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from ase import Atoms

from matsim_agents.workflows.active_learning.config import AcquisitionConfig
from matsim_agents.workflows.active_learning.md_sampler import Candidate
from matsim_agents.workflows.active_learning.uncertainty import (
    ensemble_force_statistics,
    greedy_farthest_point,
    score_ensemble,
    score_random,
    select_candidates,
)

# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _make_candidate(symbol: str = "Si", n_atoms: int = 2, idx: int = 0) -> Candidate:
    atoms = Atoms(
        symbols=[symbol] * n_atoms,
        positions=np.random.default_rng(idx).normal(size=(n_atoms, 3)) * 0.1,
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    return Candidate(
        candidate_id=f"cand_{idx:03d}",
        atoms=atoms,
        seed_path=f"/seed/{symbol}.vasp",
        md_step=idx,
    )


@dataclass
class _ConstantForceCalc:
    """Tiny stand-in calculator that always returns a fixed forces array.

    Mimics just enough of an ASE calculator for the uncertainty scorer:
    `atoms.get_forces()` after `atoms.calc = self` must return our value.
    """

    forces: np.ndarray

    def get_forces(self, atoms: Atoms) -> np.ndarray:  # pragma: no cover
        return self.forces

    # ASE attaches the calculator and calls calculate()/results lookups.
    # The minimal interface used by uncertainty._forces_from is just
    # `atoms.get_forces()`, which dispatches via ASE -> calc.calculate.
    # ASE's BaseCalculator path is simpler if we expose a `calculate` method.
    def calculate(self, atoms=None, properties=None, system_changes=None) -> None:
        self.results = {"forces": self.forces}

    implemented_properties = ["forces"]


# --------------------------------------------------------------------------- #
# score_ensemble                                                              #
# --------------------------------------------------------------------------- #


def test_score_ensemble_identical_models_yield_zero() -> None:
    """If every model predicts the same forces, disagreement must be zero."""
    cands = [_make_candidate(idx=i) for i in range(3)]
    f = np.zeros((2, 3))
    calcs = [_ConstantForceCalc(forces=f.copy()) for _ in range(3)]

    scores = score_ensemble(cands, calcs)
    assert scores.shape == (3,)
    assert np.allclose(scores, 0.0)


def test_score_ensemble_disagreement_is_positive() -> None:
    """Disagreeing models must produce strictly-positive scores."""
    cands = [_make_candidate(idx=i) for i in range(2)]
    calcs = [
        _ConstantForceCalc(forces=np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        _ConstantForceCalc(forces=np.array([[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])),
    ]
    scores = score_ensemble(cands, calcs)
    assert (scores > 0).all()


def test_ensemble_force_statistics_known_values() -> None:
    forces = np.zeros((2, 54, 3))
    forces[:, 0, 0] = [-0.1, 0.1]
    statistics = ensemble_force_statistics(forces)
    assert np.allclose(statistics["mean_forces"], 0)
    assert statistics["component_std"][0][0] == pytest.approx(0.1)
    assert statistics["rms_std"] == pytest.approx(0.1 / np.sqrt(162))
    assert statistics["max_atom_rms_std"] == pytest.approx(0.1 / np.sqrt(3))
    forces[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ensemble_force_statistics(forces)


@pytest.mark.parametrize("policy,expected", [("skip", 0), ("top_n", 1)])
def test_below_threshold_policy_is_explicit(policy, expected) -> None:
    calculators = [_ConstantForceCalc(np.zeros((2, 3))) for _ in range(2)]
    config = AcquisitionConfig(
        n_select=1,
        min_uncertainty_eV_per_A=0.02,
        below_threshold_policy=policy,
        diversity_filter=False,
    )
    selected, scores = select_candidates(
        [_make_candidate()],
        config,
        primary_calculator=None,
        ensemble_calculators=calculators,
        seed=0,
    )
    assert len(selected) == expected
    assert scores[0] == 0


def test_score_ensemble_requires_two_models() -> None:
    cands = [_make_candidate()]
    with pytest.raises(ValueError, match=r">=2"):
        score_ensemble(cands, [_ConstantForceCalc(forces=np.zeros((2, 3)))])


# --------------------------------------------------------------------------- #
# score_random                                                                #
# --------------------------------------------------------------------------- #


def test_score_random_is_reproducible() -> None:
    cands = [_make_candidate(idx=i) for i in range(5)]
    a = score_random(cands, np.random.default_rng(0))
    b = score_random(cands, np.random.default_rng(0))
    assert np.allclose(a, b)
    assert a.shape == (5,)


# --------------------------------------------------------------------------- #
# greedy_farthest_point                                                       #
# --------------------------------------------------------------------------- #


def test_greedy_farthest_point_picks_diverse_compositions() -> None:
    """Greedy FPS must pick across multiple element types when available."""
    # Mix three element types so FPS is forced to spread its picks.
    cands = (
        [_make_candidate("Si", idx=i) for i in range(4)]
        + [_make_candidate("Li", idx=10 + i) for i in range(4)]
        + [_make_candidate("O", idx=20 + i) for i in range(4)]
    )
    scores = np.ones(len(cands))
    chosen = greedy_farthest_point(cands, scores, n_select=3)

    # Three picks across three distinct elements.
    chosen_symbols = {cands[i].atoms.get_chemical_symbols()[0] for i in chosen}
    assert len(chosen_symbols) == 3


def test_greedy_farthest_point_returns_all_when_n_geq_pool() -> None:
    cands = [_make_candidate(idx=i) for i in range(3)]
    scores = np.array([0.1, 0.2, 0.3])
    chosen = greedy_farthest_point(cands, scores, n_select=10)
    assert sorted(chosen) == [0, 1, 2]


# --------------------------------------------------------------------------- #
# select_candidates: end-to-end via the acquisition strategies                #
# --------------------------------------------------------------------------- #


def test_select_candidates_random_strategy() -> None:
    cands = [_make_candidate(idx=i) for i in range(8)]
    cfg = AcquisitionConfig(strategy="random", n_select=3, diversity_filter=False)
    selected, scores = select_candidates(cands, cfg, primary_calculator=None, seed=0)
    assert len(selected) == 3
    assert scores.shape == (8,)


def test_select_candidates_ensemble_strategy_picks_high_disagreement() -> None:
    """The candidate with the largest model disagreement must be selected."""
    cands = [_make_candidate(idx=i, symbol="Si") for i in range(4)]
    # Model A always predicts zero; Model B predicts something different on
    # candidate index 2 only -> only that candidate has nonzero disagreement.
    forces_default = np.zeros((2, 3))

    @dataclass
    class _PerCandCalc:
        signature: str  # "A" or "B"

        def get_forces(self, atoms: Atoms) -> np.ndarray:
            if self.signature == "B" and atoms.info.get("idx") == 2:
                return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
            return forces_default.copy()

        def calculate(self, atoms=None, properties=None, system_changes=None) -> None:
            self.results = {"forces": self.get_forces(atoms)}

        implemented_properties = ["forces"]

    # Tag each Atoms with a stable index so the calculator can branch.
    for i, c in enumerate(cands):
        c.atoms.info["idx"] = i

    calcs = [_PerCandCalc(signature="A"), _PerCandCalc(signature="B")]
    cfg = AcquisitionConfig(strategy="ensemble", n_select=1, diversity_filter=False)
    selected, scores = select_candidates(
        cands, cfg, primary_calculator=None, ensemble_calculators=calcs, seed=0
    )
    assert len(selected) == 1
    assert selected[0].candidate_id == cands[2].candidate_id
    # The non-disagreeing candidates must score zero, the disagreeing one >0.
    nonzero = np.flatnonzero(scores > 0)
    assert nonzero.tolist() == [2]


def test_select_candidates_ensemble_requires_two_calculators() -> None:
    cands = [_make_candidate(idx=0)]
    cfg = AcquisitionConfig(strategy="ensemble", n_select=1)
    with pytest.raises(ValueError, match=r"ensemble"):
        select_candidates(
            cands,
            cfg,
            primary_calculator=None,
            ensemble_calculators=[_ConstantForceCalc(forces=np.zeros((2, 3)))],
            seed=0,
        )


def test_select_candidates_empty_input_returns_empty() -> None:
    cfg = AcquisitionConfig(strategy="random", n_select=5)
    selected, scores = select_candidates([], cfg, primary_calculator=None, seed=0)
    assert selected == []
    assert scores.shape == (0,)


# --------------------------------------------------------------------------- #
# inject_inference_dropout: MC-Dropout on a model without native dropout       #
# --------------------------------------------------------------------------- #


def test_inject_inference_dropout_makes_mc_dropout_nonzero() -> None:
    """A model trained without dropout yields ZERO MC-Dropout variance until
    test-time dropout is injected; afterwards the variance is strictly positive.
    """
    import torch
    import torch.nn as nn

    from matsim_agents.backends.mlip.dropout import inject_inference_dropout
    from matsim_agents.workflows.active_learning.uncertainty import score_mc_dropout

    class _TorchForceCalc:
        """Minimal ASE-like calc: forces = MLP(positions), no native dropout."""

        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            torch.manual_seed(0)
            self.model = nn.Sequential(
                nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 3)
            )
            self.model.eval()

        def get_forces(self, atoms: Atoms) -> np.ndarray:
            x = torch.tensor(atoms.get_positions(), dtype=torch.float32)
            out = self.model(x)
            return out.detach().numpy().astype(np.float64)

        def calculate(self, atoms=None, properties=None, system_changes=None) -> None:
            x = torch.tensor(atoms.get_positions(), dtype=torch.float32)
            out = self.model(x)
            self.results = {
                "energy": float(out.sum().item()),
                "forces": out.detach().numpy().astype(np.float64),
            }

    cands = [_make_candidate(idx=i, n_atoms=3) for i in range(4)]

    # 1) No dropout layers -> every pass identical -> zero variance.
    calc = _TorchForceCalc()
    before = score_mc_dropout(cands, calc, passes=8, p=0.1, seed=0)
    assert np.allclose(before, 0.0)

    # 2) Inject dropout -> stochastic passes -> positive variance.
    n = inject_inference_dropout(calc.model, p=0.2, target_layers="linear")
    assert n >= 1
    after = score_mc_dropout(cands, calc, passes=16, p=0.2, seed=0)
    assert (after > 0).all()

    # 3) Injection is dormant for ordinary (eval-mode) prediction: two plain
    #    force evaluations must be identical.
    calc.model.eval()
    a = _make_candidate(idx=99, n_atoms=3)
    f1 = a.atoms.copy()
    f1.calc = calc
    forces_1 = np.asarray(f1.get_forces())
    f2 = a.atoms.copy()
    f2.calc = calc
    forces_2 = np.asarray(f2.get_forces())
    assert np.allclose(forces_1, forces_2)


def test_mc_dropout_resets_ase_calculator_between_passes() -> None:
    import torch.nn as nn
    from ase.calculators.calculator import Calculator, all_changes

    from matsim_agents.workflows.active_learning.uncertainty import score_mc_dropout

    class CachedCalculator(Calculator):
        implemented_properties = ["forces"]

        def __init__(self):
            super().__init__()
            self.model = nn.Sequential(nn.Dropout(p=0.5))
            self.calls = 0

        def calculate(self, atoms=None, properties=("forces",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.calls += 1
            self.results["forces"] = np.full((len(atoms), 3), float(self.calls))

    calculator = CachedCalculator()
    scores = score_mc_dropout(
        [_make_candidate(idx=0, n_atoms=2)], calculator, passes=4, p=0.5, seed=0
    )

    assert calculator.calls == 4
    assert scores[0] > 0.0


def test_inject_inference_dropout_is_idempotent() -> None:
    import torch.nn as nn

    from matsim_agents.backends.mlip.dropout import inject_inference_dropout

    model = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 3))
    n1 = inject_inference_dropout(model, p=0.1)
    n2 = inject_inference_dropout(model, p=0.1)
    assert n1 == 2  # two Linear layers
    assert n2 == 0  # already instrumented -> nothing new injected


def test_mc_dropout_pathway_shares_dropout_draw_on_accelerator() -> None:
    import torch
    import torch.nn as nn
    from ase.calculators.calculator import Calculator, all_changes

    from matsim_agents.workflows.active_learning.uncertainty import score_mc_dropout_pathway

    if not (torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available())):
        pytest.skip("no accelerator available")
    device = torch.device("cuda" if torch.cuda.is_available() else "xpu")

    class RecordingCalculator(Calculator):
        implemented_properties = ["energy"]

        def __init__(self):
            super().__init__()
            self.model = nn.Sequential(nn.Dropout(p=0.5)).to(device)
            self.model.register_parameter("anchor", nn.Parameter(torch.ones(1, device=device)))
            self.energies: list[float] = []

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            energy = float(self.model(torch.ones(256, device=device)).sum())
            self.energies.append(energy)
            self.results["energy"] = energy

    calculator = RecordingCalculator()
    images = [Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.7 + 0.1 * i]]) for i in range(3)]
    passes = 4
    score = score_mc_dropout_pathway(images, calculator, passes, 0.5, seed=0)

    per_pass = np.asarray(calculator.energies).reshape(passes, len(images))
    assert (per_pass == per_pass[:, :1]).all()
    assert len({round(value, 6) for value in per_pass[:, 0]}) > 1
    assert score.forward_barrier_eV == 0.0
