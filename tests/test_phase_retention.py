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

"""Aliovalent arrangements, phase diagnostics, thermal cycles, retention ranking, Green-Kubo."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ase import units
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write

from matsim_agents.core.seeding import numpy_rng
from matsim_agents.science.phases.diagnostics import (
    UNRESOLVED,
    DiagnosticSettings,
    classify,
    signature,
)
from matsim_agents.science.phases.dynamics_checks import nve_energy_drift
from matsim_agents.science.phases.green_kubo import (
    EV_PER_A_PS_K_TO_W_PER_M_K,
    green_kubo_conductivity,
)
from matsim_agents.science.phases.retention import (
    PhasePair,
    dft_gap_tolerance,
    phase_order_validation,
    rank_recipes,
    repeat_check,
    retention_record,
)
from matsim_agents.science.phases.thermal_cycle import (
    Segment,
    ThermalSchedule,
    mean_expansion_coefficient,
    run_thermal_cycle,
)
from matsim_agents.science.structures.aliovalent import (
    DopantRecipe,
    matched_arrangements,
    net_charge,
)

CHARGES = {"Zr": 4, "Ca": 2, "Mg": 2, "Y": 3, "O": -2}


def _recipe(name, **dopants):
    return DopantRecipe(
        name=name,
        host_cation="Zr",
        anion="O",
        dopants=dopants,
        host_charge=4,
        dopant_charges={k: CHARGES[k] for k in dopants},
        anion_charge=-2,
    )


def test_recipe_vacancy_count_follows_charge_balance():
    assert _recipe("A", Ca=10, Mg=10).n_vacancies == 20
    assert _recipe("Y", Y=20).n_vacancies == 10
    with pytest.raises(ValueError, match="whole vacancy"):
        _recipe("odd", Y=3)


def test_matched_arrangements_share_sites_and_are_neutral():
    parent = bulk("ZrO2", "fluorite", a=5.1, cubic=True).repeat(2)  # 32 Zr, 64 O
    a, b = _recipe("A", Ca=2, Mg=2), _recipe("B", Ca=3, Mg=1)
    arrs = matched_arrangements(parent, [a, b], n_arrangements=3, seed=7, placement="near_dopant")
    assert len({tuple(x.vacancy_sites) for x in arrs}) == 3
    for arr in arrs:
        sa, sb = arr.structures["A"], arr.structures["B"]
        assert len(sa) == len(sb) == len(parent) - 4
        assert net_charge(sa, CHARGES) == net_charge(sb, CHARGES) == 0
        assert np.allclose(sa.positions, sb.positions)
        diff = np.array(sa.get_chemical_symbols()) != np.array(sb.get_chemical_symbols())
        assert diff.sum() == 1  # one Mg relabeled Ca
    repeat = matched_arrangements(parent, [a, b], n_arrangements=3, seed=7, first_index=3)
    assert {r.index for r in repeat}.isdisjoint({r.index for r in arrs})
    with pytest.raises(ValueError, match="matched recipes"):
        matched_arrangements(parent, [a, _recipe("C", Ca=1)], n_arrangements=1, seed=7)


def _settings():
    return DiagnosticSettings(
        cation_species=("Zr",), anion_species=("O",), coordination_cutoff_A=2.6, repeats=(1, 1, 1)
    )


def _tetragonal(c_over_a, shift):
    atoms = bulk("ZrO2", "fluorite", a=5.1, cubic=True)
    atoms.set_cell(atoms.cell.array * np.diag([1, 1, c_over_a]), scale_atoms=True)
    ref = atoms.positions.copy()
    pos = atoms.positions.copy()
    oxygens = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "O"]
    for k, i in enumerate(oxygens):
        pos[i, 2] += shift * (1 if k % 2 else -1)
    atoms.positions = pos
    return atoms, ref


def test_classifier_agrees_on_clear_cases_and_flags_disagreement():
    s = _settings()
    refs = {}
    for phase, (q, d) in {"cubic": (1.0, 0.0), "tetragonal": (1.03, 0.08)}.items():
        refs[phase] = []
        for e in (0.0, 0.002):
            atoms, ref = _tetragonal(q + e, d + e)
            refs[phase].append(signature(atoms, s, reference_positions_A=ref))
    atoms, ref = _tetragonal(1.029, 0.079)
    assert classify(signature(atoms, s, reference_positions_A=ref), refs, s).phase == "tetragonal"
    # Tetragonal cell with no oxygen shift: metric and local order point different ways.
    atoms, ref = _tetragonal(1.03, 0.0)
    result = classify(signature(atoms, s, reference_positions_A=ref), refs, s)
    assert result.phase == UNRESOLVED and result.reasons


def test_worked_ranking_example():
    a = retention_record("A", ["retained"] * 4 + ["transformed"] * 2)
    b = retention_record("B", ["retained"] * 5 + ["transformed"])
    assert rank_recipes([a, b]).leader == "B"
    # Guide example: 4 retained, 1 unresolved, 1 transformed against 4/6 is not yet a lead.
    b2 = retention_record("B", ["retained"] * 4 + ["unresolved", "transformed"])
    assert b2.bounds == pytest.approx((4 / 6, 5 / 6))
    assert rank_recipes([a, b2]).decision == "resolve_unresolved"
    clear = rank_recipes(
        [
            retention_record("A", ["retained"] + ["transformed"] * 5),
            retention_record("B", ["retained"] * 6),
        ]
    )
    assert clear.decision == "lead" and clear.leader == "B"
    failed = retention_record("C", ["retained", "failed"])
    assert failed.classified == 1 and failed.failed == 1


def test_m4_gate_and_m2_tolerance_and_m6_repeat():
    pairs = [PhasePair(label=f"p{i}", model_gap_meV=5, reference_gap_meV=6) for i in range(19)]
    pairs += [PhasePair(label="wrong", model_gap_meV=-2, reference_gap_meV=3)]
    pairs += [PhasePair(label="tie", model_gap_meV=1, reference_gap_meV=1)]
    ok = phase_order_validation(pairs, resolution_meV=2, force_rmse_eV_A=0.12)
    assert ok.passed and ok.resolved == 20 and ok.ties == 1 and ok.correct == 19
    assert not phase_order_validation(pairs, resolution_meV=2, force_rmse_eV_A=0.18).passed
    series = [{"A_tm": 8, "B_tm": 2, "B_ct": -5}, {"A_tm": 7, "B_tm": 1, "B_ct": -7}]
    assert dft_gap_tolerance(series) == 2
    lead = rank_recipes(
        [
            retention_record("A", ["retained"] + ["transformed"] * 5),
            retention_record("B", ["retained"] * 6),
        ]
    )
    assert repeat_check(lead, lead, {"g": 8}, {"g": 9}, tolerance_meV=2).passed
    assert not repeat_check(lead, lead, {"g": 8}, {"g": 11}, tolerance_meV=2).passed


def test_emt_is_conservative_and_nve_drift_is_small():
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    cu.rattle(0.05, seed=1)
    from matsim_agents.science.properties.consistency import finite_difference_check

    report = finite_difference_check(EMT(), cu, stress=False)
    assert report["forces_max_abs_err_eV_per_A"] < 1e-4
    drift = nve_energy_drift(
        cu, EMT, temperature_K=300, timesteps_fs=[1.0, 2.0], duration_fs=100, seed=4
    )
    assert drift.recommended_timestep_fs == 2.0


def test_thermal_cycle_returns_to_start_with_small_strain():
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    schedule = ThermalSchedule(
        segments=(
            Segment(label="start", start_K=300, end_K=300, steps=200),
            Segment(label="heat", start_K=300, end_K=900, steps=200),
            Segment(label="cool", start_K=900, end_K=300, steps=200),
            Segment(label="end", start_K=300, end_K=300, steps=200),
        ),
        timestep_fs=2.0,
        sample_every=20,
        seed=5,
    )
    traj = run_thermal_cycle(cu, EMT, schedule)
    assert not traj.problems
    # 32 atoms: the instantaneous cell fluctuates by about 1 %.
    assert all(np.isfinite(traj.residual_strain)) and max(map(abs, traj.residual_strain)) < 0.05
    assert len(mean_expansion_coefficient(traj, "heat")) == 3
    with pytest.raises(ValueError, match="return"):
        ThermalSchedule(
            segments=(
                Segment(label="a", start_K=300, end_K=300, steps=1),
                Segment(label="b", start_K=400, end_K=400, steps=1),
            ),
            seed=1,
        )


def test_green_kubo_recovers_an_ou_process():
    tau_ps, var, dt_fs, n = 0.2, 1e-4, 2.0, 40000
    phi = np.exp(-dt_fs / 1000 / tau_ps)
    runs = []
    for k in range(4):
        rng = numpy_rng(11, "gk", k)
        j = np.zeros((n, 3))
        noise = rng.normal(scale=np.sqrt(var * (1 - phi**2)), size=(n, 3))
        for t in range(1, n):
            j[t] = phi * j[t - 1] + noise[t]
        runs.append(j)
    volume, temp = 1000.0, 1000.0
    result = green_kubo_conductivity(
        runs,
        volume_A3=volume,
        temperature_K=temp,
        sample_interval_fs=dt_fs,
        correlation_time_ps=2.0,
        max_plateau_slope=0.5,
    )
    expected = volume / (units.kB * temp**2) * var * tau_ps * EV_PER_A_PS_K_TO_W_PER_M_K
    assert result.kappa_W_mK is not None, result.problems
    assert result.kappa_W_mK == pytest.approx(expected, rel=0.25)
    single = green_kubo_conductivity(
        runs[:1],
        volume_A3=volume,
        temperature_K=temp,
        sample_interval_fs=dt_fs,
        correlation_time_ps=2.0,
        max_plateau_slope=0.5,
    )
    assert single.kappa_W_mK is None


def test_retention_workflow_end_to_end(tmp_path):
    from matsim_agents.workflows.phase_retention import RetentionScreenConfig, run_retention_screen

    # Rock-salt NiO stand-in that EMT can evaluate: Cu and Ag (+1) replace Ni (+2).
    parent = bulk("NiO", "rocksalt", a=4.17, cubic=True).repeat(2)
    write(tmp_path / "parent.extxyz", parent)
    squashed = parent.copy()
    squashed.set_cell(parent.cell.array * np.diag([1, 1, 1.08]), scale_atoms=True)
    write(tmp_path / "cubic.extxyz", parent)
    write(tmp_path / "tetra.extxyz", squashed)
    recipe = dict(host_cation="Ni", anion="O", host_charge=2, anion_charge=-2)
    config = RetentionScreenConfig(
        mlip={"backend": "emt"},
        parent=tmp_path / "parent.extxyz",
        target_phase="cubic",
        references={"cubic": tmp_path / "cubic.extxyz", "tetragonal": tmp_path / "tetra.extxyz"},
        recipes=[
            DopantRecipe(
                name="A", dopants={"Cu": 1, "Ag": 1}, dopant_charges={"Cu": 1, "Ag": 1}, **recipe
            ),
            DopantRecipe(name="B", dopants={"Cu": 2}, dopant_charges={"Cu": 1}, **recipe),
        ],
        n_arrangements=2,
        seed=9,
        schedule=ThermalSchedule(
            segments=(
                Segment(label="start", start_K=100, end_K=100, steps=20),
                Segment(label="hot", start_K=100, end_K=300, steps=20),
                Segment(label="end", start_K=300, end_K=100, steps=20),
                Segment(label="end_hold", start_K=100, end_K=100, steps=20),
            ),
            pressure_GPa=None,
            sample_every=5,
            reference_window=2,
            seed=9,
        ),
        diagnostics=DiagnosticSettings(
            cation_species=("Ni", "Cu", "Ag"), anion_species=("O",), coordination_cutoff_A=2.5
        ),
        window_frames=2,
        min_classified=1,
        require_smooth_extensive=False,
    )
    path = run_retention_screen(config, tmp_path / "out", calc_factory=EMT, model_id="emt")
    report = json.loads(path.read_text())
    assert len(report["runs"]) == 4
    assert {r["outcome"] for r in report["runs"]} <= {
        "retained",
        "transformed",
        "unresolved",
        "failed",
    }
    again = run_retention_screen(
        config, tmp_path / "out", resume=True, calc_factory=EMT, model_id="emt"
    )
    assert json.loads(again.read_text())["runs"] == report["runs"]


def test_model_guard_refuses_a_split_shell_and_a_non_smooth_model():
    from types import SimpleNamespace

    from matsim_agents.science.phases.model_checks import (
        ModelSuitabilityError,
        check_model,
    )

    bcc = bulk("W", "bcc", a=3.17, cubic=True).repeat(3)
    capped = SimpleNamespace(radius=5.0, max_neighbours=20)
    with pytest.raises(ModelSuitabilityError, match="max_neighbours is 20"):
        check_model(capped, [bcc], require_smooth_extensive=False)
    ok = SimpleNamespace(
        radius=5.0, max_neighbours=80, energy_readout="node_sum", activations=("silu", "silu")
    )
    assert check_model(ok, [bcc], require_smooth_extensive=True)["max_neighbour_count"] == 26
    relu = SimpleNamespace(
        radius=5.0, max_neighbours=80, energy_readout="graph", activations=("pretrained",) * 2
    )
    with pytest.raises(ModelSuitabilityError, match="not extensive"):
        check_model(relu, [bcc], require_smooth_extensive=True)
    assert check_model(relu, [bcc], require_smooth_extensive=False)["max_neighbours"] == 80
