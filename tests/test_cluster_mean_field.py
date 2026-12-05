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

"""Mean-field bimolecular coupling, model-form comparison and channel sensitivity.

All numbers are synthetic; the tests check the equations against closed-form solutions,
inventory conservation and the evidence rules, not physical values.
"""

import math

import pytest

from matsim_agents.science.kinetics.cluster_dynamics import (
    FUTURE_WORK,
    BimolecularReaction,
    ClusterError,
    ClusterNetwork,
    ClusterReaction,
    ClusterState,
    Mobility,
    SinkTerm,
    SourceTerm,
    capabilities,
)
from matsim_agents.science.kinetics.mean_field import diffusion_limited_coefficient
from matsim_agents.science.kinetics.rates import KB_EV_PER_K

T = 600.0
VOLUME = 1e-24  # m^3, synthetic


def cs(v=0, he=0, h=0, i=0, env="bulk"):
    return ClusterState(
        n_vacancies=v, n_helium=he, n_hydrogen=h, n_interstitials=i, environment=env
    )


V1, V2, HE, VHE, I1 = cs(v=1), cs(v=2), cs(he=1, env="int"), cs(v=1, he=1), cs(i=1)


def mobility(state, d=1e-9):
    return Mobility(
        state_key=state.key,
        evidence_ref="synthetic-D",
        qualification="synthetic",
        diffusivity_m2_s=d,
        table_temperature_K=T,
    )


def pair(a, b, product, mechanism="cluster_association", radius=5e-10, **kw):
    basis = {"capture_radius_m": radius} if "rate_coefficient_m3_s" not in kw else {}
    return BimolecularReaction(
        mechanism=mechanism,
        reactant_keys=(a.key, b.key),
        product_key=None if product is None else product.key,
        evidence_ref="synthetic-pair",
        qualification="synthetic",
        **basis,
        **kw,
    )


def network(*states, volume=VOLUME):
    net = ClusterNetwork(T, volume_m3=volume)
    for s in states:
        net.add_state(s)
    return net


def test_capabilities_move_bimolecular_coupling_out_of_future_work():
    assert "mean_field_bimolecular_coupling" not in FUTURE_WORK
    caps = capabilities()
    assert caps["mean_field_bimolecular_coupling"] == "implemented"
    assert caps["model_form_comparison"] == caps["channel_sensitivity"] == "implemented"
    for name in ("bubble_pressure", "bubble_morphology", "bubble_bursting"):
        assert caps[name] == "FUTURE_WORK"


def test_smoluchowski_coefficient_and_barrier_mobility():
    assert diffusion_limited_coefficient(2e-10, 1e-9, 3e-9) == pytest.approx(
        4 * math.pi * 2e-10 * 4e-9
    )
    m = Mobility(
        state_key=V1.key,
        evidence_ref="r",
        qualification="synthetic",
        migration_barrier_eV=0.5,
        prefactor_m2_s=1e-6,
    )
    assert m.diffusivity(T) == pytest.approx(1e-6 * math.exp(-0.5 / (KB_EV_PER_K * T)))
    assert m.diffusivity(T, barrier_shift_eV=-1.0) == pytest.approx(1e-6)


def test_hetero_association_matches_closed_form():
    net = network(V1, HE, VHE)
    net.add_mobility(mobility(V1, 1e-9))
    net.add_mobility(mobility(HE, 3e-9))
    net.add_bimolecular(pair(V1, HE, VHE))
    c = 4 * math.pi * 5e-10 * 4e-9 / VOLUME
    na0, nb0, t = 300.0, 100.0, 2e-3
    out = net.evolve({V1.key: na0, HE.key: nb0}, t)
    delta = na0 - nb0
    na = delta / (1 - (nb0 / na0) * math.exp(-c * delta * t))
    assert out[V1.key] == pytest.approx(na, rel=1e-6)
    assert out[HE.key] == pytest.approx(na - delta, rel=1e-6)
    assert out[VHE.key] == pytest.approx(na0 - na, rel=1e-6)
    assert net.inventory(out) == pytest.approx({"He": nb0, "V": na0}, rel=1e-9)


def test_self_association_uses_half_rate_and_consumes_two():
    net = network(V1, V2)
    net.add_mobility(mobility(V1))
    net.add_bimolecular(pair(V1, V1, V2))
    c = 4 * math.pi * 5e-10 * 2e-9 / VOLUME
    n0, t = 1000.0, 5e-4
    out = net.evolve({V1.key: n0}, t)
    n = n0 / (1 + c * n0 * t)
    assert out[V1.key] == pytest.approx(n, rel=1e-6)
    assert out[V2.key] == pytest.approx((n0 - n) / 2, rel=1e-6)
    assert net.inventory(out)["V"] == pytest.approx(n0, rel=1e-9)


def test_recombination_removes_equal_vacancies_and_interstitials():
    net = network(V1, I1)
    net.add_mobility(mobility(I1))
    net.add_bimolecular(pair(V1, I1, None, mechanism="frenkel_recombination"))
    out = net.evolve({V1.key: 50.0, I1.key: 80.0}, 1.0)
    assert out[V1.key] < 1e-3 * 50.0
    assert out[I1.key] == pytest.approx(30.0 + out[V1.key], rel=1e-6)
    balance = net.inventory_balance({V1.key: 50.0, I1.key: 80.0})
    assert balance["bimolecular"]["V"] == pytest.approx(balance["bimolecular"]["I"])
    assert balance["bimolecular"]["V"] < 0


def test_low_dose_limit_reproduces_the_linear_model():
    net = network(V1, HE, VHE, volume=1e-12)  # c * N ~ 1e-12 /s: far below the sink rate
    net.add_mobility(mobility(V1))
    net.add_bimolecular(pair(V1, HE, VHE))
    net.add_source(SourceTerm(state_key=V1.key, rate_per_s=1e-6, reservoir="r", basis="b"))
    net.add_sink(SinkTerm(state_key=V1.key, rate_per_s=2.0, sink="s", basis="b"))
    start = {V1.key: 1e-9, HE.key: 1e-9}
    linear = net.evolve(start, 3.0, include_bimolecular=False)
    mean_field = net.evolve(start, 3.0, atol=1e-20)
    for key in net.state_keys:
        assert mean_field[key] == pytest.approx(linear[key], rel=1e-5, abs=1e-18)
    report = net.model_form_comparison(start, 3.0, lambda p: p[V1.key])
    assert report.verdict == "linear_adequate"


def test_high_dose_flags_bimolecular_coupling():
    net = network(V1, HE, VHE)
    net.add_mobility(mobility(V1))
    net.add_bimolecular(pair(V1, HE, VHE))
    start = {V1.key: 1e3, HE.key: 1e3}
    report = net.model_form_comparison(start, 1e-3, lambda p: p[VHE.key])
    assert report.linear_value == 0.0 and report.mean_field_value > 0
    assert report.verdict == "bimolecular_coupling_matters"
    linear_only = network(V1, HE)
    assert (
        linear_only.model_form_comparison({V1.key: 1.0}, 1.0, lambda p: p[V1.key]).verdict
        == "no_bimolecular_channels"
    )


def test_bimolecular_evidence_rules():
    with pytest.raises(ClusterError, match="volume_m3"):
        network(V1, HE, VHE, volume=None).add_bimolecular(pair(V1, HE, VHE))
    counts = ClusterNetwork(T, population_unit="per_m3", volume_m3=VOLUME)
    for s in (V1, HE, VHE):
        counts.add_state(s)
    with pytest.raises(ClusterError, match="cluster counts"):
        counts.add_bimolecular(pair(V1, HE, VHE))
    with pytest.raises(ClusterError, match="conserve"):
        network(V1, HE, V2).add_bimolecular(pair(V1, HE, V2))
    with pytest.raises(ClusterError, match="table rate coefficient"):
        network(V1, HE, VHE).add_bimolecular(
            pair(V1, HE, VHE, rate_coefficient_m3_s=1e-20, table_temperature_K=T + 1)
        )
    with pytest.raises(ValueError, match="either a capture radius"):
        BimolecularReaction(
            mechanism="cluster_association",
            reactant_keys=(V1.key, HE.key),
            product_key=VHE.key,
            evidence_ref="r",
            qualification="synthetic",
        )
    immobile = network(V1, HE, VHE)
    immobile.add_bimolecular(pair(V1, HE, VHE))
    with pytest.raises(ClusterError, match="no reactant has a mobility record"):
        immobile.evolve({V1.key: 1.0}, 1.0)
    with pytest.raises(ClusterError, match="several steady states"):
        immobile.steady_state()
    with pytest.raises(ClusterError, match="duplicate mobility"):
        net = network(V1)
        net.add_mobility(mobility(V1))
        net.add_mobility(mobility(V1))


def test_table_coefficient_needs_no_mobility():
    net = network(V1, HE, VHE)
    net.add_bimolecular(pair(V1, HE, VHE, rate_coefficient_m3_s=1e-22, table_temperature_K=T))
    out = net.evolve({V1.key: 10.0, HE.key: 10.0}, 1.0)
    c = 1e-22 / VOLUME
    assert out[V1.key] == pytest.approx(10.0 / (1 + c * 10.0), rel=1e-6)


def two_state_barrier():
    net = ClusterNetwork(T, volume_m3=VOLUME)
    free, trapped = cs(he=1, env="free"), cs(he=1, env="trapped")
    net.add_state(free)
    net.add_state(trapped)
    net.add_reaction(
        ClusterReaction(
            mechanism="helium_trapping",
            source_key=free.key,
            target_key=trapped.key,
            evidence_ref="synthetic",
            qualification="synthetic",
            barrier_eV=1.2,
            attempt_frequency_hz=1e13,
        )
    )
    return net, free, trapped


def test_new_uncertainty_terms_widen_and_are_reported():
    net, free, trapped = two_state_barrier()
    t = 0.5 / net.reaction_rate(net.reactions[0])
    base = dict(
        barrier_sigma_eV=0.0,
        table_log10_sigma=0.0,
        source_log10_sigma=0.0,
        n_samples=64,
        seed=11,
    )

    def obs(p):
        return p[trapped.key]

    flat = net.propagate_uncertainty({free.key: 1.0}, t, obs, **base)
    assert flat.std == pytest.approx(0.0, abs=1e-12)
    assert "temperature error" in flat.not_propagated
    assert "attempt-frequency error of barrier-based reactions" in flat.not_propagated
    nu = net.propagate_uncertainty(
        {free.key: 1.0}, t, obs, attempt_frequency_log10_sigma=0.3, **base
    )
    temp = net.propagate_uncertainty({free.key: 1.0}, t, obs, temperature_sigma_K=20.0, **base)
    assert nu.std > 0.05 and temp.std > 0.05
    assert "attempt-frequency and diffusion-prefactor errors" in nu.propagated
    assert "temperature error" not in temp.not_propagated
    assert temp == net.propagate_uncertainty(
        {free.key: 1.0}, t, obs, temperature_sigma_K=20.0, **base
    )
    with pytest.raises(ClusterError, match="fifth"):
        net.propagate_uncertainty({free.key: 1.0}, t, obs, temperature_sigma_K=T / 4, **base)


def test_new_draws_leave_linear_samples_unchanged():
    net, free, trapped = two_state_barrier()
    t = 0.5 / net.reaction_rate(net.reactions[0])
    kw = dict(table_log10_sigma=0.0, source_log10_sigma=0.0, n_samples=32, seed=5)
    a = net.propagate_uncertainty(
        {free.key: 1.0}, t, lambda p: p[trapped.key], barrier_sigma_eV=0.05, **kw
    )
    b = net.propagate_uncertainty(
        {free.key: 1.0},
        t,
        lambda p: p[trapped.key],
        barrier_sigma_eV=0.05,
        capture_radius_log10_sigma=0.5,
        **kw,
    )
    assert (a.mean, a.std) == (b.mean, b.std)


def test_mean_field_uncertainty_covers_capture_radius():
    net = network(V1, HE, VHE)
    net.add_mobility(mobility(V1))
    net.add_bimolecular(pair(V1, HE, VHE))
    start = {V1.key: 1e3, HE.key: 1e3}
    kw = dict(barrier_sigma_eV=0.0, table_log10_sigma=0.0, source_log10_sigma=0.0)
    res = net.propagate_uncertainty(
        start,
        1e-4,
        lambda p: p[VHE.key],
        n_samples=32,
        seed=2,
        capture_radius_log10_sigma=0.2,
        **kw,
    )
    assert res.model == "mean_field" and res.std > 0
    assert "capture-radius errors" in res.propagated
    assert "model-form error of the mean-field rate equations" in res.not_propagated
    fixed = net.propagate_uncertainty(start, 1e-4, lambda p: p[VHE.key], n_samples=4, seed=2, **kw)
    assert "capture-radius error" in fixed.not_propagated


def test_channel_sensitivity_ranks_present_and_candidate_channels():
    net = network(V1, HE, VHE)
    net.add_mobility(mobility(V1))
    net.add_bimolecular(pair(V1, HE, VHE))
    net.add_sink(SinkTerm(state_key=V1.key, rate_per_s=1e3, sink="dislocations", basis="b"))
    start = {V1.key: 1e3, HE.key: 1e3}
    candidate = pair(V1, V1, V2)
    res = net.channel_sensitivity(
        start, 1e-3, lambda p: p[VHE.key], candidates=(candidate,), candidate_states=(V2,)
    )
    by_id = {e.channel_id: e for e in res.effects}
    removed = by_id[net.bimolecular_reactions[0].reaction_id]
    assert removed.action == "removed" and removed.value == 0.0
    assert removed.relative_delta == pytest.approx(1.0)
    assert by_id["sink:dislocations:" + V1.key].delta > 0
    added = by_id[candidate.reaction_id]
    assert added.action == "added" and added.delta < 0
    assert abs(res.effects[0].delta) >= abs(res.effects[-1].delta)
    assert V2.key not in net.state_keys  # candidates never modify the network
    assert res.largest_relative_delta == pytest.approx(1.0)


def test_mean_field_example_config_solves(tmp_path):
    from pathlib import Path

    from matsim_agents.workflows.cluster_dynamics_run import (
        load_cluster_config,
        run_cluster_dynamics,
    )

    example = (
        Path(__file__).parents[1] / "examples/kinetics_defects/cluster_dynamics_mean_field.yaml"
    )
    out = run_cluster_dynamics(load_cluster_config(example), tmp_path)
    assert out["model"] == "mean_field" and out["n_bimolecular"] == 2
    assert out["model_form"]["verdict"] == "bimolecular_coupling_matters"
    assert "capture-radius errors" in out["uncertainty"]["propagated"]
    assert out["channel_sensitivity"]["effects"][0]["kind"] == "bimolecular"
    assert out["capabilities"]["mean_field_bimolecular_coupling"] == "implemented"
