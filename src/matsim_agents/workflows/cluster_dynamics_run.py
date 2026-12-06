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

"""Config-driven driver for cluster dynamics (exploratory).

States are named in the config; reactions, sources and sinks refer to those names. Optionally a
transition network is imported through ``import_transition_network`` with an explicit
state map. With ``bimolecular_reactions`` (which need ``volume_m3`` and, for diffusion-limited
rates, ``mobilities``) the mean-field equations are solved; otherwise the linear master
equation. ``model_form`` compares the two and ``channel_sensitivity`` removes each channel and
adds named candidates. No rate, barrier, prefactor, capture radius or diffusivity is
defaulted, and the output is always labelled exploratory (MLIP-grade evidence at best, never
qualified).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.science.kinetics.cluster_dynamics import (
    BimolecularReaction,
    ClusterError,
    ClusterNetwork,
    ClusterReaction,
    ClusterState,
    Mobility,
    SinkTerm,
    SourceTerm,
    capabilities,
    import_transition_network,
)
from matsim_agents.science.kinetics.gas_mechanisms import OpenSystemTerm
from matsim_agents.science.kinetics.serialization import read_network


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReactionSpec(_Model):
    mechanism: str = Field(min_length=1)
    source: str = Field(min_length=1, description="Name of a declared state.")
    target: str = Field(min_length=1, description="Name of a declared state.")
    evidence_ref: str = Field(min_length=1)
    qualification: Literal["synthetic", "exploratory"] = "exploratory"
    rate_per_s: float | None = Field(None, ge=0, allow_inf_nan=False)
    table_temperature_K: float | None = Field(None, gt=0, allow_inf_nan=False)
    barrier_eV: float | None = Field(None, ge=0, allow_inf_nan=False)
    attempt_frequency_hz: float | None = Field(None, gt=0, allow_inf_nan=False)
    multiplicity: StrictInt = Field(1, ge=1)
    open_terms: tuple[OpenSystemTerm, ...] = ()


class MobilitySpec(_Model):
    state: str = Field(min_length=1, description="Name of a declared state.")
    evidence_ref: str = Field(min_length=1)
    qualification: Literal["synthetic", "exploratory"] = "exploratory"
    diffusivity_m2_s: float | None = Field(None, gt=0, allow_inf_nan=False)
    table_temperature_K: float | None = Field(None, gt=0, allow_inf_nan=False)
    migration_barrier_eV: float | None = Field(None, ge=0, allow_inf_nan=False)
    prefactor_m2_s: float | None = Field(None, gt=0, allow_inf_nan=False)


class BimolecularSpec(_Model):
    mechanism: str = Field(min_length=1)
    reactants: tuple[str, str] = Field(description="Names of two declared states (may repeat).")
    product: str | None = Field(None, description="Declared state, or null when none remains.")
    evidence_ref: str = Field(min_length=1)
    qualification: Literal["synthetic", "exploratory"] = "exploratory"
    capture_radius_m: float | None = Field(None, gt=0, allow_inf_nan=False)
    rate_coefficient_m3_s: float | None = Field(None, ge=0, allow_inf_nan=False)
    table_temperature_K: float | None = Field(None, gt=0, allow_inf_nan=False)


class SourceSpec(_Model):
    state: str
    rate_per_s: float = Field(ge=0, allow_inf_nan=False)
    reservoir: str = Field(min_length=1)
    basis: str = Field(min_length=1)


class SinkSpec(_Model):
    state: str
    rate_per_s: float = Field(gt=0, allow_inf_nan=False)
    sink: str = Field(min_length=1)
    basis: str = Field(min_length=1)


class ImportSpec(_Model):
    network: Path
    state_map: dict[str, str] = Field(
        min_length=1, description="Transition state id or config label -> declared state name."
    )
    require: Literal["exploratory"] = "exploratory"
    fallback_attempt_frequency_hz: float | None = Field(None, gt=0, allow_inf_nan=False)


class UncertaintySpec(_Model):
    observable_state: str
    barrier_sigma_eV: float = Field(ge=0, allow_inf_nan=False)
    table_log10_sigma: float = Field(0.0, ge=0, allow_inf_nan=False)
    source_log10_sigma: float = Field(0.0, ge=0, allow_inf_nan=False)
    attempt_frequency_log10_sigma: float = Field(0.0, ge=0, allow_inf_nan=False)
    temperature_sigma_K: float = Field(0.0, ge=0, allow_inf_nan=False)
    capture_radius_log10_sigma: float = Field(0.0, ge=0, allow_inf_nan=False)
    n_samples: StrictInt = Field(200, ge=2)
    seed: StrictInt = 0
    time_s: float = Field(gt=0, allow_inf_nan=False)


class ModelFormSpec(_Model):
    observable_state: str
    time_s: float = Field(gt=0, allow_inf_nan=False)
    rel_tol: float = Field(0.05, gt=0, allow_inf_nan=False)


class ChannelSensitivitySpec(_Model):
    observable_state: str
    time_s: float = Field(gt=0, allow_inf_nan=False)
    candidate_states: dict[str, ClusterState] = Field(
        default_factory=dict, description="States used only by candidate channels."
    )
    candidate_reactions: tuple[ReactionSpec, ...] = ()
    candidate_bimolecular: tuple[BimolecularSpec, ...] = ()


class ClusterRunConfig(_Model):
    temperature_K: float = Field(gt=0, allow_inf_nan=False)
    population_unit: str = "clusters"
    volume_m3: float | None = Field(
        None, gt=0, allow_inf_nan=False, description="Volume holding the cluster counts."
    )
    states: dict[str, ClusterState] = Field(default_factory=dict)
    reactions: tuple[ReactionSpec, ...] = ()
    mobilities: tuple[MobilitySpec, ...] = ()
    bimolecular_reactions: tuple[BimolecularSpec, ...] = ()
    sources: tuple[SourceSpec, ...] = ()
    sinks: tuple[SinkSpec, ...] = ()
    transition_network: ImportSpec | None = None
    initial_populations: dict[str, float] = Field(default_factory=dict)
    times_s: tuple[float, ...] = ()
    steady_state: bool = False
    uncertainty: UncertaintySpec | None = None
    model_form: ModelFormSpec | None = None
    channel_sensitivity: ChannelSensitivitySpec | None = None

    @model_validator(mode="after")
    def _nonempty(self) -> ClusterRunConfig:
        if not (self.reactions or self.bimolecular_reactions or self.transition_network):
            raise ValueError("give reactions, bimolecular_reactions and/or a transition_network")
        return self


def load_cluster_config(path: str | Path) -> ClusterRunConfig:
    path = Path(path)
    cfg = ClusterRunConfig.model_validate(load_yaml_mapping(path))
    if cfg.transition_network is not None:
        imp = cfg.transition_network.model_copy(
            update={"network": path.parent / cfg.transition_network.network}
        )
        cfg = cfg.model_copy(update={"transition_network": imp})
    return cfg


def _reaction(r: ReactionSpec, need: Callable[[str], str]) -> ClusterReaction:
    return ClusterReaction(
        source_key=need(r.source),
        target_key=need(r.target),
        **r.model_dump(exclude={"source", "target"}),
    )


def _bimolecular(r: BimolecularSpec, need: Callable[[str], str]) -> BimolecularReaction:
    return BimolecularReaction(
        reactant_keys=(need(r.reactants[0]), need(r.reactants[1])),
        product_key=None if r.product is None else need(r.product),
        **r.model_dump(exclude={"reactants", "product"}),
    )


def _namer(states: Mapping[str, ClusterState]) -> Callable[[str], str]:
    def need(name: str) -> str:
        if name not in states:
            raise ClusterError(f"unknown state name {name!r}; declared: {sorted(states)}")
        return states[name].key

    return need


def build_cluster_network(cfg: ClusterRunConfig) -> tuple[ClusterNetwork, dict[str, Any]]:
    net = ClusterNetwork(cfg.temperature_K, cfg.population_unit, cfg.volume_m3)
    for state in cfg.states.values():
        net.add_state(state)
    need = _namer(cfg.states)

    report: dict[str, Any] = {}
    if cfg.transition_network is not None:
        imp = cfg.transition_network
        mapping = {sid: cfg.states[n] for sid, n in imp.state_map.items() if n in cfg.states}
        missing = sorted(set(imp.state_map.values()) - set(cfg.states))
        if missing:
            raise ClusterError(f"state_map refers to undeclared states {missing}")
        tn = read_network(imp.network)
        # accept config labels as aliases of transition-state ids
        full = dict(mapping)
        for s in tn.states:
            if s.state_id not in full and s.config_id in mapping:
                full[s.state_id] = mapping[s.config_id]
        bridge = import_transition_network(
            net,
            tn,
            full,
            require=imp.require,
            fallback_attempt_frequency_hz=imp.fallback_attempt_frequency_hz,
        )
        report["import"] = json.loads(bridge.model_dump_json())
    for r in cfg.reactions:
        net.add_reaction(_reaction(r, need))
    for m in cfg.mobilities:
        net.add_mobility(Mobility(state_key=need(m.state), **m.model_dump(exclude={"state"})))
    for b in cfg.bimolecular_reactions:
        net.add_bimolecular(_bimolecular(b, need))
    for s in cfg.sources:
        net.add_source(SourceTerm(state_key=need(s.state), **s.model_dump(exclude={"state"})))
    for k in cfg.sinks:
        net.add_sink(SinkTerm(state_key=need(k.state), **k.model_dump(exclude={"state"})))
    pops = {need(n): v for n, v in cfg.initial_populations.items()}
    return net, {"initial": pops, **report}


def run_cluster_dynamics(
    cfg: ClusterRunConfig, out_dir: str | Path | None, *, validate_only: bool = False
) -> dict[str, Any]:
    """Build and validate the network; unless ``validate_only`` also solve and write JSON."""
    net, info = build_cluster_network(cfg)
    pops = info.pop("initial")
    summary: dict[str, Any] = {
        "status": "exploratory",
        "label": "exploratory; MLIP-grade evidence at best; not qualified",
        "temperature_K": cfg.temperature_K,
        "population_unit": cfg.population_unit,
        "states": list(net.state_keys),
        "model": net.model,
        "n_reactions": len(net.reactions),
        "n_bimolecular": len(net.bimolecular_reactions),
        "reaction_qualification": {
            q: sum(1 for r in net.reactions if r.qualification == q)
            for q in ("synthetic", "exploratory", "qualified")
        },
        "n_sources": len(net.sources),
        "n_sinks": len(net.sinks),
        "capabilities": capabilities(),
        "validated_only": validate_only,
        **info,
    }
    if validate_only:
        return summary
    if out_dir is None:
        raise ClusterError("an output directory is required to solve")
    if not pops and (cfg.times_s or cfg.uncertainty or cfg.model_form or cfg.channel_sensitivity):
        raise ClusterError("initial_populations are required to evolve")

    def observed(name: str) -> str:
        if name not in cfg.states:
            raise ClusterError(f"unknown observable_state {name!r}")
        return cfg.states[name].key

    summary["trajectory"] = [
        {"time_s": t, "populations": net.evolve(pops, t), "inventory": None} for t in cfg.times_s
    ]
    for row in summary["trajectory"]:
        row["inventory"] = net.inventory(row["populations"])
    if cfg.steady_state:
        summary["steady_state"] = net.steady_state()
    if cfg.uncertainty is not None:
        u = cfg.uncertainty
        key = observed(u.observable_state)
        res = net.propagate_uncertainty(
            pops,
            u.time_s,
            lambda p: p.get(key, 0.0),
            barrier_sigma_eV=u.barrier_sigma_eV,
            table_log10_sigma=u.table_log10_sigma,
            source_log10_sigma=u.source_log10_sigma,
            n_samples=u.n_samples,
            seed=u.seed,
            attempt_frequency_log10_sigma=u.attempt_frequency_log10_sigma,
            temperature_sigma_K=u.temperature_sigma_K,
            capture_radius_log10_sigma=u.capture_radius_log10_sigma,
        )
        summary["uncertainty"] = json.loads(res.model_dump_json())
    if cfg.model_form is not None:
        key = observed(cfg.model_form.observable_state)
        report = net.model_form_comparison(
            pops, cfg.model_form.time_s, lambda p: p.get(key, 0.0), rel_tol=cfg.model_form.rel_tol
        )
        summary["model_form"] = json.loads(report.model_dump_json())
    if cfg.channel_sensitivity is not None:
        c = cfg.channel_sensitivity
        key = observed(c.observable_state)
        extra = _namer({**cfg.states, **c.candidate_states})
        candidates = [_reaction(r, extra) for r in c.candidate_reactions]
        candidates += [_bimolecular(b, extra) for b in c.candidate_bimolecular]
        report = net.channel_sensitivity(
            pops,
            c.time_s,
            lambda p: p.get(key, 0.0),
            candidates=candidates,
            candidate_states=tuple(c.candidate_states.values()),
        )
        summary["channel_sensitivity"] = json.loads(report.model_dump_json())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cluster-dynamics.json"
    atomic_write_text(path, json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    summary["path"] = str(path)
    return summary
