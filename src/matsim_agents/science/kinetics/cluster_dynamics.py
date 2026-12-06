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

"""Cluster dynamics on states ``(n_vacancies, n_helium, n_hydrogen, environment)``.

A population vector ``N`` over cluster states obeys

``dN/dt = A N + g + sum_r s_r R_r(N)``

where ``A`` collects unimolecular reactions and first-order sinks, ``g`` collects explicit
source terms and ``R_r`` are mean-field bimolecular rates (``a + b -> p``, see
:mod:`matsim_agents.science.kinetics.mean_field`) with stoichiometry ``s_r``. Without
bimolecular reactions the solution is the exact matrix exponential; with them the equations
are integrated with a stiff BDF method and an exact Jacobian, and the linear model remains
available for comparison. This is the transition-network <-> cluster-dynamics bridge: it
consumes rates, it never creates them.

Rules enforced here:

* A reaction carries either a table rate (with the temperature it was tabulated at and an
  evidence reference) or barrier evidence with an explicit attempt frequency. A bimolecular
  reaction carries either a table rate coefficient or a capture radius, and its reactants'
  diffusivities come from explicit mobility records. There is no default rate, barrier,
  prefactor, capture radius or diffusivity.
* Closed reactions conserve the inventory ``(V, He, H)``; recombination removes equal numbers
  of vacancies and interstitials. A reaction that exchanges gas or vacancies with a reservoir
  must carry explicit ``OpenSystemTerm`` records that equal the change. Sources and sinks name
  their reservoir and basis.
* Environment labels are part of the state identity. Closed reactions between different
  environments represent rearrangements (for example ``trap_mutation``).
* Bubble pressure, bubble morphology and bubble bursting are flagged future work and are
  rejected, not approximated.

Uncertainty is propagated by Monte Carlo over barrier, table-rate, source, temperature,
attempt-frequency/prefactor and capture-radius errors whose widths the caller supplies.
``model_form_comparison`` gives the model-form error of the linear result (linear against
mean field) and ``channel_sensitivity`` ranks present channels and tests named missing ones.
The mean-field model's own model-form error and channels nobody has proposed are reported as
not propagated.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from ase.data import chemical_symbols
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from matsim_agents.core.seeding import numpy_rng
from matsim_agents.science.kinetics.event_library import RESERVED_LABELS, check_event
from matsim_agents.science.kinetics.gas_mechanisms import GasMechanismError, OpenSystemTerm
from matsim_agents.science.kinetics.graph import TransitionNetwork
from matsim_agents.science.kinetics.mean_field import (
    BimolecularReaction,
    Mobility,
    RateQualification,
    diffusion_limited_coefficient,
)
from matsim_agents.science.kinetics.rates import RateError, event_rate, htst_rate
from matsim_agents.science.kinetics.uncertainty import _quantile

FUTURE_WORK: dict[str, str] = {
    "bubble_pressure": "equation of state and overpressure of gas-filled cavities",
    "bubble_morphology": "cavity shape, faceting and surface-energy anisotropy",
    "bubble_bursting": "cavity rupture and gas release at surfaces or boundaries",
    "precipitate_formation": "no validated nucleation or precipitation model is available",
}


class ClusterError(ValueError):
    """The requested reaction, source or solve is not justified by supplied evidence."""


class FutureWorkError(ClusterError):
    """The request needs a model that is flagged as future work."""


def reject_future_work(name: str) -> None:
    if name in FUTURE_WORK:
        raise FutureWorkError(f"{name} is future work: {FUTURE_WORK[name]}")


def capabilities() -> dict[str, str]:
    """Implementation status of each feature, for reports."""
    status = {
        "linear_master_equation": "implemented",
        "closed_and_open_inventory_accounting": "implemented",
        "transition_network_bridge": "implemented",
        "uncertainty_propagation": "implemented",
        "mean_field_bimolecular_coupling": "implemented",
        "model_form_comparison": "implemented",
        "channel_sensitivity": "implemented",
    }
    status.update({name: "FUTURE_WORK" for name in FUTURE_WORK})
    return status


class ClusterState(BaseModel):
    """Cluster identified by its defect inventory and an environment label.

    Interstitials and solute atoms (including transmutation products) are optional; the key
    of a state without them is unchanged. Solute symbols may not be ``V``, ``I``, ``H`` or
    ``He``, which are the vacancy, interstitial and gas labels.
    """

    model_config = ConfigDict(frozen=True)

    n_vacancies: StrictInt = Field(ge=0)
    n_helium: StrictInt = Field(ge=0)
    n_hydrogen: StrictInt = Field(ge=0)
    environment: str = Field(min_length=1)
    n_interstitials: StrictInt = Field(default=0, ge=0)
    solutes: tuple[tuple[str, StrictInt], ...] = ()

    @field_validator("solutes", mode="before")
    @classmethod
    def _normalise_solutes(cls, value):
        items = value.items() if isinstance(value, Mapping) else value
        pairs = sorted((str(s), n) for s, n in items)
        seen = [s for s, _ in pairs]
        if len(set(seen)) != len(seen):
            raise ValueError("duplicate solute species")
        for symbol, count in pairs:
            if symbol in RESERVED_LABELS or symbol not in chemical_symbols[1:]:
                raise ValueError(f"{symbol!r} is not a usable solute symbol")
            if not isinstance(count, int) or count < 1:
                raise ValueError("solute counts must be positive integers")
        return tuple(pairs)

    @property
    def key(self) -> str:
        interstitial = f"I{self.n_interstitials}" if self.n_interstitials else ""
        solutes = "".join(f"+{s}{n}" for s, n in self.solutes)
        return (
            f"V{self.n_vacancies}He{self.n_helium}H{self.n_hydrogen}"
            f"{interstitial}{solutes}@{self.environment}"
        )

    @property
    def inventory(self) -> dict[str, int]:
        raw = {
            "V": self.n_vacancies,
            "I": self.n_interstitials,
            "He": self.n_helium,
            "H": self.n_hydrogen,
            **dict(self.solutes),
        }
        return {k: v for k, v in raw.items() if v}


class ClusterReaction(BaseModel):
    """One unimolecular event with its rate evidence."""

    model_config = ConfigDict(frozen=True)

    mechanism: str = Field(min_length=1)
    source_key: str = Field(min_length=1)
    target_key: str = Field(min_length=1)
    evidence_ref: str = Field(min_length=1)
    qualification: RateQualification
    rate_per_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    table_temperature_K: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    barrier_eV: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    attempt_frequency_hz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    multiplicity: StrictInt = Field(default=1, ge=1)
    open_terms: tuple[OpenSystemTerm, ...] = ()

    @property
    def reaction_id(self) -> str:
        return f"{self.mechanism}:{self.source_key}->{self.target_key}"

    @property
    def barrier_based(self) -> bool:
        return self.barrier_eV is not None

    @model_validator(mode="after")
    def _one_rate_basis(self) -> ClusterReaction:
        table = self.rate_per_s is not None
        barrier = self.barrier_eV is not None
        if table == barrier:
            raise ValueError("give either a table rate or barrier evidence, not both or neither")
        if table and self.table_temperature_K is None:
            raise ValueError("a table rate needs the temperature it was tabulated at")
        if barrier and self.attempt_frequency_hz is None:
            raise ValueError("barrier evidence needs an explicit attempt frequency")
        if self.source_key == self.target_key:
            raise ValueError("a reaction must change the cluster state")
        return self


class SourceTerm(BaseModel):
    """Explicit generation of one cluster state from a named reservoir."""

    model_config = ConfigDict(frozen=True)

    state_key: str = Field(min_length=1)
    rate_per_s: float = Field(ge=0, allow_inf_nan=False)
    reservoir: str = Field(min_length=1)
    basis: str = Field(min_length=1)


class SinkTerm(BaseModel):
    """Explicit first-order removal of one cluster state to a named sink."""

    model_config = ConfigDict(frozen=True)

    state_key: str = Field(min_length=1)
    rate_per_s: float = Field(gt=0, allow_inf_nan=False)
    sink: str = Field(min_length=1)
    basis: str = Field(min_length=1)


class ClusterUncertainty(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_samples: int
    mean: float
    std: float
    p05: float
    p95: float
    barrier_sigma_eV: float
    table_log10_sigma: float
    source_log10_sigma: float
    attempt_frequency_log10_sigma: float = 0.0
    temperature_sigma_K: float = 0.0
    capture_radius_log10_sigma: float = 0.0
    model: Literal["linear", "mean_field"] = "linear"
    propagated: tuple[str, ...]
    not_propagated: tuple[str, ...]


class ModelFormReport(BaseModel):
    """Linear master equation against the mean-field model at one time.

    The difference is the model-form error of the linear result (it omits cluster-cluster
    coupling). It is not an error bar on the mean-field result, whose own model-form error
    (spatial and cascade correlations, truncated cluster sizes) is not estimated here.
    """

    model_config = ConfigDict(frozen=True)

    time_s: float
    n_bimolecular: int
    linear_value: float
    mean_field_value: float
    absolute_difference: float
    relative_difference: float
    rel_tol: float
    verdict: Literal["no_bimolecular_channels", "linear_adequate", "bimolecular_coupling_matters"]
    notes: tuple[str, ...]


ChannelKind = Literal["reaction", "bimolecular", "sink"]


class ChannelEffect(BaseModel):
    model_config = ConfigDict(frozen=True)

    channel_id: str
    kind: ChannelKind
    action: Literal["removed", "added"]
    value: float
    delta: float
    relative_delta: float


class ChannelSensitivity(BaseModel):
    """Change of an observable when one channel is removed or one candidate is added.

    Removal ranks the channels the result depends on; adding a named candidate measures the
    effect of that missing channel. Channels nobody has proposed are not covered.
    """

    model_config = ConfigDict(frozen=True)

    time_s: float
    baseline: float
    effects: tuple[ChannelEffect, ...]
    largest_relative_delta: float
    notes: tuple[str, ...]


@dataclass(frozen=True)
class _Params:
    """Evaluated rates for one solve: unimolecular (1/s), sinks, sources, k (m^3/s)."""

    rates: dict[str, float]
    sinks: list[float]
    sources: list[float]
    coefficients: dict[str, float]


def _relative(delta: float, reference: float) -> float:
    if delta == 0:
        return 0.0
    return abs(delta) / abs(reference) if reference else math.inf


class ClusterNetwork:
    def __init__(
        self,
        temperature_K: float,
        population_unit: str = "clusters",
        volume_m3: float | None = None,
    ) -> None:
        if not math.isfinite(temperature_K) or temperature_K <= 0:
            raise ClusterError("temperature must be finite and positive")
        if volume_m3 is not None and (not math.isfinite(volume_m3) or volume_m3 <= 0):
            raise ClusterError("volume must be finite and positive")
        self.temperature_K = temperature_K
        self.population_unit = population_unit
        self.volume_m3 = volume_m3
        self._states: dict[str, ClusterState] = {}
        self._reactions: dict[str, ClusterReaction] = {}
        self._sources: list[SourceTerm] = []
        self._sinks: list[SinkTerm] = []
        self._mobilities: dict[str, Mobility] = {}
        self._bimolecular: dict[str, BimolecularReaction] = {}

    @property
    def state_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._states))

    @property
    def reactions(self) -> tuple[ClusterReaction, ...]:
        return tuple(self._reactions[k] for k in sorted(self._reactions))

    @property
    def bimolecular_reactions(self) -> tuple[BimolecularReaction, ...]:
        return tuple(self._bimolecular[k] for k in sorted(self._bimolecular))

    @property
    def mobilities(self) -> tuple[Mobility, ...]:
        return tuple(self._mobilities[k] for k in sorted(self._mobilities))

    @property
    def sources(self) -> tuple[SourceTerm, ...]:
        return tuple(self._sources)

    @property
    def sinks(self) -> tuple[SinkTerm, ...]:
        return tuple(self._sinks)

    @property
    def model(self) -> Literal["linear", "mean_field"]:
        return "mean_field" if self._bimolecular else "linear"

    def state(self, key: str) -> ClusterState:
        try:
            return self._states[key]
        except KeyError:
            raise ClusterError(f"unknown cluster state {key!r}") from None

    def _copy(self) -> ClusterNetwork:
        new = ClusterNetwork(self.temperature_K, self.population_unit, self.volume_m3)
        new._states = dict(self._states)
        new._reactions = dict(self._reactions)
        new._sources = list(self._sources)
        new._sinks = list(self._sinks)
        new._mobilities = dict(self._mobilities)
        new._bimolecular = dict(self._bimolecular)
        return new

    # -- construction ------------------------------------------------------- #

    def add_state(self, state: ClusterState) -> str:
        self._states.setdefault(state.key, state)
        return state.key

    def _check_table_temperature(self, table_temperature_K: float | None, what: str) -> None:
        if table_temperature_K is not None and not math.isclose(
            table_temperature_K, self.temperature_K, rel_tol=1e-9
        ):
            raise ClusterError(
                f"{what} is for {table_temperature_K} K but the network is at "
                f"{self.temperature_K} K; supply barrier evidence or a value at this temperature"
            )

    def add_reaction(self, reaction: ClusterReaction) -> None:
        reject_future_work(reaction.mechanism)
        source = self.state(reaction.source_key)
        target = self.state(reaction.target_key)
        try:
            check_event(reaction.mechanism, source.inventory, target.inventory, reaction.open_terms)
        except GasMechanismError as exc:
            raise ClusterError(str(exc)) from exc
        if reaction.reaction_id in self._reactions:
            raise ClusterError(f"duplicate reaction {reaction.reaction_id}")
        if reaction.rate_per_s is not None:
            self._check_table_temperature(reaction.table_temperature_K, "table rate")
        self._reactions[reaction.reaction_id] = reaction

    def add_mobility(self, mobility: Mobility) -> None:
        self.state(mobility.state_key)
        if mobility.state_key in self._mobilities:
            raise ClusterError(f"duplicate mobility for {mobility.state_key}")
        if mobility.diffusivity_m2_s is not None:
            self._check_table_temperature(mobility.table_temperature_K, "table diffusivity")
        self._mobilities[mobility.state_key] = mobility

    def add_bimolecular(self, reaction: BimolecularReaction) -> None:
        """Add ``a + b -> product``; populations must be cluster counts in ``volume_m3``."""
        reject_future_work(reaction.mechanism)
        if self.volume_m3 is None:
            raise ClusterError("bimolecular reactions need the network volume_m3")
        if self.population_unit != "clusters":
            raise ClusterError("bimolecular reactions need populations as cluster counts")
        combined: Counter = Counter()
        for key in reaction.reactant_keys:
            combined.update(self.state(key).inventory)
        product = {} if reaction.product_key is None else self.state(reaction.product_key).inventory
        try:
            check_event(reaction.mechanism, dict(combined), product)
        except GasMechanismError as exc:
            raise ClusterError(str(exc)) from exc
        if reaction.reaction_id in self._bimolecular:
            raise ClusterError(f"duplicate reaction {reaction.reaction_id}")
        if reaction.rate_coefficient_m3_s is not None:
            self._check_table_temperature(reaction.table_temperature_K, "table rate coefficient")
        self._bimolecular[reaction.reaction_id] = reaction

    def add_source(self, term: SourceTerm) -> None:
        self.state(term.state_key)
        self._sources.append(term)

    def add_sink(self, term: SinkTerm) -> None:
        self.state(term.state_key)
        self._sinks.append(term)

    # -- rates -------------------------------------------------------------- #

    def reaction_rate(
        self,
        reaction: ClusterReaction,
        barrier_shift_eV: float = 0.0,
        *,
        temperature_K: float | None = None,
        attempt_log10_shift: float = 0.0,
    ) -> float:
        """Rate in 1/s. A table rate does not change with temperature or attempt frequency."""
        if reaction.rate_per_s is not None:
            return reaction.rate_per_s
        barrier = max(0.0, (reaction.barrier_eV or 0.0) + barrier_shift_eV)
        assert reaction.attempt_frequency_hz is not None
        return htst_rate(
            barrier,
            temperature_K or self.temperature_K,
            reaction.attempt_frequency_hz * 10.0**attempt_log10_shift,
            reaction.multiplicity,
        )

    def bimolecular_coefficient(
        self,
        reaction: BimolecularReaction,
        *,
        temperature_K: float | None = None,
        diffusivities: Mapping[str, float] | None = None,
        log10_scale: float = 0.0,
    ) -> float:
        """``k`` in m^3/s, from the table coefficient or ``4 pi r (D_a + D_b)``."""
        scale = 10.0**log10_scale
        if reaction.rate_coefficient_m3_s is not None:
            return reaction.rate_coefficient_m3_s * scale
        temperature = temperature_K or self.temperature_K
        d = []
        for key in reaction.reactant_keys:
            if diffusivities is not None and key in diffusivities:
                d.append(diffusivities[key])
            elif key in self._mobilities:
                d.append(self._mobilities[key].diffusivity(temperature))
            else:
                d.append(None)
        if all(v is None for v in d):
            raise ClusterError(
                f"{reaction.reaction_id}: no reactant has a mobility record; a diffusion-limited "
                "rate cannot be evaluated"
            )
        assert reaction.capture_radius_m is not None
        return diffusion_limited_coefficient(
            reaction.capture_radius_m * scale, d[0] or 0.0, d[1] or 0.0
        )

    def _nominal(self) -> _Params:
        return _Params(
            rates={r.reaction_id: self.reaction_rate(r) for r in self.reactions},
            sinks=[s.rate_per_s for s in self._sinks],
            sources=[t.rate_per_s for t in self._sources],
            coefficients={
                r.reaction_id: self.bimolecular_coefficient(r) for r in self.bimolecular_reactions
            },
        )

    # -- equations ---------------------------------------------------------- #

    def _generator(self, params: _Params) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
        keys = self.state_keys
        index = {k: i for i, k in enumerate(keys)}
        matrix = np.zeros((len(keys), len(keys)))
        gen = np.zeros(len(keys))
        for r in self.reactions:
            k = params.rates[r.reaction_id]
            matrix[index[r.source_key], index[r.source_key]] -= k
            matrix[index[r.target_key], index[r.source_key]] += k
        for s, rate in zip(self._sinks, params.sinks, strict=True):
            matrix[index[s.state_key], index[s.state_key]] -= rate
        for t, rate in zip(self._sources, params.sources, strict=True):
            gen[index[t.state_key]] += rate
        return keys, matrix, gen

    def _pair_terms(
        self, keys: Sequence[str], params: _Params
    ) -> list[tuple[int, int, int | None, float]]:
        """``(a, b, product, k/V)`` per bimolecular reaction, in population units."""
        if not self._bimolecular:
            return []
        assert self.volume_m3 is not None
        index = {k: i for i, k in enumerate(keys)}
        return [
            (
                index[r.reactant_keys[0]],
                index[r.reactant_keys[1]],
                None if r.product_key is None else index[r.product_key],
                params.coefficients[r.reaction_id] / self.volume_m3,
            )
            for r in self.bimolecular_reactions
        ]

    @staticmethod
    def _pair_rate(n: np.ndarray, a: int, b: int, c: float) -> float:
        return 0.5 * c * n[a] * n[a] if a == b else c * n[a] * n[b]

    def _vector(self, populations: Mapping[str, float], keys: Sequence[str]) -> np.ndarray:
        unknown = set(populations) - set(keys)
        if unknown:
            raise ClusterError(f"populations for unknown states: {sorted(unknown)}")
        if any(v < 0 or not math.isfinite(v) for v in populations.values()):
            raise ClusterError("populations must be finite and nonnegative")
        return np.array([populations.get(k, 0.0) for k in keys])

    def _evolve(
        self,
        populations: Mapping[str, float],
        t_s: float,
        params: _Params | None = None,
        *,
        include_bimolecular: bool = True,
        rtol: float = 1e-8,
        atol: float | None = None,
    ) -> dict[str, float]:
        if not math.isfinite(t_s) or t_s < 0:
            raise ClusterError("time must be finite and nonnegative")
        params = params or self._nominal()
        keys, matrix, gen = self._generator(params)
        x0 = self._vector(populations, keys)
        pairs = self._pair_terms(keys, params) if include_bimolecular else []
        if not pairs:
            n = len(keys)
            augmented = np.zeros((n + 1, n + 1))
            augmented[:n, :n] = matrix
            augmented[:n, n] = gen
            x = (expm(augmented * t_s) @ np.append(x0, 1.0))[:n]
            return {k: 0.0 if -1e-12 < v < 0 else float(v) for k, v in zip(keys, x, strict=True)}
        x = self._integrate(x0, t_s, matrix, gen, pairs, rtol, atol)
        return dict(zip(keys, (float(v) for v in x), strict=True))

    def _integrate(self, x0, t_s, matrix, gen, pairs, rtol, atol) -> np.ndarray:
        """Stiff BDF solve of ``dN/dt = A N + g + sum_r s_r R_r(N)`` with exact Jacobian."""
        scale = max(1.0, float(x0.sum()), float(gen.sum()) * t_s)
        atol = rtol * 1e-6 * scale if atol is None else atol
        if t_s == 0:
            return x0.copy()

        def rhs(_t, n):
            f = matrix @ n + gen
            for a, b, p, c in pairs:
                rate = self._pair_rate(n, a, b, c)
                f[a] -= rate
                f[b] -= rate  # a == b: two clusters consumed
                if p is not None:
                    f[p] += rate
            return f

        def jac(_t, n):
            j = matrix.copy()
            for a, b, p, c in pairs:
                grad = {a: c * n[a]} if a == b else {a: c * n[b], b: c * n[a]}
                for col, value in grad.items():
                    j[a, col] -= value
                    j[b, col] -= value
                    if p is not None:
                        j[p, col] += value
            return j

        sol = solve_ivp(
            rhs, (0.0, t_s), x0, method="BDF", jac=jac, rtol=rtol, atol=atol, t_eval=[t_s]
        )
        if not sol.success:
            raise ClusterError(f"mean-field integration failed: {sol.message}")
        x = sol.y[:, -1]
        if (x < -10 * atol).any():
            raise ClusterError("mean-field integration went negative; tighten rtol/atol")
        return np.clip(x, 0.0, None)

    def evolve(
        self,
        populations: Mapping[str, float],
        t_s: float,
        *,
        include_bimolecular: bool = True,
        rtol: float = 1e-8,
        atol: float | None = None,
    ) -> dict[str, float]:
        """Populations at ``t_s``.

        Without bimolecular reactions (or with ``include_bimolecular=False``) this is the exact
        matrix-exponential solution of ``dN/dt = A N + g``. Otherwise the mean-field equations
        are integrated with a stiff BDF method; ``atol`` defaults to ``rtol * 1e-6`` times the
        larger of the initial and sourced population.
        """
        return self._evolve(
            populations, t_s, include_bimolecular=include_bimolecular, rtol=rtol, atol=atol
        )

    def steady_state(self) -> dict[str, float]:
        """``N = -A^-1 g``; raises when the network has no sink for the sourced populations."""
        if self._bimolecular:
            raise ClusterError(
                "the mean-field equations can have several steady states; integrate with "
                "evolve to a long time instead"
            )
        keys, matrix, gen = self._generator(self._nominal())
        if not gen.any():
            return dict.fromkeys(keys, 0.0)
        try:
            if np.linalg.cond(matrix) > 1e12:
                raise np.linalg.LinAlgError("singular")
            solution = np.linalg.solve(matrix, -gen)
        except np.linalg.LinAlgError:
            raise ClusterError("no steady state: sourced populations have no sink path") from None
        return dict(zip(keys, (float(v) for v in solution), strict=True))

    # -- inventory ---------------------------------------------------------- #

    def inventory(self, populations: Mapping[str, float]) -> dict[str, float]:
        total: Counter = Counter()
        for key, n in populations.items():
            for species, count in self.state(key).inventory.items():
                total[species] += n * count
        return dict(sorted(total.items()))

    def inventory_balance(self, populations: Mapping[str, float]) -> dict[str, dict[str, float]]:
        """Rate of change of each species, split by cause; closed reactions contribute zero.

        ``bimolecular`` holds the inventory change of reactions that annihilate defects
        (vacancy-interstitial recombination); conserving associations contribute zero.
        """
        parts: dict[str, Counter] = {
            "open_reactions": Counter(),
            "bimolecular": Counter(),
            "sources": Counter(),
            "sinks": Counter(),
        }
        for r in self.reactions:
            if not r.open_terms:
                continue
            flux = self.reaction_rate(r) * populations.get(r.source_key, 0.0)
            for term in r.open_terms:
                parts["open_reactions"][term.species] += flux * term.delta
        if self._bimolecular:
            assert self.volume_m3 is not None
            for r in self.bimolecular_reactions:
                a, b = (populations.get(k, 0.0) for k in r.reactant_keys)
                c = self.bimolecular_coefficient(r) / self.volume_m3
                rate = 0.5 * c * a * a if r.identical else c * a * b
                change: Counter = Counter()
                if r.product_key is not None:
                    change.update(self.state(r.product_key).inventory)
                for key in r.reactant_keys:
                    change.subtract(self.state(key).inventory)
                for species, delta in change.items():
                    if delta:
                        parts["bimolecular"][species] += rate * delta
        for t in self._sources:
            for species, count in self.state(t.state_key).inventory.items():
                parts["sources"][species] += t.rate_per_s * count
        for s in self._sinks:
            for species, count in self.state(s.state_key).inventory.items():
                parts["sinks"][species] -= s.rate_per_s * populations.get(s.state_key, 0.0) * count
        out = {name: dict(sorted(c.items())) for name, c in parts.items()}
        total: Counter = Counter()
        for c in parts.values():
            total.update(c)
        out["total"] = dict(sorted(total.items()))
        return out

    # -- uncertainty -------------------------------------------------------- #

    def propagate_uncertainty(
        self,
        populations: Mapping[str, float],
        t_s: float,
        observable: Callable[[Mapping[str, float]], float],
        *,
        barrier_sigma_eV: float,
        table_log10_sigma: float,
        source_log10_sigma: float,
        n_samples: int,
        seed: int,
        attempt_frequency_log10_sigma: float = 0.0,
        temperature_sigma_K: float = 0.0,
        capture_radius_log10_sigma: float = 0.0,
    ) -> ClusterUncertainty:
        """Monte Carlo over rate, source, temperature and mean-field parameter errors.

        Draw order per sample ``j`` from ``numpy_rng(seed, "cluster-uncertainty", j)``:
        reactions sorted by id, then sinks, then sources, then one temperature draw, then one
        attempt-frequency draw per barrier-based reaction (sorted by id), then a barrier and a
        prefactor draw per mobility (sorted by state), then one draw per bimolecular reaction
        (sorted by id). The first three groups are those of the linear model, so with the new
        sigmas at zero a linear network reproduces its earlier samples.

        Barriers shift by ``sigma * z`` eV. Table rates, table diffusivities, table rate
        coefficients and sinks scale by ``10**(table_log10_sigma * z)``; attempt frequencies
        and diffusion prefactors by ``10**(attempt_frequency_log10_sigma * z)``; capture radii
        by ``10**(capture_radius_log10_sigma * z)``. The temperature shift changes barrier-based
        rates and mobilities only; table values are not re-evaluated at the shifted temperature.
        """
        if n_samples < 2:
            raise ClusterError("n_samples must be at least 2")
        sigmas = (
            barrier_sigma_eV,
            table_log10_sigma,
            source_log10_sigma,
            attempt_frequency_log10_sigma,
            temperature_sigma_K,
            capture_radius_log10_sigma,
        )
        if min(sigmas) < 0 or not all(math.isfinite(s) for s in sigmas):
            raise ClusterError("sigmas must be finite and nonnegative")
        if 5.0 * temperature_sigma_K >= self.temperature_K:
            raise ClusterError("temperature sigma must be below a fifth of the temperature")
        reactions, bimolecular, mobilities = (
            self.reactions,
            self.bimolecular_reactions,
            self.mobilities,
        )
        values: list[float] = []
        for j in range(n_samples):
            rng = numpy_rng(seed, "cluster-uncertainty", j)
            z_rate = [float(rng.standard_normal()) for _ in reactions]
            z_sink = [float(rng.standard_normal()) for _ in self._sinks]
            z_source = [float(rng.standard_normal()) for _ in self._sources]
            temperature = self.temperature_K + temperature_sigma_K * float(rng.standard_normal())
            z_nu = {
                r.reaction_id: float(rng.standard_normal()) for r in reactions if r.barrier_based
            }
            z_mob = {
                m.state_key: (float(rng.standard_normal()), float(rng.standard_normal()))
                for m in mobilities
            }
            z_pair = [float(rng.standard_normal()) for _ in bimolecular]
            rates = {}
            for r, z in zip(reactions, z_rate, strict=True):
                if r.barrier_based:
                    rates[r.reaction_id] = self.reaction_rate(
                        r,
                        barrier_sigma_eV * z,
                        temperature_K=temperature,
                        attempt_log10_shift=attempt_frequency_log10_sigma * z_nu[r.reaction_id],
                    )
                else:
                    rates[r.reaction_id] = self.reaction_rate(r) * 10.0 ** (table_log10_sigma * z)
            diffusivities = {}
            for m in mobilities:
                zb, zp = z_mob[m.state_key]
                if m.barrier_based:
                    diffusivities[m.state_key] = m.diffusivity(
                        temperature, barrier_sigma_eV * zb, attempt_frequency_log10_sigma * zp
                    )
                else:
                    diffusivities[m.state_key] = m.diffusivity(
                        temperature, log10_scale=table_log10_sigma * zb
                    )
            coefficients = {
                r.reaction_id: self.bimolecular_coefficient(
                    r,
                    temperature_K=temperature,
                    diffusivities=diffusivities,
                    log10_scale=(
                        capture_radius_log10_sigma if r.diffusion_limited else table_log10_sigma
                    )
                    * z,
                )
                for r, z in zip(bimolecular, z_pair, strict=True)
            }
            params = _Params(
                rates=rates,
                sinks=[
                    s.rate_per_s * 10.0 ** (table_log10_sigma * z)
                    for s, z in zip(self._sinks, z_sink, strict=True)
                ],
                sources=[
                    t.rate_per_s * 10.0 ** (source_log10_sigma * z)
                    for t, z in zip(self._sources, z_source, strict=True)
                ],
                coefficients=coefficients,
            )
            values.append(float(observable(self._evolve(populations, t_s, params))))
        mean = math.fsum(values) / n_samples
        var = math.fsum((v - mean) ** 2 for v in values) / (n_samples - 1)
        propagated, not_propagated = self._coverage(
            attempt_frequency_log10_sigma, temperature_sigma_K, capture_radius_log10_sigma
        )
        return ClusterUncertainty(
            n_samples=n_samples,
            mean=mean,
            std=math.sqrt(var),
            p05=_quantile(values, 0.05),
            p95=_quantile(values, 0.95),
            barrier_sigma_eV=barrier_sigma_eV,
            table_log10_sigma=table_log10_sigma,
            source_log10_sigma=source_log10_sigma,
            attempt_frequency_log10_sigma=attempt_frequency_log10_sigma,
            temperature_sigma_K=temperature_sigma_K,
            capture_radius_log10_sigma=capture_radius_log10_sigma,
            model=self.model,
            propagated=propagated,
            not_propagated=not_propagated,
        )

    def _coverage(
        self, nu_sigma: float, temperature_sigma: float, radius_sigma: float
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        propagated = ["barrier errors", "table-rate and sink errors", "source-strength errors"]
        missing = [
            "model-form error of the linear master equation"
            if self.model == "linear"
            else "model-form error of the mean-field rate equations",
            "missing channels and states",
        ]
        has_table = any(r.rate_per_s is not None for r in self.reactions) or any(
            not m.barrier_based for m in self._mobilities.values()
        )
        if temperature_sigma > 0:
            propagated.append("temperature error of barrier-based rates and mobilities")
            if has_table:
                missing.append("temperature dependence of table rates")
        else:
            missing.append("temperature error")
        if nu_sigma > 0:
            propagated.append("attempt-frequency and diffusion-prefactor errors")
        else:
            missing.append("attempt-frequency error of barrier-based reactions")
        if self._bimolecular:
            if radius_sigma > 0:
                propagated.append("capture-radius errors")
            elif any(r.diffusion_limited for r in self._bimolecular.values()):
                missing.append("capture-radius error")
        return tuple(propagated), tuple(missing)

    # -- model form and missing channels ------------------------------------ #

    def model_form_comparison(
        self,
        populations: Mapping[str, float],
        t_s: float,
        observable: Callable[[Mapping[str, float]], float],
        *,
        rel_tol: float = 0.05,
    ) -> ModelFormReport:
        """Observable from the linear model against the mean-field model."""
        if not rel_tol > 0:
            raise ClusterError("rel_tol must be positive")
        linear = float(observable(self.evolve(populations, t_s, include_bimolecular=False)))
        mean_field = float(observable(self.evolve(populations, t_s)))
        diff = linear - mean_field
        rel = _relative(diff, mean_field)
        if not self._bimolecular:
            verdict = "no_bimolecular_channels"
        else:
            verdict = "linear_adequate" if rel <= rel_tol else "bimolecular_coupling_matters"
        return ModelFormReport(
            time_s=t_s,
            n_bimolecular=len(self._bimolecular),
            linear_value=linear,
            mean_field_value=mean_field,
            absolute_difference=abs(diff),
            relative_difference=rel,
            rel_tol=rel_tol,
            verdict=verdict,
            notes=(
                "the difference is the model-form error of the linear result",
                "the mean-field result's own model-form error (spatial and cascade "
                "correlations, truncated cluster sizes) is not estimated",
            ),
        )

    def channel_sensitivity(
        self,
        populations: Mapping[str, float],
        t_s: float,
        observable: Callable[[Mapping[str, float]], float],
        *,
        candidates: Sequence[ClusterReaction | BimolecularReaction] = (),
        candidate_states: Sequence[ClusterState] = (),
    ) -> ChannelSensitivity:
        """Remove each reaction and sink in turn, then add each named candidate channel.

        Candidates are validated like any reaction (inventory, evidence, temperature);
        ``candidate_states`` declares states that only candidates use.
        """
        nominal = self._nominal()
        baseline = float(observable(self._evolve(populations, t_s, nominal)))
        effects: list[ChannelEffect] = []

        def effect(channel_id, kind, action, value):
            delta = value - baseline
            effects.append(
                ChannelEffect(
                    channel_id=channel_id,
                    kind=kind,
                    action=action,
                    value=value,
                    delta=delta,
                    relative_delta=_relative(delta, baseline),
                )
            )

        def solve(params):
            return float(observable(self._evolve(populations, t_s, params)))

        for rid in nominal.rates:
            params = replace(nominal, rates={**nominal.rates, rid: 0.0})
            effect(rid, "reaction", "removed", solve(params))
        for rid in nominal.coefficients:
            params = replace(nominal, coefficients={**nominal.coefficients, rid: 0.0})
            effect(rid, "bimolecular", "removed", solve(params))
        for n, sink in enumerate(self._sinks):
            sinks = list(nominal.sinks)
            sinks[n] = 0.0
            effect(
                f"sink:{sink.sink}:{sink.state_key}",
                "sink",
                "removed",
                solve(replace(nominal, sinks=sinks)),
            )
        for candidate in candidates:
            trial = self._copy()
            for state in candidate_states:
                trial.add_state(state)
            if isinstance(candidate, BimolecularReaction):
                trial.add_bimolecular(candidate)
                kind: ChannelKind = "bimolecular"
            else:
                trial.add_reaction(candidate)
                kind = "reaction"
            value = float(observable(trial.evolve(populations, t_s)))
            effect(candidate.reaction_id, kind, "added", value)
        effects.sort(key=lambda e: (-abs(e.delta), e.channel_id))
        return ChannelSensitivity(
            time_s=t_s,
            baseline=baseline,
            effects=tuple(effects),
            largest_relative_delta=max((e.relative_delta for e in effects), default=0.0),
            notes=(
                "removal measures dependence on present channels; addition measures named "
                "candidates only",
                "channels nobody has proposed are not covered",
            ),
        )


# --------------------------------------------------------------------------- #
# Transition-network bridge                                                   #
# --------------------------------------------------------------------------- #


class BridgeReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    reactions_added: tuple[str, ...]
    intra_state_events: tuple[str, ...]
    notes: tuple[str, ...]


def import_transition_network(
    network: ClusterNetwork,
    transitions: TransitionNetwork,
    state_map: Mapping[str, ClusterState],
    *,
    require: Literal["qualified", "exploratory"] = "qualified",
    fallback_attempt_frequency_hz: float | None = None,
) -> BridgeReport:
    """Add every event of a transition network as a cluster reaction.

    ``state_map`` assigns each transition-network state to a cluster state; an unmapped
    endpoint is an error. Events whose endpoints map to the same cluster state change no
    population and are reported, not added. An event without usable barrier evidence raises
    ``ClusterError`` because its rate would have to be invented.
    """
    added: list[str] = []
    intra: list[str] = []
    notes: list[str] = []
    for event in transitions.events:
        for sid in (event.source_id, event.target_id):
            if sid not in state_map:
                raise ClusterError(f"transition state {sid!r} has no cluster-state mapping")
        source, target = state_map[event.source_id], state_map[event.target_id]
        try:
            rate = event_rate(
                event,
                network.temperature_K,
                require=require,
                fallback_attempt_frequency_hz=fallback_attempt_frequency_hz,
            )
        except RateError as exc:
            raise ClusterError(f"cannot import {event.transition_id}: {exc}") from exc
        if source.key == target.key:
            intra.append(event.transition_id)
            continue
        assert event.evidence is not None and rate is not None
        nu = event.attempt_frequency_hz or fallback_attempt_frequency_hz
        qualification: RateQualification = (
            "synthetic"
            if event.evidence.synthetic
            else "qualified"
            if event.qualification == "qualified"
            else "exploratory"
        )
        network.add_state(source)
        network.add_state(target)
        network.add_reaction(
            ClusterReaction(
                mechanism=event.mechanism,
                source_key=source.key,
                target_key=target.key,
                evidence_ref=event.transition_id,
                qualification=qualification,
                barrier_eV=event.evidence.forward_barrier_eV,
                attempt_frequency_hz=nu,
                multiplicity=event.multiplicity,
            )
        )
        added.append(event.transition_id)
        notes.extend(rate.assumptions)
    return BridgeReport(
        reactions_added=tuple(added),
        intra_state_events=tuple(intra),
        notes=tuple(dict.fromkeys(notes)),
    )


__all__ = [
    "FUTURE_WORK",
    "BridgeReport",
    "ClusterError",
    "ClusterNetwork",
    "ClusterReaction",
    "ClusterState",
    "BimolecularReaction",
    "ChannelEffect",
    "ChannelSensitivity",
    "ClusterUncertainty",
    "ModelFormReport",
    "Mobility",
    "FutureWorkError",
    "SinkTerm",
    "SourceTerm",
    "capabilities",
    "import_transition_network",
    "reject_future_work",
]
