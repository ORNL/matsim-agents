"""Finite-temperature phase-free-energy evidence without mutating 0 K hulls."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.core.methods import require_matching_method_signature
from matsim_agents.science.phonons.thermo import harmonic_free_energy_eV


class FiniteTemperatureEntry(BaseModel):
    """One phase at one temperature, with auditable free-energy components."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    phase_id: str = Field(min_length=1)
    formula: str = Field(min_length=1)
    method_signature: str = Field(min_length=1)
    temperature_K: float = Field(ge=0.0, allow_inf_nan=False)
    static_energy_eV_per_atom: float = Field(allow_inf_nan=False)
    n_atoms: int = Field(default=1, gt=0)
    temperature_sampled: bool = False
    vibrational_frequencies_hz: tuple[float, ...] = ()
    configurational_entropy_eV_per_atom_K: float = Field(default=0.0, allow_inf_nan=False)
    magnetic_free_energy_eV_per_atom: float = Field(default=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_frequencies(self) -> FiniteTemperatureEntry:
        if any(not math.isfinite(value) or value <= 0 for value in self.vibrational_frequencies_hz):
            raise ValueError("vibrational_frequencies_hz must contain finite positive frequencies")
        if self.configurational_entropy_eV_per_atom_K < 0:
            raise ValueError("configurational_entropy_eV_per_atom_K must be nonnegative")
        if (
            self.temperature_K == 0
            and self.vibrational_frequencies_hz
            and not all(math.isfinite(value) for value in self.vibrational_frequencies_hz)
        ):
            raise ValueError("vibrational frequencies must be finite")
        return self

    @property
    def vibrational_free_energy_eV_per_atom(self) -> float:
        if not self.vibrational_frequencies_hz:
            return 0.0
        return (
            harmonic_free_energy_eV(
                self.vibrational_frequencies_hz,
                self.temperature_K,
            )
            / self.n_atoms
        )

    @property
    def free_energy_eV_per_atom(self) -> float:
        vibrational = self.vibrational_free_energy_eV_per_atom
        thermal_entropy = -self.temperature_K * self.configurational_entropy_eV_per_atom_K
        return (
            self.static_energy_eV_per_atom
            + vibrational
            + thermal_entropy
            + self.magnetic_free_energy_eV_per_atom
        )


class FiniteTemperatureHullPoint(BaseModel):
    """Convex-hull decomposition and hull distance for one target at one temperature."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature_K: float
    target_free_energy_eV_per_atom: float
    energy_above_hull_eV_per_atom: float
    decomposition: tuple[tuple[str, float], ...]


class FiniteTemperatureHull(BaseModel):
    """Finite-temperature hull evidence for one target composition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method_signature: str = Field(min_length=1)
    target_formula: str = Field(min_length=1)
    points: tuple[FiniteTemperatureHullPoint, ...]


class FiniteTemperatureRanking(BaseModel):
    """Method-consistent ranking of phases over temperatures."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method_signature: str = Field(min_length=1)
    temperatures_K: tuple[float, ...]
    ground_state_by_temperature: tuple[tuple[float, str, float], ...]
    free_energy_by_temperature: tuple[tuple[float, tuple[tuple[str, float], ...]], ...]
    limitations: tuple[str, ...] = (
        "Vibrational terms are harmonic; configurational entropy is caller-supplied.",
        "No decomposition/convex-hull minimization is inferred here.",
    )


def _same_fractional_composition(left, right) -> bool:
    left_fractions = left.fractional_composition.get_el_amt_dict()
    right_fractions = right.fractional_composition.get_el_amt_dict()
    elements = set(left_fractions) | set(right_fractions)
    return all(
        math.isclose(
            float(left_fractions.get(element, 0.0)),
            float(right_fractions.get(element, 0.0)),
            rel_tol=1e-8,
            abs_tol=1e-8,
        )
        for element in elements
    )


def rank_finite_temperature_phases(
    entries: Sequence[FiniteTemperatureEntry],
    temperatures_K: Sequence[float],
) -> FiniteTemperatureRanking:
    """Rank free energies at requested temperatures after enforcing one method signature."""
    if not entries:
        raise ValueError("at least one finite-temperature phase entry is required")
    method = entries[0].method_signature
    for entry in entries[1:]:
        require_matching_method_signature(
            method,
            entry.method_signature,
            scope=f"finite-temperature phase {entry.phase_id}",
        )
    temperatures = tuple(sorted(set(float(value) for value in temperatures_K)))
    if not temperatures:
        raise ValueError("at least one temperature is required")
    if any(not math.isfinite(value) or value < 0 for value in temperatures):
        raise ValueError("temperatures must be finite and nonnegative")

    ground: list[tuple[float, str, float]] = []
    free_energy_table: list[tuple[float, tuple[tuple[str, float], ...]]] = []
    for temperature in temperatures:
        at_temperature = _entries_at_temperature(entries, temperature)
        ordered = tuple(
            sorted(
                ((entry.phase_id, entry.free_energy_eV_per_atom) for entry in at_temperature),
                key=lambda item: item[0],
            )
        )
        free_energy_table.append((temperature, ordered))
        winner = min(at_temperature, key=lambda entry: entry.free_energy_eV_per_atom)
        ground.append((temperature, winner.phase_id, winner.free_energy_eV_per_atom))

    return FiniteTemperatureRanking(
        method_signature=method,
        temperatures_K=temperatures,
        ground_state_by_temperature=tuple(ground),
        free_energy_by_temperature=tuple(free_energy_table),
    )


def finite_temperature_hull(
    entries: Sequence[FiniteTemperatureEntry],
    temperatures_K: Sequence[float],
    target_formula: str,
) -> FiniteTemperatureHull:
    """Evaluate one target composition on the finite-temperature convex hull."""
    if not entries:
        raise ValueError("at least one finite-temperature phase entry is required")
    method = entries[0].method_signature
    for entry in entries[1:]:
        require_matching_method_signature(
            method,
            entry.method_signature,
            scope=f"finite-temperature hull phase {entry.phase_id}",
        )

    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.core import Composition
    from pymatgen.entries.computed_entries import ComputedEntry

    target = Composition(target_formula)
    temperatures = tuple(sorted(set(float(value) for value in temperatures_K)))
    if not temperatures:
        raise ValueError("at least one temperature is required")
    if any(not math.isfinite(value) or value < 0 for value in temperatures):
        raise ValueError("temperatures must be finite and nonnegative")

    points: list[FiniteTemperatureHullPoint] = []
    for temperature in temperatures:
        at_temperature = _entries_at_temperature(entries, temperature)
        hull_entries = []
        target_free = None
        for entry in at_temperature:
            composition = Composition(entry.formula)
            free_eV = entry.free_energy_eV_per_atom
            hull_entries.append(
                ComputedEntry(composition, free_eV * composition.num_atoms, entry_id=entry.phase_id)
            )
            if _same_fractional_composition(composition, target):
                target_free = min(
                    target_free if target_free is not None else free_eV,
                    free_eV,
                )
        if target_free is None:
            raise ValueError("target composition is absent from finite-temperature entries")

        target_entry = ComputedEntry(
            target,
            target_free * target.num_atoms,
            entry_id="target",
        )
        hull_entries.append(target_entry)
        diagram = PhaseDiagram(hull_entries)
        decomposition, distance = diagram.get_decomp_and_e_above_hull(target_entry)
        if decomposition is None:
            raise ValueError("target decomposition is unavailable")
        if distance is None:
            raise ValueError("target hull distance is unavailable")
        decomposition_rows = tuple(
            sorted(
                (
                    str(
                        getattr(product, "entry_id", None)
                        or getattr(
                            getattr(product, "composition", None),
                            "reduced_formula",
                            "unknown",
                        )
                    ),
                    float(fraction),
                )
                for product, fraction in decomposition.items()
            )
        )
        points.append(
            FiniteTemperatureHullPoint(
                temperature_K=temperature,
                target_free_energy_eV_per_atom=target_free,
                energy_above_hull_eV_per_atom=float(distance),
                decomposition=decomposition_rows,
            )
        )

    return FiniteTemperatureHull(
        method_signature=method,
        target_formula=target.reduced_formula,
        points=tuple(points),
    )


def _entries_at_temperature(
    entries: Sequence[FiniteTemperatureEntry], temperature_K: float
) -> list[FiniteTemperatureEntry]:
    sampled_ids = {entry.phase_id for entry in entries if entry.temperature_sampled}
    selected: list[FiniteTemperatureEntry] = []
    for phase_id in sampled_ids:
        matching = [
            entry
            for entry in entries
            if entry.temperature_sampled
            and entry.phase_id == phase_id
            and math.isclose(entry.temperature_K, temperature_K, rel_tol=1e-9, abs_tol=1e-8)
        ]
        if len(matching) != 1:
            raise ValueError(
                f"expected one Monte Carlo sample for phase {phase_id} at {temperature_K:g} K"
            )
        selected.extend(matching)
    selected.extend(
        entry.model_copy(update={"temperature_K": temperature_K})
        for entry in entries
        if not entry.temperature_sampled
    )
    phase_ids = [entry.phase_id for entry in selected]
    if len(set(phase_ids)) != len(phase_ids):
        raise ValueError(f"duplicate phase IDs at {temperature_K:g} K")
    return selected


def ideal_solution_configurational_entropy_eV_per_atom_K(
    composition: Mapping[str, float],
) -> float:
    """Ideal mixing entropy for a normalized substitutional composition."""
    fractions = tuple(float(value) for value in composition.values())
    if not fractions or abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("composition fractions must be normalized to one")
    if any(not math.isfinite(value) or value < 0 for value in fractions):
        raise ValueError("composition fractions must be finite and nonnegative")
    from matsim_agents.science.kinetics.rates import KB_EV_PER_K

    entropy = -KB_EV_PER_K * sum(value * math.log(value) for value in fractions if value > 0)
    return float(entropy)


def finite_temperature_entries_from_mc(
    mc_result: object,
    *,
    phase_id: str,
    method_signature: str,
    formula: str | None = None,
) -> tuple[FiniteTemperatureEntry, ...]:
    """Package lattice-MC outputs as auditable finite-temperature phase entries."""
    temperatures = getattr(mc_result, "temperatures", None)
    if not isinstance(temperatures, Sequence) or not temperatures:
        raise ValueError("MC result must contain temperature samples")

    entries: list[FiniteTemperatureEntry] = []
    for temperature in temperatures:
        composition = dict(temperature.composition)
        entropy = ideal_solution_configurational_entropy_eV_per_atom_K(composition)
        from pymatgen.core import Composition

        measured_composition = Composition(composition)
        if formula is not None:
            expected_composition = Composition(formula).fractional_composition
            measured_fractions = measured_composition.fractional_composition
            symbols = set(expected_composition) | set(measured_fractions)
            if any(
                not math.isclose(
                    float(expected_composition.get(symbol, 0.0)),
                    float(measured_fractions.get(symbol, 0.0)),
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                )
                for symbol in symbols
            ):
                raise ValueError("supplied formula does not match the measured MC composition")
        entries.append(
            FiniteTemperatureEntry(
                phase_id=phase_id,
                formula=measured_composition.reduced_formula,
                method_signature=method_signature,
                temperature_K=float(temperature.temperature_K),
                static_energy_eV_per_atom=float(temperature.energy_mean_eV_atom),
                n_atoms=1,
                configurational_entropy_eV_per_atom_K=entropy,
                temperature_sampled=True,
            )
        )
    return tuple(entries)


__all__ = [
    "FiniteTemperatureEntry",
    "FiniteTemperatureHull",
    "FiniteTemperatureHullPoint",
    "FiniteTemperatureRanking",
    "finite_temperature_hull",
    "rank_finite_temperature_phases",
]
