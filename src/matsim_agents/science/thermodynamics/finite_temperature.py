"""Finite-temperature phase-free-energy evidence without mutating 0 K hulls."""

from __future__ import annotations

import math
from collections.abc import Sequence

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
        at_temperature = [
            entry.model_copy(update={"temperature_K": temperature}) for entry in entries
        ]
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


__all__ = [
    "FiniteTemperatureEntry",
    "FiniteTemperatureRanking",
    "rank_finite_temperature_phases",
]
