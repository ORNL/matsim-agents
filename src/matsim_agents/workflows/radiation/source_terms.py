"""Build exploratory spectrum-weighted source terms from cascade ensembles."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from matsim_agents.science.defects.ensemble import weighted_estimate
from matsim_agents.science.defects.source_terms import (
    YieldBin,
    YieldTable,
    cluster_source_term,
    pka_weighted_source,
)
from matsim_agents.science.irradiation.contracts import PKASpectrum
from matsim_agents.science.kinetics.cluster_dynamics import ClusterState

Observable = Literal["vacancies", "interstitials", "frenkel_pairs"]
_FIELDS = {
    "vacancies": "n_vacancies",
    "interstitials": "n_interstitials",
    "frenkel_pairs": "n_frenkel_pairs",
}
_CLUSTER_FIELDS = {
    "vacancies": "largest_vacancy_cluster",
    "interstitials": "largest_interstitial_cluster",
}


class ClusterSourceSpec(BaseModel):
    """Explicit mapping of one defect observable into a cluster state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: ClusterState
    n_target_atoms: float = Field(gt=0, allow_inf_nan=False)
    reservoir: str = Field(min_length=1)


class CascadeSourceSpec(BaseModel):
    """Explicit statistics and missing-bin policy for exploratory source estimates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observables: tuple[Observable, ...] = Field(min_length=1)
    minimum_bin_realizations: StrictInt = Field(ge=2)
    on_uncovered: Literal["error", "exclude"]
    spectrum_relative_sigma: float = Field(ge=0, allow_inf_nan=False)
    cluster_sources: dict[Observable, ClusterSourceSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_observables(self) -> CascadeSourceSpec:
        if len(set(self.observables)) != len(self.observables):
            raise ValueError("source observables must be unique")
        if set(self.cluster_sources) - set(self.observables):
            raise ValueError("cluster source mappings require a requested observable")
        if "frenkel_pairs" in self.cluster_sources:
            raise ValueError("Frenkel-pair counts do not identify a paired cluster state")
        for observable, mapping in self.cluster_sources.items():
            state = mapping.state
            expected = {
                "vacancies": (1, 0),
                "interstitials": (0, 1),
            }[observable]
            if (
                (state.n_vacancies, state.n_interstitials) != expected
                or state.n_helium
                or state.n_hydrogen
                or state.solutes
            ):
                raise ValueError(f"{observable} source needs a matching unit defect state")
        return self


def build_cascade_sources(
    spectrum: PKASpectrum,
    records: list[dict],
    spec: CascadeSourceSpec,
    *,
    temperature_K: float,
    cascade_provenance: str,
) -> dict[str, Any]:
    """Estimate per-bin yields from all usable independent cascades, then weight by PKA rate."""
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate cascade task IDs cannot be used for source terms")
    events = [record["event_id"] for record in records]
    if any(not isinstance(event, str) or not event for event in events) or len(set(events)) != len(
        events
    ):
        raise ValueError("source terms require unique cascade event IDs")
    elements = [entry.species.element for entry in spectrum.spectra]
    if len(set(elements)) != len(elements):
        raise ValueError("source terms cannot combine multiple isotope spectra for one element")
    bins: dict[tuple[str, float, float], list[dict]] = {}
    for record in records:
        if not record["numerically_stable"] or not record["boundary_ok"]:
            continue
        species_index, bin_index = record["spectrum_bin"]
        if (
            isinstance(species_index, bool)
            or not isinstance(species_index, int)
            or not 0 <= species_index < len(spectrum.spectra)
            or isinstance(bin_index, bool)
            or not isinstance(bin_index, int)
            or not 0 <= bin_index < len(spectrum.spectra[species_index].rates)
        ):
            raise ValueError(f"cascade {record['id']} has an invalid spectrum bin")
        entry = spectrum.spectra[species_index]
        key = (entry.species.element, entry.bin_low_mev[bin_index], entry.bin_high_mev[bin_index])
        bins.setdefault(key, []).append(record)

    results = {}
    for observable in spec.observables:
        for group in bins.values():
            if len(group) < spec.minimum_bin_realizations:
                continue
            for record in group:
                value = record[_FIELDS[observable]]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"cascade {record['id']} has an invalid {observable} count")
                if observable in spec.cluster_sources:
                    largest = record[_CLUSTER_FIELDS[observable]]
                    if (
                        isinstance(largest, bool)
                        or not isinstance(largest, int)
                        or largest < 0
                        or largest > value
                        or bool(largest) != bool(value)
                    ):
                        raise ValueError(f"cascade {record['id']} has invalid cluster counts")
                    if largest > 1:
                        raise ValueError(
                            f"cascade {record['id']} contains clustered {observable}; "
                            "total counts cannot be mapped to unit-defect sources"
                        )
        estimates = [
            YieldBin(
                element=element,
                low_mev=low,
                high_mev=high,
                estimate=weighted_estimate(
                    [float(record[_FIELDS[observable]]) for record in group]
                ),
            )
            for (element, low, high), group in sorted(bins.items())
            if len(group) >= spec.minimum_bin_realizations
        ]
        if not estimates:
            raise ValueError(
                f"no {observable} yield bin has {spec.minimum_bin_realizations} usable cascades"
            )
        table = YieldTable(
            defect_class=observable,
            bins=tuple(estimates),
            material=spectrum.scenario.parent_alloy_id,
            temperature_K=temperature_K,
            cascade_provenance=cascade_provenance,
        )
        source = pka_weighted_source(
            spectrum,
            table,
            on_uncovered=spec.on_uncovered,
            spectrum_relative_sigma=spec.spectrum_relative_sigma,
        )
        results[observable] = {
            "yield_bins": [asdict(item) for item in estimates],
            "source": asdict(source),
        }
        if observable in spec.cluster_sources:
            mapping = spec.cluster_sources[observable]
            cluster_source = cluster_source_term(
                source,
                state_key=mapping.state.key,
                n_target_atoms=mapping.n_target_atoms,
                reservoir=mapping.reservoir,
            )
            results[observable]["cluster_source"] = cluster_source.model_dump(mode="json")
    return {
        "status": "exploratory_unqualified",
        "observables": results,
        "caveats": [
            "unstable and boundary-contaminated cascades are excluded and can bias yields",
            "isotope-specific masses and site assignments are not modelled",
            "cascade potential model error is not included in the uncertainty",
            "adaptive stopping and sparse bin counts can affect interval coverage",
            "vacancy and interstitial yields are correlated and are not independent measurements",
            "cluster source contracts do not carry the estimated source uncertainty",
            "cluster assignments use the cascade-analysis cutoff and are not validated",
        ],
    }
