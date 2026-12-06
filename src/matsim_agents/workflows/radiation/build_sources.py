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

"""Files-in/files-out source builder: PKA spectrum and cascade yields to cluster SourceTerms.

A thin wrapper over ``pka_weighted_source`` and the species/solute mappings of the radiation
workflow. It adds no physics and no defaults for scientific choices.

Routing of the entries of a labelled ``PKASpectrum`` (``product_kind``):

* displacement, and transmutation daughters of HOST elements: counted as recoils of their
  element through the yield lookup (``on_uncovered`` decides what a missing bin does);
* transmutation daughters of HOST elements are also reported as ``host_composition_drift``
  (atoms per target atom per s, per element). That changes composition, not the defect
  inventory, so it never becomes a ``SourceTerm``. ``host_daughters`` must be set explicitly:
  ``error`` stops, ``report_composition_drift`` reports it;
* emitted light ions and transmutation daughters of NON-host elements: one atom per event,
  mapped to cluster states through explicit ``ClusterSourceSpec`` records (a missing mapping
  is an error). Daughters are split between interstitial and substitutional sites by an
  explicit per-element ``substitutional_fraction``; light ions are interstitial. Their own
  recoil damage is not counted and the rate is reported.

Solute production that is not a PKA recoil (for example Re and Os from (n,gamma) on W plus
decay) is an optional second input from a depletion run.

The yields file is written by ``write_yield_tables`` (``kinetics write-yields``) from the
``cascade_sources`` section of an integrated cascade report. It records the
``spectrum_identity`` of the spectrum the cascades sampled (``yield_spectrum_identity``), and
``build_sources`` refuses tables whose identity differs from that of its own spectrum: an indexed
yield bin is a position in that spectrum, so a different spectrum would silently re-route it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.science.defects.ensemble import EnsembleEstimate
from matsim_agents.science.defects.source_terms import (
    YieldBin,
    YieldTable,
    cluster_source_term,
    pka_weighted_source,
)
from matsim_agents.science.irradiation.contracts import RATE_BASIS_PER_ATOM_PER_S, PKASpectrum
from matsim_agents.science.kinetics.cluster_dynamics import SourceTerm
from matsim_agents.workflows.radiation.source_terms import (
    UNIT_DEFECT_STATES,
    ClusterSourceSpec,
    check_species_mappings,
    check_unit_defect_mapping,
    species_inventory,
)


class BuildSourcesError(ValueError):
    pass


class SourceBuildConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    on_uncovered: Literal["error", "exclude", "hold_nearest"]
    host_daughters: Literal["error", "report_composition_drift"]
    spectrum_relative_sigma: float = Field(ge=0, allow_inf_nan=False)
    defect_sources: dict[str, ClusterSourceSpec] = Field(default_factory=dict)
    species_interstitial_sources: dict[str, ClusterSourceSpec] = Field(default_factory=dict)
    species_substitutional_sources: dict[str, ClusterSourceSpec] = Field(default_factory=dict)
    substitutional_fraction: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _fractions(self) -> SourceBuildConfig:
        for element, f in self.substitutional_fraction.items():
            if not (0.0 <= f <= 1.0) or not math.isfinite(f):
                raise ValueError(f"substitutional_fraction[{element}] must be in [0, 1]")
        for defect_class, mapping in self.defect_sources.items():
            check_unit_defect_mapping(defect_class, mapping)
        check_species_mappings(
            self.species_interstitial_sources, self.species_substitutional_sources
        )
        return self


class DepletionProduct(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    solute: str = Field(min_length=1)
    rate_per_target_atom_per_s: float = Field(ge=0, allow_inf_nan=False)
    target: ClusterSourceSpec

    @model_validator(mode="after")
    def _one_solute_atom(self) -> DepletionProduct:
        inventory = self.target.state.inventory
        allowed = (species_inventory(self.solute, False), species_inventory(self.solute, True))
        if inventory not in allowed:
            raise ValueError(
                f"depletion target for {self.solute} must hold exactly one {self.solute} atom "
                f"(substitutional or interstitial) and nothing else; got {inventory}"
            )
        return self


class DepletionInput(BaseModel):
    """Solute production from a depletion run: per target atom per second, with provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provenance: str = Field(min_length=1)
    products: tuple[DepletionProduct, ...]


YIELDS_FORMAT = "matsim-agents cascade yield tables v1"


def _is_yield_entry(entry, host: set[str]) -> bool:
    """Displacement recoils and host-element daughters go through the yield lookup."""
    return entry.product_kind == "displacement" or (
        entry.product_kind == "transmutation_daughter" and entry.species.element in host
    )


def _check_labelled(spectrum: PKASpectrum) -> None:
    for s in spectrum.spectra:
        if s.product_kind is None:
            raise BuildSourcesError(
                "the spectrum has unlabelled entries (no product_kind); use the "
                "reaction-labelled spectrum (select_products), not the global blocks"
            )


def yield_spectrum_identity(spectrum: PKASpectrum) -> str:
    """SHA-256 of the labelled spectrum as the yield lookup sees it.

    The rates of entries that are not routed to the yield lookup (emitted light ions and non-host
    daughters) are zeroed first, as in ``build_sources``. A cascade run on the full labelled
    spectrum and one on a copy with those rates zeroed (so that they are never sampled) therefore
    have the same identity. Everything else (scenario, provenance, entry order, species, bins and
    the yield-entry rates) enters the hash.
    """
    _check_labelled(spectrum)
    host = set(spectrum.scenario.composition)
    subset = _subset(spectrum, lambda s: _is_yield_entry(s, host))
    return sha256_json(subset.model_dump(mode="json"))


def load_yields(path: Path) -> tuple[list[YieldTable], str | None]:
    """Yield tables and the recorded ``spectrum_identity`` (None if the file has none)."""
    doc = json.loads(path.read_text())
    return load_yield_tables(path, doc), doc.get("spectrum_identity")


def load_yield_tables(path: Path, doc: dict | None = None) -> list[YieldTable]:
    if doc is None:
        doc = json.loads(path.read_text())
    tables = []
    for t in doc["tables"]:
        bins = tuple(
            YieldBin(
                element=b["element"],
                low_mev=b["low_mev"],
                high_mev=b["high_mev"],
                estimate=EnsembleEstimate(**b["estimate"]),
                spectrum_index=b.get("spectrum_index"),
            )
            for b in t["bins"]
        )
        tables.append(
            YieldTable(
                defect_class=t["defect_class"],
                bins=bins,
                material=t["material"],
                temperature_K=t["temperature_K"],
                cascade_provenance=t["cascade_provenance"],
            )
        )
    return tables


def _subset(spectrum: PKASpectrum, keep) -> PKASpectrum:
    """Zero the rates of entries not routed to the yield lookup.

    Entries keep their positions so that indexed yield bins (``YieldBin.spectrum_index``) still
    point at the entry they were computed for; the lookup skips zero-rate bins.
    """
    spectra = tuple(
        s if keep(s) else s.model_copy(update={"rates": (0.0,) * len(s.rates)})
        for s in spectrum.spectra
    )
    if not math.fsum(s.total_rate for s in spectra) > 0.0:
        raise BuildSourcesError("no spectrum rate is left for the yield lookup")
    return spectrum.model_copy(update={"spectra": spectra})


def build_sources(
    spectrum: PKASpectrum,
    tables: list[YieldTable],
    config: SourceBuildConfig,
    depletion: DepletionInput | None = None,
    *,
    yields_spectrum_identity: str | None = None,
) -> dict[str, Any]:
    """``yields_spectrum_identity``: the identity recorded with ``tables``, required with tables."""
    if spectrum.rate_basis != RATE_BASIS_PER_ATOM_PER_S:
        raise BuildSourcesError(
            f"spectrum rate_basis is {spectrum.rate_basis!r}; source terms need "
            f"{RATE_BASIS_PER_ATOM_PER_S!r}"
        )
    host = set(spectrum.scenario.composition)
    _check_labelled(spectrum)
    if tables:
        if yields_spectrum_identity is None:
            raise BuildSourcesError(
                "the yield tables record no spectrum_identity; write them with "
                "`matsim-agents kinetics write-yields` from the cascade report"
            )
        own = yield_spectrum_identity(spectrum)
        if yields_spectrum_identity != own:
            raise BuildSourcesError(
                f"the yield tables were computed on spectrum {yields_spectrum_identity}, not on "
                f"this spectrum ({own}); indexed yield bins would point at other entries"
            )
    host_drift: dict[str, float] = {}
    light_ions: dict[str, float] = {}
    daughters: dict[str, float] = {}
    for s in spectrum.spectra:
        element = s.species.element
        if s.product_kind == "transmutation_daughter" and element in host:
            host_drift[element] = host_drift.get(element, 0.0) + s.total_rate
        elif s.product_kind == "emitted_light_ion":
            light_ions[element] = light_ions.get(element, 0.0) + s.total_rate
        elif s.product_kind == "transmutation_daughter":
            daughters[element] = daughters.get(element, 0.0) + s.total_rate
    if host_drift and config.host_daughters == "error":
        raise BuildSourcesError(
            f"host-element transmutation daughters {sorted(host_drift)} are present; set "
            "host_daughters='report_composition_drift' to report them as composition drift"
        )
    stray = set(config.substitutional_fraction) - set(daughters)
    if stray:
        raise BuildSourcesError(
            "substitutional_fraction names elements that are not non-host daughters: "
            f"{sorted(stray)}"
        )
    if depletion is not None:
        overlap = {p.solute for p in depletion.products} & (
            set(daughters) | set(light_ions) | set(host_drift)
        )
        if overlap:
            raise BuildSourcesError(
                f"{sorted(overlap)} appear both as PKA daughters/ions and in the depletion input; "
                "keep one source"
            )
    mappings = [
        *config.defect_sources.values(),
        *config.species_interstitial_sources.values(),
        *config.species_substitutional_sources.values(),
    ]
    if depletion is not None:
        mappings += [p.target for p in depletion.products]
    cell_sizes = {m.n_target_atoms for m in mappings}
    if len(cell_sizes) > 1:
        raise BuildSourcesError(
            f"all mappings must share one n_target_atoms; found {sorted(cell_sizes)}"
        )

    def is_yield_entry(s) -> bool:
        return _is_yield_entry(s, host)

    yield_spectrum = _subset(spectrum, is_yield_entry) if tables else None
    terms: list[SourceTerm] = []
    defects: dict[str, Any] = {}
    for table in tables:
        routed_away = {
            b.spectrum_index
            for b in table.bins
            if b.spectrum_index is not None
            and b.spectrum_index < len(spectrum.spectra)
            and not is_yield_entry(spectrum.spectra[b.spectrum_index])
        }
        if routed_away:
            raise BuildSourcesError(
                f"{table.defect_class} yield bins index spectrum entries {sorted(routed_away)} "
                "that are not displacement or host-daughter recoils"
            )
        mapping = config.defect_sources.get(table.defect_class)
        if mapping is None:
            raise BuildSourcesError(f"no defect_sources mapping for {table.defect_class!r}")
        src = pka_weighted_source(
            yield_spectrum,
            table,
            on_uncovered=config.on_uncovered,
            spectrum_relative_sigma=config.spectrum_relative_sigma,
        )
        terms.append(
            cluster_source_term(
                src,
                state_key=mapping.state.key,
                n_target_atoms=mapping.n_target_atoms,
                reservoir=mapping.reservoir,
            )
        )
        defects[table.defect_class] = {
            "rate_per_target_atom_per_s": src.rate_per_target_atom_per_s,
            "standard_error": src.standard_error,
            "excluded_rate_fraction": src.excluded_rate_fraction,
            "extrapolated_rate_fraction": src.extrapolated_rate_fraction,
            "not_propagated": list(src.not_propagated),
        }

    merged: dict[tuple[str, str], float] = {}
    for element, rate in sorted(light_ions.items()):
        merged[(element, "interstitial")] = rate
    for element, rate in sorted(daughters.items()):
        frac = config.substitutional_fraction.get(element)
        if frac is None:
            raise BuildSourcesError(f"no substitutional_fraction for daughter {element}")
        key = (element, "interstitial")
        merged[key] = merged.get(key, 0.0) + rate * (1.0 - frac)
        merged[(element, "substitutional")] = rate * frac
    for (element, kind), rate in sorted(merged.items()):
        if rate == 0.0:
            continue
        table_map = (
            config.species_interstitial_sources
            if kind == "interstitial"
            else config.species_substitutional_sources
        )
        m = table_map.get(element)
        if m is None:
            raise BuildSourcesError(f"no species_{kind}_sources mapping for {element}")
        terms.append(
            SourceTerm(
                state_key=m.state.key,
                rate_per_s=rate * m.n_target_atoms,
                reservoir=m.reservoir,
                basis=(
                    f"{element} {kind}: {rate:.6g} atoms per target atom per s "
                    f"x {m.n_target_atoms:g} target atoms (one atom per event; "
                    f"{spectrum.provenance.source})"
                ),
            )
        )

    if depletion is not None:
        for p in depletion.products:
            terms.append(
                SourceTerm(
                    state_key=p.target.state.key,
                    rate_per_s=p.rate_per_target_atom_per_s * p.target.n_target_atoms,
                    reservoir=p.target.reservoir,
                    basis=(
                        f"{p.solute} from depletion: {p.rate_per_target_atom_per_s:.6g} per "
                        f"target atom per s x {p.target.n_target_atoms:g} target atoms; "
                        f"{depletion.provenance}"
                    ),
                )
            )

    return {
        "status": "exploratory, not validated",
        "source_terms": [t.model_dump() for t in terms],
        "host_composition_drift_per_target_atom_per_s": host_drift,
        "defect_sources": defects,
        "species_rates_per_target_atom_per_s": {
            **light_ions,
            **{k: daughters[k] + light_ions.get(k, 0.0) for k in daughters},
        },
        "n_target_atoms": next(iter(cell_sizes)) if cell_sizes else None,
        "not_counted": "recoil damage of non-host daughters and emitted light ions",
        "spectrum_identity": spectrum.scenario.neutron_spectrum_identity,
    }


def run_build_sources(
    spectrum_file: Path,
    yields_file: Path,
    config_file: Path,
    out: Path,
    depletion_file: Path | None = None,
) -> Path:
    spectrum = PKASpectrum.model_validate_json(spectrum_file.read_text())
    config = SourceBuildConfig.model_validate_json(config_file.read_text())
    depletion = (
        DepletionInput.model_validate_json(depletion_file.read_text()) if depletion_file else None
    )
    tables, identity = load_yields(yields_file)
    result = build_sources(spectrum, tables, config, depletion, yields_spectrum_identity=identity)
    inputs = {
        "spectrum": spectrum_file,
        "yields": yields_file,
        "config": config_file,
        "depletion": depletion_file,
    }
    result["inputs_sha256"] = {
        role: {"path": str(p), "sha256": sha256_file(p)} for role, p in inputs.items() if p
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(result, indent=2, sort_keys=True) + "\n")
    return out


def write_yield_tables(
    report_file: Path,
    spectrum_file: Path,
    out: Path,
    observables: list[str] | None = None,
) -> Path:
    """Write the ``{"tables": [...]}`` yields file from an integrated cascade report.

    ``report_file`` is the ``report.json`` of the integrated cascade run and ``spectrum_file``
    the displacement-spectrum file it sampled (its SHA-256 must equal the report's
    ``pka_source.sha256``). One table is written per defect-count observable of
    ``cascade_sources`` that build-sources can map (``vacancies``, ``interstitials``; both, where
    present, by default). Frenkel-pair counts are refused: they do not identify a cluster state.
    Only bins of entries routed to the yield lookup (displacement recoils and host daughters) are
    written, with their spectrum indices unchanged; the number left out is recorded. The file
    records the spectrum's ``yield_spectrum_identity``.
    """
    report = json.loads(report_file.read_text())
    pka = report.get("pka_source") or {}
    if pka.get("type") != "spectrum":
        raise BuildSourcesError("the cascade report did not sample a PKA spectrum")
    digest = sha256_file(spectrum_file)
    if pka.get("sha256") != digest:
        raise BuildSourcesError(
            f"{spectrum_file} (sha256 {digest}) is not the spectrum the cascades sampled "
            f"(sha256 {pka.get('sha256')})"
        )
    if pka.get("channel") != "reaction_products":
        raise BuildSourcesError(
            "build-sources needs yields from the reaction-labelled spectrum "
            f"(channel reaction_products); the cascades used {pka.get('channel')!r}"
        )
    doc = json.loads(spectrum_file.read_text())
    spectrum = PKASpectrum.model_validate(doc.get("spectrum", doc))
    sources = report.get("cascade_sources")
    if not isinstance(sources, dict) or "observables" not in sources:
        reason = sources.get("reason") if isinstance(sources, dict) else None
        raise BuildSourcesError(
            f"the cascade report has no cascade source yields{f': {reason}' if reason else ''}"
        )
    for key in ("material", "temperature_K", "cascade_provenance"):
        if key not in sources:
            raise BuildSourcesError(
                f"cascade_sources has no {key!r}; the report predates write-yields support"
            )
    available = sources["observables"]
    if observables is None:
        chosen = [name for name in available if name in UNIT_DEFECT_STATES]
    else:
        chosen = list(observables)
        unsupported = [name for name in chosen if name not in UNIT_DEFECT_STATES]
        if unsupported:
            raise BuildSourcesError(
                f"observables {unsupported} cannot be mapped by build-sources "
                f"(supported: {sorted(UNIT_DEFECT_STATES)})"
            )
    missing = [name for name in chosen if name not in available]
    if missing or not chosen:
        raise BuildSourcesError(
            f"observables {missing or chosen} not in the report (available: {sorted(available)})"
        )
    host = set(spectrum.scenario.composition)
    tables, dropped = [], {}
    for name in chosen:
        bins = available[name]["yield_bins"]
        if any(b.get("spectrum_index") is None for b in bins):
            raise BuildSourcesError(f"{name} yield bins are not indexed to spectrum entries")
        if any(not 0 <= b["spectrum_index"] < len(spectrum.spectra) for b in bins):
            raise BuildSourcesError(f"{name} yield bins index entries outside the spectrum")
        kept = [b for b in bins if _is_yield_entry(spectrum.spectra[b["spectrum_index"]], host)]
        if not kept:
            raise BuildSourcesError(
                f"{name} has no yield bins for displacement or host-daughter entries"
            )
        dropped[name] = len(bins) - len(kept)
        bins = kept
        tables.append(
            {
                "defect_class": name,
                "material": sources["material"],
                "temperature_K": sources["temperature_K"],
                "cascade_provenance": sources["cascade_provenance"],
                "bins": bins,
            }
        )
    result = {
        "format": YIELDS_FORMAT,
        "status": "exploratory, not validated",
        "spectrum_identity": yield_spectrum_identity(spectrum),
        "inputs_sha256": {
            "cascade_report": {"path": str(report_file), "sha256": sha256_file(report_file)},
            "cascade_spectrum": {"path": str(spectrum_file), "sha256": digest},
        },
        "execution_fingerprint": report.get("execution_fingerprint"),
        "bins_not_routed_to_yields": dropped,
        "tables": tables,
    }
    load_yield_tables(out, result)  # the written file must load
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(result, indent=2, sort_keys=True) + "\n")
    return out
