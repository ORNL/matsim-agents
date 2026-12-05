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

from __future__ import annotations

import json

import pytest

from matsim_agents.science.defects.ensemble import EnsembleEstimate
from matsim_agents.science.defects.source_terms import YieldBin, YieldTable
from matsim_agents.science.irradiation.contracts import (
    IrradiationScenario,
    PKASourceProvenance,
    PKASpectrum,
    RecoilSpecies,
    SpeciesSpectrum,
)
from matsim_agents.science.kinetics.cluster_dynamics import ClusterState
from matsim_agents.workflows.radiation.build_sources import (
    BuildSourcesError,
    SourceBuildConfig,
    build_sources,
)
from matsim_agents.workflows.radiation.source_terms import ClusterSourceSpec


def _entry(el, kind, rate, parent=None):
    return SpeciesSpectrum(
        species=RecoilSpecies(element=el),
        parent=RecoilSpecies(element=parent or el),
        reaction="r",
        product_kind=kind,
        bin_low_mev=(0.0,),
        bin_high_mev=(1.0,),
        rates=(rate,),
    )


def _spectrum(kind_ta="transmutation_daughter"):
    return PKASpectrum(
        scenario=IrradiationScenario(
            scenario_id="s",
            parent_alloy_id="a",
            composition={"W": 0.8, "Ta": 0.2},
            neutron_spectrum_identity="test",
            flux_normalization="n",
        ),
        spectra=(
            _entry("W", "displacement", 1e-9),
            _entry("Ta", kind_ta, 2e-10, parent="W"),
            _entry("Nb", "transmutation_daughter", 4e-10, parent="Zr"),
            _entry("H", "emitted_light_ion", 3e-10, parent="W"),
        ),
        rate_unit="u",
        rate_basis="per_target_atom_per_s",
        provenance=PKASourceProvenance(source="test", nuclear_data_identity="t"),
    )


def _est(mean):
    return EnsembleEstimate(
        mean=mean,
        standard_error=0.0,
        ci_low=mean,
        ci_high=mean,
        confidence=0.95,
        method="m",
        n=3,
        effective_n=3.0,
        seed=None,
    )


def _tables():
    bins = tuple(YieldBin(el, 0.0, 1.0, _est(10.0)) for el in ("W", "Ta"))
    return [YieldTable("vacancies", bins, "W-Ta", 300.0, "test cascades")]


def _spec(state, n=100.0):
    return ClusterSourceSpec(state=state, n_target_atoms=n, reservoir="irr")


def _config(**kw):
    base = dict(
        on_uncovered="error",
        host_daughters="report_composition_drift",
        spectrum_relative_sigma=0.0,
        defect_sources={
            "vacancies": _spec(
                ClusterState(n_vacancies=1, n_helium=0, n_hydrogen=0, environment="bulk")
            )
        },
        species_interstitial_sources={
            "H": _spec(ClusterState(n_vacancies=0, n_helium=0, n_hydrogen=1, environment="bulk")),
            "Nb": _spec(
                ClusterState(
                    n_vacancies=0, n_helium=0, n_hydrogen=0, environment="bulk", solutes={"Nb": 1}
                )
            ),
        },
        species_substitutional_sources={},
        substitutional_fraction={"Nb": 0.0},
    )
    base.update(kw)
    return SourceBuildConfig(**base)


def test_routing_and_rates():
    out = build_sources(_spectrum(), _tables(), _config())
    terms = {t["state_key"]: t for t in out["source_terms"]}
    # displacement W and host daughter Ta recoils both go through the yield lookup
    vac = next(t for t in out["source_terms"] if "vacancies" in t["basis"])
    assert vac["rate_per_s"] == pytest.approx((1e-9 + 2e-10) * 10.0 * 100.0)
    assert out["host_composition_drift_per_target_atom_per_s"] == {"Ta": 2e-10}
    assert out["species_rates_per_target_atom_per_s"] == {"H": 3e-10, "Nb": 4e-10}
    assert len(terms) == 3
    assert json.dumps(out)


def test_host_daughters_must_be_explicit():
    with pytest.raises(BuildSourcesError, match="host-element"):
        build_sources(_spectrum(), _tables(), _config(host_daughters="error"))


def test_unmapped_species_fails_loudly():
    cfg = _config(species_interstitial_sources={})
    with pytest.raises(BuildSourcesError, match="mapping"):
        build_sources(_spectrum(), _tables(), cfg)


def test_missing_substitutional_fraction_fails():
    with pytest.raises(BuildSourcesError, match="substitutional_fraction"):
        build_sources(_spectrum(), _tables(), _config(substitutional_fraction={}))


def test_unlabelled_spectrum_is_refused():
    spec = _spectrum()
    bad = spec.model_copy(
        update={"spectra": (spec.spectra[0].model_copy(update={"product_kind": None}),)}
    )
    with pytest.raises(BuildSourcesError, match="unlabelled"):
        build_sources(bad, _tables(), _config())


def test_uncovered_yield_is_an_error_by_default():
    tables = [YieldTable("vacancies", (YieldBin("W", 0.0, 1.0, _est(10.0)),), "m", 300.0, "c")]
    with pytest.raises(Exception, match="no yield covers"):
        build_sources(_spectrum(), tables, _config())
    out = build_sources(_spectrum(), tables, _config(on_uncovered="exclude"))
    # Ta recoils (2e-10 of the 1.2e-9 yield-lookup rate) have no yield bin and are excluded
    assert out["defect_sources"]["vacancies"]["excluded_rate_fraction"] == pytest.approx(1 / 6)


def test_rate_basis_is_checked_without_tables():
    bad = _spectrum().model_copy(update={"rate_basis": "unspecified"})
    with pytest.raises(BuildSourcesError, match="rate_basis"):
        build_sources(bad, [], _config(defect_sources={}))


def test_no_tables_means_no_yield_entries_required():
    out = build_sources(_spectrum(), [], _config(defect_sources={}))
    assert out["host_composition_drift_per_target_atom_per_s"] == {"Ta": 2e-10}


def test_mixed_kinds_split_only_the_daughter_part():
    spec = _spectrum()
    extra = _entry("H", "transmutation_daughter", 1e-10, parent="W")
    spec = spec.model_copy(update={"spectra": (*spec.spectra, extra)})
    sub = _spec(ClusterState(n_vacancies=1, n_helium=0, n_hydrogen=1, environment="bulk"))
    cfg = _config(
        species_substitutional_sources={"H": sub},
        substitutional_fraction={"Nb": 0.0, "H": 0.5},
    )
    out = build_sources(spec, _tables(), cfg)
    rates = sorted(t["rate_per_s"] for t in out["source_terms"] if t["basis"].startswith("H "))
    # light ion (3e-10) all interstitial + daughter 1e-10 split 0.5/0.5, times 100 atoms
    assert rates == pytest.approx(sorted([(3e-10 + 0.5e-10) * 100, 0.5e-10 * 100]))


def test_depletion_overlap_is_refused():
    from matsim_agents.workflows.radiation.build_sources import DepletionInput, DepletionProduct

    nb = ClusterState(
        n_vacancies=0, n_helium=0, n_hydrogen=0, environment="bulk", solutes={"Nb": 1}
    )
    dep = DepletionInput(
        provenance="d",
        products=(
            DepletionProduct(solute="Nb", rate_per_target_atom_per_s=1e-10, target=_spec(nb)),
        ),
    )
    with pytest.raises(BuildSourcesError, match="keep one source"):
        build_sources(_spectrum(), _tables(), _config(), dep)


def test_one_cell_size_only():
    cfg = _config(
        species_interstitial_sources={
            "H": _spec(
                ClusterState(n_vacancies=0, n_helium=0, n_hydrogen=1, environment="bulk"), 50.0
            ),
            "Nb": _spec(
                ClusterState(
                    n_vacancies=0, n_helium=0, n_hydrogen=0, environment="bulk", solutes={"Nb": 1}
                )
            ),
        }
    )
    with pytest.raises(BuildSourcesError, match="n_target_atoms"):
        build_sources(_spectrum(), _tables(), cfg)
    assert build_sources(_spectrum(), _tables(), _config())["n_target_atoms"] == 100.0


def test_stray_substitutional_fraction_is_rejected():
    with pytest.raises(BuildSourcesError, match="not non-host daughters"):
        build_sources(
            _spectrum(), _tables(), _config(substitutional_fraction={"Nb": 0.0, "Zz": 0.5})
        )
