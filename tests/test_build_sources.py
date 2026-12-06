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
    yield_spectrum_identity,
)
from matsim_agents.workflows.radiation.build_sources import build_sources as _build_sources
from matsim_agents.workflows.radiation.source_terms import ClusterSourceSpec


def build_sources(spectrum, tables, config, depletion=None):
    """build_sources with tables recorded against this spectrum (identity checked separately)."""
    identity = yield_spectrum_identity(spectrum) if tables else None
    return _build_sources(spectrum, tables, config, depletion, yields_spectrum_identity=identity)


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


def _nb_interstitial():
    return ClusterState(
        n_vacancies=0,
        n_interstitials=1,
        n_helium=0,
        n_hydrogen=0,
        environment="bulk",
        solutes={"Nb": 1},
    )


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
            "Nb": _spec(_nb_interstitial()),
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
    sub = _spec(ClusterState(n_vacancies=0, n_helium=0, n_hydrogen=1, environment="lattice"))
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
            "Nb": _spec(_nb_interstitial()),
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


def _re_depletion(state):
    from matsim_agents.workflows.radiation.build_sources import DepletionInput, DepletionProduct

    return DepletionInput(
        provenance="d",
        products=(
            DepletionProduct(solute="Re", rate_per_target_atom_per_s=1e-10, target=_spec(state)),
        ),
    )


def test_mapping_inventories_are_checked():
    nb_substitutional = ClusterState(
        n_vacancies=0, n_helium=0, n_hydrogen=0, environment="bulk", solutes={"Nb": 1}
    )
    with pytest.raises(ValueError, match="incompatible state inventory"):
        _config(species_interstitial_sources={"Nb": _spec(nb_substitutional)})
    divacancy = ClusterState(n_vacancies=2, n_helium=0, n_hydrogen=0, environment="bulk")
    with pytest.raises(ValueError, match="unit defect state"):
        _config(defect_sources={"vacancies": _spec(divacancy)})
    with pytest.raises(ValueError, match="no unit defect state"):
        _config(defect_sources={"clusters": _spec(divacancy)})
    with pytest.raises(ValueError, match="Frenkel"):
        _config(defect_sources={"frenkel_pairs": _spec(divacancy)})
    h = ClusterState(n_vacancies=0, n_helium=0, n_hydrogen=1, environment="bulk")
    with pytest.raises(ValueError, match="distinct cluster states"):
        _config(species_substitutional_sources={"H": _spec(h)})


def test_depletion_target_must_hold_its_solute():
    re_sub = ClusterState(
        n_vacancies=0, n_helium=0, n_hydrogen=0, environment="bulk", solutes={"Re": 1}
    )
    out = build_sources(_spectrum(), _tables(), _config(), _re_depletion(re_sub))
    assert any(t["basis"].startswith("Re from depletion") for t in out["source_terms"])
    with pytest.raises(ValueError, match="exactly one Re atom"):
        _re_depletion(ClusterState(n_vacancies=1, n_helium=0, n_hydrogen=0, environment="bulk"))
    with pytest.raises(ValueError, match="exactly one Re atom"):
        _re_depletion(
            ClusterState(
                n_vacancies=1, n_helium=0, n_hydrogen=0, environment="bulk", solutes={"Re": 1}
            )
        )


def test_depletion_overlap_includes_host_daughters():
    from matsim_agents.workflows.radiation.build_sources import DepletionInput, DepletionProduct

    ta = ClusterState(
        n_vacancies=0, n_helium=0, n_hydrogen=0, environment="bulk", solutes={"Ta": 1}
    )
    dep = DepletionInput(
        provenance="d",
        products=(
            DepletionProduct(solute="Ta", rate_per_target_atom_per_s=1e-10, target=_spec(ta)),
        ),
    )
    with pytest.raises(BuildSourcesError, match="keep one source"):
        build_sources(_spectrum(), _tables(), _config(), dep)


def test_zero_rate_yield_subset_is_refused():
    spec = _spectrum()
    zero = spec.spectra[0].model_copy(update={"rates": (0.0,)})
    ta_zero = spec.spectra[1].model_copy(update={"rates": (0.0,)})
    bad = spec.model_copy(update={"spectra": (zero, ta_zero, *spec.spectra[2:])})
    with pytest.raises(BuildSourcesError, match="no spectrum rate"):
        build_sources(bad, _tables(), _config())


def test_indexed_yield_bins_keep_spectrum_positions():
    # Light ion first: compacting the subset would shift W and Ta to indices 0 and 1.
    spec = _spectrum()
    w, ta, nb, h = spec.spectra
    spec = spec.model_copy(update={"spectra": (h, w, ta, nb)})
    bins = (
        YieldBin("W", 0.0, 1.0, _est(10.0), spectrum_index=1),
        YieldBin("Ta", 0.0, 1.0, _est(5.0), spectrum_index=2),
    )
    tables = [YieldTable("vacancies", bins, "W-Ta", 300.0, "test cascades")]
    out = build_sources(spec, tables, _config())
    vac = next(t for t in out["source_terms"] if "vacancies" in t["basis"])
    assert vac["rate_per_s"] == pytest.approx((1e-9 * 10.0 + 2e-10 * 5.0) * 100.0)
    bad = [YieldTable("vacancies", (*bins, YieldBin("H", 0.0, 1.0, _est(1.0), 0)), "m", 300.0, "c")]
    with pytest.raises(BuildSourcesError, match="not displacement or host-daughter"):
        build_sources(spec, bad, _config())


def test_input_hashes_are_keyed_by_role(tmp_path):
    from matsim_agents.workflows.radiation.build_sources import run_build_sources

    dirs = [tmp_path / d for d in ("a", "b", "c")]
    for d in dirs:
        d.mkdir()
    spectrum_file = dirs[0] / "input.json"
    spectrum_file.write_text(_spectrum().model_dump_json())
    yields_file = dirs[1] / "input.json"
    t = _tables()[0]
    yields_file.write_text(
        json.dumps(
            {
                "spectrum_identity": yield_spectrum_identity(_spectrum()),
                "tables": [
                    {
                        "defect_class": t.defect_class,
                        "material": t.material,
                        "temperature_K": t.temperature_K,
                        "cascade_provenance": t.cascade_provenance,
                        "bins": [
                            {
                                "element": b.element,
                                "low_mev": b.low_mev,
                                "high_mev": b.high_mev,
                                "estimate": b.estimate.__dict__,
                            }
                            for b in t.bins
                        ],
                    }
                ],
            }
        )
    )
    config_file = dirs[2] / "input.json"
    config_file.write_text(_config().model_dump_json())
    out = run_build_sources(spectrum_file, yields_file, config_file, tmp_path / "out.json")
    hashes = json.loads(out.read_text())["inputs_sha256"]
    assert set(hashes) == {"spectrum", "yields", "config"}
    assert len({h["sha256"] for h in hashes.values()}) == 3


def test_yields_must_record_the_spectrum_they_were_computed_on():
    with pytest.raises(BuildSourcesError, match="no spectrum_identity"):
        _build_sources(_spectrum(), _tables(), _config())
    spec = _spectrum()
    w, ta, nb, h = spec.spectra
    reordered = spec.model_copy(update={"spectra": (ta, w, nb, h)})
    with pytest.raises(BuildSourcesError, match="computed on spectrum"):
        _build_sources(
            reordered,
            _tables(),
            _config(),
            yields_spectrum_identity=yield_spectrum_identity(spec),
        )


def test_identity_ignores_only_the_rates_of_non_yield_entries():
    spec = _spectrum()
    w, ta, nb, h = spec.spectra
    zeroed = spec.model_copy(
        update={
            "spectra": (
                w,
                ta,
                nb.model_copy(update={"rates": (0.0,)}),
                h.model_copy(update={"rates": (0.0,)}),
            )
        }
    )
    assert yield_spectrum_identity(zeroed) == yield_spectrum_identity(spec)
    changed = spec.model_copy(
        update={"spectra": (w.model_copy(update={"rates": (2e-9,)}), ta, nb, h)}
    )
    assert yield_spectrum_identity(changed) != yield_spectrum_identity(spec)
    renamed = spec.model_copy(
        update={"scenario": spec.scenario.model_copy(update={"neutron_spectrum_identity": "x"})}
    )
    assert yield_spectrum_identity(renamed) != yield_spectrum_identity(spec)
