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

import numpy as np
import pytest
from ase.calculators.lj import LennardJones

from matsim_agents.science.cascade.damage_functions import (
    arc_dpa_displacements,
    arc_dpa_efficiency,
    nrt_displacements,
)
from matsim_agents.science.irradiation.contracts import (
    IrradiationScenario,
    PKASourceProvenance,
    PKASpectrum,
    RecoilSpecies,
    SpeciesSpectrum,
)
from matsim_agents.workflows.radiation import cascade_study
from matsim_agents.workflows.radiation.cascade_study import (
    build_cell,
    choose_pka,
    displacement_probability,
    plan_threshold,
    shell_mask,
    threshold_estimates,
)


def test_nrt_regimes():
    assert nrt_displacements(30.0, 40.0) == 0.0
    assert nrt_displacements(60.0, 40.0) == 1.0
    assert nrt_displacements(1000.0, 40.0) == pytest.approx(0.8 * 1000.0 / 80.0)
    with pytest.raises(ValueError):
        nrt_displacements(10.0, 0.0)


def test_arc_dpa_is_continuous_at_the_knee_and_reduces_above_it():
    ed, b, c = 40.0, -0.568, 0.286
    knee = 2 * ed / 0.8
    assert arc_dpa_efficiency(knee, ed, b, c) == pytest.approx(1.0)
    assert arc_dpa_efficiency(1e5, ed, b, c) < 0.5
    assert arc_dpa_displacements(1e5, ed, b, c) < nrt_displacements(1e5, ed)


def test_build_cell_alloy_counts_are_exact_and_seeded():
    a = build_cell("Fe", 2.87, 3, {"Fe": 30, "Cr": 24}, seed=4)
    b = build_cell("Fe", 2.87, 3, {"Fe": 30, "Cr": 24}, seed=4)
    assert a.get_chemical_symbols().count("Cr") == 24
    assert a.get_chemical_symbols() == b.get_chemical_symbols()
    with pytest.raises(ValueError, match="sum"):
        build_cell("Fe", 2.87, 3, {"Fe": 10}, seed=1)


def test_shell_and_pka_selection():
    atoms = build_cell("Fe", 2.87, 6, None, 0)
    mask = shell_mask(atoms)
    assert 0.1 < mask.mean() < 0.5
    pka = choose_pka(atoms, "Fe", np.random.default_rng(0))
    frac = atoms.get_scaled_positions(wrap=True)[pka]
    assert np.all(np.abs(frac - 0.5) < 0.2)
    assert not mask[pka]


@pytest.mark.parametrize(
    "species,reaction,kind,offset",
    [("Ni", "(n,p)", "transmutation_daughter", None), ("He", "(n,a)", "emitted_light_ion", 1.5)],
)
def test_product_cascade_uses_parent_site_and_retains_pristine_reference(
    tmp_path, monkeypatch, species, reaction, kind, offset
):
    parent = RecoilSpecies(element="Cu", mass_number=63)
    spectrum = PKASpectrum(
        scenario=IrradiationScenario(
            scenario_id="synthetic",
            parent_alloy_id="synthetic",
            composition={"Cu": 1.0},
            neutron_spectrum_identity="synthetic",
            flux_normalization="synthetic",
        ),
        spectra=(
            SpeciesSpectrum(
                species=RecoilSpecies(element=species, mass_number=4 if species == "He" else 63),
                parent=parent,
                reaction=reaction,
                product_kind=kind,
                bin_low_mev=(1e-8,),
                bin_high_mev=(2e-8,),
                rates=(1.0,),
            ),
        ),
        rate_unit="synthetic",
        provenance=PKASourceProvenance(source="synthetic", nuclear_data_identity="synthetic"),
    )
    task = cascade_study.plan_cascades("test", "Cu", 3.6, [3], None, 1, "none", base_seed=1)[0]
    task.update(
        spectrum_sha256="synthetic",
        spectrum_channel="reaction_products",
        phase_durations_fs=[0.001, 0.001, 0.001],
        retain_defect_structures=True,
    )
    if offset is not None:
        task["emission_offset_A"] = offset
    monkeypatch.setattr(cascade_study, "relax_positions", lambda atoms: 0.0)
    result = cascade_study.run_task(
        task, {"none": LennardJones(sigma=2.2, epsilon=0.1)}, tmp_path, spectrum=spectrum
    )
    from ase.io.jsonio import decode

    reference = decode((tmp_path / result["defect_structures"]["reference"]["path"]).read_text())
    final = decode((tmp_path / result["defect_structures"]["final"]["path"]).read_text())
    assert len(reference) == 108
    assert len(final) == 108 + (kind == "emitted_light_ion")
    assert result["product_kind"] == kind
    assert result["reaction"] == reaction
    assert final[result["pka_index"]].symbol == species
    assert reference[result["parent_site_index"]].symbol == "Cu"


def test_high_energy_product_uses_configured_step_floor(tmp_path, monkeypatch):
    parent = RecoilSpecies(element="Cu", mass_number=63)
    spectrum = PKASpectrum(
        scenario=IrradiationScenario(
            scenario_id="synthetic",
            parent_alloy_id="synthetic",
            composition={"Cu": 1.0},
            neutron_spectrum_identity="synthetic",
            flux_normalization="synthetic",
        ),
        spectra=(
            SpeciesSpectrum(
                species=RecoilSpecies(element="He", mass_number=4),
                parent=parent,
                reaction="(n,a)",
                product_kind="emitted_light_ion",
                bin_low_mev=(11.2,),
                bin_high_mev=(11.4,),
                rates=(1.0,),
            ),
        ),
        rate_unit="synthetic",
        provenance=PKASourceProvenance(source="synthetic", nuclear_data_identity="synthetic"),
    )
    task = cascade_study.plan_cascades("test", "Cu", 3.6, [3], None, 1, "none", base_seed=1)[0]
    task.update(
        spectrum_sha256="synthetic",
        spectrum_channel="reaction_products",
        phase_durations_fs=[0.0001, 0.0001, 0.0001],
        emission_offset_A=1.5,
    )
    monkeypatch.setattr(cascade_study, "relax_positions", lambda atoms: 0.0)
    calculator = {"none": LennardJones(sigma=2.2, epsilon=0.1)}
    original = tmp_path / "default"
    original.mkdir()
    assert not cascade_study.run_task(task, calculator, original, spectrum=spectrum)[
        "numerically_stable"
    ]
    control = {"max_displacement_A": 0.02, "dt_min_fs": 1e-6, "dt_max_fs": 0.1, "max_steps": 100}
    task["step_controls"] = {name: control for name in ("ballistic", "thermal_spike", "cooling")}
    tuned = tmp_path / "tuned"
    tuned.mkdir()
    result = cascade_study.run_task(task, calculator, tuned, spectrum=spectrum)
    assert result["numerically_stable"]
    assert result["dt_min_used_fs"] < 1e-3


def test_plan_threshold_is_complete_and_has_distinct_seeds():
    tasks = plan_threshold("Fe", 2.87, [20.0, 30.0], ["100", "111"], 3, "zbl", base_seed=1)
    assert len(tasks) == 12
    assert len({t["seed"] for t in tasks}) == 12
    assert [t["id"] for t in tasks] == list(range(12))


def _rec(e, fp):
    return {"energy_eV": e, "n_frenkel_pairs": fp}


def test_threshold_estimates_flags_the_grid_limits():
    recs = [_rec(10.0, 0)] * 3 + [_rec(20.0, 1), _rec(20.0, 0), _rec(20.0, 1)] + [_rec(30.0, 2)] * 3
    prob = displacement_probability(recs)
    assert prob[20.0] == (pytest.approx(2 / 3), 3)
    est = threshold_estimates(prob)
    assert est["energy_at_p_half_eV"] == 20.0
    assert est["grid_starts_below_all_thresholds"] and est["grid_ends_above_all_thresholds"]
    assert est["monotonic"]
    assert est["mean_threshold_eV"] == pytest.approx(10.0 + 25.0 / 3.0)

    open_grid = threshold_estimates(displacement_probability([_rec(10.0, 1), _rec(20.0, 1)]))
    assert not open_grid["grid_starts_below_all_thresholds"]
