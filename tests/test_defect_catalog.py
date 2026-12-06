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

"""Defect catalog: geometry, manifest, energetics and CLI (no GPU, no MLIP)."""

import json

import numpy as np
import pytest
import yaml
from ase.io import read
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.science.defects.catalog import (
    CatalogSpec,
    build_catalog,
    enumerate_vacancy_clusters,
)
from matsim_agents.workflows.defect_catalog import (
    CatalogConfig,
    binding_energies,
    formation_energy_eV,
    generate_catalog,
    plan_catalog,
    read_manifest,
)

FAMILIES = dict(
    vacancy_clusters={"max_size": 3},
    voids={"sizes": [9]},
    sia_dumbbells={},
    sia_sites={},
    sia_clusters={"sizes": [2, 3], "shells": [2]},
    vi_pairs={"anchor_shells": [1, 2]},
    solute_vacancy={"shells": [1]},
    solute_sia={"orientations": ["110"]},
    solute_pairs={"shells": [1]},
    gas={"max_vacancies": 2, "counts": [1]},
)
SPEC = dict(
    host="Fe",
    lattice_parameter_A=2.87,
    supercell=4,
    solutes=["Cr"],
    transmutation=["Ni"],
    **FAMILIES,
)


@pytest.fixture(scope="module")
def build():
    return build_catalog(CatalogSpec(**SPEC))


def test_families_and_atom_counts(build):
    n = len(build.parent)
    families = build.counts()
    for family in (
        "vacancy",
        "vacancy_cluster",
        "void",
        "sia_dumbbell",
        "sia_site",
        "sia_cluster",
        "vi_pair",
        "transmutation_sub",
        "solute_vacancy",
        "solute_sia",
        "solute_pair",
        "gas_interstitial",
        "gas_vacancy_complex",
    ):
        assert families.get(family), family
    by_label = {e.label: (a, e) for a, e in build.entries}
    assert len(by_label["V1"][0]) == n - 1
    assert len(by_label["void9"][0]) == n - 9
    assert len(by_label["I_110"][0]) == n + 1
    assert len(by_label["I2_111_2nn"][0]) == n + 2
    assert len(by_label["Cr_sub"][0]) == n
    assert by_label["Cr-V_1nn"][1].composition == {"Cr": 1, "Fe": n - 2}


def test_atom_ids_unique_and_ids_stable(build):
    n = len(build.parent)
    for atoms, entry in build.entries:
        ids = atoms.get_array("atom_id")
        assert len(set(ids.tolist())) == len(atoms), entry.label
    vacancy = next(a for a, e in build.entries if e.label == "V1")
    kept = set(vacancy.get_array("atom_id").tolist())
    assert kept < set(range(n)) and len(kept) == n - 1


def test_no_unphysical_overlaps(build):
    for atoms, entry in build.entries:
        d = atoms.get_all_distances(mic=True)
        np.fill_diagonal(d, 9.9)
        assert d.min() > 0.7, (entry.label, d.min())


def test_vacancy_cluster_dedupe_and_sizes(build):
    from matsim_agents.science.defects.catalog import _Lattice

    lat = _Lattice(build.parent, 2.87)
    levels = enumerate_vacancy_clusters(lat, 3, 2, 50)
    assert [len(s) for s in levels[2]] == [2, 2]  # 1nn and 2nn pairs
    assert all(len(set(s)) == 3 for s in levels[3])


def test_entry_ids_unique_and_neb_type(build):
    ids = [e.entry_id for _, e in build.entries]
    assert len(ids) == len(set(ids))
    assert {e.neb_defect_type for _, e in build.entries} <= {
        "vacancy",
        "interstitial",
        "frenkel_pair",
    }


def test_spec_rejects_unknown_and_missing_solutes():
    with pytest.raises(ValueError):
        CatalogSpec(host="Fe", lattice_parameter_A=2.87, solute_pairs={})
    with pytest.raises(ValueError):
        CatalogSpec(host="Fe", lattice_parameter_A=2.87, bogus=1)


def test_generate_writes_manifest_and_structures(tmp_path):
    cfg = CatalogConfig(catalog=CatalogSpec(**SPEC))
    plan = plan_catalog(cfg)
    manifest_path = generate_catalog(cfg, tmp_path)
    manifest = read_manifest(manifest_path)
    assert manifest["status"] == "exploratory"
    assert manifest["counts"] == plan["counts"]
    assert len(manifest["entries"]) == plan["n_entries"]
    entry = manifest["entries"][0]
    atoms = read(tmp_path / entry["path"])
    assert len(atoms) == entry["n_atoms"]
    assert "atom_id" in atoms.arrays


def test_formation_energy_needs_potentials():
    args = (-100.0, {"Fe": 9}, -101.0, {"Fe": 10})
    assert formation_energy_eV(*args, {"Fe": -10.1}) == pytest.approx(-100 + 101 - 10.1)
    assert formation_energy_eV(-100.0, {"Fe": 10, "He": 1}, -101.0, {"Fe": 10}, {"Fe": -10}) is None


def test_binding_energy_pairs_with_lowest_reference():
    parent = {"Fe": 4}
    entries = [
        {"entry_id": "v_a", "ref_keys": ["V"], "components": [], "composition": {"Fe": 3}},
        {"entry_id": "v_b", "ref_keys": ["V"], "components": [], "composition": {"Fe": 3}},
        {"entry_id": "v2", "ref_keys": [], "components": ["V", "V"], "composition": {"Fe": 2}},
        {
            "entry_id": "bad",
            "ref_keys": [],
            "components": ["V", "He_int"],
            "composition": {"Fe": 3},
        },
    ]
    from matsim_agents.workflows.defect_catalog import _with_delta

    _with_delta(entries, parent)
    energies = {"v_a": -39.0, "v_b": -38.0, "v2": -27.0}
    out = binding_energies(entries, energies, parent_energy_eV=-50.0)
    # 2*(-39 + 50) - (-27 + 50) = 22 - 23 = -1 eV (unbound)
    assert out["v2"]["binding_energy_eV"] == pytest.approx(-1.0)
    assert out["v2"]["references"] == ["v_a", "v_a"]
    assert "bad" not in out


def test_cli_plan_and_generate(tmp_path):
    config = tmp_path / "cat.yaml"
    config.write_text(yaml.safe_dump({"catalog": SPEC}))
    runner = CliRunner()
    plan = runner.invoke(app, ["defects", "catalog", "plan", str(config)])
    assert plan.exit_code == 0, plan.output
    assert "vacancy_cluster" in plan.output
    out = tmp_path / "out"
    gen = runner.invoke(app, ["defects", "catalog", "generate", str(config), "--out", str(out)])
    assert gen.exit_code == 0, gen.output
    assert json.loads((out / "manifest.json").read_text())["schema"].endswith("/1")
    relax = runner.invoke(
        app, ["defects", "catalog", "generate", str(config), "--out", str(out), "--relax"]
    )
    assert relax.exit_code != 0 and "relax" in relax.output


def test_relax_catalog_with_stand_in_calculator(tmp_path, monkeypatch):
    """EMT stands in for the MLIP: checks bookkeeping, not physics."""
    from pathlib import Path
    from types import SimpleNamespace

    from ase.calculators.emt import EMT
    from ase.io import write

    import matsim_agents.backends.mlip.relaxation as relaxation
    from matsim_agents.workflows import defect_catalog

    def fake_relax(args, calculators=None):
        atoms = read(args.structure_path)
        atoms.calc = EMT()
        energy = float(atoms.get_potential_energy())
        target = Path(args.output_dir) / "relaxed.extxyz"
        target.parent.mkdir(parents=True, exist_ok=True)
        write(target, atoms)
        return SimpleNamespace(
            final_energy_eV=energy,
            final_max_force_eV_per_A=0.0,
            converged=True,
            optimized_structure_path=str(target),
        )

    out = tmp_path / "rel"
    spec = dict(host="Cu", lattice_parameter_A=2.9, supercell=3, vacancy_clusters={"max_size": 2})
    cfg = CatalogConfig(
        catalog=CatalogSpec(**spec), relax={"mlip": {"backend": "stand-in"}, "max_steps": 5}
    )
    monkeypatch.setattr(relaxation, "relax_with_mlip", fake_relax)
    monkeypatch.setattr(relaxation, "RelaxStructureInput", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(relaxation, "CalculatorCache", lambda: None)
    monkeypatch.setattr(defect_catalog, "_model_identifier", lambda mlip: "stand-in")
    generate_catalog(cfg, out)
    manifest = read_manifest(defect_catalog.relax_catalog(cfg, out))
    results = manifest["results"]
    assert manifest["relax"]["cell"] == "fixed"
    assert all(r["converged"] for r in results.values())
    v1 = next(e for e in manifest["entries"] if e["label"] == "V1")
    assert results[v1["entry_id"]]["formation_energy_eV"] is not None
    v2 = next(e for e in manifest["entries"] if e["label"] == "V2_1nn")
    assert "binding_energy_eV" in results[v2["entry_id"]]


def _bcc_spec(**kw):
    return CatalogSpec(host="Fe", lattice_parameter_A=2.87, supercell=4, **kw)


def test_sia_bundles_3_and_4_via_fallback_shell():
    build = build_catalog(_bcc_spec(sia_clusters={"sizes": [3, 4], "shells": [1]}))
    entries = [e for _, e in build.entries if e.family == "sia_cluster"]
    assert {e.parameters["n_sia"] for e in entries} == {3, 4}
    assert all(e.parameters["rule"] == "mutual_within_fallback_shell" for e in entries)
    assert {e.parameters["fallback_shell"] for e in entries if e.parameters["n_sia"] == 3} == {2}
    assert {e.parameters["fallback_shell"] for e in entries if e.parameters["n_sia"] == 4} == {3}
    assert all(e.n_atoms == 128 + e.parameters["n_sia"] for e in entries)
    ids = [e.entry_id for e in entries]
    assert len(set(ids)) == len(ids)
    off = build_catalog(
        _bcc_spec(sia_clusters={"sizes": [3, 4], "shells": [1], "fallback_shell": None})
    )
    assert not [e for _, e in off.entries if e.family == "sia_cluster"]
    assert len(off.skipped) == 2


def test_existing_sia_entry_ids_unchanged_by_rule_metadata():
    base = build_catalog(_bcc_spec(sia_clusters={"sizes": [2, 3], "shells": [2]}))
    greedy = [
        e for _, e in base.entries if e.parameters.get("rule") == "greedy_mutual_within_shell"
    ]
    assert {e.label for e in greedy} == {"I2_111_2nn", "I3_111_2nn"}


def _emt_relax_patch(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from ase.calculators.lj import LennardJones
    from ase.io import write

    import matsim_agents.backends.mlip.relaxation as relaxation
    from matsim_agents.workflows import defect_catalog

    def fake_relax(args, calculators=None):
        atoms = read(args.structure_path)
        atoms.calc = LennardJones(epsilon=0.01, sigma=2.0, rc=6.0)
        shift = {"He": -0.1, "H": -3.0, "Ag": -2.0}
        energy = float(atoms.get_potential_energy()) + sum(
            shift.get(sym, -1.0) for sym in atoms.get_chemical_symbols()
        )
        target = Path(args.output_dir) / "relaxed.extxyz"
        target.parent.mkdir(parents=True, exist_ok=True)
        write(target, atoms)
        return SimpleNamespace(
            final_energy_eV=energy,
            final_max_force_eV_per_A=0.0,
            converged=True,
            optimized_structure_path=str(target),
        )

    monkeypatch.setattr(relaxation, "relax_with_mlip", fake_relax)
    monkeypatch.setattr(relaxation, "RelaxStructureInput", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(relaxation, "CalculatorCache", lambda: None)
    monkeypatch.setattr(defect_catalog, "_model_identifier", lambda mlip: "stand-in")
    return defect_catalog


def test_auto_references_with_provenance_and_manual_override(tmp_path, monkeypatch):
    dc = _emt_relax_patch(monkeypatch)
    spec = dict(
        host="Cu",
        lattice_parameter_A=3.6,
        supercell=3,
        solutes=["Ag", "Au"],
        solute_vacancy={"shells": [1]},
        gas={"species": ["He", "H"], "max_vacancies": 1, "counts": [1]},
    )
    relax = {
        "mlip": {"backend": "stand-in"},
        "max_steps": 5,
        "references": "auto",
        "gas_references": {"H": "molecule"},
        "chemical_potentials_eV": {"Au": -1.0},
    }
    cfg = CatalogConfig(catalog=CatalogSpec(**spec), relax=relax)
    out = tmp_path / "o"
    generate_catalog(cfg, out)
    manifest = read_manifest(dc.relax_catalog(cfg, out))
    prov = manifest["relax"]["chemical_potential_provenance"]
    mu = manifest["relax"]["chemical_potentials_eV"]
    assert prov["Au"]["source"] == "manual_override" and mu["Au"] == -1.0
    assert prov["Ag"]["source"] == "elemental_reference" and prov["Ag"]["cell_relaxed"]
    assert prov["Ag"]["calculator"] == "stand-in" and "Ag" in mu
    assert prov["H"]["gas_reference"] == "molecule" and prov["H"]["n_atoms"] == 2
    assert prov["He"]["source"] == "unresolved" and "gas_references" in prov["He"]["reason"]
    assert "He" not in mu
    for e in manifest["entries"]:
        f = manifest["results"][e["entry_id"]]["formation_energy_eV"]
        if set(e["composition"]) == {"Cu"} or set(e["composition"]) <= {"Cu", "Ag", "Au", "H"}:
            assert f is not None
        if "He" in e["composition"]:
            assert f is None


def test_parent_has_atom_ids(tmp_path):
    spec = dict(host="Cu", lattice_parameter_A=2.9, supercell=3)
    generate_catalog(CatalogConfig(catalog=CatalogSpec(**spec)), tmp_path)
    parent = read(tmp_path / "parent.extxyz")
    assert parent.get_array("atom_id").tolist() == list(range(len(parent)))


def test_loader_expands_the_relax_mlip_block(tmp_path, monkeypatch):
    from matsim_agents.workflows.defect_catalog import load_catalog_config

    monkeypatch.setenv("CATALOG_TEST_LOGDIR", str(tmp_path / "weights"))
    path = tmp_path / "cat.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "catalog": {"host": "Cu", "lattice_parameter_A": 2.9, "supercell": 3},
                "relax": {
                    "mlip": {
                        "backend": "hydragnn",
                        "logdir": "${CATALOG_TEST_LOGDIR}",
                        "hydragnn_root": "src-tree",
                    }
                },
            }
        )
    )
    mlip = load_catalog_config(path).relax.mlip
    assert mlip["logdir"] == str(tmp_path / "weights")
    assert mlip["hydragnn_root"] == str(tmp_path / "src-tree")


def test_relax_catalog_with_a_relative_output_directory(tmp_path, monkeypatch):
    """The backend reports absolute paths; a relative --out must still give relative ones."""
    import os
    from types import SimpleNamespace

    import matsim_agents.backends.mlip.relaxation as relaxation
    from matsim_agents.workflows import defect_catalog

    def fake_relax(args, calculators=None):
        target = os.path.join(os.path.abspath(args.output_dir), "relaxed.extxyz")
        return SimpleNamespace(
            final_energy_eV=-1.0,
            final_max_force_eV_per_A=0.0,
            converged=True,
            optimized_structure_path=target,
        )

    monkeypatch.chdir(tmp_path)
    spec = dict(host="Cu", lattice_parameter_A=2.9, supercell=3)
    cfg = CatalogConfig(catalog=CatalogSpec(**spec), relax={"mlip": {"backend": "stand-in"}})
    monkeypatch.setattr(relaxation, "relax_with_mlip", fake_relax)
    monkeypatch.setattr(relaxation, "RelaxStructureInput", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(relaxation, "CalculatorCache", lambda: None)
    monkeypatch.setattr(defect_catalog, "_model_identifier", lambda mlip: "stand-in")
    generate_catalog(cfg, "catalog_out")
    manifest = read_manifest(defect_catalog.relax_catalog(cfg, "catalog_out"))
    assert all(r["relaxed_path"].startswith("relaxed/") for r in manifest["results"].values())
