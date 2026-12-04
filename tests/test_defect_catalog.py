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
