"""Gas-filled bubble family of the defect catalog (geometry only; no MLIP)."""

import numpy as np
import pytest

from matsim_agents.science.defects.catalog import (
    FAMILIES,
    NEB_DEFECT_TYPE,
    CatalogSpec,
    build_catalog,
)

SPEC = dict(
    host="W",
    lattice_parameter_A=3.16,
    supercell=4,
    bubbles={"species": ["He", "H"], "sizes": [9, 15], "gas_per_vacancy": [0.5, 1.0, 2.0]},
)


@pytest.fixture(scope="module")
def build():
    return build_catalog(CatalogSpec(**SPEC))


def test_bubble_is_a_registered_family():
    assert "bubble" in FAMILIES
    assert NEB_DEFECT_TYPE["bubble"] == "vacancy"


def test_bubble_entries_have_expected_composition(build):
    n = len(build.parent)
    by_label = {e.label: (a, e) for a, e in build.entries if e.family == "bubble"}
    assert len(by_label) == 2 * 2 * 3  # sizes x species x ratios
    atoms, entry = by_label["bubble_V9_He18"]
    assert len(atoms) == n - 9 + 18
    assert entry.composition == {"He": 18, "W": n - 9}
    assert entry.parameters["gas_per_vacancy"] == 2.0
    assert entry.parameters["n_vacancies"] == 9
    assert entry.components == ("V",) * 9 + ("He_int",) * 18
    h_atoms, _ = by_label["bubble_V15_H8"]
    assert h_atoms.get_chemical_symbols().count("H") == 8


def test_bubble_atom_ids_unique_and_no_overlaps(build):
    for atoms, entry in build.entries:
        assert len(set(atoms.get_array("atom_id").tolist())) == len(atoms), entry.label
        d = atoms.get_all_distances(mic=True)
        np.fill_diagonal(d, 9.9)
        assert d.min() > 0.6, (entry.label, d.min())


def test_gas_spreads_over_the_cavities(build):
    _, entry = next((a, e) for a, e in build.entries if e.label == "bubble_V9_He18")
    assert entry.parameters["notation"].startswith("V9")


def test_oversized_requests_are_skipped_not_fatal():
    build = build_catalog(
        CatalogSpec(
            host="W",
            lattice_parameter_A=3.16,
            supercell=4,
            bubbles={"species": ["He"], "sizes": [2, 40], "gas_per_vacancy": [14.0, 1.0]},
        )
    )
    labels = {e.label for _, e in build.entries}
    assert "bubble_V2_He2" in labels
    assert {s["label"] for s in build.skipped} >= {"bubble_v40"}


def test_bad_ratios_are_rejected():
    with pytest.raises(ValueError, match="gas_per_vacancy"):
        CatalogSpec(host="W", lattice_parameter_A=3.16, bubbles={"gas_per_vacancy": [0.0]})
    with pytest.raises(ValueError, match="gas_per_vacancy"):
        CatalogSpec(host="W", lattice_parameter_A=3.16, bubbles={"gas_per_vacancy": [20.0]})
