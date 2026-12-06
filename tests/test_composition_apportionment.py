"""Deterministic apportionment of target fractions onto finite bcc cells."""

from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy
from matsim_agents.science.structures.composition import apportion_composition, normalize_target

# A six-element target with power-of-two denominators (exact on 128 and 1024 sites, not on 16,
# 54, 250, 432). The test data only; generic code carries no composition.
TARGET = {"W": 0.625, "Ta": 0.125, "Cr": 0.0625, "V": 0.09375, "Hf": 0.03125, "Mo": 0.0625}
REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("n", "counts"),
    [
        (128, {"W": 80, "Ta": 16, "Cr": 8, "V": 12, "Hf": 4, "Mo": 8}),
        (1024, {"W": 640, "Ta": 128, "Cr": 64, "V": 96, "Hf": 32, "Mo": 64}),
    ],
)
def test_exact_sizes(n, counts):
    a = apportion_composition(TARGET, n)
    assert dict(a.counts) == counts
    assert a.exact and a.max_abs_fraction_error == 0.0 and not a.dropped
    assert a.exact_site_count == 32


@pytest.mark.parametrize(
    ("n", "counts"),
    [
        # floors 10,2,1,1,0,1; one site left, V and Hf tie at 0.5 -> larger fraction (V).
        (16, {"W": 10, "Ta": 2, "Cr": 1, "V": 2, "Hf": 0, "Mo": 1}),
        (54, {"W": 34, "Ta": 7, "Cr": 3, "V": 5, "Hf": 2, "Mo": 3}),
        (250, {"W": 156, "Ta": 31, "Cr": 16, "V": 23, "Hf": 8, "Mo": 16}),
        (432, {"W": 270, "Ta": 54, "Cr": 27, "V": 41, "Hf": 13, "Mo": 27}),
    ],
)
def test_inexact_sizes_are_deterministic_and_recorded(n, counts):
    a = apportion_composition(TARGET, n)
    assert dict(a.counts) == counts
    assert sum(a.counts.values()) == n
    assert not a.exact
    # Largest remainder: no count is more than one atom from the ideal.
    assert all(abs(a.counts[s] - Fraction(repr(f)) * n) < 1 for s, f in TARGET.items())
    meta = a.metadata()
    assert meta["counts"] == counts and meta["exact"] is False
    assert meta["max_abs_fraction_error"] == pytest.approx(
        max(abs(counts[s] / n - f) for s, f in TARGET.items())
    )


def test_dict_order_does_not_matter():
    reverse = dict(reversed(list(TARGET.items())))
    for n in (16, 54, 250, 432):
        assert apportion_composition(reverse, n).counts == apportion_composition(TARGET, n).counts


def test_dropped_element_and_min_count():
    a = apportion_composition(TARGET, 16)
    assert a.dropped == ("Hf",)
    b = apportion_composition(TARGET, 16, min_count=1)
    assert dict(b.counts) == {"W": 10, "Ta": 2, "Cr": 1, "V": 1, "Hf": 1, "Mo": 1}
    assert not b.dropped and sum(b.counts.values()) == 16
    # min_count forcing several elements up takes atoms back from the most over-represented.
    c = apportion_composition({"W": 0.97, "Ta": 0.01, "Mo": 0.01, "V": 0.01}, 4, min_count=1)
    assert dict(c.counts) == {"Mo": 1, "Ta": 1, "V": 1, "W": 1}


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="sum"):
        apportion_composition({"W": 0.5, "Mo": 0.4}, 10)
    with pytest.raises(ValueError, match="unknown element"):
        apportion_composition({"Xx": 1.0}, 10)
    with pytest.raises(ValueError, match="positive"):
        apportion_composition(TARGET, 0)
    with pytest.raises(ValueError, match="cannot hold"):
        apportion_composition(TARGET, 5, min_count=1)


def test_counts_feed_alloy_spec_on_every_tier():
    for r in (2, 3, 4, 5, 6):
        n = 2 * r**3
        a = apportion_composition(TARGET, n, min_count=1)
        spec = AlloySpec(
            crystal_structure="bcc",
            lattice_parameter=3.16,
            repeats=(r, r, r),
            counts=dict(a.counts),
            seed=7,
        )
        atoms = generate_alloy(spec)
        assert len(atoms) == n
        symbols = atoms.get_chemical_symbols()
        assert {s: symbols.count(s) for s in a.counts} == dict(a.counts)


def test_1024_campaign_composition_unchanged():
    cfg = yaml.safe_load((REPO / "examples/fusion_bcc_1024/campaign.yaml").read_text())
    parent = cfg["parent_supercell"]
    assert parent["conventional_repeats"] == [8, 8, 8]
    assert parent["composition"] == dict(apportion_composition(TARGET, 1024).counts)
    assert cfg["numerical_qualification"]["prohibit_smaller_cell_substitution"] is True


def test_float_residual_goes_on_the_largest_fraction():
    # sums to 1 + 5e-10 (within tolerance); Zr sorts last and is smaller than the residual
    target = normalize_target({"Mo": 1.0000000004, "Zr": 1e-10})
    assert sum(target.values()) == 1
    assert target["Zr"] == Fraction("1e-10")
    assert target["Mo"] == 1 - Fraction("1e-10")
