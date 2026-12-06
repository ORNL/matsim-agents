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

"""Identify exclusive SPECTRA-PKA product blocks using the input matrix MT numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ase.data import atomic_numbers

from matsim_agents.backends.external.spectra_pka.config import CampaignSpec
from matsim_agents.backends.external.spectra_pka.parser import (
    ParsedOutput,
    ParseError,
    ReactionProduct,
    reaction_products,
)
from matsim_agents.science.irradiation.contracts import (
    RATE_BASIS_PER_ATOM_PER_S,
    IrradiationScenario,
    PKASourceProvenance,
    PKASpectrum,
    SpeciesSpectrum,
)

_HEADER = re.compile(
    r"^\s*(\([^)]*\))\s+([A-Za-z0-9]+)\s+matrix\s+(\d+)\s+",
    re.IGNORECASE,
)
_TOTALS = {
    4: range(51, 92),
    16: range(875, 892),
    103: range(600, 650),
    104: range(650, 700),
    105: range(700, 750),
    106: range(750, 800),
    107: range(800, 850),
}
_EXCLUSIVE_MT = {
    2,
    4,
    11,
    16,
    17,
    22,
    23,
    24,
    25,
    28,
    29,
    30,
    32,
    33,
    34,
    35,
    36,
    37,
    41,
    42,
    44,
    45,
    *range(51, 92),
    *range(102, 118),
    *range(600, 850),
    *range(875, 892),
}
_LIGHT_PRODUCTS = {
    "proton": ("H", 1),
    "deuteron": ("H", 2),
    "triton": ("H", 3),
    "alpha": ("He", 4),
    "he3": ("He", 3),
}


@dataclass(frozen=True)
class SelectedProduct:
    spectrum: ReactionProduct
    mt: int
    kind: Literal["displacement", "transmutation_daughter", "emitted_light_ion"]


@dataclass(frozen=True)
class ExcludedProduct:
    spectrum: ReactionProduct
    mt: int
    reason: str
    overlapping: bool


@dataclass(frozen=True)
class ProductSelection:
    selected: tuple[SelectedProduct, ...]
    excluded: tuple[ExcludedProduct, ...]

    def to_spectrum(
        self, scenario: IrradiationScenario, provenance: PKASourceProvenance
    ) -> PKASpectrum:
        spectra = []
        for item in self.selected:
            product = item.spectrum
            assert product.species is not None
            spectra.append(
                SpeciesSpectrum(
                    species=product.species,
                    parent=product.parent,
                    reaction=product.reaction,
                    product_kind=item.kind,
                    bin_low_mev=product.bin_low_mev,
                    bin_high_mev=product.bin_high_mev,
                    rates=product.rates_per_target_atom_per_s,
                )
            )
        if not spectra:
            raise ParseError("no identifiable exclusive product spectra")
        return PKASpectrum(
            scenario=scenario,
            spectra=tuple(spectra),
            rate_unit="product recoils s^-1 per target atom",
            rate_basis=RATE_BASIS_PER_ATOM_PER_S,
            provenance=provenance,
        )


def _matrix_headers(path: Path) -> dict[tuple[str, str], int]:
    result: dict[tuple[str, str], int] = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            match = _HEADER.match(line)
            if not match:
                continue
            key = (match.group(1).lower(), match.group(2).lower())
            mt = int(match.group(3))
            if key in result:
                raise ParseError(f"{path}: ambiguous repeated matrix header {key}")
            result[key] = mt
    return result


def select_products(parsed: ParsedOutput, campaign: CampaignSpec) -> ProductSelection:
    """Keep distinct identifiable products; report overlapping or unidentifiable blocks.

    MT identity comes from the actual configured matrix, not an inference from the displayed
    reaction label. Product spectra are marginal distributions, not correlated events.
    """
    products = reaction_products(parsed, campaign)
    headers = {
        (channel.parent_ele, channel.parent_num): _matrix_headers(channel.pka_file)
        for channel in campaign.channels
    }
    indexed: list[tuple[ReactionProduct, int]] = []
    for product in products:
        parent = (product.parent.element, product.parent.mass_number)
        key = (product.reaction.lower(), product.product.lower())
        mt = headers[parent].get(key)
        if mt is None:
            raise ParseError(f"{product.parent.key}: no unique matrix MT for {key}")
        indexed.append((product, mt))
    present = {(product.parent.key, product.product, mt) for product, mt in indexed}
    selected = []
    excluded = []
    for product, mt in indexed:
        overlaps = any(
            mt in parts and (product.parent.key, product.product, total) in present
            for total, parts in _TOTALS.items()
        )
        if overlaps or mt == 5:
            excluded.append(ExcludedProduct(product, mt, "inclusive or overlapping matrix", True))
            continue
        if mt not in _EXCLUSIVE_MT:
            excluded.append(ExcludedProduct(product, mt, "unsupported MT", False))
            continue
        species = product.species
        if species is None or species.element not in atomic_numbers:
            excluded.append(ExcludedProduct(product, mt, "unidentified product", False))
            continue
        if product.product == "recoil":
            kind = "displacement" if species == product.parent else "transmutation_daughter"
        elif (
            product.product in _LIGHT_PRODUCTS
            and (
                species.element,
                species.mass_number,
            )
            == _LIGHT_PRODUCTS[product.product]
        ):
            kind = "emitted_light_ion"
        else:
            excluded.append(ExcludedProduct(product, mt, "unsupported product type", False))
            continue
        selected.append(SelectedProduct(product, mt, kind))
    return ProductSelection(tuple(selected), tuple(excluded))
