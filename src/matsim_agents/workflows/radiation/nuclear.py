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

"""Prepare reaction-resolved cascade inputs from neutron transport and SPECTRA-PKA."""

from __future__ import annotations

import json
import math
from pathlib import Path

from matsim_agents.backends.external.openmc_activation.transport import (
    load_transport_spec,
    run_transport,
)
from matsim_agents.backends.external.spectra_pka import adapter
from matsim_agents.backends.external.spectra_pka.config import (
    FluxSpec,
    load_config_file,
)
from matsim_agents.backends.external.spectra_pka.input_writer import pka_link_name
from matsim_agents.backends.external.spectra_pka.parser import parse_output_file
from matsim_agents.backends.external.spectra_pka.reaction_channels import (
    ExcludedProduct,
    ProductSelection,
    select_products,
)
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.execution.locking import exclusive_lock
from matsim_agents.workflows.radiation.integrated import (
    DisplacementSpectrum,
    NuclearSourceSpec,
    PotentialSpec,
    build_calculator,
)


def _transport(config_path: Path, root: Path) -> Path:
    spec = load_transport_spec(config_path)
    identity = sha256_json(spec.model_dump(mode="json"))
    receipt = root / "transport-receipt.json"
    output = root / "transport" / "neutron-spectrum.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        if (
            saved["identity"] != identity
            or not output.is_file()
            or sha256_file(output) != saved["sha256"]
        ):
            raise ValueError("saved OpenMC transport does not match the requested inputs")
        provenance = json.loads(output.read_text())["provenance"]
        paths = {
            "cross_sections.xml": spec.cross_sections,
            "openmc_executable": spec.executable,
        }
        for name, digest in provenance["input_sha256"].items():
            path = paths.get(name, Path(name))
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"OpenMC input is missing or changed: {path}")
        statepoint = output.parent / f"statepoint.{spec.batches}.h5"
        if not statepoint.is_file() or sha256_file(statepoint) != provenance["statepoint_sha256"]:
            raise ValueError("OpenMC statepoint is missing or changed")
        return output
    result = run_transport(spec, root / "transport")
    atomic_write_text(
        receipt,
        json.dumps({"identity": identity, "sha256": sha256_file(result)}, sort_keys=True) + "\n",
    )
    return result


def prepare_nuclear_source(
    spec: NuclearSourceSpec, root: Path, potential: PotentialSpec
) -> tuple[Path | None, dict]:
    """Run nuclear stages and persist their product spectra and exclusion record."""
    with exclusive_lock(root / ".nuclear.lock", timeout=0):
        return _prepare_nuclear_source(spec, root, potential)


def _prepare_nuclear_source(
    spec: NuclearSourceSpec, root: Path, potential: PotentialSpec
) -> tuple[Path | None, dict]:
    config_sha = sha256_file(spec.spectra_pka_config)
    flux = None
    transport_config_sha = None
    if spec.openmc_config is not None:
        transport_config_sha = sha256_file(spec.openmc_config)
        transport = load_transport_spec(spec.openmc_config)
        flux = FluxSpec(
            spectrum_file=(root / "transport" / "neutron-spectrum.json").resolve(),
            identity=transport.identity,
            normalization="OpenMC volume-averaged absolute flux",
            energy_units="eV",
            flux_units="n/cm2/s",
            value_kind="integrated",
            absolute=True,
            norm_type=2,
        )
    parsed_config = load_config_file(spec.spectra_pka_config, flux_override=flux)
    campaign = parsed_config.campaign
    if campaign is None:
        raise ValueError("SPECTRA-PKA configuration has no campaign")
    tool = parsed_config.external_tools.spectra_pka
    if tool.execution.mode != "local":
        raise ValueError("integrated nuclear execution currently requires local SPECTRA-PKA")
    if campaign.options.do_mtd_sums or not campaign.options.do_global_sums:
        raise ValueError(
            "integrated nuclear execution requires do_mtd_sums=false and do_global_sums=true"
        )
    root.mkdir(parents=True, exist_ok=True)
    neutron_path = None
    if spec.openmc_config is not None:
        neutron_path = _transport(spec.openmc_config, root)
        if sha256_file(spec.openmc_config) != transport_config_sha:
            raise ValueError("OpenMC configuration changed during transport")
    tool = tool.model_copy(update={"workdir": root / "spectra-pka"})
    before = {channel.pka_file: sha256_file(channel.pka_file) for channel in campaign.channels}
    flux_sha = sha256_file(campaign.flux.source_path)
    if tool.executable is None:
        raise ValueError("SPECTRA-PKA executable is not configured")
    executable_sha = sha256_file(tool.executable)
    identity = sha256_json(
        {
            "nuclear_spec": spec.model_dump(mode="json"),
            "spectra_pka_config_sha256": config_sha,
            "openmc_config_sha256": transport_config_sha,
            "matrix_sha256": {str(path): digest for path, digest in before.items()},
            "flux_sha256": flux_sha,
            "executable_sha256": executable_sha,
            "potential": potential.model_dump(mode="json"),
            "potential_file_sha256": (
                sha256_file(potential.potential_file) if potential.potential_file else None
            ),
        }
    )
    identity_path = root / "nuclear-identity.json"
    if identity_path.exists():
        saved = json.loads(identity_path.read_text())
        if saved["identity"] != identity:
            raise ValueError("nuclear inputs changed since the previous run")
        for name, digest in saved["artifacts"].items():
            path = root / name
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"saved nuclear artifact is missing or changed: {path}")
    elif adapter.run_directory(tool, campaign).exists():
        raise ValueError("incomplete nuclear execution has no identity receipt; use a new run")
    result = adapter.run(tool, campaign, execute=True)
    if result.status != "STRUCTURALLY_VALID" or result.spectrum is None:
        raise ValueError(f"SPECTRA-PKA failed: {result.status}: {result.message}")
    if (
        sha256_file(spec.spectra_pka_config) != config_sha
        or sha256_file(campaign.flux.source_path) != flux_sha
        or sha256_file(tool.executable) != executable_sha
        or result.spectrum.provenance.executable_sha256 != executable_sha
    ):
        raise ValueError("nuclear configuration, flux or executable changed during execution")
    flux_key = "spectrum_source" if campaign.flux.spectrum_file is not None else "flux.dat"
    if result.spectrum.provenance.input_sha256[flux_key] != flux_sha:
        raise ValueError("staged SPECTRA-PKA flux does not match the source")
    for channel in campaign.channels:
        expected = result.spectrum.provenance.input_sha256[
            pka_link_name(channel.parent_ele, channel.parent_num)
        ]
        if (
            sha256_file(channel.pka_file) != before[channel.pka_file]
            or before[channel.pka_file] != expected
        ):
            raise ValueError(f"SPECTRA-PKA matrix changed during execution: {channel.pka_file}")
    output = result.run_dir / f"{campaign.results_stub}.out"
    indexes = result.run_dir / f"{campaign.results_stub}.indexes"
    raw = parse_output_file(output, indexes)
    if raw.output_sha256 != result.spectrum.provenance.output_sha256[
        output.name
    ] or raw.indexes_sha256 != result.spectrum.provenance.output_sha256.get(indexes.name):
        raise ValueError("SPECTRA-PKA output changed before product selection")
    selection = select_products(raw, campaign)
    if potential.backend == "emt":
        from ase.calculators.emt import parameters

        unsupported = {
            item.spectrum.species.element
            for item in selection.selected
            if item.spectrum.species is not None and item.spectrum.species.element not in parameters
        }
    elif potential.backend == "eam_fs":
        calculator, _ = build_calculator(potential)
        unsupported = {
            item.spectrum.species.element
            for item in selection.selected
            if item.spectrum.species is not None
            and item.spectrum.species.element not in calculator.elements
        }
    else:
        assert potential.mlip is not None
        unsupported = set(
            potential.mlip.unsupported_elements(
                item.spectrum.species.element
                for item in selection.selected
                if item.spectrum.species is not None
            )
        )
    selection = ProductSelection(
        selected=tuple(
            item
            for item in selection.selected
            if item.spectrum.species is not None
            and item.spectrum.species.element not in unsupported
        ),
        excluded=(
            *selection.excluded,
            *(
                ExcludedProduct(item.spectrum, item.mt, "potential does not cover product", False)
                for item in selection.selected
                if item.spectrum.species is not None
                and item.spectrum.species.element in unsupported
            ),
        ),
    )
    for path, digest in before.items():
        if sha256_file(path) != digest:
            raise ValueError(f"SPECTRA-PKA matrix changed during product selection: {path}")
    if sha256_file(output) != raw.output_sha256 or (
        raw.indexes_sha256 is not None
        and (not indexes.is_file() or sha256_file(indexes) != raw.indexes_sha256)
    ):
        raise ValueError("SPECTRA-PKA output changed during product selection")
    excluded = [
        {
            "index": item.spectrum.index,
            "parent": item.spectrum.parent.key,
            "reaction": item.spectrum.reaction,
            "product": item.spectrum.product,
            "mt": item.mt,
            "reason": item.reason,
            "overlapping": item.overlapping,
            "raw_product_rate_per_target_atom_per_s": math.fsum(
                item.spectrum.rates_per_target_atom_per_s
            ),
        }
        for item in selection.excluded
    ]
    warnings = list(result.validation.warnings) if result.validation else []
    report = {
        "state": "partial"
        if not selection.selected
        or any(not item.overlapping or item.mt == 5 for item in selection.excluded)
        or warnings
        else "complete",
        "neutron_source": "openmc" if neutron_path else "supplied",
        "neutron_spectrum": str(neutron_path or campaign.flux.source_path),
        "spectra_pka_run": str(result.run_dir),
        "selected_product_blocks": len(selection.selected),
        "excluded_product_blocks": excluded,
        "warnings": warnings,
        "caveats": [
            "Product recoils are modeled independently; correlated reaction products and "
            "directions are unavailable.",
            "Overlapping matrices are reported separately and must not be added to excluded rates.",
            "Nuclear outputs and the cascade model are not scientifically validated.",
            "ASE uses elemental average masses rather than the identified isotope masses.",
        ],
    }
    destination = None
    if selection.selected:
        spectrum = selection.to_spectrum(result.spectrum.scenario, result.spectrum.provenance)
        has_emitted = any(
            entry.product_kind == "emitted_light_ion" and entry.total_rate > 0
            for entry in spectrum.spectra
        )
        source = DisplacementSpectrum(
            channel="reaction_products",
            spectrum=spectrum,
            emission_offset_A=spec.emission_offset_A if has_emitted else None,
            emission_justification=spec.emission_justification if has_emitted else None,
        )
        destination = root / "reaction-spectrum.json"
        text = source.model_dump_json(indent=2) + "\n"
        if destination.exists() and destination.read_text() != text:
            raise ValueError("nuclear spectrum changed since the previous run")
        if not destination.exists():
            atomic_write_text(destination, text)
    report_path = root / "report.json"
    report_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if report_path.exists() and report_path.read_text() != report_text:
        raise ValueError("nuclear report changed since the previous run")
    if not report_path.exists():
        atomic_write_text(report_path, report_text)
    if not identity_path.exists():
        artifacts = [output, report_path, result.run_dir / adapter.CACHE_RECORD]
        if indexes.is_file():
            artifacts.append(indexes)
        if destination is not None:
            artifacts.append(destination)
        receipt = {
            "identity": identity,
            "artifacts": {str(path.relative_to(root)): sha256_file(path) for path in artifacts},
        }
        atomic_write_text(identity_path, json.dumps(receipt, sort_keys=True) + "\n")
    return destination, report
