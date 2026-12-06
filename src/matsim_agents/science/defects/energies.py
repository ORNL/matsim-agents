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

"""Formation energies of classified point defects.

A thin, strict wrapper around
:func:`matsim_agents.science.defects.defects.defect_formation_energies`. The caller
supplies the host and defect total energies, the method each came from, and explicit
chemical-potential references (one mapping per vertex). Nothing is computed here: the module
checks that the evidence belongs together and then applies

    E_f = E_defect - E_host - sum_i dn_i * mu_i

with ``dn`` the species-count change between the parent and the relaxed structure. A
configuration is rejected, not guessed at, when the relaxation did not converge, the outcome is
unresolved or belongs to another configuration or structure, the energy methods differ, or the
stoichiometry or a chemical potential is inconsistent. Neutral and charged defects are supported
only with the corresponding explicit evidence. Magnetic states
are checked only when the caller passes host and defect ``MagneticEvidence``; otherwise the
result is ``not_assessed`` (see ``defects.MAGNETISM_LIMITATION`` and
``defects.CHARGE_LIMITATION``). A number from
this module is only as good as the supplied energies and says nothing about DFT/MLIP
qualification of the method.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from matsim_agents.science.defects.defects import (
    CHARGE_LIMITATION,
    MAGNETISM_LIMITATION,
    defect_formation_energies,
    stoichiometry_change,
)
from matsim_agents.science.defects.finite_size import FiniteSizeExtrapolation
from matsim_agents.science.defects.point_defects import (
    DefectConfiguration,
    DefectOutcome,
    geometry_fingerprint,
)
from matsim_agents.science.magnetism.consistency import (
    MagneticEvidence,
    check_formation_energy,
)
from matsim_agents.science.structures.alloy_ensemble import occupation_fingerprint

CONSISTENT_MAGNETISM_LIMITATION = (
    "Host and defect share one method, spin treatment and magnetic class, but each is one "
    "evaluated starting state; other orderings and spin states were not searched."
)
FINITE_SIZE_LIMITATION = (
    "neutral-defect energies use the supplied periodic supercell; no elastic/image correction "
    "or supercell-size extrapolation is applied."
)
THERMAL_LIMITATION = (
    "The evaluator uses supplied static energies; defect vibrational free energy and zero-point "
    "energy are not added."
)
SMEARING_LIMITATION = "Electronic-smearing corrections are not included unless supplied explicitly."
CHEMICAL_POTENTIAL_LIMITATION = (
    "Chemical-potential stability is checked only against the supplied reference phases; "
    "omitted competing phases can invalidate the bounds."
)


@dataclass(frozen=True)
class ClassifiedDefectEnergy:
    """Formation energy of one defect at every supplied chemical-potential vertex (eV)."""

    config_id: str
    classification: str
    method: str
    stoichiometry_change: tuple[tuple[str, int], ...]
    formation_energy_eV_by_vertex: tuple[tuple[str, float], ...]
    formation_energy_min_eV: float
    formation_energy_max_eV: float
    stoichiometry_conserving: bool
    limitations: tuple[str, ...]
    charge: int = 0
    finite_size_correction_eV: float = 0.0
    finite_size_extrapolation: FiniteSizeExtrapolation | None = None
    charged_formation_correction_eV: float = 0.0
    vibrational_free_energy_correction_eV: float = 0.0
    vibrational_entropy_correction_eV_K: float = 0.0
    electronic_smearing_correction_eV: float = 0.0
    formation_free_energy_eV_by_vertex: tuple[tuple[str, float], ...] = ()
    formation_free_energy_min_eV: float | None = None
    formation_free_energy_max_eV: float | None = None
    temperature_K: float | None = None
    magnetic_verdict: str = "not_assessed"
    magnetic_reasons: tuple[str, ...] = ()


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _validate_chemical_potentials(
    host_symbols: Sequence[str],
    reservoir_symbols: Sequence[str],
    host_energy_eV: float,
    chemical_potentials: Mapping[str, Mapping[str, float]],
    reference_phases: Sequence[Mapping[str, object]],
    method: str,
    *,
    tolerance_eV_per_atom: float = 0.02,
) -> None:
    if not reference_phases:
        raise ValueError("chemical_potential_references must include competing phase evidence")
    host_counts = Counter(host_symbols)
    elements = set(host_counts) | set(reservoir_symbols)
    unary_elements: set[str] = set()
    parsed_phases: list[tuple[str, dict[str, float], float]] = []
    for index, phase in enumerate(reference_phases):
        if phase.get("method_id") != method:
            raise ValueError(
                f"chemical-potential reference {index} method_id must match host_method"
            )
        composition = phase.get("composition")
        if not isinstance(composition, Mapping) or not composition:
            raise ValueError(f"chemical-potential reference {index} needs a composition mapping")
        counts: dict[str, float] = {}
        for element, amount in composition.items():
            if not isinstance(element, str) or element not in elements:
                raise ValueError(f"chemical-potential reference {index} has an unknown element")
            if isinstance(amount, bool) or not isinstance(amount, (int, float)):
                raise ValueError(f"chemical-potential reference {index} has invalid stoichiometry")
            if not np.isfinite(amount) or amount <= 0:
                raise ValueError(f"chemical-potential reference {index} has invalid stoichiometry")
            counts[element] = float(amount)
        phase_energy = _finite(
            f"chemical-potential reference {index} energy_eV", phase.get("energy_eV")
        )
        phase_id = str(phase.get("phase_id", index))
        parsed_phases.append((phase_id, counts, phase_energy))
        if len(counts) == 1:
            unary_elements.update(counts)
    if unary_elements != elements:
        raise ValueError(
            "chemical-potential references need unary bounds for "
            f"{sorted(elements - unary_elements)}"
        )

    for vertex, values in chemical_potentials.items():
        mu = {
            element: _finite(f"chemical potential {element} at {vertex}", value)
            for element, value in values.items()
        }
        extra = mu.keys() - elements
        if extra:
            raise ValueError(
                f"chemical potentials at {vertex} have unknown elements {sorted(extra)}"
            )
        missing = elements - mu.keys()
        if missing:
            raise ValueError(f"no chemical potential for {sorted(missing)} at {vertex}")
        host_mu_eV = sum(count * mu[element] for element, count in host_counts.items())
        host_tolerance = tolerance_eV_per_atom * len(host_symbols)
        if abs(host_mu_eV - host_energy_eV) > host_tolerance:
            raise ValueError(
                f"chemical potentials at {vertex} do not reproduce the host energy "
                f"({host_mu_eV:.6g} vs {host_energy_eV:.6g} eV)"
            )
        for phase_id, counts, phase_energy in parsed_phases:
            phase_mu_eV = sum(count * mu[element] for element, count in counts.items())
            phase_tolerance = tolerance_eV_per_atom * sum(counts.values())
            if phase_mu_eV > phase_energy + phase_tolerance:
                raise ValueError(
                    f"chemical potentials at {vertex} destabilize reference phase {phase_id}"
                )


def classified_defect_formation_energy(
    parent: Atoms,
    relaxed: Atoms,
    config: DefectConfiguration,
    outcome: DefectOutcome,
    *,
    host_energy_eV: float,
    defect_energy_eV: float,
    host_method: str,
    defect_method: str,
    chemical_potentials: Mapping[str, Mapping[str, float]],
    chemical_potential_references: Sequence[Mapping[str, object]] = (),
    host_magnetic: MagneticEvidence | None = None,
    defect_magnetic: MagneticEvidence | None = None,
    charge: int = 0,
    finite_size_correction_eV: float = 0.0,
    finite_size_extrapolation: FiniteSizeExtrapolation | dict[str, object] | None = None,
    electronic_smearing_correction_eV: float = 0.0,
    temperature_K: float | None = None,
    host_vibrational_frequencies_hz: Sequence[float] | None = None,
    defect_vibrational_frequencies_hz: Sequence[float] | None = None,
    host_vibrational_free_energy_eV: float | None = None,
    defect_vibrational_free_energy_eV: float | None = None,
    reservoir_vibrational_free_energy_eV_by_species: Mapping[str, float] | None = None,
    host_vibrational_entropy_eV_K: float | None = None,
    defect_vibrational_entropy_eV_K: float | None = None,
    reservoir_vibrational_entropy_eV_K_by_species: Mapping[str, float] | None = None,
    charged_evidence: object | None = None,
) -> ClassifiedDefectEnergy:
    """Formation energy of a converged, classified defect against explicit references.

    ``parent`` is the host supercell the energy ``host_energy_eV`` belongs to, ``relaxed`` the
    structure of ``defect_energy_eV``. ``chemical_potentials[vertex][element]`` are absolute
    chemical potentials in eV/atom; they must cover every element whose count changes.

    A host or defect with magnetic species needs ``host_magnetic`` and ``defect_magnetic``.
    Without both, the energy is still returned but marked ``not_assessed``; with both, a
    difference between methods, spin polarization or magnetic class raises, because the
    number would mix magnetic states.
    """
    if isinstance(charge, bool) or not isinstance(charge, int):
        raise ValueError("charge must be an integer charge state")
    from matsim_agents.science.defects.charged import ChargedDefectEvidence

    charged_evidence_typed = None
    if charged_evidence is not None:
        if isinstance(charged_evidence, ChargedDefectEvidence):
            charged_evidence_typed = charged_evidence
        elif isinstance(charged_evidence, dict):
            charged_evidence_typed = ChargedDefectEvidence.model_validate(charged_evidence)
        else:
            raise ValueError("charged_evidence must be ChargedDefectEvidence or a mapping")
    if charge == 0:
        if charged_evidence_typed is not None:
            raise ValueError("charged_evidence is only valid for charge != 0")
    else:
        if charged_evidence_typed is None:
            raise ValueError(
                "charged defects need Fermi-level and finite-size electrostatic corrections"
            )
        if charged_evidence_typed.charge != charge:
            raise ValueError(
                f"charge evidence has q={charged_evidence_typed.charge}, expected q={charge}"
            )
        from matsim_agents.core.methods import require_matching_method_signature

        require_matching_method_signature(
            host_method,
            charged_evidence_typed.method_id,
            scope="charged-defect evidence",
        )
        relaxed_volume_A3 = float(relaxed.get_volume())
        relaxed_length_A = relaxed_volume_A3 ** (1.0 / 3.0)
        evidence_length_A = charged_evidence_typed.supercell_length_resolved_A
        if not math.isclose(
            evidence_length_A,
            relaxed_length_A,
            rel_tol=1e-3,
            abs_tol=1e-3,
        ):
            raise ValueError(
                "charged_evidence supercell length does not match the evaluated defect cell"
            )
    if not host_method or not defect_method:
        raise ValueError("host_method and defect_method must be nonempty strings")
    from matsim_agents.core.methods import require_matching_method_signature

    require_matching_method_signature(
        host_method,
        defect_method,
        scope="host and defect formation energies",
    )
    host_energy = _finite("host_energy_eV", host_energy_eV)
    defect_energy = _finite("defect_energy_eV", defect_energy_eV)
    finite_size_correction = _finite("finite_size_correction_eV", finite_size_correction_eV)
    if isinstance(finite_size_extrapolation, dict):
        finite_size_extrapolation = FiniteSizeExtrapolation.model_validate(
            finite_size_extrapolation
        )
    smearing_correction = _finite(
        "electronic_smearing_correction_eV", electronic_smearing_correction_eV
    )
    if outcome.config_id != config.config_id:
        raise ValueError("outcome belongs to a different defect configuration")
    if outcome.relaxation_converged is not True:
        raise ValueError("relaxation did not converge; no formation energy is reported")
    if outcome.classification == "unresolved":
        raise ValueError("defect outcome is unresolved; no formation energy is reported")
    if outcome.classification == "recombined_restored":
        raise ValueError("defect recombined to the perfect lattice; there is no defect to score")
    if outcome.geometry_fingerprint != geometry_fingerprint(relaxed):
        raise ValueError("relaxed structure does not match the classified outcome")
    if len(parent) != config.n_parent_atoms:
        raise ValueError(f"parent has {len(parent)} atoms, config expects {config.n_parent_atoms}")
    if occupation_fingerprint(parent) != config.parent_ordering_id:
        raise ValueError("parent is not the host ordering this defect was generated from")
    if not chemical_potentials:
        raise ValueError("at least one chemical-potential vertex is required")
    _validate_chemical_potentials(
        parent.get_chemical_symbols(),
        relaxed.get_chemical_symbols(),
        host_energy,
        chemical_potentials,
        chemical_potential_references,
        host_method,
    )

    change = stoichiometry_change(parent.get_chemical_symbols(), relaxed.get_chemical_symbols())
    expected = Counter(parent.get_chemical_symbols())
    for site in config.sites:
        if site.role == "vacancy":
            expected[site.species] -= 1
        elif site.role == "interstitial":
            expected[site.species] += 1
    if Counter(relaxed.get_chemical_symbols()) != +expected:
        raise ValueError("relaxed composition differs from the configuration's expected one")

    magnetic_verdict: str = "not_assessed"
    magnetic_reasons: tuple[str, ...] = ()
    if host_magnetic is not None and defect_magnetic is not None:
        report = check_formation_energy(defect_magnetic, host_magnetic)
        if report.verdict == "inconsistent":
            raise ValueError(
                "host and defect magnetic states are not comparable: " + "; ".join(report.reasons)
            )
        magnetic_verdict, magnetic_reasons = report.verdict, report.reasons
    elif host_magnetic is not None or defect_magnetic is not None:
        raise ValueError("host_magnetic and defect_magnetic must be given together")

    if temperature_K is not None:
        temperature_K = _finite("temperature_K", temperature_K)
        if temperature_K < 0:
            raise ValueError("temperature_K must be nonnegative")

    full_free_energies_supplied = (
        host_vibrational_free_energy_eV is not None or defect_vibrational_free_energy_eV is not None
    )
    frequency_lists_supplied = (
        host_vibrational_frequencies_hz is not None or defect_vibrational_frequencies_hz is not None
    )
    correction_requested = full_free_energies_supplied or frequency_lists_supplied
    reservoir_thermal_supplied = (
        reservoir_vibrational_free_energy_eV_by_species is not None
        or reservoir_vibrational_entropy_eV_K_by_species is not None
    )
    if reservoir_thermal_supplied and not correction_requested:
        raise ValueError(
            "reservoir thermal evidence requires complete host/defect thermal evidence"
        )
    if full_free_energies_supplied and frequency_lists_supplied:
        raise ValueError("supply either full vibrational free energies or spectra, not both")
    if full_free_energies_supplied and (
        host_vibrational_free_energy_eV is None
        or defect_vibrational_free_energy_eV is None
        or temperature_K is None
    ):
        raise ValueError(
            "full vibrational corrections require temperature_K and both host/defect free energies"
        )
    if frequency_lists_supplied and (
        temperature_K is None
        or host_vibrational_frequencies_hz is None
        or defect_vibrational_frequencies_hz is None
    ):
        raise ValueError(
            "frequency corrections require temperature_K and both complete host/defect spectra"
        )
    if temperature_K is not None and not correction_requested:
        raise ValueError("temperature_K requires complete host and defect thermal evidence")

    host_entropy_supplied = host_vibrational_entropy_eV_K is not None
    defect_entropy_supplied = defect_vibrational_entropy_eV_K is not None
    if host_entropy_supplied != defect_entropy_supplied:
        raise ValueError("host and defect vibrational entropies must be supplied together")
    if (host_entropy_supplied or defect_entropy_supplied) and not full_free_energies_supplied:
        raise ValueError(
            "explicit vibrational entropies require explicit host/defect free energies"
        )
    if (
        reservoir_vibrational_entropy_eV_K_by_species is not None
        and not host_entropy_supplied
        and not frequency_lists_supplied
    ):
        raise ValueError("reservoir vibrational entropy requires host and defect entropies")

    if full_free_energies_supplied:
        host_vibrational_free_energy_eV = _finite(
            "host_vibrational_free_energy_eV", host_vibrational_free_energy_eV
        )
        defect_vibrational_free_energy_eV = _finite(
            "defect_vibrational_free_energy_eV", defect_vibrational_free_energy_eV
        )
    if host_entropy_supplied:
        host_vibrational_entropy_eV_K = _finite(
            "host_vibrational_entropy_eV_K", host_vibrational_entropy_eV_K
        )
        defect_vibrational_entropy_eV_K = _finite(
            "defect_vibrational_entropy_eV_K", defect_vibrational_entropy_eV_K
        )

    if reservoir_vibrational_free_energy_eV_by_species is not None:
        reservoir_vibrational_free_energy_eV_by_species = {
            species: _finite(f"reservoir vibrational free energy for {species}", value)
            for species, value in reservoir_vibrational_free_energy_eV_by_species.items()
        }
    if reservoir_vibrational_entropy_eV_K_by_species is not None:
        reservoir_vibrational_entropy_eV_K_by_species = {
            species: _finite(f"reservoir vibrational entropy for {species}", value)
            for species, value in reservoir_vibrational_entropy_eV_K_by_species.items()
        }

    vibrational_correction = 0.0
    vibrational_entropy = 0.0
    if full_free_energies_supplied:
        assert host_vibrational_free_energy_eV is not None
        assert defect_vibrational_free_energy_eV is not None
        assert temperature_K is not None
        vibrational_correction = defect_vibrational_free_energy_eV - host_vibrational_free_energy_eV
        if host_entropy_supplied:
            assert host_vibrational_entropy_eV_K is not None
            assert defect_vibrational_entropy_eV_K is not None
            vibrational_entropy = defect_vibrational_entropy_eV_K - host_vibrational_entropy_eV_K

    if frequency_lists_supplied:
        assert host_vibrational_frequencies_hz is not None
        assert defect_vibrational_frequencies_hz is not None
        assert temperature_K is not None
        expected_host_modes = 3 * len(parent) - 3
        expected_defect_modes = 3 * len(relaxed) - 3
        if len(host_vibrational_frequencies_hz) != expected_host_modes:
            raise ValueError(
                f"host spectrum has {len(host_vibrational_frequencies_hz)} modes; "
                f"expected {expected_host_modes} real 3D bulk modes"
            )
        if len(defect_vibrational_frequencies_hz) != expected_defect_modes:
            raise ValueError(
                f"defect spectrum has {len(defect_vibrational_frequencies_hz)} modes; "
                f"expected {expected_defect_modes} real 3D bulk modes"
            )
        host_vibrational_frequencies_hz = tuple(
            _finite("host vibrational frequency", value)
            for value in host_vibrational_frequencies_hz
        )
        defect_vibrational_frequencies_hz = tuple(
            _finite("defect vibrational frequency", value)
            for value in defect_vibrational_frequencies_hz
        )
        if any(value <= 0 for value in host_vibrational_frequencies_hz) or any(
            value <= 0 for value in defect_vibrational_frequencies_hz
        ):
            raise ValueError("vibrational spectra must contain stable positive real modes")

        from matsim_agents.science.phonons.thermo import harmonic_thermo

        host_thermo = harmonic_thermo(host_vibrational_frequencies_hz, temperature_K)
        defect_thermo = harmonic_thermo(defect_vibrational_frequencies_hz, temperature_K)
        vibrational_correction = defect_thermo.free_energy_eV - host_thermo.free_energy_eV
        vibrational_entropy = defect_thermo.entropy_eV_K - host_thermo.entropy_eV_K

    if correction_requested and change:
        reservoir_free = reservoir_vibrational_free_energy_eV_by_species
        if reservoir_free is None:
            raise ValueError(
                "stoichiometry-changing defects require species-resolved reservoir "
                "vibrational free energies"
            )
        missing_free = set(change) - set(reservoir_free)
        if missing_free:
            raise ValueError(
                f"reservoir vibrational free energies missing for {sorted(missing_free)}"
            )
        for species, count in change.items():
            vibrational_correction -= count * reservoir_free[species]

        reservoir_entropy = reservoir_vibrational_entropy_eV_K_by_species
        if reservoir_entropy is not None:
            missing_entropy = set(change) - set(reservoir_entropy)
            if missing_entropy:
                raise ValueError(
                    f"reservoir vibrational entropies missing for {sorted(missing_entropy)}"
                )
            for species, count in change.items():
                vibrational_entropy -= count * reservoir_entropy[species]

    energies = defect_formation_energies(
        parent.get_chemical_symbols(),
        host_energy,
        relaxed.get_chemical_symbols(),
        defect_energy,
        {vertex: dict(mu) for vertex, mu in chemical_potentials.items()},
    )
    if any(not math.isfinite(value) for value in energies.values()):
        raise ValueError("formation energies must be finite")
    if finite_size_extrapolation is not None:
        volume_A3 = float(parent.get_volume())
        if not math.isfinite(volume_A3) or volume_A3 <= 0:
            raise ValueError("finite-size evidence requires a parent with positive 3D cell volume")
        evaluated_length_A = volume_A3 ** (1.0 / 3.0)
        matching_lengths = [
            index
            for index, length in enumerate(finite_size_extrapolation.supercell_lengths_A)
            if math.isclose(length, evaluated_length_A, rel_tol=1e-3, abs_tol=1e-3)
        ]
        if len(matching_lengths) != 1:
            raise ValueError(
                "finite_size_extrapolation must contain exactly one sample matching the "
                "evaluated parent supercell length"
            )
        sample_index = matching_lengths[0]
        sample_energy = finite_size_extrapolation.formation_energies_eV[sample_index]
        if not any(
            math.isclose(sample_energy, value, rel_tol=1e-6, abs_tol=1e-8)
            for value in energies.values()
        ):
            raise ValueError(
                "finite_size_extrapolation sample energy does not match an evaluated "
                "formation-energy vertex"
            )
        extrapolated_correction = (
            finite_size_extrapolation.corrected_formation_energy_eV - sample_energy
        )
        if finite_size_correction != 0 and not math.isclose(
            finite_size_correction,
            extrapolated_correction,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ValueError("finite_size_correction_eV disagrees with finite_size_extrapolation")
        finite_size_correction = _finite("inferred finite-size correction", extrapolated_correction)
    if not math.isfinite(vibrational_correction) or not math.isfinite(vibrational_entropy):
        raise ValueError("vibrational corrections must be finite")
    charged_correction = (
        0.0 if charged_evidence_typed is None else charged_evidence_typed.formation_correction_eV()
    )
    correction = (
        finite_size_correction + smearing_correction + vibrational_correction + charged_correction
    )
    free_energies = {vertex: value + correction for vertex, value in energies.items()}
    if not math.isfinite(correction) or any(
        not math.isfinite(value) for value in free_energies.values()
    ):
        raise ValueError("formation free energies and combined corrections must be finite")
    limitations: list[str] = []
    if magnetic_verdict == "consistent":
        limitations.append(CONSISTENT_MAGNETISM_LIMITATION)
    else:
        limitations.append(MAGNETISM_LIMITATION)
    limitations.append(CHEMICAL_POTENTIAL_LIMITATION)
    if charge == 0:
        limitations.append(CHARGE_LIMITATION)
    else:
        assert charged_evidence_typed is not None
        if charged_evidence_typed.quadrupole_correction_eV == 0:
            limitations.append(
                "Charged-defect correction uses an isotropic Makov-Payne image term; "
                "anisotropic quadrupole or higher-order finite-size corrections are not included."
            )
    if finite_size_correction == 0 and charged_evidence_typed is None:
        limitations.append(FINITE_SIZE_LIMITATION)
    if not correction_requested:
        limitations.append(THERMAL_LIMITATION)
    if smearing_correction == 0:
        limitations.append(SMEARING_LIMITATION)

    return ClassifiedDefectEnergy(
        config_id=config.config_id,
        classification=outcome.classification,
        method=host_method,
        stoichiometry_change=tuple(change.items()),
        formation_energy_eV_by_vertex=tuple(energies.items()),
        formation_energy_min_eV=min(energies.values()),
        formation_energy_max_eV=max(energies.values()),
        stoichiometry_conserving=not change,
        limitations=tuple(limitations),
        charge=charge,
        magnetic_verdict=magnetic_verdict,
        magnetic_reasons=magnetic_reasons,
        finite_size_correction_eV=finite_size_correction,
        finite_size_extrapolation=(
            finite_size_extrapolation
            if isinstance(finite_size_extrapolation, FiniteSizeExtrapolation)
            else None
        ),
        charged_formation_correction_eV=charged_correction,
        vibrational_free_energy_correction_eV=vibrational_correction,
        temperature_K=temperature_K,
        vibrational_entropy_correction_eV_K=vibrational_entropy,
        electronic_smearing_correction_eV=smearing_correction,
        formation_free_energy_eV_by_vertex=tuple(free_energies.items()),
        formation_free_energy_min_eV=min(free_energies.values()),
        formation_free_energy_max_eV=max(free_energies.values()),
    )


__all__ = ["ClassifiedDefectEnergy", "classified_defect_formation_energy"]
