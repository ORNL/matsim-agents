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

"""End-to-end cascade investigation from one configuration.

One run chains qualification-gate resolution, an adaptive cascade ensemble, surviving-defect
characterization, ensemble statistics, evidence-ledger records and a hypothesis revision.
Only exploratory execution is supported. The PKA energy is imposed and the protocol has not
been qualified, so no result here is a physical damage prediction.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from ase.calculators.calculator import Calculator
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from matsim_agents.backends.dft.qe_neb import QENebConfig
from matsim_agents.backends.mlip.config import MLIPConfig
from matsim_agents.core.contracts import EvidenceLevel
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.core.seeding import stream_seed
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.execution.ledger import (
    EvidenceLedger,
    EvidenceOutcome,
    EvidenceRecord,
    HypothesisRecord,
    HypothesisStatus,
    LedgerQuantity,
    MethodRecord,
)
from matsim_agents.execution.locking import exclusive_lock
from matsim_agents.science.cascade.qualification import (
    Check,
    Domain,
    Level,
    QualificationRecord,
    Query,
    Resolution,
    resolve_level,
)
from matsim_agents.science.irradiation.contracts import PKASpectrum
from matsim_agents.science.magnetism.survey import MagneticSurvey
from matsim_agents.workflows.radiation import cascade_study
from matsim_agents.workflows.radiation.cluster_kinetics import (
    ClusterKineticsSpec,
    run_cluster_kinetics,
    validate_source_mappings,
)
from matsim_agents.workflows.radiation.neb_execution import NebExecutionSpec
from matsim_agents.workflows.radiation.source_terms import (
    CascadeSourceSpec,
    InsufficientSourceCoverage,
    UnsupportedProductSource,
    build_cascade_sources,
)

Z_95 = 1.959963984540054
Classification = Literal["production", "exploratory"]
EXPLORATORY_LABEL = "exploratory_unqualified"
PRODUCTION_LABEL = "qualified_production"


class GateRefusal(PermissionError):
    """Production was requested without the qualification evidence to allow it."""


class MaterialSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    element: str = Field(min_length=1)
    lattice_parameter_A: float = Field(gt=0, allow_inf_nan=False)
    n_cells: StrictInt = Field(ge=2, description="Cubic conventional-cell repeats per axis.")
    counts: dict[str, StrictInt] | None = Field(
        default=None, description="Random substitutional alloy occupation; None means pure."
    )


class NuclearSourceSpec(BaseModel):
    """Run SPECTRA-PKA with a supplied flux or an OpenMC transport configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    spectra_pka_config: Path
    openmc_config: Path | None = None
    emission_offset_A: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    emission_justification: str | None = None


class PKASpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str | None = None
    energy_eV: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    spectrum_file: Path | None = None
    nuclear: NuclearSourceSpec | None = None
    direction: str = "iso"
    temperature_K: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _source(self) -> PKASpec:
        if (
            sum(source is not None for source in (self.energy_eV, self.spectrum_file, self.nuclear))
            != 1
        ):
            raise ValueError("specify exactly one of energy_eV, spectrum_file or nuclear")
        if (self.spectrum_file is not None or self.nuclear is not None) and self.symbol:
            raise ValueError("spectrum sources forbid symbol")
        return self


class DisplacementSpectrum(BaseModel):
    """A saved displacement spectrum or an explicitly resolved product spectrum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    channel: Literal["elastic", "inelastic", "reaction_products"]
    spectrum: PKASpectrum
    emission_offset_A: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    emission_justification: str | None = None

    @model_validator(mode="after")
    def _emission(self) -> DisplacementSpectrum:
        # Only entries with rate are sampled (zero-rate entries keep their spectrum positions).
        emitted = any(
            s.product_kind == "emitted_light_ion" and s.total_rate > 0
            for s in self.spectrum.spectra
        )
        if emitted and (
            self.channel != "reaction_products"
            or self.emission_offset_A is None
            or not self.emission_justification
            or not self.emission_justification.strip()
        ):
            raise ValueError("emitted products require an explicit offset and justification")
        if not emitted and (self.emission_offset_A is not None or self.emission_justification):
            raise ValueError("emission settings require emitted products")
        return self


class PhaseDurations(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ballistic_fs: float = Field(default=200.0, gt=0)
    thermal_spike_fs: float = Field(default=2000.0, gt=0)
    cooling_fs: float = Field(default=5000.0, gt=0)


class PhaseStepControl(BaseModel):
    """Explicit integration limits for one cascade phase."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_displacement_A: float = Field(gt=0, allow_inf_nan=False)
    dt_min_fs: float = Field(gt=0, allow_inf_nan=False)
    dt_max_fs: float = Field(gt=0, allow_inf_nan=False)
    max_steps: StrictInt = Field(default=1_000_000, ge=1)

    @model_validator(mode="after")
    def _bounds(self) -> PhaseStepControl:
        if self.dt_min_fs > self.dt_max_fs:
            raise ValueError("dt_min_fs must not exceed dt_max_fs")
        return self


class CascadeStepControls(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ballistic: PhaseStepControl
    thermal_spike: PhaseStepControl
    cooling: PhaseStepControl


class EnsembleSpec(BaseModel):
    """Adaptive sample size: N ~ (1.96 sd / (w |mean|))^2 for relative half-width ``w``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    initial_realizations: StrictInt = Field(ge=2)
    max_realizations: StrictInt = Field(ge=2)
    relative_ci_half_width: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _ordered(self) -> EnsembleSpec:
        if self.max_realizations < self.initial_realizations:
            raise ValueError("max_realizations must be >= initial_realizations")
        return self


class PotentialSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["emt", "eam_fs", "mlip"] = Field(description="ASE calculator backend.")
    checkpoint: str = Field(min_length=1, description="Identity the qualification record names.")
    potential_file: Path | None = None
    mlip: MLIPConfig | None = None
    short_range: Literal["none", "zbl"] = "none"
    native_short_range: bool | None = None
    short_range_justification: str | None = None
    precision: str = "float64"
    qualification_record: Path | None = None

    @model_validator(mode="after")
    def _potential_identity(self) -> PotentialSpec:
        if self.backend == "eam_fs":
            if self.potential_file is None:
                raise ValueError("eam_fs requires potential_file")
            if len(self.checkpoint) != 71 or not self.checkpoint.startswith("sha256:"):
                raise ValueError("eam_fs checkpoint must be sha256:<64 lowercase hex digits>")
            if any(c not in "0123456789abcdef" for c in self.checkpoint[7:]):
                raise ValueError("eam_fs checkpoint must be sha256:<64 lowercase hex digits>")
            if self.short_range != "none":
                raise ValueError("eam_fs supports only the original potential without added ZBL")
            if self.precision != "float64":
                raise ValueError("eam_fs requires precision float64")
        elif self.potential_file is not None:
            raise ValueError("potential_file is only supported for eam_fs")
        if self.backend == "mlip":
            if self.mlip is None:
                raise ValueError("mlip backend requires an MLIP configuration")
            if self.checkpoint != self.mlip.model_identifier():
                raise ValueError("mlip checkpoint must match the configured model identity")
            if self.native_short_range is None:
                raise ValueError("MLIP requires an explicit native_short_range declaration")
            if self.native_short_range and self.short_range == "zbl":
                raise ValueError("cannot add ZBL to a model with native short-range repulsion")
            if self.short_range == "zbl" and not (
                self.short_range_justification and self.short_range_justification.strip()
            ):
                raise ValueError("MLIP additive ZBL requires an explicit justification")
        elif self.mlip is not None or self.native_short_range is not None:
            raise ValueError("mlip and native_short_range are only supported for the mlip backend")
        return self


class HypothesisSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)


class SpectrumCoverageSpec(BaseModel):
    """Bounds for supplementary coverage, independent of the statistical ensemble."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    coverage_cascades: StrictInt = Field(ge=1)
    strategy: Literal["legacy", "rate_first"] = "legacy"
    max_failed_attempts_per_bin: StrictInt = Field(default=2, ge=1)


class PromotedCascadeSpec(BaseModel):
    """Short-range policy for cascades using a promoted MLIP."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    native_short_range: bool
    short_range: Literal["none", "zbl"]
    short_range_justification: str | None = None

    @model_validator(mode="after")
    def _short_range(self) -> PromotedCascadeSpec:
        if self.native_short_range and self.short_range == "zbl":
            raise ValueError("cannot add ZBL to a model with native short-range repulsion")
        if self.short_range == "zbl" and not (
            self.short_range_justification and self.short_range_justification.strip()
        ):
            raise ValueError("MLIP additive ZBL requires an explicit justification")
        return self


class DefectDiscoverySpec(BaseModel):
    """Explicit limits for defect labelling and NEB preparation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active_learning_config_file: Path
    max_dft_candidates: StrictInt = Field(ge=3)
    rare_bin_quota: StrictInt = Field(ge=1)
    high_damage_quota: StrictInt = Field(ge=1)
    max_neb_preparations: StrictInt = Field(ge=1)
    neb: QENebConfig
    magnetic_survey: MagneticSurvey
    magnetic_nn_cutoff_A: float = Field(gt=0, allow_inf_nan=False)
    promoted_cascade: PromotedCascadeSpec | None = None
    neb_execution: NebExecutionSpec | None = None

    @model_validator(mode="after")
    def _quotas(self) -> DefectDiscoverySpec:
        if self.rare_bin_quota + self.high_damage_quota >= self.max_dft_candidates:
            raise ValueError("the DFT candidate budget must leave at least one uncertainty slot")
        return self


class IntegratedCascadeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    campaign_id: str = Field(min_length=1)
    classification: Classification
    seed: StrictInt = 0
    material: MaterialSpec
    pka: PKASpec
    phases: PhaseDurations = PhaseDurations()
    step_controls: CascadeStepControls | None = None
    ensemble: EnsembleSpec
    potential: PotentialSpec
    hypothesis: HypothesisSpec
    spectrum_coverage: SpectrumCoverageSpec | None = None
    defect_discovery: DefectDiscoverySpec | None = None
    cascade_sources: CascadeSourceSpec | None = None
    cluster_kinetics: ClusterKineticsSpec | None = None

    @model_validator(mode="after")
    def _coverage_requires_spectrum(self) -> IntegratedCascadeConfig:
        if (
            self.spectrum_coverage is not None
            and self.pka.spectrum_file is None
            and self.pka.nuclear is None
        ):
            raise ValueError("spectrum_coverage requires a saved PKA spectrum")
        if self.defect_discovery is not None and self.spectrum_coverage is None:
            raise ValueError("defect_discovery requires spectrum_coverage")
        if (
            self.cascade_sources is not None
            and self.pka.spectrum_file is None
            and self.pka.nuclear is None
        ):
            raise ValueError("cascade_sources requires a saved PKA spectrum")
        if self.cluster_kinetics is not None:
            if self.cascade_sources is None:
                raise ValueError("cluster_kinetics requires cascade_sources")
            validate_source_mappings(self.cluster_kinetics, self.cascade_sources)
            if self.cluster_kinetics.neb_mappings and (
                self.defect_discovery is None or self.defect_discovery.neb_execution is None
            ):
                raise ValueError("cluster kinetics NEB mappings require checked NEB execution")
        return self

    @classmethod
    def from_yaml(cls, path: str | os.PathLike) -> IntegratedCascadeConfig:
        cfg = cls.model_validate(load_yaml_mapping(path))
        updates = {}
        for field in ("qualification_record", "potential_file"):
            value = getattr(cfg.potential, field)
            if value is not None and not value.is_absolute():
                updates[field] = (Path(path).parent / value).resolve()
        if cfg.potential.mlip is not None:
            mlip = cfg.potential.mlip.with_resolved_paths(Path(path).parent)
            updates["mlip"] = mlip
            updates["checkpoint"] = mlip.model_identifier()
        if updates:
            cfg = cfg.model_copy(update={"potential": cfg.potential.model_copy(update=updates)})
        spectrum = cfg.pka.spectrum_file
        if spectrum is not None and not spectrum.is_absolute():
            cfg = cfg.model_copy(
                update={
                    "pka": cfg.pka.model_copy(
                        update={"spectrum_file": (Path(path).parent / spectrum).resolve()}
                    )
                }
            )
        if cfg.pka.nuclear is not None:
            nuclear = cfg.pka.nuclear
            nuclear_updates = {}
            for name in ("spectra_pka_config", "openmc_config"):
                value = getattr(nuclear, name)
                if value is not None and not value.is_absolute():
                    nuclear_updates[name] = (Path(path).parent / value).resolve()
            if nuclear_updates:
                cfg = cfg.model_copy(
                    update={
                        "pka": cfg.pka.model_copy(
                            update={"nuclear": nuclear.model_copy(update=nuclear_updates)}
                        )
                    }
                )
        if cfg.defect_discovery is not None:
            al_path = cfg.defect_discovery.active_learning_config_file
            neb = cfg.defect_discovery.neb
            neb_updates = {}
            for name in ("pseudo_dir", "pseudo_manifest"):
                value = getattr(neb, name)
                if value is not None and not Path(value).is_absolute():
                    neb_updates[name] = str((Path(path).parent / value).resolve())
            discovery_updates = {}
            if not al_path.is_absolute():
                discovery_updates["active_learning_config_file"] = (
                    Path(path).parent / al_path
                ).resolve()
            if neb_updates:
                discovery_updates["neb"] = neb.model_copy(update=neb_updates)
            if discovery_updates:
                cfg = cfg.model_copy(
                    update={
                        "defect_discovery": cfg.defect_discovery.model_copy(
                            update=discovery_updates
                        )
                    }
                )
        return cfg


def load_qualification_record(path: Path) -> QualificationRecord:
    raw = json.loads(Path(path).read_text())
    domain = raw["domain"]
    for check in raw["checks"]:
        if not isinstance(check["passed"], bool):
            raise ValueError(
                f"{path}: qualification check {check['name']!r} must have a boolean 'passed'"
            )
    return QualificationRecord(
        checkpoint=raw["checkpoint"],
        domain=Domain(
            elements=frozenset(domain["elements"]),
            temperature_K=tuple(domain["temperature_K"]),
            recoil_energy_eV=tuple(domain["recoil_energy_eV"]),
            n_atoms=tuple(domain["n_atoms"]),
            precision=domain["precision"],
            short_range_model=domain["short_range_model"],
        ),
        checks=tuple(
            Check(
                name=c["name"],
                passed=c["passed"],
                criterion=c["criterion"],
                value=c.get("value"),
                dataset=c["dataset"],
            )
            for c in raw["checks"]
        ),
    )


def _n_atoms(material: MaterialSpec) -> int:
    sites = {"bcc": 2, "fcc": 4}[
        {"Fe": "bcc", "W": "bcc", "Cr": "bcc", "Cu": "fcc", "Ni": "fcc", "Al": "fcc"}[
            material.element
        ]
    ]
    return sites * material.n_cells**3


def resolve_gate(cfg: IntegratedCascadeConfig) -> Resolution:
    """Resolve the qualification level of this exact query; no record means UNASSESSED."""
    if cfg.pka.spectrum_file is not None or cfg.pka.nuclear is not None:
        return Resolution(
            Level.UNASSESSED,
            ("spectrum-sampled events have not been individually qualified",),
            {},
        )
    path = cfg.potential.qualification_record
    if path is None or not Path(path).is_file():
        return Resolution(
            Level.UNASSESSED,
            (f"no qualification record for checkpoint {cfg.potential.checkpoint!r}",),
            {},
        )
    record = load_qualification_record(Path(path))
    assert cfg.pka.energy_eV is not None
    elements = set(cfg.material.counts or {cfg.material.element: 1})
    query = Query(
        elements=frozenset(elements | {cfg.pka.symbol or cfg.material.element}),
        temperature_K=cfg.pka.temperature_K,
        recoil_energy_eV=cfg.pka.energy_eV,
        n_atoms=_n_atoms(cfg.material),
        precision=cfg.potential.precision,
        short_range_model=cfg.potential.short_range,
    )
    return resolve_level(record, query, checkpoint=cfg.potential.checkpoint)


def classify(cfg: IntegratedCascadeConfig, resolution: Resolution) -> str:
    """Only exploratory execution is supported, regardless of record assertions."""
    if cfg.classification == "production":
        if resolution.level < Level.CASCADE_QUALIFIED:
            missing = "; ".join(resolution.reasons or ("no evidence",))
            raise GateRefusal(
                f"production requires CASCADE_QUALIFIED, "
                f"model is {resolution.level.name}: {missing}"
            )
        raise GateRefusal("this integration is exploratory only; production is not supported")
    return EXPLORATORY_LABEL


def required_realizations(values: list[float], relative_half_width: float) -> int | None:
    """N for a 95% CI of +-w|mean|; None when the mean is zero (formula inapplicable)."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    if mean == 0.0:
        return None
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return max(2, math.ceil((Z_95 * math.sqrt(var) / (relative_half_width * abs(mean))) ** 2))


def build_calculator(spec: PotentialSpec, *, mlip_calculator: Calculator | None = None):
    if spec.backend == "emt":
        from ase.calculators.emt import EMT

        base = EMT()
        native = False
        justification = (
            "EMT verification potential; software integration check only, no cascade physics"
        )
    elif spec.backend == "eam_fs":
        from ase.calculators.eam import EAM

        assert spec.potential_file is not None
        actual = f"sha256:{sha256_file(spec.potential_file)}"
        if actual != spec.checkpoint:
            raise ValueError(
                f"potential file checksum mismatch: expected {spec.checkpoint}, got {actual}"
            )
        base = EAM(potential=str(spec.potential_file), form="fs")
        native = False
        justification = "Original EAM/FS potential, without an added short-range correction."
    elif spec.backend == "mlip":
        assert spec.mlip is not None
        assert spec.native_short_range is not None
        base = mlip_calculator if mlip_calculator is not None else spec.mlip.build_calculator()
        native = spec.native_short_range
        justification = spec.short_range_justification or (
            "MLIP collision behaviour is not qualified."
        )
    else:  # pragma: no cover - the Literal forbids it
        raise ValueError(f"unsupported backend {spec.backend!r}")
    from matsim_agents.science.cascade.zbl import build_short_range_calculator

    calculator, model = build_short_range_calculator(
        base,
        native_short_range=native,
        additive_zbl=spec.short_range == "zbl",
        justification=justification,
    )
    return calculator, model


def _plan(cfg: IntegratedCascadeConfig) -> list[dict]:
    """All potential tasks up front so seeds never depend on the stopping decision."""
    m = cfg.material
    counts = dict(m.counts) if m.counts else None
    tasks = cascade_study.plan_cascades(
        "integrated",
        m.element,
        m.lattice_parameter_A,
        [m.n_cells],
        cfg.pka.energy_eV,
        cfg.ensemble.max_realizations,
        cfg.potential.short_range,
        counts_for=(lambda n, c=counts: c) if counts else None,
        pka_symbol=cfg.pka.symbol,
        temperature_K=cfg.pka.temperature_K,
        base_seed=cfg.seed,
    )
    durations = (cfg.phases.ballistic_fs, cfg.phases.thermal_spike_fs, cfg.phases.cooling_fs)
    for task in tasks:
        task["direction"] = cfg.pka.direction
        task["phase_durations_fs"] = list(durations)
        if cfg.step_controls is not None:
            task["step_controls"] = cfg.step_controls.model_dump(mode="json")
        if cfg.spectrum_coverage is not None or (
            cfg.cascade_sources is not None
            and (
                cfg.cascade_sources.pair_source is not None
                or cfg.cascade_sources.species_interstitial_sources
                or cfg.cascade_sources.species_substitutional_sources
            )
        ):
            task["retain_defect_structures"] = True
    return tasks


def read_discovery_approval(out_dir: Path) -> dict[str, Any] | None:
    path = Path(out_dir) / "defect_discovery" / "approval.json"
    if not path.is_file():
        return None
    approval = json.loads(path.read_text())
    if (
        not isinstance(approval, dict)
        or not isinstance(approval.get("approved_by"), str)
        or not approval["approved_by"].strip()
        or not isinstance(approval.get("execution_fingerprint"), str)
        or not isinstance(approval.get("max_dft_attempts"), int)
        or isinstance(approval["max_dft_attempts"], bool)
        or approval["max_dft_attempts"] < 1
    ):
        raise ValueError(f"{path}: invalid cascade discovery approval")
    return approval


def run_investigation(
    cfg: IntegratedCascadeConfig,
    out_dir: str | os.PathLike,
    *,
    dispatch: bool = False,
    approved_by: str | None = None,
    neb_approved_by: str | None = None,
) -> dict[str, Any]:
    """Execute the full chain and return the report (also written to ``report.json``)."""
    if neb_approved_by and not dispatch:
        raise ValueError("NEB approval requires dispatch=True")
    if neb_approved_by and (
        cfg.defect_discovery is None or cfg.defect_discovery.neb_execution is None
    ):
        raise ValueError("NEB approval requires defect_discovery.neb_execution")
    if cfg.defect_discovery is not None:
        with exclusive_lock(Path(out_dir) / ".cascade-discovery.lock", timeout=0):
            return _run_investigation(
                cfg,
                out_dir,
                dispatch=dispatch,
                approved_by=approved_by,
                neb_approved_by=neb_approved_by,
            )
    return _run_investigation(
        cfg, out_dir, dispatch=dispatch, approved_by=approved_by, neb_approved_by=neb_approved_by
    )


def _run_investigation(
    cfg: IntegratedCascadeConfig,
    out_dir: str | os.PathLike,
    *,
    dispatch: bool,
    approved_by: str | None,
    neb_approved_by: str | None = None,
    mlip_calculator: Calculator | None = None,
    feedback_round: bool = False,
) -> dict[str, Any]:
    if cfg.pka.nuclear is not None:
        raise ValueError("nuclear sources must be prepared by the campaign runner before cascades")
    out = Path(out_dir)
    tasks_dir = out / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    resolution = resolve_gate(cfg)
    gate = {
        "level": resolution.level.name,
        "reasons": list(resolution.reasons),
        "missing": {k: list(v) for k, v in resolution.missing.items()},
    }
    atomic_write_text(out / "gate.json", json.dumps(gate, indent=2))
    label = classify(cfg, resolution)  # raises GateRefusal; gate.json records why

    al_config = None
    al_config_sha256 = None
    if cfg.defect_discovery is not None:
        from matsim_agents.workflows.radiation.defect_discovery import validate_al_config

        spec = cfg.defect_discovery
        al_config_sha256 = sha256_file(spec.active_learning_config_file)
        al_config = validate_al_config(
            spec.active_learning_config_file,
            minimum_candidates=spec.rare_bin_quota + spec.high_damage_quota + 1,
            spin_count=(
                3
                if set(spec.magnetic_survey.elements)
                & set(cfg.material.counts or {cfg.material.element: 1})
                else 1
            ),
        )
        if al_config.loop.n_iterations > 1 and spec.promoted_cascade is None:
            raise ValueError("multiple discovery rounds require a promoted_cascade policy")

    spectrum = None
    spectrum_sha256 = None
    spectrum_channel = None
    emission_offset_A = None
    if cfg.pka.spectrum_file is not None:
        spectrum_sha256 = sha256_file(cfg.pka.spectrum_file)
        source = DisplacementSpectrum.model_validate_json(cfg.pka.spectrum_file.read_text())
        spectrum = source.spectrum
        spectrum_channel = source.channel
        emission_offset_A = source.emission_offset_A
        if spectrum.provenance.numerical_validation.value == "STRUCTURALLY_INVALID":
            raise ValueError("spectrum provenance reports structurally invalid data")
        counts = cfg.material.counts or {cfg.material.element: _n_atoms(cfg.material)}
        total = sum(counts.values())
        composition = {element: count / total for element, count in counts.items()}
        if set(composition) != set(spectrum.scenario.composition) or any(
            not math.isclose(fraction, spectrum.scenario.composition[element], abs_tol=1e-6)
            for element, fraction in composition.items()
        ):
            raise ValueError("spectrum composition does not match the simulated material")
        for entry in spectrum.spectra:
            if spectrum_channel == "reaction_products":
                if (
                    entry.parent is None
                    or entry.parent.mass_number is None
                    or entry.parent.element not in counts
                    or entry.species.mass_number is None
                    or entry.product_kind is None
                    or not entry.reaction
                ):
                    raise ValueError("reaction product lacks explicit parent, isotope or channel")
                if entry.product_kind == "displacement" and entry.parent != entry.species:
                    raise ValueError("displacement products must preserve the parent isotope")
                if entry.product_kind == "transmutation_daughter" and entry.parent == entry.species:
                    raise ValueError("transmutation daughters must differ from the parent isotope")
                if entry.product_kind == "emitted_light_ion" and entry.species.element not in {
                    "H",
                    "He",
                }:
                    raise ValueError("emitted light ions must be H or He")
                continue
            if (
                entry.parent is None
                or entry.parent.mass_number is None
                or entry.parent != entry.species
            ):
                raise ValueError(
                    f"spectrum species {entry.species.key} does not identify an unchanged isotope"
                )
            if entry.species.element not in counts or entry.species.element in {"H", "He"}:
                raise ValueError(
                    f"spectrum species {entry.species.key} is not a supported lattice recoil"
                )

    if cfg.potential.backend == "mlip":
        assert cfg.potential.mlip is not None
        elements = set(cfg.material.counts or {cfg.material.element: 1})
        if spectrum is not None:
            elements.update(entry.species.element for entry in spectrum.spectra)
        missing = cfg.potential.mlip.unsupported_elements(elements)
        if missing:
            raise ValueError(f"potential does not cover elements: {', '.join(sorted(missing))}")
    from matsim_agents.workflows.radiation.cascade_workers import cascade_task, payload, pool

    if mlip_calculator is not None or cfg.potential.backend != "mlip":
        from matsim_agents.backends.mlip.pool import MLIPWorkerPool

        cascade_pool = MLIPWorkerPool()
    else:
        cascade_pool = pool()
    if cascade_pool.uses_workers:
        from matsim_agents.science.cascade.zbl import ShortRangeModel

        if cfg.potential.short_range == "zbl":
            if cfg.potential.native_short_range:
                raise ValueError("native short range and additive ZBL double count")
            short_range_model = ShortRangeModel(
                "additive_zbl",
                0.8,
                1.6,
                False,
                cfg.potential.short_range_justification
                or "MLIP collision behaviour is not qualified.",
                (),
            )
        else:
            short_range_model = ShortRangeModel(
                "native" if cfg.potential.native_short_range else "none",
                None,
                None,
                bool(cfg.potential.native_short_range),
                cfg.potential.short_range_justification
                or "MLIP collision behaviour is not qualified.",
                ()
                if cfg.potential.native_short_range
                else ("no short-range correction: unqualified in the collision regime",),
            )
        calculator = None
    else:
        calculator, short_range_model = build_calculator(
            cfg.potential, mlip_calculator=mlip_calculator
        )
    if cfg.potential.backend == "eam_fs":
        elements = set(cfg.material.counts or {cfg.material.element: 1})
        elements.add(cfg.pka.symbol or cfg.material.element)
        if spectrum is not None:
            elements.update(entry.species.element for entry in spectrum.spectra)
        if calculator is None:
            raise ValueError(
                "parallel cascades are implemented for MLIP and UMA backends, not EAM/FS"
            )
        missing = elements - set(calculator.elements)
        if missing:
            raise ValueError(f"potential does not cover elements: {', '.join(sorted(missing))}")
    calculators = None if calculator is None else {cfg.potential.short_range: calculator}
    tasks = _plan(cfg)
    config_identity = cfg.model_dump(
        mode="json", exclude={"pka": {"spectrum_file"}} if spectrum is None else None
    )
    config_identity["pka"].pop("nuclear", None)
    if cfg.step_controls is None:
        config_identity.pop("step_controls")
    if spectrum is not None:
        config_identity["spectrum_pka_placement"] = "central-40-percent-v1"
    mlip_file_sha256 = None
    if cfg.potential.mlip is not None:
        mlip_file_sha256 = {
            str(path): sha256_file(path) for path in cfg.potential.mlip.model_files()
        }
        config_identity["mlip_file_sha256"] = mlip_file_sha256
    if cfg.spectrum_coverage is None:
        config_identity.pop("spectrum_coverage")
    elif cfg.spectrum_coverage.strategy == "legacy":
        config_identity["spectrum_coverage"].pop("strategy")
        config_identity["spectrum_coverage"].pop("max_failed_attempts_per_bin")
    if cfg.defect_discovery is None:
        config_identity.pop("defect_discovery")
    else:
        from matsim_agents.workflows.active_learning.dft_protocol import (
            path_identity,
            scientific_dft_payload,
        )

        assert al_config is not None
        models = [al_config.mlip] + [
            al_config.mlip.ensemble_member(member) for member in al_config.mlip.ensemble_models
        ]
        config_identity["active_learning_config_sha256"] = al_config_sha256
        config_identity["active_learning_model_files"] = {
            str(path): sha256_file(path) for model in models for path in model.model_files()
        }
        config_identity["active_learning_dft"] = scientific_dft_payload(
            al_config.dft, set(cfg.material.counts or {cfg.material.element: 1})
        )
        config_identity["active_learning_reference_files"] = {
            name: path_identity(getattr(al_config.trainer, name))
            for name in ("validation_set", "validation_reference_set")
        }
        validation_set = al_config.trainer.validation_set
        if validation_set is not None:
            config_identity["active_learning_reference_files"]["validation_sidecar"] = (
                path_identity(validation_set.with_suffix(validation_set.suffix + ".manifest.json"))
            )
        references = al_config.trainer.training_references
        if references is not None:
            config_identity["active_learning_reference_files"]["training_manifest"] = path_identity(
                references.manifest
            )
    if cfg.cluster_kinetics is None:
        config_identity.pop("cluster_kinetics")
    else:
        if not cfg.cluster_kinetics.species_source_classes:
            config_identity["cluster_kinetics"].pop("species_source_classes")
        if not cfg.cluster_kinetics.pair_source_classes:
            config_identity["cluster_kinetics"].pop("pair_source_classes")
            for mapping in config_identity["cluster_kinetics"]["neb_mappings"]:
                mapping.pop("pair_class")
                mapping.pop("representative_justification")
    if cfg.cascade_sources is not None:
        if cfg.cascade_sources.pair_source is None:
            config_identity["cascade_sources"].pop("pair_source")
        if not cfg.cascade_sources.species_interstitial_sources:
            config_identity["cascade_sources"].pop("species_interstitial_sources")
        if not cfg.cascade_sources.species_substitutional_sources:
            config_identity["cascade_sources"].pop("species_substitutional_sources")
    fingerprint = sha256_json(
        config_identity
        if spectrum is None
        else {"config": config_identity, "spectrum_sha256": spectrum_sha256}
    )
    if cfg.defect_discovery is not None and dispatch:
        assert al_config is not None and al_config.loop.max_dft_calculations is not None
        prior = read_discovery_approval(out)
        if prior is not None:
            if (
                prior["execution_fingerprint"] != fingerprint
                or prior["max_dft_attempts"] != al_config.loop.max_dft_calculations
            ):
                raise ValueError("cascade discovery approval does not match the campaign inputs")
            if approved_by and approved_by.strip() != prior["approved_by"]:
                raise ValueError("cascade discovery was approved by a different approver")
            approved_by = prior["approved_by"]
        else:
            if not approved_by or not approved_by.strip():
                raise PermissionError("cascade DFT dispatch requires an explicit approver")
            approved_by = approved_by.strip()
            atomic_write_text(
                out / "defect_discovery" / "approval.json",
                json.dumps(
                    {
                        "approved_by": approved_by,
                        "execution_fingerprint": fingerprint,
                        "max_dft_attempts": al_config.loop.max_dft_calculations,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )

    records: list[dict] = []
    stopping = "budget_exhausted"
    required: int | None = None

    def run_batch(batch: list[dict]) -> list[dict]:
        for task in batch:
            task["qualification"] = label
            task["execution_fingerprint"] = fingerprint
            if spectrum is not None:
                task["spectrum_sha256"] = spectrum_sha256
                task["spectrum_channel"] = spectrum_channel
                if emission_offset_A is not None:
                    task["emission_offset_A"] = emission_offset_A
        if not cascade_pool.uses_workers:
            assert calculators is not None
            return [
                cascade_study.run_task(task, calculators, tasks_dir)
                if spectrum is None
                else cascade_study.run_task(task, calculators, tasks_dir, spectrum=spectrum)
                for task in batch
            ]
        outcomes = cascade_pool.map(
            cascade_task,
            [payload(cfg, task, tasks_dir, cfg.pka.spectrum_file, fingerprint) for task in batch],
        )
        result = []
        for outcome in outcomes:
            if outcome.error is not None:
                raise outcome.error
            result.append(outcome.value)
        return result

    next_task = 0
    while next_task < len(tasks):
        width = cfg.ensemble.initial_realizations if not records else cascade_pool.concurrency
        batch = tasks[next_task : next_task + width]
        next_task += len(batch)
        records.extend(run_batch(batch))
        if len(records) >= cfg.ensemble.initial_realizations:
            usable_so_far = [r for r in records if r["numerically_stable"] and r["boundary_ok"]]
            required = required_realizations(
                [float(r["n_frenkel_pairs"]) for r in usable_so_far],
                cfg.ensemble.relative_ci_half_width,
            )
            if required is not None and len(usable_so_far) >= required:
                stopping = "target_met"
                break

    coverage_records: list[dict] = []
    if cfg.spectrum_coverage is not None:
        assert spectrum is not None
        bins = [
            (si, bi, rate)
            for si, entry in enumerate(spectrum.spectra)
            for bi, rate in enumerate(entry.rates)
            if rate > 0
        ]
        observed = Counter(
            tuple(record["spectrum_bin"])
            for record in records
            if record["numerically_stable"] and record["boundary_ok"]
        )
        minimum = (
            cfg.cascade_sources.minimum_bin_realizations if cfg.cascade_sources is not None else 1
        )
        rate_first = cfg.spectrum_coverage.strategy == "rate_first"
        ordered_bins = sorted(
            bins, key=lambda item: (-item[2] if rate_first else item[2], item[0], item[1])
        )
        failed_attempts: Counter[tuple[int, int]] = Counter()
        coverage_tasks = cascade_study.plan_cascades(
            "integrated-coverage",
            cfg.material.element,
            cfg.material.lattice_parameter_A,
            [cfg.material.n_cells],
            None,
            cfg.spectrum_coverage.coverage_cascades,
            cfg.potential.short_range,
            counts_for=(lambda n, c=dict(cfg.material.counts): c) if cfg.material.counts else None,
            temperature_K=cfg.pka.temperature_K,
            base_seed=cfg.seed,
            first_id=cfg.ensemble.max_realizations,
        )
        task_index = 0
        while task_index < len(coverage_tasks):
            batch: list[dict] = []
            reserved: Counter[tuple[int, int]] = Counter()
            for task in coverage_tasks[task_index : task_index + cascade_pool.concurrency]:
                target = next(
                    (
                        entry
                        for entry in ordered_bins
                        if observed[(entry[0], entry[1])] + reserved[(entry[0], entry[1])] < minimum
                        and (
                            not rate_first
                            or failed_attempts[(entry[0], entry[1])]
                            < cfg.spectrum_coverage.max_failed_attempts_per_bin
                        )
                    ),
                    None,
                )
                if target is None:
                    break
                si, bi, _ = target
                reserved[(si, bi)] += 1
                task.update(
                    direction=cfg.pka.direction,
                    phase_durations_fs=[
                        cfg.phases.ballistic_fs,
                        cfg.phases.thermal_spike_fs,
                        cfg.phases.cooling_fs,
                    ],
                    retain_defect_structures=True,
                    target_spectrum_bin=[si, bi],
                )
                if cfg.step_controls is not None:
                    task["step_controls"] = cfg.step_controls.model_dump(mode="json")
                batch.append(task)
            if not batch:
                break
            task_index += len(batch)
            done = run_batch(batch)
            coverage_records.extend(done)
            for record in done:
                key = tuple(record["spectrum_bin"])
                if record["numerically_stable"] and record["boundary_ok"]:
                    observed[key] += 1
                else:
                    failed_attempts[key] += 1

    usable = [r for r in records if r["numerically_stable"] and r["boundary_ok"]]
    excluded = [
        {
            "id": r["id"],
            "reasons": (["numerically unstable"] if not r["numerically_stable"] else [])
            + r["boundary_findings"],
        }
        for r in records
        if r not in usable
    ]
    values = [float(r["n_frenkel_pairs"]) for r in usable]
    mean, sem = cascade_study.mean_sem(values) if values else (float("nan"), float("nan"))
    if required is None and values:
        required = required_realizations(values, cfg.ensemble.relative_ci_half_width)

    def finite(x: float) -> float | None:
        return float(x) if math.isfinite(x) else None

    statistics = {
        "observable": "surviving_frenkel_pairs",
        "n_run": len(records),
        "n_usable": len(usable),
        "n_excluded": len(excluded),
        "mean": finite(mean),
        "sem": finite(sem),
        "required_realizations_95": required,
        "stopping": stopping if values else "no_usable_realizations",
        "statement": (
            "boundary-contaminated and unstable runs are excluded from the statistics and "
            "retained as qualification evidence"
        ),
    }

    recoil_label = (
        f"{cfg.pka.energy_eV:g}eV"
        if cfg.pka.energy_eV is not None
        else f"spectrum-{spectrum_sha256}"
    )
    subject = f"{cfg.campaign_id}:{cfg.material.element}-{recoil_label}"
    method = MethodRecord(
        backend=cfg.potential.backend,
        model=cfg.potential.checkpoint,
        model_sha256=(cfg.potential.checkpoint[7:] if cfg.potential.backend == "eam_fs" else None),
        settings={
            "short_range": short_range_model.policy,
            "phase_durations_fs": [
                cfg.phases.ballistic_fs,
                cfg.phases.thermal_spike_fs,
                cfg.phases.cooling_fs,
            ],
            "temperature_K": cfg.pka.temperature_K,
            "n_cells": cfg.material.n_cells,
            "qualification": label,
            "spectrum_sha256": spectrum_sha256,
            "spectrum_channel": spectrum_channel,
            **({"mlip_file_sha256": mlip_file_sha256} if mlip_file_sha256 is not None else {}),
        },
    )
    ledger = EvidenceLedger(out / "ledger.jsonl")
    assumptions = [
        f"classification: {label}",
        (
            "PKA energy imposed by configuration; no nuclear data"
            if spectrum is None
            else (
                "PKA spectrum and reaction channel supplied by the user; "
                "not independently validated"
            )
        ),
        *(
            [
                "isotope-specific masses and isotope site assignments are not modelled",
                "excluded trajectories can bias spectrum-averaged defect statistics",
            ]
            if spectrum is not None
            else []
        ),
        "initial velocities are sampled without equilibrium MD; electronic stopping is off",
        *short_range_model.assumptions,
    ]
    input_hashes = {"pka_spectrum": spectrum_sha256} if spectrum_sha256 is not None else {}
    if values:
        evidence = EvidenceRecord(
            kind="property",
            subject=subject,
            campaign_id=cfg.campaign_id,
            method=method,
            evidence_level=(
                EvidenceLevel.MLIP_PREDICTION
                if cfg.potential.backend == "mlip"
                else EvidenceLevel.EMPIRICAL_POTENTIAL_PREDICTION
            ),
            input_sha256=input_hashes,
            outcome=EvidenceOutcome.MEASURED,
            values=[
                LedgerQuantity(name="surviving_frenkel_pairs_mean", value=mean, unit="count"),
                LedgerQuantity(name="n_realizations", value=float(len(usable)), unit="count"),
                *(
                    [LedgerQuantity(name="surviving_frenkel_pairs_sem", value=sem, unit="count")]
                    if math.isfinite(sem)
                    else []
                ),
            ],
            uncertainties={"standard_error": sem} if math.isfinite(sem) else {},
            physical_assumptions=assumptions,
        )
    else:
        evidence = EvidenceRecord(
            kind="property",
            subject=subject,
            campaign_id=cfg.campaign_id,
            method=method,
            evidence_level=(
                EvidenceLevel.MLIP_PREDICTION
                if cfg.potential.backend == "mlip"
                else EvidenceLevel.EMPIRICAL_POTENTIAL_PREDICTION
            ),
            input_sha256=input_hashes,
            outcome=EvidenceOutcome.FAILED_TO_COMPUTE,
            failure_reason="no numerically stable, boundary-clean realization",
            physical_assumptions=assumptions,
        )
    stored = ledger.append(evidence)

    status = HypothesisStatus.UNRESOLVED if values else HypothesisStatus.PROPOSED
    proposed = [
        f"{level}: obtain {', '.join(names)}" for level, names in resolution.missing.items()
    ] or (
        ["none: the qualification domain covers this query"]
        if resolution.level >= Level.CASCADE_QUALIFIED
        else ["obtain a qualification record for this exact potential and domain"]
    )
    revision = ledger.append(
        HypothesisRecord(
            hypothesis_id=cfg.hypothesis.hypothesis_id,
            campaign_id=cfg.campaign_id,
            claim_type="property",
            scientific_claim=cfg.hypothesis.claim,
            falsifiable_prediction=None,
            status=status,
            evidence_ids=[stored.evidence_id],
            support_level=ledger.support_level([stored.evidence_id]),
            scientific_rationale=(
                f"Deterministic: {label} ensemble of {len(usable)} usable / {len(records)} run "
                f"cascades; stopping={statistics['stopping']}. Not a physical damage prediction."
            ),
            proposed_tests=proposed,
        )
    )

    report = {
        "campaign_id": cfg.campaign_id,
        "execution_fingerprint": fingerprint,
        "classification": label,
        "gate": gate,
        "potential": {
            "backend": cfg.potential.backend,
            "checkpoint": cfg.potential.checkpoint,
            "potential_file": (
                str(cfg.potential.potential_file) if cfg.potential.potential_file else None
            ),
            "short_range": short_range_model.policy,
            **({"mlip_file_sha256": mlip_file_sha256} if mlip_file_sha256 is not None else {}),
        },
        "pka_source": (
            {"type": "imposed", "energy_eV": cfg.pka.energy_eV}
            if spectrum is None
            else {
                "type": "spectrum",
                "sha256": spectrum_sha256,
                "scenario_id": spectrum.scenario.scenario_id,
                "channel": spectrum_channel,
                "rate_basis": spectrum.rate_basis,
                "rate_unit": spectrum.rate_unit,
                "nuclear_data_identity": spectrum.provenance.nuclear_data_identity,
                "numerical_validation": spectrum.provenance.numerical_validation.value,
            }
        ),
        "statistics": statistics,
        "excluded": excluded,
        "evidence_id": stored.evidence_id,
        "hypothesis_revision_id": revision.revision_id,
        "hypothesis_status": status.value,
        "caveats": assumptions,
    }
    if cfg.spectrum_coverage is not None:
        covered = {key for key, count in observed.items() if count >= minimum}
        report["spectrum_coverage"] = {
            "budget": cfg.spectrum_coverage.coverage_cascades,
            "supplementary_tasks": [r["id"] for r in coverage_records],
            "uncovered_bins": [[si, bi] for si, bi, _ in bins if (si, bi) not in covered],
            "statement": (
                "Supplementary targeted cascades are excluded from ensemble statistics. "
                "Retained geometries are exploratory and are not qualified defect structures."
            ),
        }
        if rate_first:
            report["spectrum_coverage"]["strategy"] = "rate_first"
            report["spectrum_coverage"]["failed_attempts"] = [
                {"spectrum_bin": list(key), "count": count}
                for key, count in sorted(failed_attempts.items())
            ]
    if cfg.cascade_sources is not None:
        assert spectrum is not None
        try:
            report["cascade_sources"] = build_cascade_sources(
                spectrum,
                [*records, *coverage_records],
                cfg.cascade_sources,
                temperature_K=cfg.pka.temperature_K,
                cascade_provenance=f"cascade execution fingerprint {fingerprint}",
                tasks_dir=tasks_dir,
            )
        except InsufficientSourceCoverage as error:
            if (
                cfg.cluster_kinetics is None
                and not feedback_round
                and not isinstance(error, UnsupportedProductSource)
                and cfg.cascade_sources.on_uncovered == "error"
            ):
                raise
            report["cascade_sources"] = {"status": "unavailable", "reason": str(error)}
    if cfg.defect_discovery is not None:
        from matsim_agents.workflows.radiation.defect_discovery import run_discovery

        spec = cfg.defect_discovery
        if sha256_file(spec.active_learning_config_file) != al_config_sha256:
            raise ValueError("active-learning configuration changed during the cascade run")
        assert al_config is not None

        def sample_round(current, iteration, incumbent):
            root = Path(current.loop.out_dir)
            promoted = any(
                json.loads(path.read_text()).get("model_promoted")
                for path in sorted(root.glob("iteration_*/state.json"))
                if int(path.parent.name.removeprefix("iteration_")) < iteration
            )
            potential = cfg.potential
            if promoted:
                policy = spec.promoted_cascade
                assert policy is not None
                potential = PotentialSpec(
                    backend="mlip",
                    checkpoint=current.mlip.model_identifier(),
                    mlip=current.mlip.model_copy(deep=True),
                    precision=current.mlip.precision or cfg.potential.precision,
                    native_short_range=policy.native_short_range,
                    short_range=policy.short_range,
                    short_range_justification=policy.short_range_justification,
                )
            round_cfg = cfg.model_copy(
                update={
                    "seed": stream_seed(cfg.seed, "cascade-discovery", iteration),
                    "potential": potential,
                    "defect_discovery": None,
                    "cluster_kinetics": None,
                }
            )
            round_path = out / "defect_discovery" / "cascades" / f"round-{iteration:04d}"
            round_report = _run_investigation(
                round_cfg,
                round_path,
                dispatch=False,
                approved_by=None,
                mlip_calculator=(
                    incumbent
                    if potential.mlip is not None and potential.mlip == current.mlip
                    else None
                ),
                feedback_round=True,
            )
            round_tasks = round_path / "tasks"
            task_ids = [
                *range(round_report["statistics"]["n_run"]),
                *round_report["spectrum_coverage"]["supplementary_tasks"],
            ]
            round_records = [
                json.loads((round_tasks / f"task-{task_id:05d}.json").read_text())
                for task_id in task_ids
            ]
            return round_records, round_tasks, potential.checkpoint

        report["defect_discovery"] = run_discovery(
            [*records, *coverage_records],
            tasks_dir,
            out / "defect_discovery",
            campaign_id=cfg.campaign_id,
            potential_id=cfg.potential.checkpoint,
            al_config=al_config,
            max_candidates=spec.max_dft_candidates,
            coverage_quota=spec.rare_bin_quota,
            damage_quota=spec.high_damage_quota,
            neb_config=spec.neb,
            neb_budget=spec.max_neb_preparations,
            magnetic_survey=spec.magnetic_survey,
            magnetic_nn_cutoff_A=spec.magnetic_nn_cutoff_A,
            dispatch=dispatch,
            approved_by=approved_by,
            neb_execution=spec.neb_execution,
            neb_approved_by=neb_approved_by,
            round_sampler=sample_round,
        )
    if cfg.cascade_sources is not None:
        assert spectrum is not None
        source_rounds = [
            {
                "round": 0,
                "potential": report["potential"],
                "execution_fingerprint": fingerprint,
                "source": report["cascade_sources"],
            }
        ]
        for item in report.get("defect_discovery", {}).get("rounds", []):
            iteration = item["iteration"]
            if iteration == 0:
                continue
            round_path = out / "defect_discovery" / "cascades" / f"round-{iteration:04d}"
            round_report_path = round_path / "report.json"
            if not round_report_path.is_file():
                source_rounds.append(
                    {
                        "round": iteration,
                        "source": {"status": "unavailable", "reason": "cascade report is missing"},
                    }
                )
                continue
            round_report = json.loads(round_report_path.read_text())
            if round_report["pka_source"]["sha256"] != spectrum_sha256:
                raise ValueError(f"cascade round {iteration} has a different PKA spectrum")
            round_fingerprint = round_report["execution_fingerprint"]
            task_ids = [
                *range(round_report["statistics"]["n_run"]),
                *round_report["spectrum_coverage"]["supplementary_tasks"],
            ]
            round_tasks = round_path / "tasks"
            task_paths = [round_tasks / f"task-{task_id:05d}.json" for task_id in task_ids]
            if not all(path.is_file() for path in task_paths):
                source_rounds.append(
                    {
                        "round": iteration,
                        "potential": round_report["potential"],
                        "execution_fingerprint": round_fingerprint,
                        "source": {
                            "status": "unavailable",
                            "reason": "cascade task records are missing",
                        },
                    }
                )
                continue
            round_records = [json.loads(path.read_text()) for path in task_paths]
            if any(
                record.get("id") != task_id
                or record.get("execution_fingerprint") != round_fingerprint
                or record.get("spectrum_sha256") != spectrum_sha256
                for task_id, record in zip(task_ids, round_records, strict=True)
            ):
                raise ValueError(f"cascade round {iteration} task provenance does not match")
            model_files = round_report["potential"].get("mlip_file_sha256", {})
            if any(
                not Path(path).is_file() or sha256_file(path) != digest
                for path, digest in model_files.items()
            ):
                source_rounds.append(
                    {
                        "round": iteration,
                        "potential": round_report["potential"],
                        "execution_fingerprint": round_fingerprint,
                        "source": {
                            "status": "unavailable",
                            "reason": "cascade model files are missing or changed",
                        },
                    }
                )
                continue
            try:
                source = build_cascade_sources(
                    spectrum,
                    round_records,
                    cfg.cascade_sources,
                    temperature_K=cfg.pka.temperature_K,
                    cascade_provenance=f"cascade execution fingerprint {round_fingerprint}",
                    tasks_dir=round_tasks,
                )
            except InsufficientSourceCoverage as error:
                source = {"status": "unavailable", "reason": str(error)}
            if json.loads(json.dumps(source)) != round_report["cascade_sources"]:
                raise ValueError(
                    f"cascade round {iteration} source report does not match its tasks"
                )
            source_rounds.append(
                {
                    "round": iteration,
                    "potential": round_report["potential"],
                    "execution_fingerprint": round_fingerprint,
                    "source": source,
                }
            )
        report["cascade_source_rounds"] = source_rounds
    if cfg.cluster_kinetics is not None:
        assert cfg.cascade_sources is not None
        discovery = report.get("defect_discovery", {})
        selected = next(
            (
                entry
                for entry in source_rounds
                if entry["round"] == cfg.cluster_kinetics.source_round
            ),
            None,
        )
        if selected is None or selected["source"]["status"] == "unavailable":
            reason = (
                "selected cascade round has not completed"
                if selected is None
                else selected["source"]["reason"]
            )
            report["cluster_kinetics"] = {
                "state": "partial",
                "qualification": EXPLORATORY_LABEL,
                "source_round": cfg.cluster_kinetics.source_round,
                "reason": reason,
            }
        else:
            report["cluster_kinetics"] = run_cluster_kinetics(
                cfg.cluster_kinetics,
                cfg.cascade_sources,
                selected["source"],
                temperature_K=cfg.pka.temperature_K,
                neb_root=out / "defect_discovery" / "neb_execution",
                neb_report=discovery.get("neb_execution"),
                discovery_rounds=discovery.get("rounds"),
            )
            report["cluster_kinetics"]["source_round"] = selected["round"]
            report["cluster_kinetics"]["source_execution_fingerprint"] = selected[
                "execution_fingerprint"
            ]
    atomic_write_text(out / "report.json", json.dumps(report, indent=2, sort_keys=True))
    cascade_pool.close()
    return report


__all__ = [
    "EXPLORATORY_LABEL",
    "PRODUCTION_LABEL",
    "GateRefusal",
    "IntegratedCascadeConfig",
    "build_calculator",
    "classify",
    "load_qualification_record",
    "required_realizations",
    "resolve_gate",
    "run_investigation",
]
