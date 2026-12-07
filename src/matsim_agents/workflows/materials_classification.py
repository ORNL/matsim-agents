"""Materials performance classification from finite-temperature and kinetics predictions.

This stage synthesizes outputs from the campaign's FT analysis (thermodynamic properties,
phase stability) and kinetics predictions (cascade damage, cluster evolution, void swelling)
to classify material state and predict radiation-tolerance performance.

Outputs:
  - material-classification.json: indexed by composition, with risk scores and flags
  - performance-summary.md: human-readable classification report
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matsim_agents.core.fileio import atomic_write_text


@dataclass
class DefectProductionMetrics:
    """Cascade defect production (per cascade); only the Frenkel-pair count is required.

    The others are ``None`` when the cascade records do not carry them.
    """

    total_frenkel_pairs: float  # Mean surviving Frenkel pairs per cascade (cascades stage)
    vacancy_yield: float | None = None  # Vacancies per cascade
    interstitial_yield: float | None = None  # Interstitials per cascade
    cluster_fraction: float | None = None  # Fraction of defects in clusters vs. single
    survival_fraction: float | None = None  # Surviving fraction of the NRT displacements


@dataclass
class ClusterDynamicsMetrics:
    """Cluster evolution predictions from the cluster master equation.

    Every quantity except the temperature is optional: ``None`` means no evidence was produced
    (the engine has no validated swelling or hardening model), never a favourable default.
    """

    temperature_K: float
    void_swelling_rate_percent_dpa: float | None = None  # Swelling per DPA
    bubble_density_m3: float | None = None  # Bubble number density
    average_bubble_size_nm: float | None = None  # Mean cluster size
    critical_resolved_shear_stress_mpa: float | None = None  # Hardening from obstacles


@dataclass
class FiniteTemperatureMetrics:
    """Thermodynamic properties from the finite-temperature bundle.

    Optional quantities are ``None`` when no calculation produced them.
    """

    temperature_K: float
    phase_stability: str | None = None  # "stable" | "metastable" | "unstable"; None = not assessed
    thermal_expansion_percent: float | None = None  # CTE over operating range
    elastic_c44_gpa: float | None = None  # Shear modulus (affects dislocation interaction)
    # bcc has no stable stacking fault: the unstable generalized stacking-fault energy is recorded
    # as context; no validated threshold turns it into a risk.
    unstable_gsf_j_m2: float | None = None


@dataclass
class MaterialClassification:
    """Radiation-damage performance classification for a composition."""

    composition: str  # e.g., "W0.625Ta0.125Cr0.0625V0.09375Hf0.03125Mo0.0625"
    temperature_K: float

    # Input metrics
    cascade_metrics: DefectProductionMetrics
    kinetics_metrics: ClusterDynamicsMetrics
    ft_metrics: FiniteTemperatureMetrics

    # Derived risk scores (0-100, higher = worse); None = not assessable from the evidence given
    swelling_risk: float | None  # Void swelling potential
    embrittlement_risk: float | None  # Brittle-fracture susceptibility
    transmutation_risk: float | None  # Alloying from (n,α), (n,p) reactions
    creep_risk: float | None  # Dislocation creep under load
    phase_stability_risk: float | None  # Ordering/phase separation

    # acceptable is None when a mechanism that gates it is not assessable and none already fails it
    acceptable_at_operating_point: bool | None
    needs_further_validation: bool
    primary_concern: str  # a mechanism name, "none", or "undetermined" (no mechanism assessable)

    # Evidence summary
    reasoning: str


def classify_swelling_risk(
    kinetics: ClusterDynamicsMetrics,
    ft: FiniteTemperatureMetrics,
) -> tuple[float | None, str]:
    """Assess void swelling risk from CME predictions and FT metrics.

    Returns:
        risk_score: 0-100 (higher = worse); None when no swelling rate was produced
        reasoning: explanation
    """
    swelling_rate = kinetics.void_swelling_rate_percent_dpa
    if swelling_rate is None:
        return None, "not assessable: no swelling-rate evidence (no validated swelling model)"
    if swelling_rate < 0.1:
        base_risk = 10
        reasoning = "Low swelling rate (<0.1%/DPA)"
    elif swelling_rate < 0.5:
        base_risk = 30
        reasoning = "Moderate swelling rate (0.1-0.5%/DPA)"
    elif swelling_rate < 1.0:
        base_risk = 60
        reasoning = "High swelling rate (0.5-1.0%/DPA)"
    else:
        base_risk = 85
        reasoning = f"Very high swelling rate (>{swelling_rate:.1f}%/DPA)"

    # Modulation by bubble density and size
    bubble_risk_factor = 1.0
    if kinetics.average_bubble_size_nm is not None and kinetics.average_bubble_size_nm > 10:
        bubble_risk_factor = 1.3  # Large bubbles accelerate swelling
        reasoning += "; large bubble sizes accelerate evolution"

    if kinetics.bubble_density_m3 is not None and kinetics.bubble_density_m3 > 1e22:
        bubble_risk_factor *= 1.2  # High density limits coarsening, but provides more sites
        reasoning += "; very high bubble density"

    # Modulation by thermal expansion (swelling is T-dependent)
    if ft.thermal_expansion_percent is not None and ft.thermal_expansion_percent > 0.5:
        bubble_risk_factor *= 1.1
        reasoning += "; high thermal expansion amplifies swelling"

    risk_score = min(100, base_risk * bubble_risk_factor)
    return risk_score, reasoning


def classify_embrittlement_risk(
    cascade: DefectProductionMetrics,
    kinetics: ClusterDynamicsMetrics,
    ft: FiniteTemperatureMetrics,
) -> tuple[float | None, str]:
    """Assess embrittlement risk from defect production and radiation hardening.

    Returns:
        risk_score: 0-100 (higher = worse); None when no hardening (CRSS) was produced
        reasoning: explanation
    """
    crss = kinetics.critical_resolved_shear_stress_mpa
    if crss is None:
        return None, "not assessable: no hardening evidence (no validated hardening model)"
    base_risk = 20
    reasoning = "Base risk from radiation-induced hardening"

    # Production rate: more Frenkel pairs = more obstacles
    if cascade.total_frenkel_pairs > 50:
        base_risk += 30
        reasoning += f"; high defect production ({cascade.total_frenkel_pairs:.0f} FP/cascade)"
    elif cascade.total_frenkel_pairs > 20:
        base_risk += 15
        reasoning += f"; moderate defect production ({cascade.total_frenkel_pairs:.0f} FP/cascade)"

    # Hardening: CRSS increase from obstacle pinning
    if crss > 500:
        base_risk += 25
        reasoning += f"; significant hardening ({crss:.0f} MPa CRSS)"

    # Cluster fraction: interstitial loops are stronger obstacles than single defects
    if cascade.cluster_fraction is not None and cascade.cluster_fraction > 0.6:
        base_risk += 15
        reasoning += f"; high cluster fraction ({cascade.cluster_fraction:.0%}) increases hardening"

    risk_score = min(100, base_risk)
    return risk_score, reasoning


def classify_transmutation_risk(
    cascade: DefectProductionMetrics,
    temperature_K: float,
) -> tuple[float, str]:
    """Assess transmutation and compositional stability risk.

    Transmutation from (n,α) and (n,p) reactions produces He and H, which are
    mobile at service temperatures and can form precipitates or degrade void swelling.

    Returns:
        risk_score: 0-100 (higher = worse)
        reasoning: explanation
    """
    base_risk = 20
    reasoning = "Base risk from transmutation gas production"

    # He/H mobility increases with T
    if temperature_K > 600:
        base_risk += 25
        reasoning += f"; high temperature ({temperature_K} K) accelerates He/H mobility"
    elif temperature_K > 500:
        base_risk += 10
        reasoning += f"; elevated temperature ({temperature_K} K) increases gas mobility"

    # Cluster formation: if defects cluster readily, so do He/H
    if cascade.cluster_fraction is not None and cascade.cluster_fraction > 0.7:
        base_risk += 20
        reasoning += "; high cluster fraction suggests gas bubble formation"

    risk_score = min(100, base_risk)
    return risk_score, reasoning


def classify_phase_stability_risk(
    ft: FiniteTemperatureMetrics,
) -> tuple[float | None, str]:
    """Assess risk from phase instability or precipitation.

    Returns:
        risk_score: 0-100 (higher = worse); None when phase stability was not assessed
        reasoning: explanation
    """
    if ft.phase_stability is None:
        return None, "not assessable: no phase-stability evidence"
    if ft.phase_stability == "stable":
        return 10, "Phase stable; low risk"
    elif ft.phase_stability == "metastable":
        return 50, "Metastable phase; risk of ordering/decomposition under irradiation"
    elif ft.phase_stability == "unstable":
        return 85, "Thermodynamically unstable; high risk of phase transformation"
    raise ValueError(
        f"phase_stability must be stable, metastable or unstable: {ft.phase_stability!r}"
    )


def classify_creep_risk(
    ft: FiniteTemperatureMetrics,
) -> tuple[float | None, str]:
    """Assess dislocation creep risk from elastic moduli and temperature.

    Returns:
        risk_score: 0-100 (higher = worse); None when no shear modulus was produced
        reasoning: explanation
    """
    if ft.elastic_c44_gpa is None:
        return None, "not assessable: no elastic-constant evidence for this composition"
    base_risk = 20
    reasoning = "Base risk from thermally-activated creep"

    # Low shear modulus = easier creep
    if ft.elastic_c44_gpa < 100:
        base_risk += 30
        reasoning += f"; low shear modulus ({ft.elastic_c44_gpa:.0f} GPa) reduces creep resistance"

    # High temperature accelerates creep
    # (Creep ~exp(-Q/kT), so this is qualitative)
    if ft.temperature_K > 600:
        base_risk += 20
        reasoning += f"; high temperature ({ft.temperature_K} K) accelerates creep"

    risk_score = min(100, base_risk)
    return risk_score, reasoning


def classify_material(
    composition: str,
    cascade_metrics: DefectProductionMetrics,
    kinetics_metrics: ClusterDynamicsMetrics,
    ft_metrics: FiniteTemperatureMetrics,
) -> MaterialClassification:
    """Synthesize all metrics into a material classification.

    Raises:
        ValueError: if kinetics and FT temperatures do not match.
    """
    # Reject mismatched temperatures before combining metrics
    if kinetics_metrics.temperature_K != ft_metrics.temperature_K:
        raise ValueError(
            f"Temperature mismatch: kinetics at {kinetics_metrics.temperature_K} K "
            f"but FT at {ft_metrics.temperature_K} K. Cannot combine predictions "
            f"from different operating temperatures."
        )

    swelling_risk, swelling_reasoning = classify_swelling_risk(kinetics_metrics, ft_metrics)
    embrittlement_risk, embr_reasoning = classify_embrittlement_risk(
        cascade_metrics, kinetics_metrics, ft_metrics
    )
    transmutation_risk, trans_reasoning = classify_transmutation_risk(
        cascade_metrics, ft_metrics.temperature_K
    )
    creep_risk, creep_reasoning = classify_creep_risk(ft_metrics)
    phase_risk, phase_reasoning = classify_phase_stability_risk(ft_metrics)

    # Determine primary concern (highest assessable risk)
    risks = {
        "swelling": swelling_risk,
        "embrittlement": embrittlement_risk,
        "transmutation": transmutation_risk,
        "phase_stability": phase_risk,
        "creep": creep_risk,
    }
    assessed = {name: r for name, r in risks.items() if r is not None}
    if not assessed:
        primary_concern, max_risk = "undetermined", 0.0
    else:
        primary_concern = max(assessed, key=assessed.__getitem__)
        max_risk = assessed[primary_concern]
        if max_risk == 0:
            primary_concern = "none"

    # Acceptability heuristic: at ITER operating point (300°C, <100 dpa), swelling & embrittlement
    # are primary concerns. Thresholds are illustrative; refine with campaign data. A failing
    # criterion makes it False; a criterion that cannot be assessed leaves it undetermined (None).
    checks = [
        None if swelling_risk is None else swelling_risk < 60,
        None if embrittlement_risk is None else embrittlement_risk < 70,
        None
        if ft_metrics.phase_stability is None
        else ft_metrics.phase_stability in ("stable", "metastable"),
    ]
    if any(c is False for c in checks):
        acceptable: bool | None = False
    elif any(c is None for c in checks):
        acceptable = None
    else:
        acceptable = True

    needs_validation = (
        any(r is None for r in risks.values())
        or (swelling_risk or 0) > 40
        or (embrittlement_risk or 0) > 50
        or (transmutation_risk or 0) > 50
    )

    combined_reasoning = (
        f"Swelling: {swelling_reasoning}\n"
        f"Embrittlement: {embr_reasoning}\n"
        f"Transmutation: {trans_reasoning}\n"
        f"Creep: {creep_reasoning}\n"
        f"Phase stability: {phase_reasoning}\n"
        f"Primary concern: {primary_concern.upper()} (risk={max_risk:.0f}/100)"
    )

    return MaterialClassification(
        composition=composition,
        temperature_K=ft_metrics.temperature_K,
        cascade_metrics=cascade_metrics,
        kinetics_metrics=kinetics_metrics,
        ft_metrics=ft_metrics,
        swelling_risk=swelling_risk,
        embrittlement_risk=embrittlement_risk,
        transmutation_risk=transmutation_risk,
        creep_risk=creep_risk,
        phase_stability_risk=phase_risk,
        acceptable_at_operating_point=acceptable,
        needs_further_validation=needs_validation,
        primary_concern=primary_concern,
        reasoning=combined_reasoning,
    )


def build_classification_report(
    classifications: Sequence[MaterialClassification],
) -> dict[str, Any]:
    """Build a JSON report from material classifications."""
    return {
        "schema": "matsim-materials-classification/1",
        "summary": {
            "total_materials": len(classifications),
            "acceptable": sum(
                1 for c in classifications if c.acceptable_at_operating_point is True
            ),
            "undetermined": sum(
                1 for c in classifications if c.acceptable_at_operating_point is None
            ),
            "needs_validation": sum(1 for c in classifications if c.needs_further_validation),
        },
        "classifications": [
            {
                "composition": c.composition,
                "temperature_K": c.temperature_K,
                "risk_scores": risks,
                "not_assessable": sorted(name for name, r in risks.items() if r is None),
                "primary_concern": c.primary_concern,
                "acceptable": c.acceptable_at_operating_point,
                "needs_validation": c.needs_further_validation,
                "reasoning": c.reasoning,
            }
            for c in classifications
            for risks in [
                {
                    "swelling": c.swelling_risk,
                    "embrittlement": c.embrittlement_risk,
                    "transmutation": c.transmutation_risk,
                    "creep": c.creep_risk,
                    "phase_stability": c.phase_stability_risk,
                }
            ]
        ],
    }


def render_classification_markdown(report: Mapping[str, Any]) -> str:
    """Render a human-readable classification report."""
    summary = report["summary"]
    lines = [
        "# Materials Classification Report",
        "",
        f"Total materials evaluated: {summary['total_materials']}",
        f"Acceptable at operating point: {summary['acceptable']}",
        f"Undetermined (evidence missing): {summary['undetermined']}",
        f"Requires further validation: {summary['needs_validation']}",
        "",
        "## Classifications",
        "",
    ]

    def score(value: float | None) -> str:
        return "not assessable" if value is None else f"{value:.0f}"

    for c in report["classifications"]:
        risks = c["risk_scores"]
        acceptable = {True: "Yes", False: "No", None: "Undetermined"}[c["acceptable"]]
        lines += [
            f"### {c['composition']} @ {c['temperature_K']} K",
            "",
            f"**Primary Concern:** {c['primary_concern'].upper()}",
            f"**Acceptable:** {acceptable}",
            f"**Needs Validation:** {'Yes' if c['needs_validation'] else 'No'}",
            "",
            "**Risk Scores (0-100, higher is worse):**",
            f"- Swelling: {score(risks['swelling'])}",
            f"- Embrittlement: {score(risks['embrittlement'])}",
            f"- Transmutation: {score(risks['transmutation'])}",
            f"- Creep: {score(risks['creep'])}",
            f"- Phase Stability: {score(risks['phase_stability'])}",
            "",
            "**Detailed Reasoning:**",
            "",
        ]
        for line in c["reasoning"].split("\n"):
            lines.append(f"{line}")
        lines.append("")

    return "\n".join(lines)


def write_classification_report(
    report: Mapping[str, Any],
    directory: str | os.PathLike,
) -> tuple[Path, Path]:
    """Atomically write classification-report.json and classification-report.md."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)

    json_file = root / "material-classification.json"
    md_file = root / "material-classification.md"

    atomic_write_text(json_file, json.dumps(report, indent=2, allow_nan=False) + "\n")
    atomic_write_text(md_file, render_classification_markdown(report))

    return json_file, md_file


__all__ = [
    "DefectProductionMetrics",
    "ClusterDynamicsMetrics",
    "FiniteTemperatureMetrics",
    "MaterialClassification",
    "classify_material",
    "build_classification_report",
    "render_classification_markdown",
    "write_classification_report",
]
