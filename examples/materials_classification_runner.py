"""Example stage runner script for materials classification.

This demonstrates how to call the materials_classification module
in the context of a campaign stage.
"""

import json
import sys
from pathlib import Path

from matsim_agents.workflows.materials_classification import (
    DefectProductionMetrics,
    FiniteTemperatureMetrics,
    ClusterDynamicsMetrics,
    classify_material,
    build_classification_report,
    write_classification_report,
)


def parse_cascade_report(report_path: Path) -> DefectProductionMetrics:
    """Parse cascade defect production from cascades/report.json."""
    with open(report_path) as f:
        report = json.load(f)
    
    # Require measured fields; fail early on missing data
    try:
        total_fp = report["statistics"]["mean_frenkel_pairs"]
        vacancies = report["statistics"]["mean_vacancies"]
        interstitials = report["statistics"]["mean_interstitials"]
        cluster_frac = report["statistics"]["cluster_fraction"]
        survival_frac = report["statistics"]["survival_fraction"]
    except KeyError as e:
        raise ValueError(
            f"Cascade report missing required field: {e}. "
            f"Expected schema: statistics.{{mean_frenkel_pairs, mean_vacancies, "
            f"mean_interstitials, cluster_fraction, survival_fraction}}"
        ) from e
    
    return DefectProductionMetrics(
        total_frenkel_pairs=total_fp,
        vacancy_yield=vacancies,
        interstitial_yield=interstitials,
        cluster_fraction=cluster_frac,
        survival_fraction=survival_frac,
    )


def parse_kinetics_report(report_path: Path) -> ClusterDynamicsMetrics:
    """Parse cluster dynamics predictions from cluster_dynamics/report.json."""
    with open(report_path) as f:
        report = json.load(f)
    
    # Require measured fields; fail early on missing data
    try:
        temperature = report["temperature_K"]
        swelling_rate = report["void_swelling_rate_percent_per_dpa"]
        bubble_density = report["steady_state"]["bubble_density_m3"]
        bubble_size = report["steady_state"]["mean_bubble_size_nm"]
        crss = report["crss_increase_mpa"]
    except KeyError as e:
        raise ValueError(
            f"Kinetics report missing required field: {e}. "
            f"Expected schema: {{temperature_K, void_swelling_rate_percent_per_dpa, "
            f"steady_state.{{bubble_density_m3, mean_bubble_size_nm}}, crss_increase_mpa}}"
        ) from e
    
    return ClusterDynamicsMetrics(
        temperature_K=temperature,
        void_swelling_rate_percent_dpa=swelling_rate,
        bubble_density_m3=bubble_density,
        average_bubble_size_nm=bubble_size,
        critical_resolved_shear_stress_mpa=crss,
    )


def parse_ft_bundle(bundle_path: Path) -> FiniteTemperatureMetrics:
    """Parse finite-temperature properties from ft_bundle.json."""
    with open(bundle_path) as f:
        bundle = json.load(f)
    
    # Require measured fields; fail early on missing data
    try:
        temperature = bundle["temperature_K"]
        phase = bundle["phase_stability"]
        cte = bundle["thermal_expansion_percent"]
        c44 = bundle["elastic_c44_gpa"]
        sfe = bundle["stacking_fault_energy_mj_m2"]
    except KeyError as e:
        raise ValueError(
            f"FT bundle missing required field: {e}. "
            f"Expected schema: {{temperature_K, phase_stability, "
            f"thermal_expansion_percent, elastic_c44_gpa, stacking_fault_energy_mj_m2}}"
        ) from e
    
    return FiniteTemperatureMetrics(
        temperature_K=temperature,
        phase_stability=phase,
        thermal_expansion_percent=cte,
        elastic_c44_gpa=c44,
        stacking_fault_energy_mj_m2=sfe,
    )


def main():
    """Main entry point for the materials_classification stage."""
    output_dir = Path(".")  # Modified by launcher to actual output directory
    
    # Paths to cascade, kinetics, and FT outputs
    cascade_report = output_dir / "cascades" / "report.json"
    kinetics_report = output_dir / "cluster_dynamics" / "report.json"
    ft_bundle = output_dir / "finite_temperature" / "ft_bundle.json"
    
    # Check that all inputs exist
    for path in (cascade_report, kinetics_report, ft_bundle):
        if not path.exists():
            print(f"ERROR: required input not found: {path}", file=sys.stderr)
            return 1
    
    # Parse inputs
    cascade_metrics = parse_cascade_report(cascade_report)
    kinetics_metrics = parse_kinetics_report(kinetics_report)
    ft_metrics = parse_ft_bundle(ft_bundle)
    
    # Classify
    # Composition: W-Ta-Cr-V-Hf-Mo (1024-site cell)
    composition = "W0.625Ta0.125Cr0.0625V0.09375Hf0.03125Mo0.0625"
    
    classification = classify_material(
        composition,
        cascade_metrics,
        kinetics_metrics,
        ft_metrics,
    )
    
    # Build and write report
    report = build_classification_report([classification])
    json_file, md_file = write_classification_report(report, output_dir)
    
    print(f"Classification report written to:")
    print(f"  {json_file}")
    print(f"  {md_file}")
    
    # Print classification summary to stdout
    print(f"\nClassification: {composition}")
    print(f"Temperature: {ft_metrics.temperature_K} K")
    print(f"Primary Concern: {classification.primary_concern}")
    print(f"Acceptable at ITER: {classification.acceptable_at_operating_point}")
    print(f"Needs Validation: {classification.needs_further_validation}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
