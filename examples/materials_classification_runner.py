"""Example stage runner script for materials classification.

This demonstrates how to call the materials_classification module
in the context of a campaign stage.
"""

import json
import sys
from pathlib import Path

from matsim_agents.workflows.materials_classification import (
    ClassificationConfig,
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
    
    # Extract yields (units depend on stage output format)
    # This is example logic; adapt to actual cascade report structure
    total_fp = report.get("statistics", {}).get("mean_frenkel_pairs", 0)
    vacancies = report.get("statistics", {}).get("mean_vacancies", 0)
    interstitials = report.get("statistics", {}).get("mean_interstitials", 0)
    cluster_frac = report.get("statistics", {}).get("cluster_fraction", 0)
    survival_frac = report.get("statistics", {}).get("survival_fraction", 0)
    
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
    
    # Extract kinetics predictions (adapt to actual report structure)
    temperature = report.get("temperature_K", 300)
    swelling_rate = report.get("void_swelling_rate_percent_per_dpa", 0.1)
    bubble_density = report.get("steady_state", {}).get("bubble_density_m3", 1e21)
    bubble_size = report.get("steady_state", {}).get("mean_bubble_size_nm", 5)
    crss = report.get("crss_increase_mpa", 100)
    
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
    
    # Extract thermodynamic properties (adapt to actual bundle structure)
    temperature = bundle.get("temperature_K", 300)
    phase = bundle.get("phase_stability", "stable")
    cte = bundle.get("thermal_expansion_percent", 0.1)
    c44 = bundle.get("elastic_c44_gpa", 160)
    sfe = bundle.get("stacking_fault_energy_mj_m2", 150)
    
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
