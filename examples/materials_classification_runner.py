"""Example stage runner script for materials classification.

This demonstrates how to call the materials_classification module
in the context of a campaign stage.
"""

import argparse
import json
import math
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


def _optional_number(section: dict, key: str, where: str) -> float | None:
    """A measured quantity that may be absent: missing or null means no evidence, never a default."""
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: {key} must be a finite number or null, got {value!r}")
    return float(value)


def _required_number(section: dict, key: str, where: str) -> float:
    """A required measurement: it must be present and a finite number (not null, a string or NaN)."""
    value = _optional_number(section, key, where)
    if value is None:
        raise ValueError(f"{where}: {key} is required and must be a finite number, got null")
    return value


def parse_cascade_report(report_path: Path) -> DefectProductionMetrics:
    """Parse cascade defect production from cascades/report.json.

    ``statistics.mean_frenkel_pairs`` is required; the other fields are optional (None = the
    cascade records do not carry them).
    """
    with open(report_path) as f:
        report = json.load(f)

    try:
        stats = report["statistics"]
        stats["mean_frenkel_pairs"]
    except KeyError as e:
        raise ValueError(
            f"Cascade report missing required field: {e}. "
            f"Expected schema: statistics.{{mean_frenkel_pairs, [mean_vacancies, "
            f"mean_interstitials, cluster_fraction, survival_fraction]}}"
        ) from e
    where = str(report_path)
    total_fp = _required_number(stats, "mean_frenkel_pairs", where)

    return DefectProductionMetrics(
        total_frenkel_pairs=total_fp,
        vacancy_yield=_optional_number(stats, "mean_vacancies", where),
        interstitial_yield=_optional_number(stats, "mean_interstitials", where),
        cluster_fraction=_optional_number(stats, "cluster_fraction", where),
        survival_fraction=_optional_number(stats, "survival_fraction", where),
    )


def parse_kinetics_report(report_path: Path) -> ClusterDynamicsMetrics:
    """Parse cluster dynamics predictions from cluster_dynamics/report.json."""
    with open(report_path) as f:
        report = json.load(f)

    try:
        report["temperature_K"]
    except KeyError as e:
        raise ValueError(
            f"Kinetics report missing required field: {e}. "
            f"Expected schema: {{temperature_K, [void_swelling_rate_percent_per_dpa, "
            f"steady_state.{{bubble_density_m3, mean_bubble_size_nm}}, crss_increase_mpa]}}"
        ) from e
    steady = report.get("steady_state") or {}
    where = str(report_path)
    temperature = _required_number(report, "temperature_K", where)

    return ClusterDynamicsMetrics(
        temperature_K=temperature,
        void_swelling_rate_percent_dpa=_optional_number(
            report, "void_swelling_rate_percent_per_dpa", where
        ),
        bubble_density_m3=_optional_number(steady, "bubble_density_m3", where),
        average_bubble_size_nm=_optional_number(steady, "mean_bubble_size_nm", where),
        critical_resolved_shear_stress_mpa=_optional_number(report, "crss_increase_mpa", where),
    )


def parse_ft_bundle(bundle_path: Path) -> FiniteTemperatureMetrics:
    """Parse finite-temperature properties from ft_bundle.json."""
    with open(bundle_path) as f:
        bundle = json.load(f)

    try:
        bundle["temperature_K"]
    except KeyError as e:
        raise ValueError(
            f"FT bundle missing required field: {e}. "
            f"Expected schema: {{temperature_K, [phase_stability, thermal_expansion_percent, "
            f"elastic_c44_gpa, unstable_gsf_j_m2]}}"
        ) from e
    phase = bundle.get("phase_stability")
    if phase not in (None, "stable", "metastable", "unstable"):
        raise ValueError(
            f"{bundle_path}: phase_stability must be stable, metastable, unstable or null"
        )
    where = str(bundle_path)
    temperature = _required_number(bundle, "temperature_K", where)

    return FiniteTemperatureMetrics(
        temperature_K=temperature,
        phase_stability=phase,
        thermal_expansion_percent=_optional_number(bundle, "thermal_expansion_percent", where),
        elastic_c44_gpa=_optional_number(bundle, "elastic_c44_gpa", where),
        unstable_gsf_j_m2=_optional_number(bundle, "unstable_gsf_j_m2", where),
    )


def main(argv=None):
    """Main entry point for the materials_classification stage.

    With no arguments it reads cascades/report.json, cluster_dynamics/report.json and
    finite_temperature/ft_bundle.json from the working directory and writes there.
    """
    parser = argparse.ArgumentParser(description="Classify a composition from campaign reports.")
    parser.add_argument("--cascade-report", type=Path, default=Path("cascades/report.json"))
    parser.add_argument(
        "--kinetics-report", type=Path, default=Path("cluster_dynamics/report.json")
    )
    parser.add_argument("--ft-bundle", type=Path, default=Path("finite_temperature/ft_bundle.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--composition",
        default="W0.625Ta0.125Cr0.0625V0.09375Hf0.03125Mo0.0625",
        help="label of the classified composition (W-Ta-Cr-V-Hf-Mo 1,024-site cell by default)",
    )
    args = parser.parse_args(argv)
    output_dir = args.out_dir
    cascade_report, kinetics_report, ft_bundle = (
        args.cascade_report,
        args.kinetics_report,
        args.ft_bundle,
    )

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
    composition = args.composition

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
    not_assessable = report["classifications"][0]["not_assessable"]
    print(f"Not assessable (evidence missing): {', '.join(not_assessable) or 'none'}")
    print(f"Needs Validation: {classification.needs_further_validation}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
