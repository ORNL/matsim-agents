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

import importlib.util
import json
from pathlib import Path

import pytest

from matsim_agents.workflows.materials_classification import (
    ClusterDynamicsMetrics,
    DefectProductionMetrics,
    FiniteTemperatureMetrics,
    build_classification_report,
    classify_material,
    render_classification_markdown,
)

CASCADE = DefectProductionMetrics(
    total_frenkel_pairs=10,
    vacancy_yield=10,
    interstitial_yield=10,
    cluster_fraction=0.3,
    survival_fraction=0.2,
)


def _ft(**kw):
    return FiniteTemperatureMetrics(temperature_K=300, phase_stability="stable", **kw)


def _classify(kinetics, ft):
    return classify_material("X", CASCADE, kinetics, ft)


def test_missing_evidence_is_not_assessable_not_scored():
    c = _classify(ClusterDynamicsMetrics(temperature_K=300), _ft())
    assert c.swelling_risk is None
    assert c.embrittlement_risk is None
    assert c.creep_risk is None
    assert c.phase_stability_risk is not None
    assert c.acceptable_at_operating_point is None
    assert c.needs_further_validation
    assert c.primary_concern in {"phase_stability", "transmutation"}


def test_fully_evidenced_material_is_decided():
    kinetics = ClusterDynamicsMetrics(
        temperature_K=300,
        void_swelling_rate_percent_dpa=0.05,
        bubble_density_m3=1e21,
        average_bubble_size_nm=2,
        critical_resolved_shear_stress_mpa=100,
    )
    c = _classify(kinetics, _ft(thermal_expansion_percent=0.1, elastic_c44_gpa=160))
    assert c.acceptable_at_operating_point is True
    assert c.creep_risk is not None


def test_a_failing_criterion_decides_even_with_other_evidence_missing():
    c = _classify(
        ClusterDynamicsMetrics(temperature_K=300),
        FiniteTemperatureMetrics(temperature_K=300, phase_stability="unstable"),
    )
    assert c.acceptable_at_operating_point is False


def test_report_and_markdown_name_what_is_not_assessable():
    c = _classify(ClusterDynamicsMetrics(temperature_K=300), _ft())
    report = build_classification_report([c])
    entry = report["classifications"][0]
    assert entry["risk_scores"]["swelling"] is None
    assert entry["not_assessable"] == ["creep", "embrittlement", "swelling"]
    assert report["summary"]["undetermined"] == 1 and report["summary"]["acceptable"] == 0
    json.dumps(report, allow_nan=False)
    markdown = render_classification_markdown(report)
    assert "Swelling: not assessable" in markdown and "Undetermined" in markdown


def test_temperature_mismatch_is_refused():
    with pytest.raises(ValueError, match="Temperature mismatch"):
        _classify(ClusterDynamicsMetrics(temperature_K=900), _ft())


def _runner():
    path = Path(__file__).resolve().parents[1] / "examples" / "materials_classification_runner.py"
    spec = importlib.util.spec_from_file_location("materials_classification_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_treats_absent_and_null_as_missing_but_rejects_non_numbers(tmp_path):
    runner = _runner()
    ok = tmp_path / "ft.json"
    ok.write_text(
        json.dumps({"temperature_K": 300, "phase_stability": "stable", "elastic_c44_gpa": None})
    )
    ft = runner.parse_ft_bundle(ok)
    assert ft.elastic_c44_gpa is None and ft.unstable_gsf_j_m2 is None
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({"temperature_K": 300, "phase_stability": "stable", "elastic_c44_gpa": "160"})
    )
    with pytest.raises(ValueError, match="elastic_c44_gpa"):
        runner.parse_ft_bundle(bad)
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"phase_stability": "stable"}))
    with pytest.raises(ValueError, match="temperature_K"):
        runner.parse_ft_bundle(missing)
    odd = tmp_path / "odd.json"
    odd.write_text(json.dumps({"temperature_K": 300, "phase_stability": "fine"}))
    with pytest.raises(ValueError, match="phase_stability"):
        runner.parse_ft_bundle(odd)


def test_unassessed_phase_stability_is_not_scored():
    c = _classify(
        ClusterDynamicsMetrics(temperature_K=300),
        FiniteTemperatureMetrics(temperature_K=300, elastic_c44_gpa=150),
    )
    assert c.phase_stability_risk is None
    assert c.creep_risk is not None
    assert c.acceptable_at_operating_point is None


def test_runner_reads_explicit_paths_and_writes_to_out_dir(tmp_path):
    runner = _runner()
    (tmp_path / "c.json").write_text(json.dumps({"statistics": {"mean_frenkel_pairs": 12.5}}))
    (tmp_path / "k.json").write_text(json.dumps({"temperature_K": 573}))
    (tmp_path / "f.json").write_text(
        json.dumps({"temperature_K": 573, "phase_stability": "stable", "elastic_c44_gpa": 150})
    )
    out = tmp_path / "out"
    code = runner.main(
        [
            "--cascade-report", str(tmp_path / "c.json"),
            "--kinetics-report", str(tmp_path / "k.json"),
            "--ft-bundle", str(tmp_path / "f.json"),
            "--out-dir", str(out),
            "--composition", "X",
        ]
    )  # fmt: skip
    assert code == 0
    entry = json.loads((out / "material-classification.json").read_text())["classifications"][0]
    assert entry["composition"] == "X"
    assert entry["not_assessable"] == ["embrittlement", "swelling"]
    assert entry["risk_scores"]["creep"] is not None


@pytest.mark.parametrize("bad", ["12.5", "nan", None, True, float("inf")])
def test_runner_refuses_an_unusable_required_measurement(tmp_path, bad):
    runner = _runner()
    cascades = tmp_path / "c.json"
    cascades.write_text(
        json.dumps({"statistics": {"mean_frenkel_pairs": bad}}).replace("NaN", "NaN")
    )
    with pytest.raises(ValueError, match="mean_frenkel_pairs"):
        runner.parse_cascade_report(cascades)
    for name, parse in (("k", runner.parse_kinetics_report), ("f", runner.parse_ft_bundle)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"temperature_K": bad}))
        with pytest.raises(ValueError, match="temperature_K"):
            parse(path)
