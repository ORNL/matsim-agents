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

import yaml

ROOT = Path(__file__).resolve().parents[1]
GATE_YAML = ROOT / "benchmarks/refractory_physics/gate.yaml"


def _gate():
    spec = importlib.util.spec_from_file_location(
        "mlip_qualification_gate", ROOT / "scripts/diagnostics/mlip_qualification_gate.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref(model, reference):
    return {"model": model, "reference": reference, "rel_err": (model - reference) / abs(reference)}


def _crystal(**vs):
    vs = {
        "a_A": _ref(3.19, 3.184),
        "B_EOS_GPa": _ref(310.0, 301.6),
        "C11_GPa": _ref(530.0, 521.0),
        "C12_GPa": _ref(200.0, 195.0),
        "C44_GPa": _ref(140.0, 147.0),
        "alpha_L_300K_1e-6_per_K": _ref(5.2, 4.9),
        **vs,
    }
    return {
        "equilibrium": {
            "a_A": 3.19,
            "relax_converged": True,
            "residual_stress_GPa": [0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
        },
        "eos": {"B_EOS_GPa": 310.0, "fit_rms_meV_per_atom": 0.1},
        "elastic": {"B_Voigt_GPa": 310.0, "mechanically_stable": True, "converged": True},
        "phonons": {"min_mesh_THz": 0.0, "dynamically_stable": True, "linearity_max_dTHz": 0.02},
        "qha": {"points": [{"T_K": 300, "alpha_L_1e-6_per_K": 5.2}], "problems": []},
        "vs_reference": vs,
    }


def _limits():
    return yaml.safe_load(GATE_YAML.read_text())


def test_a_model_close_to_pbe_qualifies():
    v = _gate().qualify({"crystals": {"W": _crystal()}}, _limits(), {"gate": {"passed": True}})
    assert v["passed"], v
    assert v["crystals"]["W"]["failed"] == []


def test_a_lattice_constant_off_by_two_percent_fails():
    c = _crystal(a_A=_ref(3.184 * 1.02, 3.184))
    v = _gate().qualify({"crystals": {"W": c}}, _limits(), None)
    assert not v["passed"]
    assert v["crystals"]["W"]["failed"] == ["a_A"]


def test_the_absolute_floor_saves_a_small_shear_modulus():
    # V C44 = 22 GPa: 30 GPa is 36% off but within the 10 GPa floor.
    c = _crystal(C44_GPa=_ref(30.0, 22.0))
    assert _gate().qualify({"crystals": {"V": c}}, _limits(), None)["passed"]
    c = _crystal(C44_GPa=_ref(35.0, 22.0))
    assert not _gate().qualify({"crystals": {"V": c}}, _limits(), None)["passed"]


def test_a_missing_required_property_fails_and_an_optional_one_is_skipped():
    c = _crystal()
    del c["vs_reference"]["C44_GPa"]
    del c["vs_reference"]["alpha_L_300K_1e-6_per_K"]
    v = _gate().qualify({"crystals": {"W": c}}, _limits(), None)
    assert v["crystals"]["W"]["failed"] == ["C44_GPa"]


def test_instability_extensivity_and_missing_crystals_fail():
    gate = _gate()
    c = _crystal()
    c["phonons"].update(min_mesh_THz=-1.2, dynamically_stable=False)
    v = gate.qualify({"crystals": {"W": c}}, _limits(), None)
    assert v["crystals"]["W"]["failed"] == ["dynamically_stable"]
    v = gate.qualify({"crystals": {"W": _crystal()}}, _limits(), {"gate": {"passed": False}})
    assert not v["passed"] and not v["extensivity"]["passed"]
    v = gate.qualify({"crystals": {"W": _crystal()}}, _limits(), None, ["W", "Ta"])
    assert not v["passed"] and not v["crystals"]["Ta"]["passed"]


def test_a_failed_qha_and_a_missing_elastic_tensor_fail():
    c = _crystal()
    c["qha"] = {"points": [], "problems": ["QHA not possible: too few volumes"]}
    c["elastic"] = {"error": "RuntimeError('boom')"}
    failed = _gate().qualify({"crystals": {"W": c}}, _limits(), None)["crystals"]["W"]["failed"]
    assert failed == [
        "B_Voigt_vs_EOS_rel",
        "mechanically_stable",
        "elastic_converged",
        "qha_alpha_L_300K",
    ]


def test_cr_skips_the_antiferromagnetic_references():
    c = _crystal(B_EOS_GPa=_ref(250.0, 183.9), C11_GPa=_ref(700.0, 448.1))
    assert _gate().qualify({"crystals": {"Cr": c}}, _limits(), None)["passed"]


def test_cli_writes_the_verdict_and_exits_nonzero_on_failure(tmp_path):
    gate = _gate()
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps({"crystals": {"W": _crystal()}}))
    bad.write_text(json.dumps({"crystals": {"W": _crystal(a_A=_ref(3.3, 3.184))}}))
    assert gate.main(["--physics-eval", str(good), "--out", str(tmp_path / "v1.json")]) == 0
    assert gate.main(["--physics-eval", str(bad), "--out", str(tmp_path / "v2.json")]) == 1
    v = json.loads((tmp_path / "v2.json").read_text())
    assert v["passed"] is False and v["inputs"]["thresholds"].endswith("gate.yaml")


def test_reference_model_labels_failures_without_changing_the_verdict():
    gate = _gate()
    model = _crystal(a_A=_ref(3.3, 3.184))
    model["phonons"].update(min_mesh_THz=-1.0, dynamically_stable=False)
    base = _crystal()
    base["phonons"].update(min_mesh_THz=-2.0, dynamically_stable=False)
    physics = {"crystals": {"W": model, "Ta": _crystal(a_A=_ref(3.5, 3.3))}}
    verdict = gate.qualify(physics, _limits(), None)
    ref = gate.compare_reference(verdict, {"crystals": {"W": base}}, _limits())
    assert not verdict["passed"] and ref["passed"] is False
    assert ref["triage"]["W"] == {
        "regression": ["a_A"],
        "shared": ["dynamically_stable"],
        "unknown": [],
        "fixed": [],
    }
    assert ref["triage"]["Ta"]["unknown"] == ["a_A"]


def test_a_check_only_one_model_evaluated_is_neither_a_regression_nor_fixed():
    gate = _gate()
    off = _crystal(**{"alpha_L_300K_1e-6_per_K": _ref(15.0, 4.9)})
    skipped = _crystal()
    del skipped["vs_reference"]["alpha_L_300K_1e-6_per_K"]
    verdict = gate.qualify({"crystals": {"W": off}}, _limits(), None)
    (check,) = verdict["crystals"]["W"]["failed"]
    triage = gate.compare_reference(verdict, {"crystals": {"W": skipped}}, _limits())["triage"]
    assert triage["W"] == {"regression": [], "shared": [], "unknown": [check], "fixed": []}
    verdict = gate.qualify({"crystals": {"W": skipped}}, _limits(), None)
    triage = gate.compare_reference(verdict, {"crystals": {"W": off}}, _limits())["triage"]
    assert triage["W"]["fixed"] == []


def test_cli_records_the_reference_triage(tmp_path):
    gate = _gate()
    model, base = tmp_path / "m.json", tmp_path / "b.json"
    model.write_text(json.dumps({"crystals": {"W": _crystal(a_A=_ref(3.3, 3.184))}}))
    base.write_text(json.dumps({"crystals": {"W": _crystal()}}))
    out = tmp_path / "v.json"
    argv = ["--physics-eval", str(model), "--reference-physics", str(base), "--out", str(out)]
    assert gate.main(argv) == 1
    v = json.loads(out.read_text())
    assert v["reference"]["passed"] is True
    assert v["reference"]["triage"]["W"]["regression"] == ["a_A"]
    assert v["inputs"]["reference_physics"] == str(base)


def test_magnetic_gate_keeps_the_limits_and_gates_cr_b_and_cij():
    plain = _limits()
    magnetic = yaml.safe_load((GATE_YAML.parent / "gate-magnetic.yaml").read_text())
    assert {k: v for k, v in magnetic.items() if k != "elements"} == {
        k: v for k, v in plain.items() if k != "elements"
    }
    assert magnetic["elements"] == {"Cr": {"skip": ["a_A"]}}
    # An AFM-evaluated Cr: B and Cij are now gated; the NM PBE lattice constant is not.
    cr = _crystal(a_A=_ref(2.88, 2.846), B_EOS_GPa=_ref(120.0, 183.9))
    verdict = _gate().qualify({"crystals": {"Cr": cr}}, magnetic, None)
    rows = {r["check"]: r for r in verdict["crystals"]["Cr"]["checks"]}
    assert "a_A" not in rows and rows["B_EOS_GPa"]["passed"] is False
    assert verdict["passed"] is False
