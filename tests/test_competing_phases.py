"""Competing-phase generation and hull-based phase-stability workflow (EMT stand-in model)."""

import json

import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.science.thermodynamics.competing_phases import (
    BINARY_PROTOTYPES,
    classify_hull_distance,
    generate_candidates,
    substitute_fraction,
)
from matsim_agents.workflows.competing_phases import (
    CompetingPhasesConfig,
    plan_competing_phases,
    run_competing_phases,
)

VOLUMES = {"Cu": 11.8, "Ni": 10.9, "Al": 16.6}


def test_candidates_cover_unary_and_binary_prototypes():
    candidates = generate_candidates(["Cu", "Al"], volume_lookup=VOLUMES.__getitem__)
    ids = {c.phase_id for c in candidates}
    assert {"bcc:Cu", "fcc:Cu", "hcp:Cu", "bcc:Al", "fcc:Al", "hcp:Al"} <= ids
    for prototype in BINARY_PROTOTYPES:
        assert f"{prototype}:Al-Cu" in ids
    sizes = {c.prototype: len(c.atoms) for c in candidates if "-" in c.phase_id}
    assert sizes == {"laves_c14": 12, "laves_c15": 6, "a15": 8, "sigma": 30}


def test_binary_prototypes_put_the_larger_element_first_and_hit_mean_volume():
    candidates = generate_candidates(["Cu", "Al"], volume_lookup=VOLUMES.__getitem__)
    c15 = next(c for c in candidates if c.prototype == "laves_c15")
    assert c15.formula == "Al2Cu4"
    expected = (2 * VOLUMES["Al"] + 4 * VOLUMES["Cu"]) / 6
    assert c15.atoms.get_volume() / len(c15.atoms) == pytest.approx(expected)


def test_bad_pairs_and_volumes_are_rejected():
    with pytest.raises(ValueError, match="distinct configured"):
        generate_candidates(["Cu", "Al"], pairs=[("Cu", "Cu")], volume_lookup=VOLUMES.__getitem__)
    with pytest.raises(ValueError, match="positive"):
        generate_candidates(
            ["Cu"], volumes_A3_per_atom={"Cu": -1.0}, volume_lookup=VOLUMES.__getitem__
        )
    with pytest.raises(ValueError, match="at least one"):
        generate_candidates([])


def test_classification_thresholds():
    kwargs = {"stable_tolerance_eV_per_atom": 0.01, "metastable_tolerance_eV_per_atom": 0.05}
    assert classify_hull_distance(0.0, **kwargs) == "stable"
    assert classify_hull_distance(0.03, **kwargs) == "metastable"
    assert classify_hull_distance(0.2, **kwargs) == "unstable"
    with pytest.raises(ValueError, match="tolerance"):
        classify_hull_distance(
            0.0, stable_tolerance_eV_per_atom=0.1, metastable_tolerance_eV_per_atom=0.01
        )


def test_substitute_fraction_is_even_and_validated():
    atoms = bulk("Cu", cubic=True).repeat((2, 2, 2))
    out = substitute_fraction(atoms, "Cu", "Ni", 0.25)
    assert out.get_chemical_symbols().count("Ni") == 8
    assert atoms.get_chemical_symbols().count("Ni") == 0
    with pytest.raises(ValueError, match="no Al"):
        substitute_fraction(atoms, "Al", "Ni", 0.5)
    with pytest.raises(ValueError, match="replaces no"):
        substitute_fraction(atoms, "Cu", "Ni", 0.001)


def _config(tmp_path, **extra):
    target = tmp_path / "cuni.extxyz"
    atoms = bulk("Cu", cubic=True).repeat((2, 2, 2))
    atoms.set_chemical_symbols(["Cu", "Ni"] * 16)
    write(str(target), atoms)
    body = {
        "mlip": {"backend": "unused"},
        "output_dir": tmp_path / "out",
        "targets": [{"label": "cuni", "structure": target}],
        "temperatures_K": [0.0, 900.0],
        "unary_prototypes": ["fcc"],
        "binary_prototypes": ["laves_c15"],
        "relaxation": {"max_steps": 300, "fmax_eV_per_A": 0.05},
        **extra,
    }
    return CompetingPhasesConfig.model_validate(body)


def test_plan_runs_nothing_and_counts_structures(tmp_path):
    plan = plan_competing_phases(_config(tmp_path))
    assert plan["executed"] is False
    assert plan["n_competing_phases"] == 3  # fcc:Cu, fcc:Ni, laves_c15:Cu-Ni
    assert plan["n_relaxations"] == 4
    assert not (tmp_path / "out").exists()
    assert plan["limits"]


def test_run_emits_hull_verdict_and_caches_relaxations(tmp_path):
    cfg = _config(tmp_path)
    logs: list[str] = []
    report = run_competing_phases(
        cfg,
        EMT,
        model_identity="emt-test",
        volume_lookup=lambda e: VOLUMES[e],
        log=logs.append,
    )
    (target,) = report["targets"]
    assert target["phase_stability"] in {"stable", "metastable", "unstable"}
    assert target["energy_above_hull_eV_per_atom"] >= -1e-9
    assert target["operating_temperature_K"] == 900.0
    assert report["limits"] and target["limits"]
    saved = json.loads((tmp_path / "out" / "competing-phases-report.json").read_text())
    assert saved["schema"] == "matsim_agents.competing_phases_report.v1"
    lines = (tmp_path / "out" / "relaxations.jsonl").read_text().splitlines()
    assert len(lines) == 4

    # Resumed run reuses every relaxation.
    run_competing_phases(
        cfg, EMT, model_identity="emt-test", volume_lookup=lambda e: VOLUMES[e], log=logs.append
    )
    assert len((tmp_path / "out" / "relaxations.jsonl").read_text().splitlines()) == 4


def test_injected_calculator_requires_identity(tmp_path):
    with pytest.raises(ValueError, match="model_identity"):
        run_competing_phases(_config(tmp_path), EMT, volume_lookup=lambda e: VOLUMES[e])


def test_config_rejects_bad_operating_temperature(tmp_path):
    with pytest.raises(ValueError, match="operating_temperature_K"):
        _config(tmp_path, operating_temperature_K=500.0)


def test_cli_plan(tmp_path):
    target = tmp_path / "cuni.extxyz"
    atoms = bulk("Cu", cubic=True)
    atoms.set_chemical_symbols(["Cu", "Ni", "Cu", "Ni"])
    write(str(target), atoms)
    config = tmp_path / "cp.yaml"
    config.write_text(
        "output_dir: out\n"
        "temperatures_K: [900]\n"
        "unary_prototypes: [fcc]\n"
        "binary_prototypes: [laves_c15]\n"
        "targets:\n"
        f"  - {{label: cuni, structure: {target}}}\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["thermodynamics", "competing-phases-plan", str(config)])
    assert result.exit_code == 0, result.output
    assert '"n_relaxations": 4' in result.output
