"""High-temperature check: errors on held-out snapshots and their limits."""

from __future__ import annotations

import contextlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import write
from ase.units import GPa

REPO = Path(__file__).resolve().parents[1]
LIMITS = yaml.safe_load((REPO / "benchmarks/refractory_physics/gate.yaml").read_text())[
    "hot_frames"
]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts/diagnostics" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Shifted(Calculator):
    """EMT with a constant extra pressure and force error."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, dp_GPa=0.0, df=0.0):
        super().__init__()
        self.dp, self.df = dp_GPa, df

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = atoms.copy()
        a.calc = EMT()
        stress = a.get_stress()
        stress[:3] -= self.dp * GPa
        self.results = {
            "energy": a.get_potential_energy() + 3.0,
            "forces": a.get_forces() + self.df,
            "stress": stress,
        }


def _frames(n=3, temperature=600.0, rattle=0.08):
    out = []
    for i in range(n):
        a = bulk("Cu", "fcc", a=3.63, cubic=True).repeat((3, 3, 3))
        a.symbols[:27] = "Au"
        a.rattle(rattle, seed=i)
        ref = a.copy()
        ref.calc = EMT()
        a.calc = SinglePointCalculator(
            a, energy=ref.get_potential_energy(), forces=ref.get_forces(), stress=ref.get_stress()
        )
        a.info["temperature_K"] = temperature
        out.append(a)
    return out


def _gate_rows(report):
    g = _load("mlip_qualification_gate").hot_checks({"groups": report}, LIMITS)
    return next(iter(g.values()))


def test_an_exact_model_passes_whatever_its_energy_reference():
    (row,) = _load("mlip_hot_eval").evaluate(_frames(), _Shifted(), md_steps=300).values()
    assert row["composition"] == "Au1Cu3" and row["n_frames"] == 3
    assert row["force_mae_eV_per_A"] == pytest.approx(0, abs=1e-9)
    assert row["energy_mae_after_shift_eV_per_atom"] == pytest.approx(0, abs=1e-9)
    assert row["md"]["stable"], row["md"]
    assert _gate_rows({"g": row})["passed"]


def test_pressure_error_gives_the_lattice_error():
    hot = _load("mlip_hot_eval")
    (row,) = hot.evaluate(_frames(), _Shifted(dp_GPa=3.0), md_steps=0).values()
    assert row["pressure_error_GPa"] == pytest.approx(3.0)
    assert 80 < row["bulk_modulus_GPa"] < 250
    assert row["lattice_error_rel"] == pytest.approx(1.0 / row["bulk_modulus_GPa"])
    assert _gate_rows({"g": row})["failed"] == ["pressure_error_GPa", "md_stable"]
    row["lattice_error_rel"] = -0.006
    assert "lattice_error_rel" in _gate_rows({"g": row})["failed"]


@pytest.mark.parametrize(("rel", "ok"), [(0.099, True), (0.101, False)])
@pytest.mark.parametrize("size", [1.0, 0.1])
def test_force_limit_scales_with_the_dft_forces(rel, ok, size):
    frames = _frames(1)
    frames[0].positions += (size - 1) * (frames[0].positions - _frames(1, rattle=0)[0].positions)
    ref = frames[0].copy()
    ref.calc = EMT()
    forces = ref.get_forces()
    frames[0].calc = SinglePointCalculator(
        frames[0], energy=ref.get_potential_energy(), forces=forces, stress=ref.get_stress()
    )
    df = rel * abs(forces).mean()
    (row,) = _load("mlip_hot_eval").evaluate(frames, _Shifted(df=df), md_steps=0).values()
    assert row["force_error_rel"] == pytest.approx(rel)
    assert ("force_error_rel" not in _gate_rows({"g": row})["failed"]) is ok


def test_a_report_without_the_relative_force_error_fails():
    row = {"force_mae_eV_per_A": 0.0, "pressure_error_GPa": 0.0, "lattice_error_rel": 0.0}
    assert _gate_rows({"g": {**row, "md": {"stable": True}}})["failed"] == ["force_error_rel"]


def test_unstable_md_is_reported():
    hot = _load("mlip_hot_eval")
    frame = _frames(1)[0]
    assert not hot.md_stability(frame, _Shifted(dp_GPa=80.0), 600.0, steps=600, dt_fs=2.0, seed=0)[
        "stable"
    ]
    melted = hot.md_stability(frame, EMT(), 6000.0, steps=1500, dt_fs=2.0, seed=0)
    assert not melted["stable"]


@pytest.mark.parametrize("steps", [1, 2, 10])
def test_too_few_md_samples_are_not_stable(steps):
    md = _load("mlip_hot_eval").md_stability(
        _frames(1)[0], EMT(), 300.0, steps=steps, dt_fs=2.0, seed=0
    )
    assert md["stable"] is False and "samples" in md["reason"]


@pytest.mark.parametrize("dt_fs", [0.0, -1.0, float("nan"), float("inf")])
def test_an_unphysical_timestep_is_refused(dt_fs):
    hot = _load("mlip_hot_eval")
    with pytest.raises(ValueError, match="dt_fs"):
        hot.md_stability(_frames(1)[0], EMT(), 300.0, steps=300, dt_fs=dt_fs, seed=0)
    with pytest.raises(ValueError, match="dt_fs"):
        hot.evaluate(_frames(1), _Shifted(), md_steps=300, dt_fs=dt_fs)


@pytest.mark.parametrize("source", ["mlip_prediction", "synthetic"])
def test_frames_without_dft_labels_are_refused(source):
    frames = _frames(2)
    frames[1].info["label_source"] = source
    with pytest.raises(ValueError, match=f"frame 1 has {source} labels"):
        _load("mlip_hot_eval").evaluate(frames, _Shifted(), md_steps=0)


def test_close_temperatures_stay_separate_groups():
    frames = _frames(1, 1000.001) + _frames(1, 1000.002) + _frames(1, 1000.0)
    groups = _load("mlip_hot_eval").evaluate(frames, _Shifted(), md_steps=0)
    assert set(groups) == {"Au1Cu3@1000K", "Au1Cu3@1000.001K", "Au1Cu3@1000.002K"}


def test_hot_frames_do_not_replace_the_0K_evaluation(tmp_path, monkeypatch):
    qualify = _load("mlip_qualify")
    monkeypatch.setattr(qualify, "load_mlip_config", lambda path: None)
    monkeypatch.setattr(qualify.gate, "model_hash", lambda cfg: {"model_sha256": "0" * 64})
    row = {"force_error_rel": 0.0, "pressure_error_GPa": 0.0, "lattice_error_rel": 0.0}
    hot, physics, out = (tmp_path / n for n in ("hot.json", "physics.json", "record.json"))
    model = {"model_sha256": "0" * 64}
    hot.write_text(json.dumps({**model, "groups": {"W1@1000K": {**row, "md": {"stable": True}}}}))
    physics.write_text(json.dumps({**model, "crystals": {}}))
    argv = ["run", "--mlip-config", "x.yaml", "--physics", str(physics), "--hot-frames", str(hot)]
    assert qualify.main([*argv, "--out", str(out)]) == 2
    assert not out.exists()


def _qualify_inputs(tmp_path, monkeypatch, hot_model, physics_model=None):
    qualify = _load("mlip_qualify")
    monkeypatch.setattr(qualify, "load_mlip_config", lambda path: None)
    monkeypatch.setattr(qualify.gate, "model_hash", lambda cfg: {"model_sha256": "b" * 64})
    row = {"force_error_rel": 0.0, "pressure_error_GPa": 0.0, "lattice_error_rel": 0.0}
    hot, physics, out = (tmp_path / n for n in ("hot.json", "physics.json", "record.json"))
    groups = {"W1@1000K": {**row, "md": {"stable": True}}}
    hot.write_text(json.dumps({**hot_model, "groups": groups}))
    physics_model = {"model_sha256": "b" * 64} if physics_model is None else physics_model
    physics.write_text(json.dumps({**physics_model, "crystals": {"W": {}}}))
    argv = ["run", "--mlip-config", "x.yaml", "--physics", str(physics), "--hot-frames", str(hot)]
    return qualify.main([*argv, "--out", str(out)]), out


@pytest.mark.parametrize("hot_model", [{}, {"model_sha256": None}, {"model_sha256": "a" * 64}])
def test_a_hot_report_of_another_model_is_refused(tmp_path, monkeypatch, hot_model):
    code, out = _qualify_inputs(tmp_path, monkeypatch, hot_model)
    assert code == 2 and not out.exists()


@pytest.mark.parametrize("physics_model", [{}, {"model_sha256": "a" * 64}])
def test_hot_frames_need_a_physics_report_of_the_same_model(tmp_path, monkeypatch, physics_model):
    hot_model = {"model_sha256": "b" * 64}
    code, out = _qualify_inputs(tmp_path, monkeypatch, hot_model, physics_model)
    assert code == 2 and not out.exists()


@pytest.mark.parametrize(
    ("physics_model", "hot_model", "code"),
    [("a", "a", 1), ("a", "b", 2), (None, None, 2), ("a", None, 2), (None, "a", 2)],
)
def test_the_standalone_gate_needs_matching_models(tmp_path, physics_model, hot_model, code):
    physics, hot, out = (tmp_path / n for n in ("physics.json", "hot.json", "verdict.json"))
    physics.write_text(json.dumps({"model_sha256": physics_model, "crystals": {"W": {}}}))
    hot.write_text(json.dumps({"model_sha256": hot_model, "groups": {}}))
    argv = ["--physics-eval", str(physics), "--hot-frames", str(hot), "--out", str(out)]
    assert _load("mlip_qualification_gate").main(argv) == code
    assert out.exists() is (code == 1)


def test_the_physics_report_names_the_evaluated_model(tmp_path, monkeypatch):
    from matsim_agents.backends.mlip import calculator, config, gate

    ev = _load("mlip_physics_eval")
    cfg = type("Cfg", (), {"model_identifier": lambda self: "m"})()
    monkeypatch.setattr(config, "load_mlip_config", lambda path: cfg)
    monkeypatch.setattr(calculator, "make_mlip_calculator", lambda cfg: _Shifted())
    monkeypatch.setattr(gate, "model_hash", lambda cfg: {"model_sha256": "c" * 64})
    monkeypatch.setattr(ev, "_evaluation_evidence", lambda *a: contextlib.nullcontext(tmp_path))
    crystal = {"equilibrium": {}, "eos": {"B_EOS_GPa": 1.0}, "elastic": {}, "phonons": {}}
    monkeypatch.setattr(ev, "evaluate", lambda *a: dict(crystal))
    out = tmp_path / "physics.json"
    assert ev.main(["--mlip-config", "x.yaml", "--crystal", "W:bcc:3.18", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["model_sha256"] == "c" * 64


def test_a_hot_report_of_the_same_model_enters_the_record(tmp_path, monkeypatch):
    code, out = _qualify_inputs(tmp_path, monkeypatch, {"model_sha256": "b" * 64})
    record = json.loads(out.read_text())
    assert code == 1  # the empty 0 K evaluation fails
    hot = [c for c in record["checks"] if c["element"] == "W1@1000K"]
    assert len(hot) == 4 and all(c["passed"] for c in hot)


def test_the_report_names_the_evaluated_model(tmp_path, monkeypatch):
    from matsim_agents.backends.mlip import calculator, config, gate

    monkeypatch.setattr(config, "load_mlip_config", lambda path: "cfg")
    monkeypatch.setattr(calculator, "make_mlip_calculator", lambda cfg: _Shifted())
    monkeypatch.setattr(gate, "model_hash", lambda cfg: {"model_sha256": "c" * 64})
    frames, train, out = (tmp_path / n for n in ("hot.extxyz", "train.extxyz", "o.json"))
    write(frames, _frames(1))
    write(train, bulk("Cu", "fcc", a=3.6))
    argv = ["--mlip-config", "x.yaml", "--frames", str(frames), "--training-dataset", str(train)]
    assert _load("mlip_hot_eval").main([*argv, "--md-steps", "0", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["model_sha256"] == "c" * 64


def test_errors_on_constrained_atoms_count():
    frames = _frames(1)
    frames[0].set_constraint(FixAtoms(indices=range(len(frames[0]))))
    hot = _load("mlip_hot_eval")
    (row,) = hot.evaluate(frames, _Shifted(df=0.05), md_steps=0).values()
    assert row["force_mae_eV_per_A"] == pytest.approx(0.05)
    assert len(frames[0].constraints) == 1
    melted = hot.md_stability(frames[0], EMT(), 6000.0, steps=1500, dt_fs=2.0, seed=0)
    assert not melted["stable"]


@pytest.mark.parametrize("modulus", [float("inf"), float("nan"), 0.0, -5.0])
def test_an_invalid_bulk_modulus_fails_the_lattice_check(monkeypatch, modulus):
    hot = _load("mlip_hot_eval")
    monkeypatch.setattr(hot, "bulk_modulus_GPa", lambda atoms, calc: modulus)
    (row,) = hot.evaluate(_frames(1), _Shifted(), md_steps=0).values()
    assert row["lattice_error_rel"] is None
    assert "lattice_error_rel" in _gate_rows({"g": row})["failed"]


def test_compositions_in_the_training_data_are_refused(tmp_path):
    frames, train = tmp_path / "hot.extxyz", tmp_path / "train.extxyz"
    write(frames, _frames(1))
    same = bulk("Cu", "fcc", a=3.6, cubic=True)
    same.symbols[0] = "Au"
    write(train, same)
    argv = ["--mlip-config", "none.yaml", "--frames", str(frames), "--training-dataset", str(train)]
    assert _load("mlip_hot_eval").main([*argv, "--out", str(tmp_path / "o.json")]) == 2


def test_frames_without_a_temperature_are_refused():
    frame = _frames(1)[0]
    del frame.info["temperature_K"]
    with pytest.raises(ValueError, match="temperature_K"):
        _load("mlip_hot_eval").evaluate([frame], _Shifted(), md_steps=0)


def test_hot_groups_enter_the_verdict_and_the_record():
    from matsim_agents.backends.mlip.gate import from_verdict

    gate = _load("mlip_qualification_gate")
    (row,) = _load("mlip_hot_eval").evaluate(_frames(1), _Shifted(df=0.5), md_steps=0).values()
    verdict = {"passed": True, "crystals": {}}
    gate.add_hot_checks(verdict, {"groups": {"Au1Cu3@600K": row}}, {"hot_frames": LIMITS})
    assert verdict["passed"] is False
    json.dumps(verdict)
    failed = {(c.name, c.element) for c in from_verdict(verdict) if not c.passed}
    assert ("force_error_rel", "Au1Cu3@600K") in failed
    empty = {"passed": True, "crystals": {}}
    gate.add_hot_checks(empty, {"groups": {}}, {"hot_frames": LIMITS})
    assert empty["passed"] is False
