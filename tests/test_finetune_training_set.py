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

"""Fine-tuning training sets: collected round labels to formation-ready data and references."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from matsim_agents.data.formation_training import prepare_formation_training_dataset

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 64


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fts = _load("scripts/datasets/finetune_training_set.py", "finetune_training_set")

# Synthetic E(V) per atom: a parabola with minimum E0 at V0, for each (element, mag).
SQS = {"structure": "sqs", "variant": "eq", "mag": "nm"}
CURVES = {("W", "nm"): (-10.0, 16.0), ("Cr", "nm"): (-9.0, 11.6), ("Cr", "afm"): (-9.05, 11.9)}


def _labelled(atoms, energy, fid, mag="nm", sha=SHA):
    atoms = atoms.copy()
    moments = np.zeros(len(atoms))
    if mag == "afm":
        moments = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(len(atoms))])
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=energy,
        forces=np.zeros((len(atoms), 3)),
        stress=np.full(6, 0.01),
        magmoms=moments,
    )
    atoms.info.update(frame_id=fid, dft_backend="qe", qe_settings_sha256=sha)
    return atoms


def _round(tmp_path, *, sha=SHA, training=True):
    frames, records = [], {}
    for (element, mag), (e0, v0) in CURVES.items():
        base = bulk(element, "bcc", a=(2 * v0) ** (1 / 3), cubic=True)
        for strain in (-0.03, -0.015, 0.0, 0.015, 0.03):
            atoms = base.copy()
            atoms.set_cell(base.cell * (1 + strain), scale_atoms=True)
            v = atoms.get_volume() / len(atoms)
            sign = "m" if strain < 0 else "p"
            variant = "eq" if strain == 0.0 else f"eos-{sign}{abs(strain):.3f}"
            fid = f"{element}-{mag}-{variant}"
            energy = (e0 + 0.05 * (v - v0) ** 2) * len(atoms)
            frames.append(_labelled(atoms, energy, fid, mag))
            records[fid] = {
                "set": "0-A",
                "training": training,
                "structure": f"{element}-bcc",
                "variant": variant,
                "mag": mag,
                "lattice": "bcc",
                "a_A": round(float(np.cbrt(2 * v0)), 6),
            }
    alloy = bulk("W", "bcc", a=3.0, cubic=True)
    alloy.symbols[1] = "Cr"
    for i, set_name in enumerate(("0-D", "0-F")):
        atoms = alloy.copy()
        atoms.rattle(0.01 * (i + 1), seed=i)
        fid = f"WCr-{set_name}"
        frames.append(_labelled(atoms, -19.2 - 0.01 * i, fid))
        records[fid] = {"set": set_name, "training": True, **SQS}
    frames.append(_labelled(alloy, -19.0, "pilot-check"))
    records["pilot-check"] = {"set": "check", "training": False, **SQS}
    frames[0].info["qe_settings_sha256"] = sha
    labelled = tmp_path / "labelled.extxyz"
    write(labelled, frames, format="extxyz")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": "matsim-finetune-round/1", "frames": records}))
    return labelled, manifest


def _build(tmp_path, labelled, manifest, *extra):
    out = tmp_path / "ft"
    argv = ["build", "--round", str(labelled), str(manifest), "--out", str(out), *extra]
    assert fts.main(argv) == 0
    return out


def test_build_selects_ground_state_references_and_splits(tmp_path):
    labelled, manifest = _round(tmp_path)
    out = _build(tmp_path, labelled, manifest, "--validation-sets", "0-F")

    refs = json.loads((out / "references" / "manifest.json").read_text())
    assert refs["backend"] == "qe" and refs["method_signature"] == SHA
    assert refs["references"]["Cr"]["magnetic_state"] == "afm"
    assert refs["references"]["W"]["source"] == "eos-fit"
    # A Birch-Murnaghan fit of the synthetic parabola: close to, not exactly, its minimum.
    assert refs["references"]["Cr"]["energy_eV"] == pytest.approx(-9.05 * 2, abs=1e-3)
    cr = read(out / "references" / "Cr.extxyz")
    assert cr.get_volume() / len(cr) == pytest.approx(11.9, rel=1e-3)
    assert np.allclose(np.abs(cr.get_initial_magnetic_moments()), 1.0)

    physics = yaml.safe_load((out / "physics-reference.yaml").read_text())
    assert physics["Cr"]["a_A"] == pytest.approx(np.cbrt(2 * 11.9), rel=1e-3)
    assert physics["W"]["B_EOS_GPa"] == pytest.approx(0.1 * 16.0 * 160.21766, rel=0.02)
    specs = (out / "eval-crystals.txt").read_text().split()
    assert specs == [
        f"Cr:bcc:{physics['Cr']['a_A']:.5f}:afm=1",
        f"W:bcc:{physics['W']['a_A']:.5f}",
    ]

    train = read(out / "train.extxyz", index=":")
    valid = read(out / "validation.extxyz", index=":")
    assert len(train) == 16 and len(valid) == 1  # 15 elemental + 0-D; the check frame is dropped
    assert "round_record" not in train[0].info
    sidecar = json.loads((out / "validation.extxyz.manifest.json").read_text())
    assert sidecar["split_role"] == "validation" and sidecar["method_signature"] == SHA


def test_output_loads_into_formation_preparation_with_stress_and_moments(tmp_path):
    labelled, manifest = _round(tmp_path)
    out = _build(tmp_path, labelled, manifest)
    target = prepare_formation_training_dataset(
        out / "train.extxyz", out / "references" / "manifest.json", tmp_path / "formation"
    )
    frames = read(target, index=":")
    ref_energies = json.loads((out / "references" / "manifest.json").read_text())["references"]
    afm_eq = next(a for a in frames if a.info["frame_id"] == "Cr-afm-eq")
    assert afm_eq.get_potential_energy() == pytest.approx(
        afm_eq.info["dft_total_energy_eV"] - ref_energies["Cr"]["energy_eV"], abs=1e-9
    )
    assert "stress" in afm_eq.calc.results
    assert np.allclose(np.abs(afm_eq.calc.results["magmoms"]), 1.0)


def test_mixed_settings_and_missing_fingerprints_are_refused(tmp_path):
    labelled, manifest = _round(tmp_path)
    frames = read(labelled, index=":")
    frames[3].info["qe_settings_sha256"] = "b" * 64
    write(labelled, frames, format="extxyz")
    with pytest.raises(ValueError, match="2 QE settings fingerprints"):
        _build(tmp_path, labelled, manifest)
    del frames[3].info["qe_settings_sha256"]
    write(labelled, frames, format="extxyz")
    with pytest.raises(ValueError, match="no qe_settings_sha256"):
        _build(tmp_path, labelled, manifest)


def test_unknown_frames_corrections_and_unused_validation_sets_are_refused(tmp_path):
    labelled, manifest = _round(tmp_path)
    with pytest.raises(SystemExit, match="match no labelled frame"):
        _build(tmp_path, labelled, manifest, "--validation-sets", "0-Z")
    frames = read(labelled, index=":")
    frames[0].info["kpoint_correction_eV"] = 0.01
    write(labelled, frames, format="extxyz")
    with pytest.raises(ValueError, match="k-point correction"):
        _build(tmp_path / "x", labelled, manifest)
    records = json.loads(manifest.read_text())
    del records["frames"]["WCr-0-D"]
    manifest.write_text(json.dumps(records))
    frames[0].info.pop("kpoint_correction_eV")
    write(labelled, frames, format="extxyz")
    with pytest.raises(ValueError, match="not in"):
        _build(tmp_path / "y", labelled, manifest)


def _collapsed_afm_screen(tmp_path, set_name="0-C"):
    """The round plus an AFM start on the Cr NM eq geometry that converged to zero moments."""
    from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY

    labelled, manifest = _round(tmp_path)
    frames = read(labelled, index=":")
    nm_eq = next(a for a in frames if a.info["frame_id"] == "Cr-nm-eq")
    screen = _labelled(nm_eq, nm_eq.get_potential_energy(), "Cr-afm-screen")
    screen.arrays[STARTING_MOMENTS_ARRAY] = np.array([0.1, -0.1])
    write(labelled, [*frames, screen], format="extxyz")
    records = json.loads(manifest.read_text())
    records["frames"]["Cr-afm-screen"] = {
        "set": set_name,
        "training": True,
        "structure": "Cr-bcc",
        "variant": "screen",
        "mag": "afm",
        "lattice": "bcc",
    }
    manifest.write_text(json.dumps(records))
    return labelled, manifest


def test_moment_head_keeps_a_collapsed_start_apart_from_the_nm_label(tmp_path):
    labelled, manifest = _collapsed_afm_screen(tmp_path)
    plain = _build(tmp_path, labelled, manifest)
    ids = [a.info["frame_id"] for a in read(plain / "train.extxyz", index=":")]
    assert "Cr-nm-eq" in ids and "Cr-afm-screen" not in ids  # same geometry, same label

    out = tmp_path / "head"
    argv = ["build", "--round", str(labelled), str(manifest), "--out", str(out), "--moment-head"]
    assert fts.main(argv) == 0
    ids = [a.info["frame_id"] for a in read(out / "train.extxyz", index=":")]
    assert "Cr-nm-eq" in ids and "Cr-afm-screen" in ids  # a different moment-head input
    assert json.loads((out / "summary.json").read_text())["moment_head"] is True


def test_a_training_label_equal_to_a_validation_label_goes_to_validation_only(tmp_path):
    labelled, manifest = _collapsed_afm_screen(tmp_path)
    out = _build(tmp_path, labelled, manifest, "--validation-sets", "0-C")
    train = [a.info["frame_id"] for a in read(out / "train.extxyz", index=":")]
    valid = [a.info["frame_id"] for a in read(out / "validation.extxyz", index=":")]
    assert valid == ["Cr-afm-screen"]
    assert "Cr-nm-eq" not in train and "Cr-nm-eq-eos-p0.015" not in valid
    summary = json.loads((out / "summary.json").read_text())
    assert summary["train"]["duplicate"] == 1


def _group(a_ideal, strain, moments, variant):
    atoms = bulk("Cr", "bcc", a=a_ideal * (1 + strain), cubic=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-18.0, magmoms=np.asarray(moments))
    atoms.info["round_record"] = {"variant": variant, "lattice": "bcc", "a_A": a_ideal}
    return [atoms]


def test_physics_state_takes_the_lattice_constant_of_a_strained_eos_frame():
    group = _group(2.88, 0.01, [0.0, 0.0], "eos-p010")
    fit = {"volume_A3_per_atom": group[0].get_volume() / 2, "source": "lowest-frame"}
    spec, ref = fts.physics_state(group, fit, "nm")
    assert ref["a_A"] == pytest.approx(2.88 * 1.01, abs=1e-5)
    assert spec == f"Cr:bcc:{ref['a_A']:.5f}"


def test_a_collapsed_magnetic_reference_is_evaluated_as_nm_and_small_moments_stay_positive():
    ev = _load("scripts/diagnostics/mlip_physics_eval.py", "mlip_physics_eval")
    group = _group(2.88, 0.0, [0.0, 0.0], "eq")
    fit = {"volume_A3_per_atom": group[0].get_volume() / 2, "source": "lowest-frame"}
    spec, _ = fts.physics_state(group, fit, "afm")
    assert spec == f"Cr:bcc:{np.cbrt(2 * fit['volume_A3_per_atom']):.5f}"  # nm
    assert not ev._crystal(spec).get_initial_magnetic_moments().any()
    spec, _ = fts.physics_state(_group(2.88, 0.0, [0.002, -0.002], "eq"), fit, "afm")
    assert spec.endswith(":afm=0.002")
    assert np.allclose(np.abs(ev._crystal(spec).get_initial_magnetic_moments()), 0.002)


def _qe_cfg(tmp_path, **electrons):
    from matsim_agents.backends.dft.config import QEBackendConfig

    pseudo = tmp_path / "pseudo"
    pseudo.mkdir(exist_ok=True)
    (pseudo / "W.pbe.UPF").write_text("<UPF version=1/>\n")
    return QEBackendConfig(
        pw_bin="/x/pw.x",
        pw_wrapper="/x/wrap.sh",
        pseudo_dir=pseudo,
        ecutwfc_ry=80.0,
        extra_electrons={"conv_thr": 1e-9, **electrons},
    )


def test_physics_fingerprint_ignores_the_scf_path_only(tmp_path):
    from matsim_agents.backends.dft.qe_fingerprint import (
        qe_physics_fingerprint,
        qe_settings_fingerprint,
    )

    base = _qe_cfg(tmp_path, mixing_beta=0.3, electron_maxstep=300)
    other_path = _qe_cfg(tmp_path, mixing_beta=0.1, mixing_ndim=12, electron_maxstep=600)
    assert qe_physics_fingerprint(base) == qe_physics_fingerprint(other_path)
    assert qe_settings_fingerprint(base) != qe_settings_fingerprint(other_path)
    assert qe_physics_fingerprint(base) != qe_physics_fingerprint(
        _qe_cfg(tmp_path, mixing_beta=0.3, conv_thr=1e-8)
    )
    assert qe_physics_fingerprint(base) != qe_physics_fingerprint(
        base.model_copy(update={"ecutwfc_ry": 90.0})
    )
    assert qe_physics_fingerprint(base) == qe_physics_fingerprint(
        base.model_copy(update={"koffset": (0, 0, 0)})
    )


def _stamp(labelled, frames_settings, physics):
    frames = read(labelled, index=":")
    for a, settings in zip(frames, frames_settings, strict=True):
        a.info["qe_settings_sha256"] = settings
        if physics:
            a.info["qe_physics_sha256"] = physics
    write(labelled, frames, format="extxyz")


def test_rounds_with_the_same_physics_and_another_scf_path_build_together(tmp_path):
    labelled, manifest = _round(tmp_path)
    n = len(read(labelled, index=":"))
    _stamp(labelled, ["a" * 64] * (n // 2) + ["b" * 64] * (n - n // 2), "c" * 64)
    out = _build(tmp_path, labelled, manifest)
    refs = json.loads((out / "references" / "manifest.json").read_text())
    assert refs["method_signature"] == "c" * 64
    frames = read(labelled, index=":")
    frames[0].info["qe_physics_sha256"] = "d" * 64
    write(labelled, frames, format="extxyz")
    with pytest.raises(ValueError, match="2 QE physics fingerprints"):
        fts.main(["build", "--round", str(labelled), str(manifest), "--out", str(tmp_path / "ft2")])


def test_an_older_round_gets_its_physics_fingerprint_from_its_qe_config(tmp_path):
    import yaml

    from matsim_agents.backends.dft.qe_fingerprint import (
        qe_physics_fingerprint,
        qe_settings_fingerprint,
    )

    cfg = _qe_cfg(tmp_path, mixing_beta=0.3)
    labelled, manifest = _round(tmp_path)
    _stamp(labelled, [qe_settings_fingerprint(cfg)] * len(read(labelled, index=":")), None)
    path = tmp_path / "qe.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    out = _build(tmp_path, labelled, manifest, "--qe-config", str(path))
    refs = json.loads((out / "references" / "manifest.json").read_text())
    assert refs["method_signature"] == qe_physics_fingerprint(cfg)
    with pytest.raises(ValueError, match="in no --qe-config"):
        _stamp(labelled, ["e" * 64] * len(read(labelled, index=":")), None)
        fts.main(
            [
                "build",
                "--round",
                str(labelled),
                str(manifest),
                "--out",
                str(tmp_path / "ft3"),
                "--qe-config",
                str(path),
            ]
        )


def _upf_cfg(tmp_path, name, upfs, **update):
    import yaml

    from matsim_agents.backends.dft.qe_fingerprint import qe_physics_fingerprint

    pseudo = tmp_path / "pseudo"
    pseudo.mkdir(exist_ok=True)
    for element, text in upfs.items():
        (pseudo / f"{element}-{text}.UPF").write_text(text)
    cfg = _qe_cfg(tmp_path).model_copy(
        update={"pseudopotentials": {e: f"{e}-{t}.UPF" for e, t in upfs.items()}, **update}
    )
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    return path, qe_physics_fingerprint(cfg)


def _frame(symbols, sha):
    atoms = bulk("W", "bcc", a=3.2, cubic=True)
    atoms.symbols[:] = symbols
    atoms.info.update(frame_id="-".join(symbols), qe_physics_sha256=sha)
    return atoms


def test_rounds_differing_only_in_upfs_of_absent_elements_are_one_method(tmp_path):
    base, sha_a = _upf_cfg(tmp_path, "a", {"W": "w", "Cr": "cr"})
    with_ti, sha_b = _upf_cfg(tmp_path, "b", {"W": "w", "Cr": "cr", "Ti": "ti"})
    assert sha_a != sha_b
    frames = [_frame(["W", "Cr"], sha_a), _frame(["W", "Ti"], sha_b)]
    with pytest.raises(ValueError, match="give each its --qe-config"):
        fts.method_signature(frames)
    sig = fts.method_signature(frames, [base, with_ti])
    assert sig == fts.method_signature(frames[::-1], [with_ti, base])
    assert sig not in (sha_a, sha_b)
    # One fingerprint keeps its own value: the per-element signature is only for a mix.
    assert fts.method_signature(frames[:1], [base, with_ti]) == sha_a


def test_per_element_signature_refuses_other_differences(tmp_path):
    base, sha_a = _upf_cfg(tmp_path, "a", {"W": "w", "Cr": "cr"})
    cutoff, sha_c = _upf_cfg(tmp_path, "c", {"W": "w", "Cr": "cr", "Ti": "ti"}, ecutwfc_ry=90.0)
    frames = [_frame(["W", "Cr"], sha_a), _frame(["W", "Ti"], sha_c)]
    with pytest.raises(ValueError, match="more than the UPFs"):
        fts.method_signature(frames, [base, cutoff])
    other_w, sha_w = _upf_cfg(tmp_path, "w", {"W": "w2", "Ti": "ti"})
    with pytest.raises(ValueError, match=r"\['W'\] use different UPFs"):
        fts.method_signature(
            [_frame(["W", "Cr"], sha_a), _frame(["W", "Ti"], sha_w)], [base, other_w]
        )


def test_labels_written_with_warm_start_in_the_fingerprint_join_current_ones(tmp_path):
    import yaml

    from matsim_agents.backends.dft.qe_fingerprint import (
        legacy_label_fingerprints,
        qe_physics_fingerprint,
    )

    cfg = _qe_cfg(tmp_path)
    current = qe_physics_fingerprint(cfg)
    legacy = legacy_label_fingerprints(cfg)
    assert set(legacy.values()) == {current} and current not in legacy
    old_physics = next(iter(legacy))
    path = tmp_path / "qe.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    frames = [_frame(["W", "W"], current)]
    for old in legacy:
        frames.append(_frame(["W", "W"], old))
        assert fts.method_signature(frames, [path]) == current
    with pytest.raises(ValueError, match="2 QE physics fingerprints"):
        fts.method_signature([_frame(["W", "W"], current), _frame(["W", "W"], old_physics)])
    warm = cfg.model_copy(
        update={"warm_start": cfg.warm_start.model_copy(update={"enabled": True})}
    )
    assert legacy_label_fingerprints(warm) == {}
