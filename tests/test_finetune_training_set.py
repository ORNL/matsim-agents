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
SQS = {"structure": "sqs", "variant": "eq", "mag": "NM"}
CURVES = {("W", "NM"): (-10.0, 16.0), ("Cr", "NM"): (-9.0, 11.6), ("Cr", "AFM"): (-9.05, 11.9)}


def _labelled(atoms, energy, fid, mag="NM", sha=SHA):
    atoms = atoms.copy()
    moments = np.zeros(len(atoms))
    if mag == "AFM":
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
    assert refs["references"]["Cr"]["magnetic_state"] == "AFM"
    assert refs["references"]["W"]["source"] == "eos-fit"
    # A Birch-Murnaghan fit of the synthetic parabola: close to, not exactly, its minimum.
    assert refs["references"]["Cr"]["energy_eV"] == pytest.approx(-9.05 * 2, abs=1e-3)
    cr = read(out / "references" / "Cr.extxyz")
    assert cr.get_volume() / len(cr) == pytest.approx(11.9, rel=1e-3)
    assert np.allclose(np.abs(cr.get_initial_magnetic_moments()), 1.0)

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
    afm_eq = next(a for a in frames if a.info["frame_id"] == "Cr-AFM-eq")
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
