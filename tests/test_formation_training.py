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

"""Physical reference conversion contracts; synthetic labels, no DFT execution."""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import read, write

from matsim_agents.core.energy_conventions import FORMATION_ENERGY_REFERENCE
from matsim_agents.core.energy_references import load_elemental_reference_manifest
from matsim_agents.data.formation_training import prepare_formation_training_dataset


def _dataset(tmp_path, elemental_manifest, dataset_method_sidecar, *, role="training_pool"):
    reference = elemental_manifest({"Nb": -10.0, "O": -5.0})
    frames = []
    for formula, energy in (("NbO2", -23.0), ("NbO2", -22.0), ("Nb2O4", -46.0)):
        atoms = Atoms(formula, positions=np.arange(len(Atoms(formula)) * 3).reshape(-1, 3))
        atoms.calc = SinglePointCalculator(
            atoms, energy=energy, forces=np.full((len(atoms), 3), 0.2), stress=np.arange(6) * 0.01
        )
        frames.append(atoms)
    dataset = tmp_path / "raw.extxyz"
    write(dataset, frames)
    sidecar = dataset_method_sidecar(dataset, reference)
    metadata = json.loads(sidecar.read_text())
    metadata["split_role"] = role
    sidecar.write_text(json.dumps(metadata))
    return dataset, reference


@pytest.mark.parametrize("role", ["training_pool", "validation"])
def test_physical_formation_targets_preserve_polymorph_differences_and_multiplicity(
    tmp_path, elemental_manifest, dataset_method_sidecar, role
):
    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar, role=role)
    original = dataset.read_bytes()
    output = tmp_path / "snapshot"
    target = prepare_formation_training_dataset(dataset, reference, output)
    raw = read(dataset, index=":")
    formed = read(target, index=":")
    assert [frame.get_potential_energy() for frame in formed] == pytest.approx([-3, -2, -6])
    assert formed[1].get_potential_energy() - formed[0].get_potential_energy() == pytest.approx(1)
    assert formed[2].get_potential_energy() / len(formed[2]) == pytest.approx(
        formed[0].get_potential_energy() / len(formed[0])
    )
    for source, frame in zip(raw, formed, strict=True):
        np.testing.assert_array_equal(source.get_forces(), frame.get_forces())
        np.testing.assert_array_equal(source.get_stress(), frame.get_stress())
        np.testing.assert_array_equal(source.positions, frame.positions)
        assert frame.info["dft_total_energy_eV"] == source.get_potential_energy()
        assert (
            frame.get_potential_energy() + frame.info["elemental_baseline_energy_eV"]
        ) == pytest.approx(source.get_potential_energy())
        assert frame.info["energy_convention"] == FORMATION_ENERGY_REFERENCE
    assert dataset.read_bytes() == original
    metadata = json.loads(target.with_suffix(".extxyz.manifest.json").read_text())
    assert metadata["energy_reference"] == FORMATION_ENERGY_REFERENCE
    assert metadata["split_role"] == role
    assert (
        metadata["parent_dataset_id"]
        == json.loads(dataset.with_suffix(".extxyz.manifest.json").read_text())["dataset_id"]
    )
    convention = json.loads((output / "energy-convention.json").read_text())
    assert convention["energy_normalization"] == "total_cell"
    assert convention["elemental_energies_eV_per_atom"] == {"Nb": -10, "O": -5}
    reference.unlink()
    for file in tmp_path.glob("elemental-*.extxyz"):
        file.unlink()
    _, _, snapshot = load_elemental_reference_manifest(
        output / "elemental-references.json", required_elements={"Nb", "O"}
    )
    assert len(snapshot) == 2


@pytest.mark.parametrize("defect", ["missing", "signature", "backend", "hash", "convention"])
def test_rejects_unverified_or_incompatible_raw_data(
    tmp_path, elemental_manifest, dataset_method_sidecar, defect
):
    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    sidecar = dataset.with_suffix(".extxyz.manifest.json")
    if defect == "missing":
        sidecar.unlink()
    else:
        metadata = json.loads(sidecar.read_text())
        key, value = {
            "signature": ("method_signature", "other"),
            "backend": ("dft_backend", "vasp"),
            "hash": ("sha256", "other"),
            "convention": ("energy_reference", FORMATION_ENERGY_REFERENCE),
        }[defect]
        metadata[key] = value
        if defect == "backend":
            metadata["energy_reference"] = "vasp:native_total_energy"
        sidecar.write_text(json.dumps(metadata))
    with pytest.raises((ValueError, FileNotFoundError)):
        prepare_formation_training_dataset(dataset, reference, tmp_path / "snapshot")
    assert not (tmp_path / "snapshot").exists()


def test_rejects_double_conversion(tmp_path, elemental_manifest, dataset_method_sidecar):
    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    formed = prepare_formation_training_dataset(dataset, reference, tmp_path / "first")
    with pytest.raises(ValueError, match="native DFT total"):
        prepare_formation_training_dataset(formed, reference, tmp_path / "second")


def test_rejects_formation_marked_frames_under_a_native_sidecar(
    tmp_path, elemental_manifest, dataset_method_sidecar
):
    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    frames = read(dataset, index=":")
    frames[1].info["energy_convention"] = FORMATION_ENERGY_REFERENCE
    write(dataset, frames)
    dataset_method_sidecar(dataset, reference)
    with pytest.raises(ValueError, match="frame 1 is already marked"):
        prepare_formation_training_dataset(dataset, reference, tmp_path / "snapshot")
    assert not (tmp_path / "snapshot").exists()


def test_constrained_frames_preserve_raw_force_labels(
    tmp_path, elemental_manifest, dataset_method_sidecar
):
    from matsim_agents.backends.mlip.training.hydragnn_data import _reference_forces

    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    atoms = read(dataset)
    atoms.set_constraint(FixAtoms(indices=[0]))
    raw_forces = atoms.get_forces(apply_constraint=False)
    write(dataset, atoms)
    dataset_method_sidecar(dataset, reference)
    original = dataset.read_bytes()

    target = prepare_formation_training_dataset(dataset, reference, tmp_path / "snapshot")
    formed = read(target)

    np.testing.assert_array_equal(formed.get_forces(apply_constraint=False), raw_forces)
    np.testing.assert_array_equal(formed.constraints[0].get_indices(), [0])
    np.testing.assert_array_equal(formed.get_forces()[0], np.zeros(3))
    np.testing.assert_array_equal(_reference_forces(formed), raw_forces)
    assert dataset.read_bytes() == original


def test_rejects_formation_marked_frames_with_native_sidecar(
    tmp_path, elemental_manifest, dataset_method_sidecar
):
    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    formed = prepare_formation_training_dataset(dataset, reference, tmp_path / "first")
    repacked = tmp_path / "repacked.extxyz"
    write(repacked, read(formed, index=":"), format="extxyz")
    dataset_method_sidecar(repacked, reference)
    with pytest.raises(ValueError, match="already marked as a formation-energy label"):
        prepare_formation_training_dataset(repacked, reference, tmp_path / "second")


@pytest.mark.parametrize("defect", ["missing_element", "geometry_hash", "nonfinite_reference"])
def test_rejects_invalid_elemental_references(
    tmp_path, elemental_manifest, dataset_method_sidecar, defect
):
    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    manifest = json.loads(reference.read_text())
    if defect == "missing_element":
        del manifest["references"]["O"]
    elif defect == "geometry_hash":
        manifest["references"]["Nb"]["structure_sha256"] = "invalid"
    else:
        manifest["references"]["Nb"]["energy_eV"] = float("nan")
    reference.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        prepare_formation_training_dataset(dataset, reference, tmp_path / "snapshot")
    assert not (tmp_path / "snapshot").exists()


@pytest.mark.parametrize("defect", ["energy", "forces", "missing_forces"])
def test_rejects_invalid_training_labels(
    tmp_path, elemental_manifest, dataset_method_sidecar, defect
):
    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    frame = read(dataset)
    results = {"energy": -23.0, "forces": np.zeros((len(frame), 3))}
    if defect == "missing_forces":
        del results["forces"]
    elif defect == "energy":
        results["energy"] = float("inf")
    else:
        results["forces"][0, 0] = float("nan")
    frame.calc = SinglePointCalculator(frame, **results)
    write(dataset, frame)
    dataset_method_sidecar(dataset, reference)
    with pytest.raises((ValueError, RuntimeError)):
        prepare_formation_training_dataset(dataset, reference, tmp_path / "snapshot")
    assert not (tmp_path / "snapshot").exists()


def test_refuses_overwriting_snapshot(tmp_path, elemental_manifest, dataset_method_sidecar):
    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    output = tmp_path / "snapshot"
    prepare_formation_training_dataset(dataset, reference, output)
    with pytest.raises(ValueError, match="already exists"):
        prepare_formation_training_dataset(dataset, reference, output)


def test_molecular_reference_normalizes_by_atom_count(
    tmp_path, elemental_manifest, dataset_method_sidecar
):
    reference = elemental_manifest({"O": -5.0})
    atoms = Atoms("O3", positions=[[0, 0, 0], [0, 0, 1], [0, 1, 0]])
    atoms.calc = SinglePointCalculator(atoms, energy=-13.0, forces=np.zeros((3, 3)))
    dataset = tmp_path / "raw.extxyz"
    write(dataset, atoms)
    dataset_method_sidecar(dataset, reference)
    formed = read(prepare_formation_training_dataset(dataset, reference, tmp_path / "snapshot"))
    assert formed.get_potential_energy() == pytest.approx(2.0)
    assert formed.info["elemental_baseline_energy_eV"] == pytest.approx(-15.0)


def test_dft_moments_survive_into_magnetic_training_graphs(
    tmp_path, elemental_manifest, dataset_method_sidecar
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from matsim_agents.backends.mlip.hydragnn_magnetic import labelled_moments
    from matsim_agents.backends.mlip.training.hydragnn_data import _atoms_to_data

    reference = elemental_manifest({"Nb": -10.0, "O": -5.0})
    moments = [np.array([1.2, -0.1, 0.05]), np.array([-1.1, 0.0, 0.2])]
    frames = []
    for energy, m in zip((-23.0, -22.0), moments, strict=True):
        atoms = Atoms("NbO2", positions=[[0, 0, 0], [1.4, 0, 0], [0, 1.4, 0]], cell=[4, 4, 4])
        atoms.pbc = True
        atoms.calc = SinglePointCalculator(
            atoms, energy=energy, forces=np.full((3, 3), 0.2), magmoms=m
        )
        frames.append(atoms)
    dataset = tmp_path / "raw.extxyz"
    write(dataset, frames)
    dataset_method_sidecar(dataset, reference)

    formed = read(prepare_formation_training_dataset(dataset, reference, tmp_path / "f"), ":")
    for frame, m in zip(formed, moments, strict=True):
        np.testing.assert_allclose(labelled_moments(frame)[:, 2], m)
        data = _atoms_to_data(frame, lambda d: d, torch.float64, 0.0, 0.0, magnetic=True)
        np.testing.assert_allclose(data.magmom.numpy(), labelled_moments(frame))


def test_rejects_invalid_dft_moments(tmp_path, elemental_manifest, dataset_method_sidecar):
    reference = elemental_manifest({"Nb": -10.0, "O": -5.0})
    atoms = Atoms("NbO2", positions=np.arange(9).reshape(3, 3))
    atoms.calc = SinglePointCalculator(
        atoms, energy=-23.0, forces=np.zeros((3, 3)), magmoms=[1.0, np.nan, 0.0]
    )
    dataset = tmp_path / "raw.extxyz"
    write(dataset, [atoms])
    dataset_method_sidecar(dataset, reference)
    with pytest.raises(ValueError, match="invalid DFT magmoms"):
        prepare_formation_training_dataset(dataset, reference, tmp_path / "f")


def test_restart_reuses_a_matching_snapshot_and_refuses_a_different_one(
    tmp_path, elemental_manifest, dataset_method_sidecar
):
    from matsim_agents.data.formation_training import prepare_hydragnn_training_frames

    dataset, reference = _dataset(tmp_path, elemental_manifest, dataset_method_sidecar)
    out = tmp_path / "model"
    first = prepare_hydragnn_training_frames(dataset, out, reference)
    stamp = (out / "training-reference" / "formation.extxyz").stat().st_mtime_ns
    again = prepare_hydragnn_training_frames(dataset, out, reference)  # the restart of a killed run
    assert len(again) == len(first)
    assert (out / "training-reference" / "formation.extxyz").stat().st_mtime_ns == stamp
    # Edited snapshot: not reused, and still never overwritten.
    with (out / "training-reference" / "formation.extxyz").open("a") as fh:
        fh.write("\n")
    with pytest.raises(ValueError, match="already exists"):
        prepare_hydragnn_training_frames(dataset, out, reference)
