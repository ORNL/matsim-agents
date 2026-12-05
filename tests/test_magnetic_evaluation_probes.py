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

"""Magnetic models are scored at the DFT moments each labelled frame was computed with."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from matsim_agents.backends.mlip.config import UMAConfig
from matsim_agents.backends.mlip.hydragnn_magnetic import magnetic_spec, requested_moments
from matsim_agents.core.magnetic_labels import dft_moments, evaluation_probe
from matsim_agents.workflows.active_learning.evaluate import evaluate_frames

SPEC = magnetic_spec(2, 4.0, 8, 1.0, ["Nb", "O"])


class MomentCalculator(Calculator):
    """Reads its inputs the way the magnetic HydraGNN calculator does."""

    implemented_properties = ["energy", "forces"]

    def __init__(self):
        super().__init__()
        self.seen = []

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        moments = requested_moments(atoms, SPEC)[:, 2]
        self.seen.append((atoms.get_chemical_formula(), moments.tolist()))
        self.results = {"energy": -float(len(atoms)), "forces": np.zeros((len(atoms), 3))}


def _labelled(formula, moments, *, stale=None):
    atoms = Atoms(formula, positions=np.arange(len(Atoms(formula)) * 3).reshape(-1, 3))
    if stale is not None:
        atoms.set_initial_magnetic_moments(stale)
    atoms.calc = SinglePointCalculator(
        atoms, energy=-1.0, forces=np.zeros((len(atoms), 3)), magmoms=moments
    )
    return atoms


def _manifest(tmp_path, moments):
    references = {}
    for element, energy in (("Nb", -10.0), ("O", -5.0)):
        atoms = Atoms(element + "2")
        if moments is not None:
            atoms.arrays["magmoms"] = np.asarray(moments[element], dtype=float)
        path = tmp_path / f"elemental-{element}.extxyz"
        write(path, atoms)
        references[element] = {
            "structure_path": path.name,
            "energy_eV": 2 * energy,
            "structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = tmp_path / "elemental-references.json"
    manifest.write_text(
        json.dumps({"backend": "qe", "method_signature": "synthetic", "references": references})
    )
    return manifest


def test_probe_requests_the_labelled_moments_and_drops_stale_ones():
    atoms = _labelled("NbO2", [1.5, -0.2, 0.0], stale=[4.0, 4.0, 4.0])
    probe = evaluation_probe(atoms)
    assert probe.calc is None
    np.testing.assert_array_equal(probe.get_initial_magnetic_moments(), [1.5, -0.2, 0.0])

    arrays_only = Atoms("Nb2", positions=[[0, 0, 0], [2, 0, 0]])
    arrays_only.arrays["magmoms"] = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    np.testing.assert_array_equal(
        evaluation_probe(arrays_only).arrays["initial_magmoms"], arrays_only.arrays["magmoms"]
    )

    unlabelled = Atoms("Nb2", positions=[[0, 0, 0], [2, 0, 0]])
    unlabelled.set_initial_magnetic_moments([3.0, 3.0])
    assert "initial_magmoms" not in evaluation_probe(unlabelled).arrays
    assert dft_moments(unlabelled) is None
    with pytest.raises(ValueError, match="shape"):
        dft_moments(_labelled("NbO2", [1.0, 2.0]))


def test_evaluation_scores_frames_and_references_at_their_dft_moments(tmp_path, monkeypatch):
    calculator = MomentCalculator()
    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.make_mlip_calculator", lambda _cfg: calculator
    )
    manifest = _manifest(tmp_path, {"Nb": [0.3, -0.3], "O": [0.0, 0.0]})
    frames = [
        _labelled("NbO2", [1.5, -0.2, 0.0], stale=[4.0, 4.0, 4.0]),
        _labelled("NbO2", [-1.5, 0.2, 0.0]),
    ]
    metrics, _ = evaluate_frames(UMAConfig(), frames, elemental_reference_manifest=manifest)
    assert calculator.seen == [
        ("Nb2", [0.3, -0.3]),
        ("O2", [0.0, 0.0]),
        ("NbO2", [1.5, -0.2, 0.0]),
        ("NbO2", [-1.5, 0.2, 0.0]),
    ]
    assert metrics.n_frames_evaluated == 2


def test_magnetic_model_refuses_references_without_recorded_moments(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "matsim_agents.backends.mlip.calculator.make_mlip_calculator",
        lambda _cfg: MomentCalculator(),
    )
    manifest = _manifest(tmp_path, None)
    with pytest.raises(ValueError, match="set_initial_magnetic_moments"):
        evaluate_frames(
            UMAConfig(), [_labelled("NbO2", [1.0, 0, 0])], elemental_reference_manifest=manifest
        )
