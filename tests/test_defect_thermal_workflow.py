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

"""Thermal evidence producer for matched defect structures."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from matsim_agents.science.phonons.force_constants import DisplacementSettings
from matsim_agents.workflows.defect_thermal import (
    dft_backend_forces_fn,
    produce_defect_thermal_evidence,
    write_defect_thermal_evidence,
)


def _atoms(symbols):
    atoms = Atoms(
        symbols,
        positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    return atoms


def _harmonic_force_fn(structures):
    refs = {tuple(atoms.get_chemical_symbols()): atoms.get_positions() for atoms in structures}

    def forces(atoms):
        n = len(atoms)
        hessian = np.zeros((3 * n, 3 * n))
        for axis in range(3):
            i, j = axis, 3 + axis
            hessian[i, i] += 1.0
            hessian[j, j] += 1.0
            hessian[i, j] -= 1.0
            hessian[j, i] -= 1.0
        displacement = (atoms.get_positions() - refs[tuple(atoms.get_chemical_symbols())]).ravel()
        return (-hessian @ displacement).reshape((n, 3)), True

    return forces


def test_produce_defect_thermal_evidence_and_energy_inputs(tmp_path):
    host = _atoms("Fe2")
    defect = _atoms("FeMo")
    reservoir = _atoms("Mo2")
    evidence = produce_defect_thermal_evidence(
        host,
        defect,
        {"Mo": reservoir},
        _harmonic_force_fn((host, defect, reservoir)),
        method_signature="qe:test",
        temperature_K=300.0,
        displacement_settings=DisplacementSettings(displacements_A=[0.01, 0.02]),
    )

    inputs = evidence.defect_energy_inputs()
    assert inputs["temperature_K"] == 300.0
    assert len(inputs["host_vibrational_frequencies_hz"]) == 3
    assert len(inputs["defect_vibrational_frequencies_hz"]) == 3
    assert inputs["reservoir_vibrational_free_energy_eV_by_species"]["Mo"] == pytest.approx(
        evidence.reservoirs["Mo"].free_energy_eV / 2
    )
    output = write_defect_thermal_evidence(evidence, tmp_path / "thermal.json")
    saved = json.loads(output.read_text())
    assert saved["method_signature"] == "qe:test"
    assert saved["host"]["force_constant_converged"] is True


def test_thermal_producer_rejects_mismatched_cells_and_nonunary_reservoirs():
    host = _atoms("Fe2")
    defect = _atoms("FeMo")
    reservoir = _atoms("MoFe")
    forces = _harmonic_force_fn((host, defect, reservoir))

    with pytest.raises(ValueError, match="matching cell vectors"):
        larger_cell = defect.copy()
        larger_cell.cell *= 2
        produce_defect_thermal_evidence(
            host,
            larger_cell,
            {"Mo": reservoir},
            forces,
            method_signature="qe:test",
            temperature_K=300,
        )
    with pytest.raises(ValueError, match="only that species"):
        produce_defect_thermal_evidence(
            host,
            defect,
            {"Mo": reservoir},
            forces,
            method_signature="qe:test",
            temperature_K=300,
        )
    nonperiodic_reservoir = reservoir.copy()
    nonperiodic_reservoir.pbc = False
    with pytest.raises(ValueError, match="periodic in 3D"):
        produce_defect_thermal_evidence(
            host,
            defect,
            {"Mo": nonperiodic_reservoir},
            forces,
            method_signature="qe:test",
            temperature_K=300,
        )


def test_dft_backend_adapter_returns_forces_and_convergence(tmp_path):
    atoms = _atoms("Fe2")
    calls = []

    class Backend:
        name = "qe"

        def run_one(self, spec):
            calls.append(spec)
            return SimpleNamespace(
                forces_eV_per_A=np.zeros((len(spec.atoms), 3)),
                converged=len(calls) == 1,
            )

    adapter = dft_backend_forces_fn(Backend(), object(), tmp_path)
    forces, converged = adapter(atoms)
    assert converged and forces.shape == (len(atoms), 3)
    assert calls[0].job_id == "thermal-force-000000"
    assert calls[0].work_dir.endswith("force-000000")
    _, converged = adapter(atoms)
    assert not converged
