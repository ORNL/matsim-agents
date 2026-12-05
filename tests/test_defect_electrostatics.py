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

"""QE artifact adapter for charged-defect correction evidence."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ase import Atoms
from ase.io.cube import write_cube
from typer.testing import CliRunner

from matsim_agents.cli import app
from matsim_agents.workflows.defect_electrostatics import (
    SCHEMA,
    parse_qe_band_edges,
    produce_charged_defect_evidence,
)


def _cube(path, atoms, profile):
    data = np.broadcast_to(np.asarray(profile, dtype=float), (4, 4, len(profile))).copy()
    with path.open("w") as stream:
        write_cube(stream, atoms, data=data)


def test_parse_qe_band_edges_uses_final_converged_record(tmp_path):
    output = tmp_path / "host.pw.out"
    output.write_text(
        "highest occupied, lowest unoccupied level (ev): -5.0 -4.0\n"
        "highest occupied, lowest unoccupied level (ev): -4.8 -3.9\n"
        "convergence has been achieved in 8 iterations\nJOB DONE.\n"
    )

    assert parse_qe_band_edges(output) == pytest.approx((-4.8, -3.9))


def test_parse_qe_band_edges_rejects_unconverged_output(tmp_path):
    output = tmp_path / "host.pw.out"
    output.write_text("highest occupied, lowest unoccupied level (ev): -5.0 -4.0\n")
    with pytest.raises(ValueError, match="converged output"):
        parse_qe_band_edges(output)


def test_charged_evidence_cli_reads_qe_edges_and_planar_cube_profiles(tmp_path):
    atoms = Atoms(
        "Si2",
        positions=[[0, 0, 0], [1, 1, 1]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    host_cube = tmp_path / "host.cube"
    defect_cube = tmp_path / "defect.cube"
    _cube(host_cube, atoms, (0.0, 1.0, 2.0, 3.0))
    _cube(defect_cube, atoms, (0.0, 0.5, 1.5, 2.5))
    host_output = tmp_path / "host.pw.out"
    host_output.write_text(
        "highest occupied, lowest unoccupied level (ev): -5.0 -4.0\n"
        "convergence has been achieved in 8 iterations\nJOB DONE.\n"
    )
    manifest = tmp_path / "charged.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "charge": 1,
                "method_id": "qe:si-test",
                "host_pw_output": host_output.name,
                "host_potential_cube": host_cube.name,
                "defect_potential_cube": defect_cube.name,
                "planar_axis": 2,
                "bulk_grid_indices": [1, 2],
                "potential_scale_to_eV": 1.0,
                "fermi_level_from_vbm_eV": 0.5,
                "dielectric_constant": 10.0,
            }
        )
    )

    report = produce_charged_defect_evidence(manifest)
    result = CliRunner().invoke(app, ["defects", "charged-evidence", str(manifest)])

    assert result.exit_code == 0, result.output
    assert report["evidence"]["valence_band_max_eV"] == pytest.approx(-5.0)
    assert report["evidence"]["conduction_band_min_eV"] == pytest.approx(-4.0)
    assert report["evidence"]["potential_alignment_eV"] == pytest.approx(0.5)
    assert report["evidence"]["supercell_volume_A3"] == pytest.approx(125.0)
    assert (tmp_path / "charged.charged-evidence.json").is_file()


def test_charged_evidence_rejects_misaligned_grid_cells(tmp_path):
    host = Atoms("Si2", positions=[[0, 0, 0], [1, 1, 1]], cell=[5, 5, 5], pbc=True)
    defect = host.copy()
    defect.cell *= 2
    _cube(tmp_path / "host.cube", host, (0, 1, 2, 3))
    _cube(tmp_path / "defect.cube", defect, (0, 1, 2, 3))
    (tmp_path / "pw.out").write_text("highest occupied, lowest unoccupied level (ev): -5.0 -4.0\n")
    manifest = tmp_path / "bundle.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "charge": 1,
                "method_id": "qe:test",
                "host_pw_output": "pw.out",
                "host_potential_cube": "host.cube",
                "defect_potential_cube": "defect.cube",
                "planar_axis": 2,
                "bulk_grid_indices": [1, 2],
                "potential_scale_to_eV": 1,
                "fermi_level_from_vbm_eV": 0.5,
                "dielectric_constant": 10,
            }
        )
    )
    with pytest.raises(ValueError, match="matching cell vectors"):
        produce_charged_defect_evidence(manifest)
