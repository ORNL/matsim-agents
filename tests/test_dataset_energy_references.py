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

from __future__ import annotations

import pytest
from ase import Atoms

from matsim_agents.workflows.active_learning.trainer import LabelledFrame, append_frames_to_extxyz


def _frame(backend: str) -> LabelledFrame:
    return LabelledFrame(
        atoms=Atoms("H", positions=[[0.0, 0.0, 0.0]]),
        energy_eV=-1.0,
        forces_eV_per_A=None,
        stress_eV_per_A3=None,
        source_work_dir="work",
        iteration=0,
        backend=backend,
        magmoms_muB=None,
    )


def test_rejects_mixed_backends_in_one_append(tmp_path) -> None:
    with pytest.raises(ValueError, match="mix DFT energy references"):
        append_frames_to_extxyz([_frame("vasp"), _frame("qe")], tmp_path / "data.extxyz")


def test_rejects_backend_change_across_appends(tmp_path) -> None:
    path = tmp_path / "data.extxyz"
    assert append_frames_to_extxyz([_frame("vasp")], path) == 1
    with pytest.raises(ValueError, match="existing dataset uses 'vasp'"):
        append_frames_to_extxyz([_frame("qe")], path)


def test_allows_same_backend_across_appends(tmp_path) -> None:
    path = tmp_path / "data.extxyz"
    assert append_frames_to_extxyz([_frame("qe")], path) == 1
    assert append_frames_to_extxyz([_frame("qe")], path) == 1


def test_dft_moments_reach_the_magnetic_trainer(tmp_path) -> None:
    import numpy as np
    from ase.io import read

    from matsim_agents.backends.mlip.hydragnn_magnetic import labelled_moments

    atoms = Atoms("Cr2", positions=[[0.0, 0.0, 0.0], [1.44, 1.44, 1.44]], cell=[2.88] * 3, pbc=True)
    magnetic = LabelledFrame(atoms, -1.0, np.zeros((2, 3)), None, "afm", 0, "qe", [0.8, -0.8])
    unknown = LabelledFrame(atoms, -1.1, np.zeros((2, 3)), None, "nc", 0, "qe", None)
    path = tmp_path / "data.extxyz"
    append_frames_to_extxyz([magnetic, unknown], path)
    first, second = read(path, index=":", format="extxyz")
    np.testing.assert_allclose(labelled_moments(first)[:, 2], [0.8, -0.8])
    with pytest.raises(ValueError, match="magmoms"):
        labelled_moments(second)


def test_magnetic_states_of_one_geometry_are_distinct_labels(tmp_path) -> None:
    import numpy as np
    from ase.io import read

    from matsim_agents.data.governance import validate_labelled_frames

    atoms = Atoms("Cr2", positions=[[0.0, 0.0, 0.0], [1.44, 1.44, 1.44]], cell=[2.88] * 3, pbc=True)

    def frame(name, moments):
        return LabelledFrame(atoms.copy(), -1.0, np.zeros((2, 3)), None, name, 0, "qe", moments)

    states = [frame("nm", [0.0, 0.0]), frame("fm", [0.9, 0.9]), frame("afm", [0.8, -0.8])]
    accepted, summary = validate_labelled_frames(states)
    assert len(accepted) == 3 and summary.duplicate == 0

    path = tmp_path / "data.extxyz"
    append_frames_to_extxyz(states, path)
    existing = read(path, index=":", format="extxyz")
    again = [frame("afm2", [-0.8, 0.8]), frame("unknown", None), frame("fm2", [0.5, 0.5])]
    accepted, summary = validate_labelled_frames(again, existing_frames=existing)
    # A reversed AFM pattern and a frame without moments repeat existing labels.
    assert [f.source_work_dir for f in accepted] == ["fm2"] and summary.duplicate == 2
