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

"""A converged pw.x run stays converged when many MPI ranks print after "JOB DONE."

Seen on Lux with 96 ranks: each rank's "Fortran STOP" / IEEE-exception lines pushed
"JOB DONE." out of the 4 KiB tail the parser used to search.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from matsim_agents.backends.dft import qe


def _parsed(monkeypatch, tmp_path, body: str):
    atoms = Atoms("Cr2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((2, 3)))
    monkeypatch.setattr(qe, "ase_read", lambda *a, **k: atoms)
    out = tmp_path / "pw.out"
    out.write_text(body)
    return qe._parse_pw_out(str(out), str(tmp_path), 0, 0.0, "qe")


RANK_NOISE = "IEEE arithmetic exceptions signaled: INEXACT\nFortran STOP\n" * 96


def test_job_done_before_per_rank_noise_is_converged(monkeypatch, tmp_path):
    body = "     convergence has been achieved in  39 iterations\n   JOB DONE.\n" + RANK_NOISE
    assert len(RANK_NOISE) > 4096
    assert _parsed(monkeypatch, tmp_path, body).converged


def test_unconverged_scf_anywhere_is_not_converged(monkeypatch, tmp_path):
    body = "     convergence NOT achieved after 200 iterations: stopping\n" + RANK_NOISE
    body += "   JOB DONE.\n"
    res = _parsed(monkeypatch, tmp_path, body)
    assert not res.converged
    assert "SCF did not converge" in res.notes
