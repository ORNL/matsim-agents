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

"""Generated inputs and manifests do not depend on the resource-limit environment variables.

The 1,024-atom W-Ta-Cr-V-Hf-Mo campaign is prepared with ``MATSIM_DFT_NPOOL``,
``MATSIM_DFT_TIMEOUT_SEC`` and ``MATSIM_MAX_NODE_HOURS`` unset and then set. Every file except the
per-calculation sidecars (``workload.json``, ``outcome.json``) must be byte-identical.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from matsim_agents.workflows import full_supercell_campaign as fsc
from tests.test_qe_scf_profiles import PROFILE, _config

ENV = {
    "MATSIM_DFT_NPOOL": "4",
    "MATSIM_DFT_TIMEOUT_SEC": "3600",
    "MATSIM_MAX_NODE_HOURS": "10",
}
SIDECARS = {"workload.json", "outcome.json"}


def _prepare(tmp_path: Path, monkeypatch, env: dict[str, str] | None, **qe_extra):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    out = tmp_path / "out"
    if out.exists():
        shutil.rmtree(out)
    cfg = _config(tmp_path, **qe_extra)
    entries = fsc.prepare_campaign(cfg, out, git_revision="test")
    files = {
        str(p.relative_to(out)): p.read_bytes()
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name not in SIDECARS
    }
    return entries, files


@pytest.mark.parametrize("qe_extra", [{}, {"scf_profile": PROFILE}], ids=["default", "profile"])
def test_1024_atom_inputs_and_manifests_byte_identical(tmp_path, monkeypatch, qe_extra):
    entries_a, files_a = _prepare(tmp_path, monkeypatch, None, **qe_extra)
    entries_b, files_b = _prepare(tmp_path, monkeypatch, ENV, **qe_extra)
    assert entries_a == entries_b
    assert files_a.keys() == files_b.keys()
    assert any(name.endswith("/pw.in") for name in files_a)
    assert "campaign_manifest.json" in files_a
    assert files_a == files_b
