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

"""Shared pytest fixtures for matsim-agents tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import write
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from matsim_agents.agents.state import TaskSpec
from matsim_agents.core.relaxation import RelaxationResult


@pytest.fixture(autouse=True)
def _no_ambient_scheduler(monkeypatch):
    # Tests run inside a batch job must not inherit its allocation; tests that need one set it.
    for name in list(os.environ):
        if name.startswith(("SLURM_", "PBS_", "PALS_")):
            monkeypatch.delenv(name)


@pytest.fixture
def unverified_hydragnn_source(monkeypatch):
    """For tests whose HydraGNN loaders are mocked, so no real checkout exists to verify."""
    import matsim_agents.backends.mlip.hydragnn_source as source

    monkeypatch.setattr(source, "verify_hydragnn_source", lambda logdir: {})
    monkeypatch.setattr(source, "imported_hydragnn_root", lambda: Path("/nonexistent/HydraGNN"))

    import matsim_agents.backends.mlip.hydragnn_newhead as newhead

    monkeypatch.setattr(
        newhead, "verify_ft_repo", lambda ft_repo=None: {"commit": "0" * 40, "files": {}}
    )


@pytest.fixture
def elemental_manifest(tmp_path):
    """Synthetic DFT-labelled fixed geometries; not real DFT qualification."""

    def create(energies):
        references = {}
        for element, energy_per_atom in energies.items():
            atoms = Atoms(element + "2")
            path = tmp_path / f"elemental-{element}.extxyz"
            write(path, atoms)
            references[element] = {
                "structure_path": path.name,
                "energy_eV": energy_per_atom * len(atoms),
                "structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        manifest = tmp_path / "elemental-references.json"
        manifest.write_text(
            json.dumps(
                {
                    "backend": "qe",
                    "method_signature": "synthetic-dft",
                    "references": references,
                }
            )
        )
        return manifest

    return create


@pytest.fixture
def dataset_method_sidecar():
    def create(dataset, reference_manifest, *, method_signature_elements=None):
        from matsim_agents.data.governance import (
            DatasetValidationSummary,
            write_dataset_manifest,
        )

        reference = json.loads(reference_manifest.read_text())
        return write_dataset_manifest(
            dataset,
            dft_backend=reference["backend"],
            method_signature=reference["method_signature"],
            energy_reference=f"{reference['backend']}:native_total_energy",
            validation=DatasetValidationSummary(),
            method_signature_elements=method_signature_elements,
        )

    return create


# ── fake LLM helpers ──────────────────────────────────────────────────────────


def make_fake_llm(*responses: str) -> FakeListChatModel:
    """Return a FakeListChatModel that yields each response in order."""
    return FakeListChatModel(responses=list(responses))


@pytest.fixture
def fake_llm():
    """A simple stub LLM that returns 'OK' for any invocation."""
    return make_fake_llm("OK")


# ── structure & file fixtures ─────────────────────────────────────────────────

_SI_VASP = """\
Si FCC
1.0
  2.715  2.715  0.000
  0.000  2.715  2.715
  2.715  0.000  2.715
Si
2
Direct
  0.000  0.000  0.000
  0.250  0.250  0.250
"""


@pytest.fixture
def si_vasp(tmp_path: Path) -> str:
    """Write a minimal Si VASP structure and return the path."""
    p = tmp_path / "Si.vasp"
    p.write_text(_SI_VASP)
    return str(p)


@pytest.fixture
def fake_relaxation_result(si_vasp: str, tmp_path: Path) -> RelaxationResult:
    """A synthetic RelaxationResult pointing at tmp files."""
    opt = str(tmp_path / "Si_opt.vasp")
    Path(opt).write_text(_SI_VASP)
    return RelaxationResult(
        structure_path=si_vasp,
        optimized_structure_path=opt,
        trajectory_path=str(tmp_path / "Si.traj"),
        log_csv_path=str(tmp_path / "Si.csv"),
        final_energy_eV=-5.432,
        final_max_force_eV_per_A=0.009,
        num_steps=42,
        converged=True,
    )


@pytest.fixture
def fake_task(si_vasp: str) -> TaskSpec:
    return TaskSpec(structure_path=si_vasp, optimizer="FIRE", maxiter=10)


# ── chat config fixture ───────────────────────────────────────────────────────


@pytest.fixture
def discovery_config(tmp_path: Path, si_vasp: str):
    """A DiscoveryChatConfig with all paths pointing at tmp_path."""
    from matsim_agents.agents.interactive_chat import DiscoveryChatConfig

    logdir = tmp_path / "logdir"
    logdir.mkdir()
    (logdir / "config.json").write_text("{}")

    return DiscoveryChatConfig(
        mlip={
            "backend": "hydragnn",
            "logdir": str(logdir),
        },
        output_dir=str(tmp_path / "outputs"),
        auto_confirm=True,
    )
