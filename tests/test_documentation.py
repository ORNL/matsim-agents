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

"""Regression checks for claims made by repository documentation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

VALIDATOR = (
    Path(__file__).resolve().parents[1] / "scripts" / "diagnostics" / "validate_documentation.py"
)


def _load_validator() -> ModuleType:
    # Load by path: the top-level name ``scripts`` is also claimed by installed
    # packages (mace-torch ships one), which would shadow the repository folder.
    spec = importlib.util.spec_from_file_location("validate_documentation", VALIDATOR)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_documentation_matches_repository() -> None:
    violations = _load_validator().collect_violations()
    assert not violations, "Documentation contract violations:\n" + "\n".join(violations)


@pytest.mark.parametrize("name", ["monitor", "missing_documented_symbol"])
def test_documented_import_resolves_submodules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    import matsim_agents.core

    monkeypatch.delattr(matsim_agents.core, name, raising=False)
    validator = _load_validator()
    monkeypatch.setattr(validator, "REPOSITORY_ROOT", tmp_path)
    document = tmp_path / "example.md"
    document.write_text(f"```python\nfrom matsim_agents.core import {name}\n```\n")

    violations = validator.validate_documented_imports([document])

    if name == "monitor":
        assert violations == []
    else:
        assert violations == [f"example.md: matsim_agents.core.{name} is unavailable"]
