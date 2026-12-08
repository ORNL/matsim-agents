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

"""Environment substitution: ``${VAR}`` and ``${VAR:-default}``."""

from __future__ import annotations

import pytest

from matsim_agents.core.envsubst import EnvSubstitutionError, EnvUse, substitute_env


def test_plain_text_is_unchanged():
    assert substitute_env("no references here $X", {}) == "no references here $X"


def test_variable_is_replaced():
    assert substitute_env("${A}/x", {"A": "/p"}) == "/p/x"


def test_default_used_when_unset_or_empty():
    assert substitute_env("${A:-d}", {}) == "d"
    assert substitute_env("${A:-d}", {"A": ""}) == "d"
    assert substitute_env("${A:-d}", {"A": "v"}) == "v"
    assert substitute_env("${A:-}", {}) == ""


def test_unset_without_default_stays_literal_unless_strict():
    assert substitute_env("${A}", {}) == "${A}"
    with pytest.raises(EnvSubstitutionError, match="A is not set"):
        substitute_env("${A}", {}, strict=True)


def test_uses_are_recorded():
    uses: list[EnvUse] = []
    substitute_env("${A}:${B:-x}:${C:-y}", {"A": "1", "C": "3"}, uses=uses)
    assert uses == [EnvUse("A", False), EnvUse("B", True), EnvUse("C", False)]


def test_reads_the_process_environment_by_default(monkeypatch):
    monkeypatch.setenv("MATSIM_TEST_ENVSUBST", "ok")
    assert substitute_env("${MATSIM_TEST_ENVSUBST}") == "ok"
