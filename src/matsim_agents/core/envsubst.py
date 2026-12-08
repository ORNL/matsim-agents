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

"""Environment substitution in configuration strings: ``${VAR}`` and ``${VAR:-default}``.

``${VAR}`` is replaced by the variable's value; ``${VAR:-default}`` by the value when the
variable is set and non-empty, otherwise by ``default`` (the shell rule). A variable that is
unset and has no default stays literal unless the caller asks for ``strict``, which raises
:class:`EnvSubstitutionError` naming the variable.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, MutableSequence
from dataclasses import dataclass

_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class EnvSubstitutionError(ValueError):
    """A referenced variable is unset and has no default."""


@dataclass(frozen=True)
class EnvUse:
    """One substitution that happened: the variable, and whether its default was used."""

    variable: str
    used_default: bool


def substitute_env(
    text: str,
    environ: Mapping[str, str] | None = None,
    *,
    strict: bool = False,
    uses: MutableSequence[EnvUse] | None = None,
) -> str:
    """Return *text* with every ``${VAR}`` / ``${VAR:-default}`` reference resolved."""
    env = os.environ if environ is None else environ

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        value = env.get(name)
        if default is not None:
            used_default = value is None or value == ""
            if uses is not None:
                uses.append(EnvUse(name, used_default))
            return default if used_default else str(value)
        if value is None:
            if strict:
                raise EnvSubstitutionError(f"environment variable {name} is not set")
            return match.group(0)
        if uses is not None:
            uses.append(EnvUse(name, False))
        return value

    return _REFERENCE.sub(replace, text)


__all__ = ["EnvSubstitutionError", "EnvUse", "substitute_env"]
