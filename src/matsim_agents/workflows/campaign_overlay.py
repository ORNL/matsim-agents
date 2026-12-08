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

"""Per-site overlay for a full-supercell campaign configuration.

A launcher that runs the same campaign on several systems should not keep a private copy of the
configuration file just to change a handful of site values. The overlay lets it pass those values
at the point of use while the configuration file stays the single source of the science:

* ``--set KEY=VALUE`` overrides one key from the allow-list :data:`ALLOWED_OVERRIDES`.
* ``${VAR}`` and ``${VAR:-default}`` in the file's allow-listed string and numeric values are
  resolved from the environment (see :mod:`matsim_agents.core.envsubst`).

Only allow-listed keys can be overridden; any other key raises :class:`OverlayError` naming it.
Each key has a kind. ``site`` keys (account, queue, paths) do not change a calculation;
``solver`` keys (SCF profile, mixing) change how the SCF converges; ``physics`` keys (cutoffs,
k-mesh, smearing, convergence threshold) change the numbers. Species, structure, magnetism,
Hubbard terms, the functional and the pseudopotential map are never overridable. Every applied
override is returned as a record (:func:`load_campaign`) so it can be written to the manifest and
to ``workload.json``; with no overrides and no substitution the loaded configuration is exactly
the file's.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from matsim_agents.backends.dft.qe_scf_profiles import get_scf_profile
from matsim_agents.core.envsubst import EnvSubstitutionError, EnvUse, substitute_env
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.workflows.full_supercell_campaign import FullSupercellCampaign

SITE = "site"
SOLVER = "solver"
PHYSICS = "physics"

_SMEARING = frozenset(
    {
        "gaussian",
        "gauss",
        "mp",
        "m-p",
        "methfessel-paxton",
        "mv",
        "m-v",
        "marzari-vanderbilt",
        "cold",
        "fd",
        "f-d",
        "fermi-dirac",
    }
)
_WALLTIME = re.compile(r"^(?:\d+-)?\d{1,3}:\d{2}(?::\d{2})?$")
# Keys that keep a literal ``${VAR}`` when the variable is unset (the missing-pseudopotential
# gate then blocks the inputs) instead of raising.
_LITERAL_WHEN_UNSET = frozenset({"qe.pseudo_dir", "qe.pseudo_manifest"})


class OverlayError(ValueError):
    """An override key or value is not allowed."""


def _text(key: str, value: Any) -> str:
    text = str(value).strip()
    if not text:
        raise OverlayError(f"{key}: value must not be empty")
    return text


def _positive_float(key: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise OverlayError(f"{key}: {value!r} is not a number") from None
    if not math.isfinite(number) or number <= 0.0:
        raise OverlayError(f"{key}: {value!r} must be a positive finite number")
    return number


def _mixing_beta(key: str, value: Any) -> float:
    number = _positive_float(key, value)
    if number > 1.0:
        raise OverlayError(f"{key}: {value!r} must be in (0, 1]")
    return number


def _positive_int(key: str, value: Any) -> int:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        raise OverlayError(f"{key}: {value!r} is not an integer") from None
    if number <= 0:
        raise OverlayError(f"{key}: {value!r} must be a positive integer")
    return number


def _kpts(key: str, value: Any) -> list[int]:
    if isinstance(value, str):
        parts = [p for p in re.split(r"[\s,x]+", value.strip().strip("[]()")) if p]
    else:
        parts = list(value)
    if len(parts) != 3:
        raise OverlayError(f"{key}: {value!r} must be three positive integers, e.g. 3,3,3")
    return [_positive_int(key, p) for p in parts]


def _smearing(key: str, value: Any) -> str:
    text = _text(key, value)
    if text.lower() not in _SMEARING:
        raise OverlayError(f"{key}: unknown smearing {text!r}; known: {sorted(_SMEARING)}")
    return text


def _walltime(key: str, value: Any) -> str:
    text = _text(key, value)
    if not _WALLTIME.match(text):
        raise OverlayError(f"{key}: {text!r} is not a Slurm walltime (HH:MM:SS or D-HH:MM:SS)")
    return text


def _scf_profile(key: str, value: Any) -> str:
    text = _text(key, value)
    try:
        get_scf_profile(text)
    except ValueError as error:
        raise OverlayError(f"{key}: {error}") from None
    return text


@dataclass(frozen=True)
class OverrideSpec:
    """One allow-listed key: its kind, a value coercer and a one-line description."""

    kind: str
    coerce: Callable[[str, Any], Any]
    description: str


ALLOWED_OVERRIDES: dict[str, OverrideSpec] = {
    "campaign_id": OverrideSpec(SITE, _text, "campaign identifier"),
    "slurm.account": OverrideSpec(SITE, _text, "Slurm account (metadata only)"),
    "slurm.qos": OverrideSpec(SITE, _text, "Slurm QOS (metadata only)"),
    "slurm.partition": OverrideSpec(SITE, _text, "Slurm partition (metadata only)"),
    "slurm.nodes": OverrideSpec(SITE, _positive_int, "nodes per calculation (metadata only)"),
    "slurm.walltime": OverrideSpec(SITE, _walltime, "walltime (metadata only)"),
    "slurm.job_name": OverrideSpec(SITE, _text, "job name (metadata only)"),
    "slurm.max_concurrent_jobs": OverrideSpec(SITE, _positive_int, "concurrency (metadata only)"),
    "qe.pseudo_dir": OverrideSpec(SITE, _text, "directory holding the UPF files"),
    "qe.pseudo_manifest": OverrideSpec(SITE, _text, "pseudopotential checksum manifest"),
    "qe.scf_profile": OverrideSpec(SOLVER, _scf_profile, "named SCF-solver profile"),
    "qe.mixing_beta": OverrideSpec(SOLVER, _mixing_beta, "SCF mixing beta"),
    "qe.ecutwfc_ry": OverrideSpec(PHYSICS, _positive_float, "wavefunction cutoff, Ry"),
    "qe.ecutrho_ry": OverrideSpec(PHYSICS, _positive_float, "charge-density cutoff, Ry"),
    "qe.degauss_ry": OverrideSpec(PHYSICS, _positive_float, "smearing width, Ry"),
    "qe.smearing": OverrideSpec(PHYSICS, _smearing, "smearing scheme"),
    "qe.kpts": OverrideSpec(PHYSICS, _kpts, "k-point mesh of the full cell"),
    "qe.conv_thr_ry": OverrideSpec(PHYSICS, _positive_float, "SCF convergence threshold, Ry"),
}

_FIXED_SECTIONS = (
    "parent_supercell",
    "numerical_qualification",
    "magnetism",
    "defects",
    "transmutation",
)
_FIXED_QE_KEYS = (
    "functional",
    "pseudopotentials",
    "hubbard_u_eV",
    "hubbard_manifold",
    "hubbard_projector",
    "neb_images",
)


@dataclass
class OverlaidCampaign:
    """A loaded campaign plus what the overlay changed."""

    campaign: FullSupercellCampaign
    overrides: list[dict[str, Any]] = field(default_factory=list)
    env_substitutions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def provenance(self) -> dict[str, Any]:
        return {"overrides": self.overrides, "env_substitutions": self.env_substitutions}


def _lookup(data: Mapping[str, Any], dotted: str) -> Any:
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _store(data: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = data
    for part in parents:
        child = node.get(part)
        if not isinstance(child, dict):
            child = node[part] = {}
        node = child
    node[leaf] = value


def _check_key(key: str) -> OverrideSpec:
    spec = ALLOWED_OVERRIDES.get(key)
    if spec is not None:
        return spec
    section, _, leaf = key.partition(".")
    if section in _FIXED_SECTIONS or (section == "qe" and leaf in _FIXED_QE_KEYS):
        raise OverlayError(
            f"override key {key!r} is not allowed: species, structure, magnetism, Hubbard "
            "terms, the functional and the pseudopotential map are fixed by the configuration "
            "file"
        )
    raise OverlayError(f"unknown override key {key!r}; allowed keys: {sorted(ALLOWED_OVERRIDES)}")


def _resolve(
    key: str, value: str, environ: Mapping[str, str] | None, uses: list[dict[str, Any]]
) -> str:
    found: list[EnvUse] = []
    try:
        text = substitute_env(value, environ, strict=key not in _LITERAL_WHEN_UNSET, uses=found)
    except EnvSubstitutionError as error:
        raise OverlayError(f"{key}: {error}") from None
    uses.extend(
        {"key": key, "variable": use.variable, "used_default": use.used_default} for use in found
    )
    return text


def parse_set_arguments(items: Sequence[str]) -> dict[str, str]:
    """``["a.b=1", ...]`` as an ordered mapping; a repeated key is an error."""
    parsed: dict[str, str] = {}
    for item in items:
        key, separator, value = item.partition("=")
        key = key.strip()
        if not separator or not key:
            raise OverlayError(f"--set expects KEY=VALUE, got {item!r}")
        if key in parsed:
            raise OverlayError(f"override key {key!r} given more than once")
        parsed[key] = value
    return parsed


def load_campaign(
    path: str | os.PathLike[str],
    *,
    set_values: Sequence[str] = (),
    scf_profile: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> OverlaidCampaign:
    """Load a campaign file with the overlay applied.

    *set_values* are ``KEY=VALUE`` strings (``--set``); *scf_profile* is the ``--scf-profile``
    selection, equivalent to ``qe.scf_profile``. With neither, and no ``${VAR}`` reference in an
    allow-listed value, the result equals ``FullSupercellCampaign.from_yaml(path)``.
    """
    data = load_yaml_mapping(Path(path))
    requested = parse_set_arguments(set_values)
    for key in requested:
        _check_key(key)
    uses: list[dict[str, Any]] = []

    # Environment references in the file's own allow-listed values.
    for key, spec in ALLOWED_OVERRIDES.items():
        file_value = _lookup(data, key)
        if isinstance(file_value, str) and "${" in file_value:
            text = _resolve(key, file_value, environ, uses)
            # A reference left literal (unset path variable) stays for the pseudopotential gate.
            _store(data, key, text if "${" in text else spec.coerce(key, text))

    profile_from_set = requested.pop("qe.scf_profile", None)
    applied: list[dict[str, Any]] = []
    for key, raw in requested.items():
        spec = ALLOWED_OVERRIDES[key]
        value = spec.coerce(key, _resolve(key, raw, environ, uses))
        applied.append(
            {
                "key": key,
                "kind": spec.kind,
                "value": value,
                "file_value": _lookup(data, key),
                "source": "--set",
            }
        )
        _store(data, key, value)

    campaign = FullSupercellCampaign.from_mapping(data, path)

    selected = scf_profile or None
    if profile_from_set is not None:
        chosen = _scf_profile(
            "qe.scf_profile", _resolve("qe.scf_profile", profile_from_set, environ, uses)
        )
        if selected is not None and selected != chosen:
            raise OverlayError(
                f"--scf-profile {selected!r} contradicts --set qe.scf_profile={chosen!r}"
            )
        selected = chosen
        source = "--set"
    else:
        source = "--scf-profile"
    if selected:
        applied.append(
            {
                "key": "qe.scf_profile",
                "kind": SOLVER,
                "value": selected,
                "file_value": campaign.qe.scf_profile
                if "scf_profile" in campaign.qe.model_fields_set
                else None,
                "source": source,
            }
        )
        campaign = campaign.with_scf_profile(selected)
    return OverlaidCampaign(campaign=campaign, overrides=applied, env_substitutions=uses)


__all__ = [
    "ALLOWED_OVERRIDES",
    "PHYSICS",
    "SITE",
    "SOLVER",
    "OverlaidCampaign",
    "OverlayError",
    "OverrideSpec",
    "load_campaign",
    "parse_set_arguments",
]
