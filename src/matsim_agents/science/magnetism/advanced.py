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

"""Request contracts for spin spirals and disordered local moments.

A request is executed only by a backend that implements ``execute_spin_spiral`` or
``execute_dlm``; ``backends.dft.vasp_advanced_magnetism`` does for VASP. No QE adapter does.
"""

from __future__ import annotations

import math
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

Finite = Annotated[float, Field(allow_inf_nan=False)]
Vector3 = tuple[Finite, Finite, Finite]


class QualifiedSpinSpiralBackend(Protocol):
    """Backend capability boundary for generalized-Bloch spin-spiral calculations."""

    def execute_spin_spiral(self, request: SpinSpiralRequest) -> dict: ...


class QualifiedDLMBackend(Protocol):
    """Backend capability boundary for configurational DLM sampling and free energies."""

    def execute_dlm(self, request: DLMEnsembleRequest) -> dict: ...


class SpinSpiralRequest(BaseModel):
    """Explicit generalized-Bloch spin-spiral request; executed by a qualified backend only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure_id: str = Field(min_length=1)
    method_signature: str = Field(min_length=1)
    atom_ids: tuple[StrictInt, ...] = Field(min_length=1)
    moment_magnitudes_muB: tuple[Finite, ...] = Field(min_length=1)
    q_vector_reciprocal_lattice: Vector3
    rotation_axis: Vector3
    phase_origin_rad: Finite = 0.0

    @model_validator(mode="after")
    def _valid(self) -> SpinSpiralRequest:
        if len(set(self.atom_ids)) != len(self.atom_ids):
            raise ValueError("spin-spiral atom IDs must be unique")
        if len(self.atom_ids) != len(self.moment_magnitudes_muB):
            raise ValueError("spin-spiral moments must cover every atom ID")
        if any(moment <= 0 for moment in self.moment_magnitudes_muB):
            raise ValueError("spin-spiral moment magnitudes must be positive")
        if not any(abs(value) > 0 for value in self.q_vector_reciprocal_lattice):
            raise ValueError("spin-spiral q-vector must be nonzero")
        if any(abs(value) > 0.5 for value in self.q_vector_reciprocal_lattice):
            raise ValueError("spin-spiral q-vector must lie in the first reciprocal cell")
        if math.isclose(sum(value * value for value in self.rotation_axis), 0.0):
            raise ValueError("spin-spiral rotation axis must be nonzero")
        return self

    def require_backend_support(self) -> None:
        raise NotImplementedError(
            "spin-spiral requests need a backend that implements execute_spin_spiral; "
            "this one does not execute generalized-Bloch spin spirals"
        )


def _validate_json_evidence(evidence: object, kind: str) -> dict:
    if not isinstance(evidence, dict):
        raise ValueError(f"qualified {kind} backend must return a JSON object")
    try:
        import json

        json.dumps(evidence, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"qualified {kind} backend evidence is not finite JSON data") from exc
    return evidence


def execute_spin_spiral(request: SpinSpiralRequest, backend: object) -> dict:
    """Execute a spin-spiral request only through a structurally qualified backend."""
    execute = getattr(backend, "execute_spin_spiral", None)
    if not callable(execute):
        request.require_backend_support()
    if not callable(execute):
        raise AssertionError("spin-spiral backend support check did not fail closed")
    evidence = execute(request)
    return _validate_json_evidence(evidence, "spin-spiral")


class DLMEnsembleRequest(BaseModel):
    """Disordered-local-moment ensemble request; requires a qualified ensemble backend."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure_id: str = Field(min_length=1)
    method_signature: str = Field(min_length=1)
    atom_ids: tuple[StrictInt, ...] = Field(min_length=2)
    species: tuple[str, ...] = Field(min_length=2)
    moment_magnitudes_muB: tuple[Finite, ...] = Field(min_length=2)
    temperature_K: Finite = Field(ge=0)
    n_configurations: int = Field(ge=2)
    seed: int = 0

    @model_validator(mode="after")
    def _coverage(self) -> DLMEnsembleRequest:
        n = len(self.atom_ids)
        if len(set(self.atom_ids)) != n:
            raise ValueError("DLM atom IDs must be unique")
        if len(self.species) != n or len(self.moment_magnitudes_muB) != n:
            raise ValueError("DLM species and moments must cover every atom ID")
        if any(not symbol.strip() for symbol in self.species):
            raise ValueError("DLM species symbols must be nonempty")
        if any(moment <= 0 for moment in self.moment_magnitudes_muB):
            raise ValueError("DLM moment magnitudes must be positive")
        return self

    def require_backend_support(self) -> None:
        raise NotImplementedError(
            "DLM ensembles need a backend that implements execute_dlm; this one provides "
            "no configurational sampling or magnetic free energies"
        )


def execute_dlm(request: DLMEnsembleRequest, backend: object) -> dict:
    """Execute a DLM request only through a structurally qualified backend."""
    execute = getattr(backend, "execute_dlm", None)
    if not callable(execute):
        request.require_backend_support()
    if not callable(execute):
        raise AssertionError("DLM backend support check did not fail closed")
    evidence = execute(request)
    return _validate_json_evidence(evidence, "DLM")


__all__ = [
    "DLMEnsembleRequest",
    "execute_dlm",
    "QualifiedDLMBackend",
    "QualifiedSpinSpiralBackend",
    "SpinSpiralRequest",
    "execute_spin_spiral",
]
