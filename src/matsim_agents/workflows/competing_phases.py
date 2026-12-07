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

"""Phase stability of alloy targets against generated competing phases (MLIP hull).

``plan`` lists what would be relaxed without loading a model. ``run`` relaxes the target
structures and every competing prototype with one MLIP, builds method-matched
:class:`FiniteTemperatureEntry` records and evaluates the finite-temperature hull for each
target. The report carries a ``phase_stability`` verdict (``stable``, ``metastable``,
``unstable`` or ``None``) in the vocabulary of :mod:`materials_classification`.

Limits recorded in every report: static MLIP energies with an ideal-solution mixing
entropy on solid-solution targets only (no vibrational, magnetic or electronic free
energy, so BCC vibrational entropy is not credited); prototype candidates only; no DFT
check; competing phases that fail to relax are dropped, which can only make a target look
more stable, and the report says so.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.core.methods import method_signature
from matsim_agents.science.thermodynamics.competing_phases import (
    BINARY_PROTOTYPES,
    UNARY_PROTOTYPES,
    CompetingCandidate,
    atoms_formula,
    classify_hull_distance,
    generate_candidates,
    substitute_fraction,
)
from matsim_agents.science.thermodynamics.finite_temperature import (
    FiniteTemperatureEntry,
    finite_temperature_hull,
    ideal_solution_configurational_entropy_eV_per_atom_K,
)

REPORT_SCHEMA = "matsim_agents.competing_phases_report.v1"
LIMITS = (
    "static MLIP energies; ideal-solution mixing entropy on solid-solution targets only",
    "no vibrational, magnetic or electronic free energy (BCC vibrational entropy not credited)",
    "prototype candidates only (unary, binary Laves C14/C15, A15, sigma): not exhaustive",
    "no DFT validation of any hull distance",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Substitution(_Strict):
    """Replace ``fraction`` of the ``source`` atoms with ``replacement`` (evenly spaced)."""

    source: str = Field(min_length=1)
    replacement: str = Field(min_length=1)
    fraction: float = Field(gt=0.0, le=1.0)


class TargetSpec(_Strict):
    label: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    structure: Path
    substitutions: tuple[Substitution, ...] = ()
    solid_solution: bool = True


class RelaxSettings(_Strict):
    fmax_eV_per_A: float = Field(default=0.02, gt=0.0)
    max_steps: int = Field(default=400, gt=0)
    maxstep_A: float = Field(default=0.1, gt=0.0)


class CompetingPhasesConfig(_Strict):
    mlip: dict[str, Any]
    output_dir: Path
    targets: tuple[TargetSpec, ...] = Field(min_length=1)
    temperatures_K: tuple[float, ...] = Field(min_length=1)
    operating_temperature_K: float | None = None
    unary_prototypes: tuple[str, ...] = UNARY_PROTOTYPES
    binary_prototypes: tuple[str, ...] = BINARY_PROTOTYPES
    pairs: tuple[tuple[str, str], ...] | None = None
    volumes_A3_per_atom: dict[str, float] = Field(default_factory=dict)
    relaxation: RelaxSettings = RelaxSettings()
    stable_tolerance_eV_per_atom: float = Field(default=0.005, ge=0.0)
    metastable_tolerance_eV_per_atom: float = Field(default=0.050, ge=0.0)

    @field_validator("temperatures_K")
    @classmethod
    def _temperatures(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(t) or t < 0 for t in value):
            raise ValueError("temperatures_K must be finite and nonnegative")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> CompetingPhasesConfig:
        labels = [t.label for t in self.targets]
        if len(set(labels)) != len(labels):
            raise ValueError("target labels must be unique")
        if self.stable_tolerance_eV_per_atom > self.metastable_tolerance_eV_per_atom:
            raise ValueError("stable tolerance must not exceed metastable tolerance")
        if (
            self.operating_temperature_K is not None
            and self.operating_temperature_K not in self.temperatures_K
        ):
            raise ValueError("operating_temperature_K must be one of temperatures_K")
        return self

    @property
    def operating_K(self) -> float:
        if self.operating_temperature_K is not None:
            return self.operating_temperature_K
        return max(self.temperatures_K)


def load_competing_phases_config(path: str | Path) -> CompetingPhasesConfig:
    """Read the YAML file; ``${VAR}`` expands from the environment and ``vars:``."""
    import yaml

    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.core.yamlio import load_yaml_mapping
    from matsim_agents.execution.variables import expand_variables, variable_defaults

    path = Path(path).expanduser().resolve()
    data = load_yaml_mapping(path)
    defaults = variable_defaults(data.get("vars"), source=path)
    body = {k: v for k, v in data.items() if k not in {"vars", "mlip"}}
    body = yaml.safe_load(expand_variables(yaml.safe_dump(body), defaults, source=path))
    body["mlip"] = load_mlip_config(path).model_dump(mode="json") if "mlip" in data else {}

    def resolve(value: str | Path) -> Path:
        p = Path(str(value)).expanduser()
        return p if p.is_absolute() else (path.parent / p).resolve()

    body["output_dir"] = resolve(body.get("output_dir", "competing-phases-output"))
    body["targets"] = [{**t, "structure": resolve(t["structure"])} for t in body.get("targets", [])]
    return CompetingPhasesConfig.model_validate(body)


def _target_atoms(spec: TargetSpec) -> Any:
    from ase.io import read

    atoms = read(str(spec.structure))
    for sub in spec.substitutions:
        atoms = substitute_fraction(atoms, sub.source, sub.replacement, sub.fraction)
    return atoms


def _configured_elements(cfg: CompetingPhasesConfig, targets: Mapping[str, Any]) -> list[str]:
    elements: dict[str, None] = {}
    for atoms in targets.values():
        elements.update(dict.fromkeys(atoms.get_chemical_symbols()))
    return list(elements)


def _candidates_for(
    cfg: CompetingPhasesConfig, elements: list[str], volume_lookup: Callable[[str], float] | None
) -> list[CompetingCandidate]:
    kwargs: dict[str, Any] = {}
    if volume_lookup is not None:
        kwargs["volume_lookup"] = volume_lookup
    return generate_candidates(
        elements,
        unary=cfg.unary_prototypes,
        binary=cfg.binary_prototypes,
        pairs=cfg.pairs,
        volumes_A3_per_atom=cfg.volumes_A3_per_atom,
        **kwargs,
    )


def plan_competing_phases(cfg: CompetingPhasesConfig) -> dict[str, Any]:
    """List the structures that ``run`` would relax; loads no model and relaxes nothing."""
    targets = {t.label: _target_atoms(t) for t in cfg.targets}
    elements = _configured_elements(cfg, targets)
    candidates = _candidates_for(cfg, elements, None)
    structures = [
        {"phase_id": f"target:{label}", "n_atoms": len(a), "formula": atoms_formula(a)}
        for label, a in targets.items()
    ] + [
        {"phase_id": c.phase_id, "n_atoms": len(c.atoms), "formula": c.formula} for c in candidates
    ]
    return {
        "elements": elements,
        "n_targets": len(targets),
        "n_competing_phases": len(candidates),
        "n_relaxations": len(structures),
        "temperatures_K": list(cfg.temperatures_K),
        "structures": structures,
        "limits": list(LIMITS),
        "executed": False,
    }


def _model_identity(mlip: Mapping[str, Any]) -> dict[str, Any]:
    from matsim_agents.backends.mlip.config import parse_mlip_config

    backend = parse_mlip_config(mlip)
    files = backend.model_files()
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise ValueError(f"model files not found: {', '.join(missing)}")
    return {
        "identifier": backend.model_identifier(),
        "files": {str(p): sha256_file(p) for p in files},
    }


def _relax_one(
    phase_id: str,
    atoms: Any,
    calculator: Any,
    cfg: CompetingPhasesConfig,
    root: Path,
    key: str,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    from ase.io import read, write

    from matsim_agents.science.thermodynamics.unary_references import relax_structure

    stem = phase_id.replace(":", "_").replace("/", "_")
    cached = cache.get(phase_id)
    if cached is not None and cached.get("key") == key:
        return cached
    start = root / "structures" / f"{stem}.initial.extxyz"
    final = root / "structures" / f"{stem}.relaxed.extxyz"
    start.parent.mkdir(parents=True, exist_ok=True)
    write(str(start), atoms)
    converged, steps, max_force, energy = relax_structure(
        start,
        calculator,
        output_path=final,
        log_path=root / "structures" / f"{stem}.relax.log",
        max_steps=cfg.relaxation.max_steps,
        fmax_eV_per_A=cfg.relaxation.fmax_eV_per_A,
        maxstep_A=cfg.relaxation.maxstep_A,
        relax_cell=True,
    )
    relaxed = read(str(final))
    record = {
        "phase_id": phase_id,
        "key": key,
        "formula": atoms_formula(relaxed),
        "n_atoms": len(relaxed),
        "converged": bool(converged),
        "steps": int(steps),
        "max_force_eV_per_A": float(max_force),
        "energy_eV": float(energy),
        "volume_A3_per_atom": float(relaxed.get_volume()) / len(relaxed),
    }
    with (root / "relaxations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def _load_cache(root: Path) -> dict[str, dict[str, Any]]:
    path = root / "relaxations.jsonl"
    if not path.is_file():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            cache[record["phase_id"]] = record
    return cache


def _composition(atoms: Any) -> dict[str, float]:
    symbols = atoms.get_chemical_symbols()
    return {s: symbols.count(s) / len(symbols) for s in dict.fromkeys(symbols)}


def run_competing_phases(
    cfg: CompetingPhasesConfig,
    calc_factory: Callable[[], Any] | None = None,
    *,
    model_identity: str | None = None,
    volume_lookup: Callable[[str], float] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Relax targets and competing phases, then evaluate each target's hull verdict.

    An injected ``calc_factory`` needs a ``model_identity`` string that changes whenever its
    predictions would; otherwise the identity comes from the config's MLIP backend.
    """
    if calc_factory is None:
        if not cfg.mlip:
            raise ValueError("no mlip block in the config and no calculator supplied")
        from matsim_agents.backends.mlip.calculator import make_mlip_calculator

        identity: Any = _model_identity(cfg.mlip)

        def calc_factory() -> Any:
            return make_mlip_calculator(cfg.mlip)

    else:
        if model_identity is None:
            raise ValueError("an injected calculator requires model_identity")
        identity = model_identity

    targets = {t.label: _target_atoms(t) for t in cfg.targets}
    elements = _configured_elements(cfg, targets)
    candidates = _candidates_for(cfg, elements, volume_lookup)
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    signature = method_signature(
        {"model": identity, "relaxation": cfg.relaxation.model_dump(mode="json")}
    )
    cache = _load_cache(root)
    calculator = calc_factory()

    def key_for(phase_id: str, atoms: Any) -> str:
        return sha256_json(
            {
                "signature": signature,
                "phase_id": phase_id,
                "symbols": atoms.get_chemical_symbols(),
                "cell": atoms.cell.array.round(8).tolist(),
                "positions": atoms.positions.round(8).tolist(),
            }
        )

    records: dict[str, dict[str, Any]] = {}
    jobs = [(f"target:{label}", atoms) for label, atoms in targets.items()] + [
        (c.phase_id, c.atoms) for c in candidates
    ]
    for index, (phase_id, atoms) in enumerate(jobs, start=1):
        log(f"[{index}/{len(jobs)}] relax {phase_id} ({len(atoms)} atoms)")
        records[phase_id] = _relax_one(
            phase_id, atoms, calculator, cfg, root, key_for(phase_id, atoms), cache
        )

    dropped = sorted(
        pid
        for pid, rec in records.items()
        if not rec["converged"] and not pid.startswith("target:")
    )
    competing_ok = [c for c in candidates if records[c.phase_id]["converged"]]
    report_targets = []
    for spec in cfg.targets:
        target_id = f"target:{spec.label}"
        target_atoms = targets[spec.label]
        target_rec = records[target_id]
        entry_row: dict[str, Any] = {
            "label": spec.label,
            "formula": target_rec["formula"],
            "composition": _composition(target_atoms),
            "n_atoms": target_rec["n_atoms"],
            "relaxation_converged": target_rec["converged"],
            "phase_stability": None,
            "operating_temperature_K": cfg.operating_K,
            "hull": None,
            "dropped_competing_phases": [],
            "limits": list(LIMITS),
        }
        if not target_rec["converged"]:
            entry_row["note"] = "target relaxation did not converge; no verdict"
            report_targets.append(entry_row)
            continue
        target_elements = set(target_atoms.get_chemical_symbols())
        entries = [
            FiniteTemperatureEntry(
                phase_id=target_id,
                formula=target_rec["formula"],
                method_signature=signature,
                temperature_K=0.0,
                static_energy_eV_per_atom=target_rec["energy_eV"] / target_rec["n_atoms"],
                n_atoms=target_rec["n_atoms"],
                configurational_entropy_eV_per_atom_K=(
                    ideal_solution_configurational_entropy_eV_per_atom_K(_composition(target_atoms))
                    if spec.solid_solution
                    else 0.0
                ),
                free_energy_method="ideal_solution" if spec.solid_solution else "component_sum",
            )
        ]
        for cand in competing_ok:
            if not set(cand.elements) <= target_elements:
                continue
            rec = records[cand.phase_id]
            entries.append(
                FiniteTemperatureEntry(
                    phase_id=cand.phase_id,
                    formula=rec["formula"],
                    method_signature=signature,
                    temperature_K=0.0,
                    static_energy_eV_per_atom=rec["energy_eV"] / rec["n_atoms"],
                    n_atoms=rec["n_atoms"],
                )
            )
        present = {el for e in entries for el in _formula_elements(e.formula)}
        missing_refs = sorted(
            el
            for el in target_elements
            if not any(e.formula == f"{el}{e.n_atoms}" for e in entries)
        )
        if missing_refs or not target_elements <= present:
            entry_row["note"] = f"no converged unary reference for {missing_refs}; no verdict"
            report_targets.append(entry_row)
            continue
        hull = finite_temperature_hull(entries, cfg.temperatures_K, target_rec["formula"])
        entry_row["hull"] = hull.model_dump(mode="json")
        operating = next(p for p in hull.points if math.isclose(p.temperature_K, cfg.operating_K))
        entry_row["energy_above_hull_eV_per_atom"] = operating.energy_above_hull_eV_per_atom
        entry_row["decomposition_at_operating_temperature"] = [
            list(row) for row in operating.decomposition
        ]
        entry_row["phase_stability"] = classify_hull_distance(
            operating.energy_above_hull_eV_per_atom,
            stable_tolerance_eV_per_atom=cfg.stable_tolerance_eV_per_atom,
            metastable_tolerance_eV_per_atom=cfg.metastable_tolerance_eV_per_atom,
        )
        entry_row["dropped_competing_phases"] = dropped
        entry_row["verdict_complete"] = not dropped
        report_targets.append(entry_row)

    report = {
        "schema": REPORT_SCHEMA,
        "method_signature": signature,
        "model_identity": identity,
        "temperatures_K": list(cfg.temperatures_K),
        "tolerances_eV_per_atom": {
            "stable": cfg.stable_tolerance_eV_per_atom,
            "metastable": cfg.metastable_tolerance_eV_per_atom,
        },
        "n_competing_phases_relaxed": len(candidates),
        "unconverged_competing_phases": dropped,
        "targets": report_targets,
        "limits": list(LIMITS),
    }
    destination = root / "competing-phases-report.json"
    atomic_write_text(destination, json.dumps(report, indent=2, sort_keys=True))
    report["output_path"] = str(destination)
    return report


def _formula_elements(formula: str) -> set[str]:
    from pymatgen.core import Composition

    return {str(el) for el in Composition(formula).elements}


__all__ = [
    "LIMITS",
    "REPORT_SCHEMA",
    "CompetingPhasesConfig",
    "TargetSpec",
    "load_competing_phases_config",
    "plan_competing_phases",
    "run_competing_phases",
]
