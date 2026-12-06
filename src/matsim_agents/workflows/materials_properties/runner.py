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

"""Run the enabled stages in order, resumably, and write one JSON file per stage.

Each finished stage is appended to ``stages.jsonl`` (a ``KeyedResultLog``) under a key that
hashes the stage settings, the material, the MLIP config, the model's identity (its
identifier, the SHA-256 of every file that determines its predictions and, for HydraGNN, the
verified source commit) and the lattice
parameter the stage was built at. A rerun with the same inputs skips finished stages; a
changed setting misses and reruns. A stage that raises is recorded as an error in the
summary and is not cached; the stages after it still run, except that nothing runs without
the equilibrium stage. When the model cannot be identified (a HydraGNN logdir whose
checkpoint is only chosen at load time, a HydraGNN checkout that is not the recorded clean
commit, or an injected calculator without ``model_identity``) nothing is reused.
"""

from __future__ import annotations

import json
import math
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.core.restart import KeyedResultLog
from matsim_agents.science.phonons.force_constants import DisplacementSettings, displacement_count
from matsim_agents.workflows.materials_properties.alloy_stage import run_alloy
from matsim_agents.workflows.materials_properties.calculators import ModelCalls
from matsim_agents.workflows.materials_properties.config import MaterialsPropertiesConfig
from matsim_agents.workflows.materials_properties.defect_stage import (
    run_grain_boundary,
    run_loops,
    run_stacking_fault,
    run_surface,
)
from matsim_agents.workflows.materials_properties.diffusion_stage import run_diffusion
from matsim_agents.workflows.materials_properties.equilibrium import (
    fixed_lattice,
    run_equilibrium,
)
from matsim_agents.workflows.materials_properties.phonon_stage import run_phonons

StageFn = Callable[[], dict[str, Any]]


@dataclass
class StageRecord:
    name: str
    status: str  # done | cached | error
    seconds: float = 0.0
    converged: bool | None = None
    problems: list[str] = field(default_factory=list)
    error: str | None = None


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _dumps(value: Any) -> str:
    return json.dumps(value, default=_json_default, indent=2, sort_keys=True)


def _stage_plan(cfg: MaterialsPropertiesConfig) -> list[tuple[str, Any]]:
    stages: list[tuple[str, Any]] = []
    if cfg.phonons.enabled:
        stages.append(("phonons", cfg.phonons))
    if cfg.surfaces is not None and cfg.surfaces.enabled:
        for m in cfg.surfaces.millers:
            stages.append((f"surface_{''.join(str(i) for i in m)}", (cfg.surfaces, m)))
    for sf in cfg.stacking_faults:
        if sf.enabled:
            stages.append((f"stacking_fault_{sf.name}", sf))
    for gb in cfg.grain_boundaries:
        if gb.enabled:
            stages.append((f"grain_boundary_{gb.name}", gb))
    if cfg.loops is not None and cfg.loops.enabled:
        stages.append((f"loops_{cfg.loops.kind}", cfg.loops))
    if cfg.alloy is not None and cfg.alloy.enabled:
        stages.append(("alloy", cfg.alloy))
    if cfg.diffusion is not None and cfg.diffusion.enabled:
        stages.append((f"diffusion_{cfg.diffusion.defect}", cfg.diffusion))
    return stages


def plan_properties(cfg: MaterialsPropertiesConfig) -> dict[str, Any]:
    """Stages that would run, with the model-call counts that can be known in advance."""
    out: list[dict[str, Any]] = [
        {
            "stage": "equilibrium" if cfg.equilibrium.enabled else "reference",
            "energy_calls": len(cfg.equilibrium.linear_strains) + 1
            if cfg.equilibrium.enabled
            else 1,
        }
    ]
    for name, stage in _stage_plan(cfg):
        entry: dict[str, Any] = {"stage": name}
        if name == "phonons":
            n_atoms = _atoms_per_cubic_cell(cfg.material.lattice) * math.prod(stage.supercell)
            per = displacement_count(
                n_atoms, DisplacementSettings(displacements_A=stage.displacements_A)
            )
            entry["force_calls"] = per * (1 + len(stage.qha_linear_strains))
        elif name.startswith("diffusion"):
            entry["md_steps"] = len(stage.temperatures_K) * (
                stage.equilibration_steps + stage.production_steps
            )
        elif name == "alloy":
            entry["training_structures"] = len(stage.training_compositions) * (
                stage.structures_per_composition
            )
        out.append(entry)
    return {"output_dir": str(cfg.output_dir), "material": cfg.material.model_dump(), "stages": out}


def _atoms_per_cubic_cell(lattice: str) -> int:
    return {"sc": 1, "bcc": 2, "fcc": 4}[lattice]


def _mlip_identity(mlip: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """``(identity, None)``, or ``(None, reason)`` when the model files cannot be pinned."""
    from matsim_agents.backends.mlip.config import parse_mlip_config

    try:
        backend = parse_mlip_config(mlip)
        files = backend.model_files()
    except ValueError as error:
        return None, str(error)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        return None, f"model files not found: {', '.join(missing)}"
    try:
        source = backend.model_source()
    except (ValueError, OSError, ImportError) as error:
        return None, f"model source not verified: {error}"
    return {
        "identifier": backend.model_identifier(),
        "files": {str(p): sha256_file(p) for p in files},
        "source": source,
    }, None


def run_properties(
    cfg: MaterialsPropertiesConfig,
    calc_factory: Callable[[], Any] | None = None,
    *,
    model_identity: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run every enabled stage; ``calc_factory`` defaults to the config's MLIP backend.

    An injected ``calc_factory`` is not described by ``cfg.mlip``: pass ``model_identity``
    (any string that changes whenever its predictions would) to let later runs reuse stages.
    """
    reason = None
    if calc_factory is not None:
        identity: Any = model_identity
        if identity is None:
            reason = "an injected calculator without model_identity"
    else:
        if not cfg.mlip:
            raise ValueError("no mlip block in the config and no calculator supplied")
        from matsim_agents.backends.mlip.calculator import make_mlip_calculator

        def calc_factory() -> Any:
            return make_mlip_calculator(cfg.mlip)

        identity, reason = _mlip_identity(cfg.mlip)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = KeyedResultLog(out_dir / "stages.jsonl", encode=_dumps_line)
    done = cache.load()
    if reason is not None:
        # Results are still recorded, but none (old or new) is reused by an unidentified model.
        log(f"[cache] model not identified ({reason}): no finished stage is reused")
        done = {}
        identity = {"unidentified_run": time.time_ns()}
    calls = ModelCalls(calc_factory, cfg.relaxation)
    base = {
        "material": cfg.material.model_dump(mode="json"),
        "mlip": cfg.mlip,
        "model_identity": identity,
        "relaxation": cfg.relaxation.model_dump(mode="json"),
    }
    records: list[StageRecord] = []

    def run_stage(name: str, settings: Any, fn: StageFn, extra: dict[str, Any]) -> dict | None:
        key = (
            f"{name}:{sha256_json({**base, 'settings': settings, **extra}, default=_json_default)}"
        )
        if key in done:
            log(f"[{name}] cached")
            result = done[key]
            records.append(
                StageRecord(
                    name, "cached", 0.0, result.get("converged"), result.get("problems", [])
                )
            )
            atomic_write_text(out_dir / f"{name}.json", _dumps(result))
            return result
        log(f"[{name}] running")
        t0 = time.perf_counter()
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - one failed stage must not lose the others
            seconds = time.perf_counter() - t0
            log(f"[{name}] error after {seconds:.0f} s: {exc}")
            records.append(
                StageRecord(name, "error", seconds, False, [], f"{type(exc).__name__}: {exc}")
            )
            atomic_write_text(out_dir / f"{name}.error.txt", traceback.format_exc())
            return None
        seconds = time.perf_counter() - t0
        result = json.loads(_dumps(result))
        result["seconds"] = seconds
        cache.save(key, result)
        done[key] = result
        atomic_write_text(out_dir / f"{name}.json", _dumps(result))
        records.append(
            StageRecord(name, "done", seconds, result.get("converged"), result.get("problems", []))
        )
        log(f"[{name}] done in {seconds:.0f} s (converged={result.get('converged')})")
        return result

    def settings_of(stage: Any) -> Any:
        if isinstance(stage, tuple):
            return [stage[0].model_dump(mode="json"), list(stage[1])]
        return stage.model_dump(mode="json")

    if cfg.equilibrium.enabled:
        eq = run_stage(
            "equilibrium",
            cfg.equilibrium.model_dump(mode="json"),
            lambda: run_equilibrium(cfg.material, cfg.equilibrium, calls),
            {},
        )
    else:
        eq = run_stage("reference", None, lambda: fixed_lattice(cfg.material, calls), {})
    if (
        eq is None
        or "lattice_parameter_A" not in eq
        or not math.isfinite(eq.get("bulk_energy_eV_atom", math.nan))
    ):
        return _finish(out_dir, cfg, records, calls, None, aborted=True, identity=identity)
    a0 = float(eq["lattice_parameter_A"])
    e_bulk = float(eq["bulk_energy_eV_atom"])
    ref = {"a0_A": a0, "bulk_energy_eV_atom": e_bulk}
    m = cfg.material

    for name, stage in _stage_plan(cfg):
        if name == "phonons":
            fn: StageFn = lambda s=stage: run_phonons(m, a0, s, calls)  # noqa: E731
        elif name.startswith("surface_"):
            fn = lambda s=stage: run_surface(m, a0, e_bulk, s[0], tuple(s[1]), calls)  # noqa: E731
        elif name.startswith("stacking_fault_"):
            fn = lambda s=stage: run_stacking_fault(m, a0, s, calls)  # noqa: E731
        elif name.startswith("grain_boundary_"):
            fn = lambda s=stage: run_grain_boundary(m, a0, e_bulk, s, calls)  # noqa: E731
        elif name.startswith("loops_"):
            fn = lambda s=stage: run_loops(m, a0, e_bulk, s, calls)  # noqa: E731
        elif name == "alloy":
            fn = lambda s=stage: run_alloy(m, a0, s, calls)  # noqa: E731
        else:
            stage_key = sha256_json({**base, "settings": settings_of(stage), **ref})

            def memo(sub: str, work: StageFn, _k: str = stage_key, _n: str = name) -> dict:
                key = f"{_n}/{sub}:{_k}"
                if key in done:
                    log(f"[{_n}] {sub} cached")
                    return done[key]
                t0 = time.perf_counter()
                value = json.loads(_dumps(work()))
                cache.save(key, value)
                done[key] = value
                log(f"[{_n}] {sub} done in {time.perf_counter() - t0:.0f} s")
                return value

            fn = lambda s=stage, mm=memo: run_diffusion(m, a0, s, calls, mm)  # noqa: E731
        run_stage(name, settings_of(stage), fn, ref)
    return _finish(out_dir, cfg, records, calls, ref, aborted=False, identity=identity)


def _dumps_line(value: Any) -> str:
    return json.dumps(value, default=_json_default, sort_keys=True)


def _finish(
    out_dir: Path,
    cfg: MaterialsPropertiesConfig,
    records: list[StageRecord],
    calls: ModelCalls,
    ref: dict[str, float] | None,
    *,
    aborted: bool,
    identity: Any,
) -> dict[str, Any]:
    summary = {
        "material": cfg.material.model_dump(mode="json"),
        "mlip": cfg.mlip,
        "model_identity": identity,
        "reference": ref,
        "aborted": aborted,
        "stages": [r.__dict__ for r in records],
        "model_calls_this_run": calls.counts(),
    }
    if aborted:
        summary["problems"] = ["no lattice parameter or bulk reference: later stages not run"]
    atomic_write_text(out_dir / "summary.json", _dumps(summary))
    return summary


__all__ = ["StageRecord", "plan_properties", "run_properties"]
