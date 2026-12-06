"""Plan, write and optionally relax the point-defect catalog.

``plan_catalog`` and ``generate_catalog`` are pure geometry. ``relax_catalog`` runs the
configured MLIP on every structure at fixed cell and derives formation and binding energies;
the numbers are exploratory MLIP values, never qualified evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ase.io import write as ase_write
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.science.defects.catalog import (
    CatalogBuild,
    CatalogSpec,
    build_catalog,
)

MANIFEST_SCHEMA = "matsim-agents.defect-catalog/1"
MANIFEST_NAME = "manifest.json"


class CatalogRelaxSpec(BaseModel):
    """Fixed-cell MLIP relaxation of the catalog (optional)."""

    model_config = ConfigDict(extra="forbid")

    mlip: dict[str, Any]
    fmax_eV_per_A: float = Field(0.05, gt=0, allow_inf_nan=False)
    max_steps: StrictInt = Field(300, ge=1)
    chemical_potentials_eV: dict[str, float] = Field(default_factory=dict)


class CatalogConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    catalog: CatalogSpec
    relax: CatalogRelaxSpec | None = None


def load_catalog_config(path: str | Path) -> CatalogConfig:
    """Load catalog config and normalize MLIP settings with variable expansion and path resolution."""
    from matsim_agents.backends.mlip.config import parse_mlip_config
    
    path = Path(path)
    config = CatalogConfig.model_validate(load_yaml_mapping(path))
    
    # Expand and resolve relaxation MLIP configuration relative to config directory
    if config.relax is not None:
        config.relax.mlip = parse_mlip_config(config.relax.mlip, config_dir=path.parent)
    
    return config


def plan_catalog(config: CatalogConfig) -> dict[str, Any]:
    """Counts per family (the structures are built in memory and dropped)."""
    build = build_catalog(config.catalog)
    return {
        "parent_id": build.parent_id,
        "n_parent_atoms": len(build.parent),
        "n_entries": len(build.entries),
        "counts": build.counts(),
        "skipped": build.skipped,
        "relax": config.relax is not None,
        "status": "exploratory",
    }


def _manifest(build: CatalogBuild, config: CatalogConfig) -> dict[str, Any]:
    return {
        "schema": MANIFEST_SCHEMA,
        "status": "exploratory",
        "parent_id": build.parent_id,
        "n_parent_atoms": len(build.parent),
        "spec": json.loads(config.catalog.model_dump_json()),
        "counts": build.counts(),
        "skipped": build.skipped,
        "entries": [
            {**json.loads(entry.model_dump_json()), "path": f"structures/{entry.entry_id}.extxyz"}
            for _, entry in build.entries
        ],
        "results": {},
    }


def _write_manifest(out: Path, manifest: dict[str, Any]) -> Path:
    path = out / MANIFEST_NAME
    atomic_write_text(path, json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def generate_catalog(config: CatalogConfig, out_dir: str | Path) -> Path:
    """Write ``parent.extxyz``, one extxyz per entry and ``manifest.json``; returns its path."""
    out = Path(out_dir)
    build = build_catalog(config.catalog)
    (out / "structures").mkdir(parents=True, exist_ok=True)
    parent = build.parent.copy()
    ase_write(out / "parent.extxyz", parent, format="extxyz")
    for atoms, entry in build.entries:
        ase_write(out / "structures" / f"{entry.entry_id}.extxyz", atoms, format="extxyz")
    return _write_manifest(out, _manifest(build, config))


def read_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / MANIFEST_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read catalog manifest {path}: {exc}") from None
    if data.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path}: unsupported catalog schema {data.get('schema')!r}")
    return data


# ------------------------------------------------------------------ energetics #


def formation_energy_eV(
    energy_eV: float,
    composition: dict[str, int],
    parent_energy_eV: float,
    parent_composition: dict[str, int],
    potentials: dict[str, float],
) -> float | None:
    """``E - E_parent - sum_s dn_s mu_s``; None when a needed chemical potential is missing."""
    total = energy_eV - parent_energy_eV
    for species in sorted(set(composition) | set(parent_composition)):
        delta = composition.get(species, 0) - parent_composition.get(species, 0)
        if delta == 0:
            continue
        if species not in potentials:
            return None
        total -= delta * potentials[species]
    return total


def binding_energies(
    entries: list[dict[str, Any]], energies: dict[str, float], parent_energy_eV: float
) -> dict[str, dict[str, Any]]:
    """Binding energy (eV, positive = bound) of every entry that lists ``components``.

    ``E_b = sum_c (E_c - E_parent) - (E_cluster - E_parent)`` with each component reference
    the lowest-energy single defect carrying that ``ref_key``. It is reported only when the
    components and the cluster hold the same composition change, so chemical potentials cancel.
    """
    references: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if entry["entry_id"] not in energies:
            continue
        for key in entry["ref_keys"]:
            best = references.get(key)
            if best is None or energies[entry["entry_id"]] < energies[best["entry_id"]]:
                references[key] = entry
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not entry["components"] or entry["entry_id"] not in energies:
            continue
        missing = [c for c in entry["components"] if c not in references]
        if missing:
            continue
        refs = [references[c] for c in entry["components"]]
        change: dict[str, int] = {}
        for ref in refs:
            for species, n in ref["_delta"].items():
                change[species] = change.get(species, 0) + n
        if {k: v for k, v in change.items() if v} != {
            k: v for k, v in entry["_delta"].items() if v
        }:
            continue
        energy = sum(energies[r["entry_id"]] - parent_energy_eV for r in refs) - (
            energies[entry["entry_id"]] - parent_energy_eV
        )
        result[entry["entry_id"]] = {
            "binding_energy_eV": energy,
            "references": [r["entry_id"] for r in refs],
        }
    return result


def _with_delta(entries: list[dict[str, Any]], parent_composition: dict[str, int]) -> None:
    for entry in entries:
        species = set(entry["composition"]) | set(parent_composition)
        entry["_delta"] = {
            s: entry["composition"].get(s, 0) - parent_composition.get(s, 0) for s in species
        }


def relax_catalog(config: CatalogConfig, out_dir: str | Path, *, calculators: Any = None) -> Path:
    """Relax the parent and every entry at fixed cell; write energies into the manifest."""
    from matsim_agents.backends.mlip.relaxation import (
        CalculatorCache,
        RelaxStructureInput,
        relax_with_mlip,
    )

    if config.relax is None:
        raise ValueError("the config has no relax block")
    
    # Normalize output directory to absolute path before computing relative paths
    out = Path(out_dir).resolve()
    manifest = read_manifest(out)
    spec = config.relax
    cache = calculators if calculators is not None else CalculatorCache()

    def relax(structure: Path, directory: Path):
        args = RelaxStructureInput(
            structure_path=str(structure),
            output_dir=str(directory),
            mlip=spec.mlip,
            optimizer="FIRE",
            maxiter=spec.max_steps,
            fmax=spec.fmax_eV_per_A,
        )
        return relax_with_mlip(args, calculators=cache)

    parent = relax(out / "parent.extxyz", out / "relaxed" / "parent")
    parent_composition = {s: int(n) for s, n in _count(_symbols(out / "parent.extxyz")).items()}
    host_potential = parent.final_energy_eV / sum(parent_composition.values())
    potentials = {max(parent_composition, key=parent_composition.get): host_potential}
    potentials.update(spec.chemical_potentials_eV)
    manifest["parent_energy_eV"] = parent.final_energy_eV
    manifest["parent_relax_converged"] = parent.converged
    energies: dict[str, float] = {}
    results: dict[str, dict[str, Any]] = {}
    for entry in manifest["entries"]:
        outcome = relax(out / entry["path"], out / "relaxed" / entry["entry_id"])
        results[entry["entry_id"]] = {
            "energy_eV": outcome.final_energy_eV,
            "max_force_eV_per_A": outcome.final_max_force_eV_per_A,
            "converged": outcome.converged,
            "relaxed_path": str(Path(outcome.optimized_structure_path).relative_to(out)),
            "formation_energy_eV": formation_energy_eV(
                outcome.final_energy_eV,
                entry["composition"],
                parent.final_energy_eV,
                parent_composition,
                potentials,
            ),
        }
        if outcome.converged:
            energies[entry["entry_id"]] = outcome.final_energy_eV
    _with_delta(manifest["entries"], parent_composition)
    for entry_id, binding in binding_energies(
        manifest["entries"], energies, parent.final_energy_eV
    ).items():
        results[entry_id].update(binding)
    for entry in manifest["entries"]:
        entry.pop("_delta", None)
    manifest["results"] = results
    manifest["relax"] = {
        "model_identifier": _model_identifier(spec.mlip),
        "fmax_eV_per_A": spec.fmax_eV_per_A,
        "max_steps": spec.max_steps,
        "cell": "fixed",
        "chemical_potentials_eV": potentials,
    }
    return _write_manifest(out, manifest)


def _symbols(path: Path) -> list[str]:
    from ase.io import read

    return read(path).get_chemical_symbols()


def _count(symbols: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    return counts


def _model_identifier(mlip: dict[str, Any]) -> str:
    from matsim_agents.backends.mlip.config import parse_mlip_config

    return parse_mlip_config(mlip).model_identifier()


__all__ = [
    "MANIFEST_NAME",
    "CatalogConfig",
    "CatalogRelaxSpec",
    "binding_energies",
    "formation_energy_eV",
    "generate_catalog",
    "load_catalog_config",
    "plan_catalog",
    "read_manifest",
    "relax_catalog",
]
