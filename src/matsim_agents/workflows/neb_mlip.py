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

"""MLIP nudged-elastic-band route over catalog structures and prepared endpoint files.

``plan_neb_mlip`` builds and validates the typed transitions without a calculator.
``run_neb_mlip`` relaxes the endpoints and runs a climbing-image NEB per transition through
:func:`~matsim_agents.workflows.active_learning.neb_sampler.sample_neb_candidates`.

Every result is an exploratory MLIP value: the state never exceeds ``converged_unqualified``,
``method_id`` names the model, and ``magnetic_verdict`` is recorded as ``not_assessed``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.science.defects.point_defects import DefectType, geometry_fingerprint
from matsim_agents.science.neb.contracts import (
    NebCalculationSpec,
    NebResult,
    NebTransition,
    build_correspondence,
)
from matsim_agents.science.neb.defect_moves import (
    generate_dumbbell_motion,
    generate_hop_into_vacancy,
    pair_from_structures,
    vacant_sites,
)
from matsim_agents.science.neb.endpoints import MigrationPair
from matsim_agents.workflows.defect_catalog import read_manifest

RECORD_SCHEMA = "matsim-agents.neb-mlip-record/1"
RECORD_NAME = "neb-mlip-record.json"
MAGNETIC_VERDICT = "not_assessed"


class NebMlipError(ValueError):
    """The configuration or an endpoint cannot be turned into a valid NEB transition."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EndpointRef(_Model):
    """A catalog entry (label or entry_id) or an extxyz file that carries ``atom_id``."""

    entry: str | None = None
    path: Path | None = None
    state: str | None = Field(None, description="Declared state identity of this endpoint.")

    @model_validator(mode="after")
    def _one(self) -> EndpointRef:
        if (self.entry is None) == (self.path is None):
            raise ValueError("give exactly one of entry or path")
        return self


class StructuresSpec(_Model):
    initial: EndpointRef
    final: EndpointRef
    moving_atom_ids: tuple[StrictInt, ...] | None = None
    defect_type: DefectType | None = None


class HopSpec(_Model):
    entry: str
    mover_atom_id: StrictInt
    into_site: StrictInt
    final_state: str | None = None


class HopsSpec(_Model):
    """Every first-neighbour hop into a vacant site of the entry (capped)."""

    entry: str
    max_hops: StrictInt = Field(4, ge=1)


class DumbbellSpec(_Model):
    entry: str
    atom_ids: tuple[StrictInt, StrictInt]
    new_axis: tuple[float, float, float]
    centre_shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    final_state: str | None = None


class TransitionSpec(_Model):
    label: str = Field(min_length=1)
    mechanism: str | None = None
    structures: StructuresSpec | None = None
    hop: HopSpec | None = None
    hops: HopsSpec | None = None
    dumbbell: DumbbellSpec | None = None

    @model_validator(mode="after")
    def _one(self) -> TransitionSpec:
        given = [n for n in ("structures", "hop", "hops", "dumbbell") if getattr(self, n)]
        if len(given) != 1:
            raise ValueError("give exactly one of structures, hop, hops or dumbbell")
        if self.structures is not None and self.mechanism is None:
            raise ValueError("a structures transition needs an explicit mechanism")
        return self


class NebSettings(_Model):
    n_images: StrictInt = Field(7, ge=4)
    interpolation: Literal["linear", "idpp"] = "idpp"
    climbing_image: bool = True
    optimizer: Literal["FIRE", "BFGS", "LBFGS"] = "FIRE"
    fmax_eV_per_A: float = Field(0.05, gt=0, allow_inf_nan=False)
    max_steps: StrictInt = Field(500, ge=1)
    spring_constant_eV_per_A2: float = Field(0.1, gt=0, allow_inf_nan=False)
    relax_endpoints: bool = True
    endpoint_fmax_eV_per_A: float = Field(0.02, gt=0, allow_inf_nan=False)
    endpoint_max_steps: StrictInt = Field(300, ge=1)
    endpoint_force_growth_threshold: float | None = Field(
        0.2,
        ge=0,
        allow_inf_nan=False,
        description="Abort on one-step max-force growth above this fraction; None disables.",
    )
    min_distance_A: float = Field(0.8, gt=0, allow_inf_nan=False)
    max_step_A: float = Field(1.0, gt=0, allow_inf_nan=False)


class NebMlipConfig(_Model):
    mlip: dict[str, Any]
    catalog: Path | None = Field(None, description="Catalog directory with manifest.json.")
    parent_id: str | None = None
    neb: NebSettings = Field(default_factory=NebSettings)
    transitions: tuple[TransitionSpec, ...] = Field(min_length=1)


def load_neb_mlip_config(path: str | Path) -> NebMlipConfig:
    """Read the config; ``${VAR}`` in ``mlip`` is expanded and relative paths follow the file."""
    from matsim_agents.backends.mlip.config import expand_mlip_block

    path = Path(path).expanduser().resolve()
    data = load_yaml_mapping(path)
    vars_block = data.pop("vars", None)
    if isinstance(data.get("mlip"), dict):
        data["mlip"] = expand_mlip_block(data["mlip"], path, vars_block)
    config = NebMlipConfig.model_validate(data)
    base = path.parent
    if config.catalog is not None and not config.catalog.is_absolute():
        config = config.model_copy(update={"catalog": (base / config.catalog).resolve()})
    transitions = []
    for spec in config.transitions:
        if spec.structures is not None:
            s = spec.structures
            ends = {
                name: ref.model_copy(update={"path": (base / ref.path).resolve()})
                for name, ref in (("initial", s.initial), ("final", s.final))
                if ref.path is not None and not ref.path.is_absolute()
            }
            spec = spec.model_copy(update={"structures": s.model_copy(update=ends)})
        transitions.append(spec)
    return config.model_copy(update={"transitions": tuple(transitions)})


# ------------------------------------------------------------------ resolution #

# Default mechanism per catalog family when a hop does not name one.
_DEFAULT_HOP_MECHANISM = {
    "vacancy_cluster": "vacancy_cluster_rearrangement",
    "void": "vacancy_cluster_rearrangement",
    "solute_vacancy": "solute_vacancy_exchange",
    "gas_vacancy_complex": "he_vacancy_hop",
    "bubble": "vacancy_cluster_rearrangement",
    "vacancy": "vacancy_hop",
}
# Families whose default applies only to a non-host mover; a host atom hopping into the
# vacancy is an ordinary vacancy hop.
_HOST_MOVER_MECHANISM = {"solute_vacancy": "vacancy_hop"}


@dataclass
class _Catalog:
    root: Path
    manifest: dict[str, Any]
    parent: Atoms

    def entry(self, key: str) -> dict[str, Any]:
        matches = [e for e in self.manifest["entries"] if key in (e["entry_id"], e["label"])]
        if len(matches) != 1:
            raise NebMlipError(f"catalog entry {key!r} matches {len(matches)} entries")
        return matches[0]

    def atoms(self, entry: dict[str, Any]) -> Atoms:
        return ase_read(self.root / entry["path"])

    @property
    def host(self) -> str:
        """The majority species of the parent."""
        symbols = self.parent.get_chemical_symbols()
        return max(sorted(set(symbols)), key=symbols.count)


def _open_catalog(config: NebMlipConfig) -> _Catalog | None:
    if config.catalog is None:
        return None
    manifest = read_manifest(config.catalog)
    return _Catalog(config.catalog, manifest, ase_read(config.catalog / "parent.extxyz"))


def _need_catalog(catalog: _Catalog | None, what: str) -> _Catalog:
    if catalog is None:
        raise NebMlipError(f"{what} needs a `catalog:` directory")
    return catalog


def _endpoint(ref: EndpointRef, catalog: _Catalog | None) -> tuple[Atoms, str, str | None]:
    if ref.entry is not None:
        cat = _need_catalog(catalog, "an entry reference")
        entry = cat.entry(ref.entry)
        return cat.atoms(entry), ref.state or entry["entry_id"], entry["neb_defect_type"]
    atoms = ase_read(ref.path)
    return atoms, ref.state or f"file-{geometry_fingerprint(atoms)[:12]}", None


def build_transitions(config: NebMlipConfig) -> list[tuple[str, MigrationPair]]:
    """All requested transitions as unrelaxed typed pairs, in config order."""
    catalog = _open_catalog(config)
    parent_id = config.parent_id or (catalog.manifest["parent_id"] if catalog else None)
    if parent_id is None:
        raise NebMlipError("give parent_id or a catalog directory")
    pairs: list[tuple[str, MigrationPair]] = []
    for spec in config.transitions:
        try:
            for suffix, pair in _expand(spec, catalog, parent_id):
                pairs.append((f"{spec.label}{suffix}", pair))
        except (ValueError, KeyError, OSError) as exc:
            raise NebMlipError(f"transition {spec.label!r}: {exc}") from None
    labels = [label for label, _ in pairs]
    if len(set(labels)) != len(labels):
        raise NebMlipError("transition labels must be unique")
    return pairs


def _expand(
    spec: TransitionSpec, catalog: _Catalog | None, parent_id: str
) -> list[tuple[str, MigrationPair]]:
    if spec.structures is not None:
        s = spec.structures
        initial, initial_state, initial_type = _endpoint(s.initial, catalog)
        final, final_state, final_type = _endpoint(s.final, catalog)
        defect_type = s.defect_type or initial_type or final_type
        if defect_type is None:
            raise ValueError("defect_type is required when both endpoints are files")
        return [
            (
                "",
                pair_from_structures(
                    initial,
                    final,
                    kind=spec.mechanism,
                    parent_id=parent_id,
                    defect_type=defect_type,
                    initial_state=initial_state,
                    final_state=final_state,
                    moving_atom_ids=s.moving_atom_ids,
                ),
            )
        ]
    cat = _need_catalog(catalog, "hop, hops and dumbbell transitions")
    if spec.dumbbell is not None:
        d = spec.dumbbell
        entry = cat.entry(d.entry)
        pair = generate_dumbbell_motion(
            cat.atoms(entry),
            atom_ids=d.atom_ids,
            new_axis=d.new_axis,
            centre_shift=d.centre_shift,
            kind=spec.mechanism,
            parent_id=parent_id,
            defect_type=entry["neb_defect_type"],
            initial_state=entry["entry_id"],
            final_state=d.final_state,
        )
        return [("", pair)]
    hop = spec.hop or spec.hops
    entry = cat.entry(hop.entry)
    atoms = cat.atoms(entry)
    family = entry["family"]
    if spec.mechanism is None and family not in _DEFAULT_HOP_MECHANISM:
        raise ValueError(f"family {family!r} has no default hop mechanism; name one")
    symbols = dict(
        zip(atoms.get_array("atom_id").tolist(), atoms.get_chemical_symbols(), strict=True)
    )

    def kind_for(mover: int) -> str:
        if spec.mechanism is not None:
            return spec.mechanism
        if family in _HOST_MOVER_MECHANISM and symbols.get(mover) == cat.host:
            return _HOST_MOVER_MECHANISM[family]
        return _DEFAULT_HOP_MECHANISM[family]

    nn = float(np.sort(cat.parent.get_all_distances(mic=True)[0])[1])
    if spec.hop is not None:
        pair = generate_hop_into_vacancy(
            atoms,
            cat.parent,
            mover_atom_id=spec.hop.mover_atom_id,
            into_site=spec.hop.into_site,
            kind=kind_for(spec.hop.mover_atom_id),
            parent_id=parent_id,
            defect_type=entry["neb_defect_type"],
            initial_state=entry["entry_id"],
            final_state=spec.hop.final_state,
            hop_distance=nn,
        )
        return [("", pair)]
    out: list[tuple[str, MigrationPair]] = []
    ids = atoms.get_array("atom_id")
    for site in vacant_sites(atoms, cat.parent, 0.3 * nn):
        distances = np.linalg.norm(
            _wrap(atoms.positions - cat.parent.positions[site], atoms.cell.array), axis=1
        )
        for k in np.flatnonzero(np.abs(distances - nn) <= 0.1 * nn):
            if len(out) >= spec.hops.max_hops:
                return out
            pair = generate_hop_into_vacancy(
                atoms,
                cat.parent,
                mover_atom_id=int(ids[k]),
                into_site=site,
                kind=kind_for(int(ids[k])),
                parent_id=parent_id,
                defect_type=entry["neb_defect_type"],
                initial_state=entry["entry_id"],
                hop_distance=nn,
            )
            out.append((f"-s{site}-a{int(ids[k])}", pair))
    return out


def _wrap(vectors: np.ndarray, cell: np.ndarray) -> np.ndarray:
    frac = np.linalg.solve(cell.T, vectors.T).T
    return (frac - np.round(frac)) @ cell


# ------------------------------------------------------------------------- plan #


def _model_identifier(mlip: dict[str, Any]) -> str:
    from matsim_agents.backends.mlip.config import parse_mlip_config

    return parse_mlip_config(mlip).model_identifier()


def plan_neb_mlip(config: NebMlipConfig) -> dict[str, Any]:
    pairs = build_transitions(config)
    return {
        "status": "exploratory",
        "max_result_state": "converged_unqualified",
        "magnetic_verdict": MAGNETIC_VERDICT,
        "n_images": config.neb.n_images,
        "climbing_image": config.neb.climbing_image,
        "relax_endpoints": config.neb.relax_endpoints,
        "transitions": [
            {
                "label": label,
                "transition_id": pair.transition.transition_id,
                "mechanism": pair.transition.mechanism.kind,
                "moving_atom_ids": list(pair.transition.mechanism.moving_atom_ids),
                "n_atoms": len(pair.initial),
                "initial_state": pair.transition.initial.defect_config_id,
                "final_state": pair.transition.final.defect_config_id,
            }
            for label, pair in pairs
        ],
    }


# -------------------------------------------------------------------------- run #


def _refreshed(transition: NebTransition, initial: Atoms, final: Atoms) -> NebTransition:
    """Re-point the endpoint fingerprints at the atoms as read back from the written files."""
    start = transition.initial.model_copy(
        update={"geometry_fingerprint": geometry_fingerprint(initial)}
    )
    end = transition.final.model_copy(update={"geometry_fingerprint": geometry_fingerprint(final)})
    data = transition.model_dump(mode="python")
    data.update(initial=start, final=end, correspondence=build_correspondence(start, end))
    return NebTransition.model_validate(data)


def _cap_state(result: NebResult) -> NebResult:
    if result.state == "qualified":
        raise NebMlipError("an MLIP NEB result must not be qualified")
    return result


MODEL_FILE_SUFFIXES = (".pk", ".pt", ".pth", ".ckpt", ".json", ".yaml", ".yml")


def _model_files(mlip: dict[str, Any]) -> list[Path]:
    """Weight and metadata files the configured model loads (empty when the backend names none)."""
    from matsim_agents.backends.mlip.config import parse_mlip_config

    try:
        cfg = parse_mlip_config(mlip)
    except ValueError:  # e.g. a stand-in backend: nothing on disk to hash
        return []
    files = []
    for attr in ("logdir", "model_path", "newhead_ft_config"):
        root = getattr(cfg, attr, None)
        if not root:
            continue
        root = Path(root).expanduser()
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files += sorted(
                f for f in root.rglob("*") if f.is_file() and f.suffix in MODEL_FILE_SUFFIXES
            )
    return files


def model_content_identity(mlip: dict[str, Any]) -> str:
    """sha256 of the model identifier and the bytes of every weight and metadata file it loads.

    model_identifier() names the configured path and settings (for HydraGNN possibly
    checkpoint=auto/latest), so it is unchanged when weights in the logdir are replaced;
    this identity changes with them."""
    import hashlib

    from matsim_agents.core.hashing import sha256_file

    h = hashlib.sha256(_model_identifier(mlip).encode())
    for f in _model_files(mlip):
        h.update(f"{f.name}:{sha256_file(f)}".encode())
    return h.hexdigest()


def _resumable_record(
    directory: Path, model_id: str, transition_id: str, content_id: str
) -> dict | None:
    """A finished transition's record, if written for the same model (by content) and
    transition, else None."""
    path = directory / RECORD_NAME
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if (
        record.get("model_identifier") != model_id
        or record.get("model_content_sha256") != content_id
    ):
        return None
    if (record.get("transition") or {}).get("transition_id") != transition_id:
        return None
    return record


def run_neb_mlip(config: NebMlipConfig, out_dir: str | Path, *, resume: bool = False) -> Path:
    """Run every transition; one record per transition plus ``summary.json``.

    With ``resume`` an existing output directory is continued: a transition whose record was
    written for the same model and transition is kept; every other one is recomputed (its stale
    record is removed first)."""
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.pool import release_device_memory
    from matsim_agents.workflows.active_learning.config import NebSamplingConfig
    from matsim_agents.workflows.active_learning.neb_sampler import sample_neb_candidates

    out = Path(out_dir)
    if not resume and out.exists() and (not out.is_dir() or any(out.iterdir())):
        # build-network scans every record below the directory; stale ones would be used.
        raise NebMlipError(f"output directory {out} is not empty; give a new one (or resume)")
    pairs = build_transitions(config)
    model_id = _model_identifier(config.mlip)
    content_id = model_content_identity(config.mlip)
    settings = config.neb
    if resume and out.is_dir():
        # Downstream record scans read every record below out/, so none may be outside this plan.
        planned = {out / label for label, _ in pairs}
        extra = sorted(
            str(p.parent.relative_to(out))
            for p in out.glob(f"**/{RECORD_NAME}")
            if p.parent not in planned
        )
        if extra:
            raise NebMlipError(
                f"cannot resume {out}: records outside the requested transitions: "
                f"{', '.join(extra)}; remove them or use a new output directory"
            )
    summary: list[dict[str, Any]] = []
    calculator = None
    try:
        for label, pair in pairs:
            directory = out / label
            directory.mkdir(parents=True, exist_ok=True)
            try:
                record = (
                    _resumable_record(
                        directory, model_id, pair.transition.transition_id, content_id
                    )
                    if resume
                    else None
                )
                if record is None:
                    # Before the model is loaded: a failed load must not leave the old result.
                    (directory / RECORD_NAME).unlink(missing_ok=True)
                    if calculator is None:
                        calculator = make_mlip_calculator(config.mlip)
                    record = _run_one(
                        label, pair, directory, settings, calculator, model_id, config.mlip,
                        NebSamplingConfig, sample_neb_candidates, content_id=content_id,
                    )  # fmt: skip
                summary.append(
                    {
                        "label": label,
                        "transition_id": record["transition"]["transition_id"],
                        "state": record["result"]["state"],
                        "forward_barrier_eV": record["result"]["forward_barrier_eV"],
                        "reverse_barrier_eV": record["result"]["reverse_barrier_eV"],
                        "record": str((directory / RECORD_NAME).relative_to(out)),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - one failed pathway must not stop the rest
                summary.append(
                    {"label": label, "state": "failed", "error": f"{type(exc).__name__}: {exc}"}
                )
    finally:
        release_device_memory()
    path = out / "summary.json"
    atomic_write_text(
        path,
        json.dumps(
            {
                "status": "exploratory",
                "model_identifier": model_id,
                "magnetic_verdict": MAGNETIC_VERDICT,
                "transitions": summary,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
    )
    return path


def _run_one(
    label,
    pair,
    directory,
    settings,
    calculator,
    model_id,
    mlip,
    sampling_config_cls,
    sample,
    *,
    content_id=None,
):
    initial_path, final_path = directory / "initial.extxyz", directory / "final.extxyz"
    # A failed re-run must not leave the previous attempt's record to be read as its result.
    (directory / RECORD_NAME).unlink(missing_ok=True)
    ase_write(initial_path, pair.initial, format="extxyz")
    ase_write(final_path, pair.final, format="extxyz")
    transition = _refreshed(pair.transition, ase_read(initial_path), ase_read(final_path))
    method_id = f"ase-neb-{model_id}"
    transition = transition.model_copy(
        update={
            "calculation": NebCalculationSpec(
                n_images=settings.n_images,
                engine="ase-neb",
                method_id=method_id,
                ci_scheme="manual" if settings.climbing_image else "no-CI",
            )
        }
    )
    sampling = sampling_config_cls(
        initial_path=initial_path,
        final_path=final_path,
        transition=transition,
        n_images=settings.n_images,
        interpolation=settings.interpolation,
        spring_constant_eV_per_A2=settings.spring_constant_eV_per_A2,
        optimizer=settings.optimizer,
        fmax_eV_per_A=settings.fmax_eV_per_A,
        max_steps=settings.max_steps,
        climbing_image=settings.climbing_image,
        relax_endpoints=settings.relax_endpoints,
        endpoint_fmax_eV_per_A=settings.endpoint_fmax_eV_per_A,
        endpoint_max_steps=settings.endpoint_max_steps,
        endpoint_force_growth_threshold=settings.endpoint_force_growth_threshold,
        min_distance_A=settings.min_distance_A,
        max_step_A=settings.max_step_A,
        resume=False,
    )
    outcome = sample(sampling, calculator, directory, model_id=model_id, mlip_config=mlip)
    result = _cap_state(outcome.result)
    final_transition = outcome.transition or transition
    if final_transition.calculation is None:
        final_transition = final_transition.model_copy(
            update={"calculation": transition.calculation}
        )
    record = {
        "schema": RECORD_SCHEMA,
        "status": "exploratory",
        "label": label,
        "model_identifier": model_id,
        "model_content_sha256": content_id,
        "magnetic_verdict": MAGNETIC_VERDICT,
        "transition": json.loads(final_transition.model_dump_json()),
        "result": json.loads(result.model_dump_json()),
    }
    atomic_write_text(
        directory / RECORD_NAME,
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return record


__all__ = [
    "MAGNETIC_VERDICT",
    "RECORD_NAME",
    "RECORD_SCHEMA",
    "NebMlipConfig",
    "NebMlipError",
    "build_transitions",
    "load_neb_mlip_config",
    "plan_neb_mlip",
    "run_neb_mlip",
]
