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

"""NEB records -> transition network -> exploratory kinetic Monte Carlo.

Everything built from MLIP NEB records stays exploratory/unqualified: ``require: qualified``
is refused unless the network validation reports qualified evidence for every event.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.yamlio import load_yaml_mapping
from matsim_agents.science.kinetics.contracts import NetworkProvenance
from matsim_agents.science.kinetics.ensemble import run_ensemble
from matsim_agents.science.kinetics.evidence import attach_neb_result
from matsim_agents.science.kinetics.graph import TransitionNetwork
from matsim_agents.science.kinetics.harmonic_tst import vineyard_prefactor_hz
from matsim_agents.science.kinetics.rates import RateError
from matsim_agents.science.kinetics.serialization import read_network, write_network
from matsim_agents.science.kinetics.transitions import add_candidate_transition
from matsim_agents.science.kinetics.validation import validate_network
from matsim_agents.science.neb.contracts import NebResult, NebTransition
from matsim_agents.workflows.neb_mlip import RECORD_NAME, RECORD_SCHEMA

K_B_EV_PER_K = 8.617333262e-5


class KineticsError(ValueError):
    """The records, network or request cannot support the requested kinetics."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


THZ_TO_HZ = 1.0e12
PREFACTOR_SOURCE_KEY = "prefactor_source"
HARMONIC = "harmonic_vineyard"
FIXED = "fixed_attempt_frequency"
NONE_SOURCE = "none"


class VibrationSpec(_Model):
    """Real vibrational frequencies (THz, not angular) for one NEB transition.

    ``frequencies_min_THz`` are all modes of the initial minimum, ``frequencies_saddle_THz``
    the saddle modes with the imaginary reaction coordinate removed (one fewer). Optional
    ``frequencies_final_THz`` (the final minimum) enables the reverse-direction Vineyard
    prefactor; without it the reverse event uses the fixed attempt frequency or none.
    """

    transition_id: str = Field(min_length=1, description="NebTransition.transition_id.")
    frequencies_min_THz: tuple[float, ...] = Field(min_length=1)
    frequencies_saddle_THz: tuple[float, ...] = Field(min_length=1)
    frequencies_final_THz: tuple[float, ...] | None = None
    source: str | None = Field(None, description="Free-text origin, e.g. a phonon result path.")


class BuildConfig(_Model):
    network_id: str = Field(min_length=1)
    records: tuple[Path, ...] = Field(min_length=1, description="Record files or directories.")
    attempt_frequency_hz: float | None = Field(None, gt=0, allow_inf_nan=False)
    prefactor_note: str | None = None
    vibrations: tuple[VibrationSpec, ...] = ()
    vibrations_file: Path | None = Field(
        None, description="YAML/JSON phonon result: a list, or a mapping with key 'transitions'."
    )
    notes: tuple[str, ...] = ()


class KmcConfig(_Model):
    network: Path
    initial_state: str = Field(min_length=1, description="State id or declared config label.")
    temperatures_K: tuple[float, ...] = Field(min_length=1)
    n_trajectories: StrictInt = Field(100, ge=1)
    seeds: tuple[StrictInt, ...] = (0,)
    horizon_s: float | None = Field(None, gt=0, allow_inf_nan=False)
    max_events: StrictInt = Field(100_000, ge=1)
    require: Literal["exploratory", "qualified"] = "exploratory"
    fallback_attempt_frequency_hz: float | None = Field(None, gt=0, allow_inf_nan=False)


def _load(model, path: str | Path):
    path = Path(path)
    cfg = model.model_validate(load_yaml_mapping(path))
    return cfg, path.parent


def load_build_config(path: str | Path) -> BuildConfig:
    cfg, base = _load(BuildConfig, path)
    update: dict[str, Any] = {"records": tuple((base / p) for p in cfg.records)}
    if cfg.vibrations_file is not None:
        update["vibrations_file"] = base / cfg.vibrations_file
    return cfg.model_copy(update=update)


def _vibration_table(config: BuildConfig) -> dict[str, VibrationSpec]:
    specs = list(config.vibrations)
    if config.vibrations_file is not None:
        try:
            data = yaml.safe_load(Path(config.vibrations_file).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise KineticsError(f"cannot read vibrations_file: {exc}") from None
        items = data.get("transitions") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise KineticsError("vibrations_file must hold a list or a 'transitions' list")
        specs.extend(VibrationSpec.model_validate(i) for i in items)
    table: dict[str, VibrationSpec] = {}
    for spec in specs:
        if spec.transition_id in table:
            raise KineticsError(f"duplicate vibrations for {spec.transition_id!r}")
        table[spec.transition_id] = spec
    return table


def _harmonic_prefactors(spec: VibrationSpec) -> dict[str, float]:
    """Vineyard prefactors per direction (Hz); reverse only if final-minimum modes are given."""
    saddle = [f * THZ_TO_HZ for f in spec.frequencies_saddle_THz]
    out = {
        "forward": vineyard_prefactor_hz([f * THZ_TO_HZ for f in spec.frequencies_min_THz], saddle)
    }
    if spec.frequencies_final_THz is not None:
        out["reverse"] = vineyard_prefactor_hz(
            [f * THZ_TO_HZ for f in spec.frequencies_final_THz], saddle
        )
    return out


def load_kmc_config(path: str | Path) -> KmcConfig:
    cfg, base = _load(KmcConfig, path)
    return cfg.model_copy(update={"network": base / cfg.network})


def _record_files(entries: tuple[Path, ...]) -> list[Path]:
    files: list[Path] = []
    for entry in entries:
        if entry.is_dir():
            files.extend(sorted(entry.glob(f"**/{RECORD_NAME}")))
        elif entry.is_file():
            files.append(entry)
        else:
            raise KineticsError(f"record path {entry} does not exist")
    if not files:
        raise KineticsError("no NEB records found")
    return files


def build_network(config: BuildConfig, out: str | Path) -> tuple[Path, dict[str, Any]]:
    """Fold NEB records into one network; skipped records are listed, not hidden."""
    loaded: list[tuple[Path, NebTransition, NebResult]] = []
    skipped: list[dict[str, str]] = []
    for path in _record_files(config.records):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema") != RECORD_SCHEMA:
                raise KineticsError(f"unexpected schema {data.get('schema')!r}")
            loaded.append(
                (
                    path,
                    NebTransition.model_validate(data["transition"]),
                    NebResult.model_validate(data["result"]),
                )
            )
        except (OSError, ValueError, KeyError) as exc:
            skipped.append({"record": str(path), "reason": str(exc)})
    if not loaded:
        raise KineticsError(f"no usable records; skipped: {skipped}")
    parents = {t.initial.parent_id for _, t, _ in loaded}
    orderings = {t.initial.parent_ordering_id for _, t, _ in loaded}
    if len(parents) != 1 or len(orderings) != 1:
        raise KineticsError("all records must share one parent system and chemical ordering")
    network = TransitionNetwork(
        NetworkProvenance(
            network_id=config.network_id,
            parent_id=parents.pop(),
            parent_ordering_id=orderings.pop(),
            notes=("exploratory MLIP barriers; not qualified", *config.notes),
            sources={"records": str(len(loaded))},
        )
    )
    vib = _vibration_table(config)
    unknown = set(vib) - {t.transition_id for _, t, _ in loaded}
    if unknown:
        raise KineticsError(f"vibrations given for unknown NEB transitions: {sorted(unknown)}")
    harmonic_by_id: dict[str, dict[str, float]] = {}
    for tid, spec_ in vib.items():  # a bad frequency set is an error, never a silent fallback
        try:
            harmonic_by_id[tid] = _harmonic_prefactors(spec_)
        except RateError as exc:
            raise KineticsError(f"vibrations of {tid}: {exc}") from exc
    used = 0
    counts = {HARMONIC: 0, FIXED: 0, NONE_SOURCE: 0}
    for path, transition, result in loaded:
        # Stage each record; a rejected one must leave no states or barrier-less events behind.
        staged = copy.deepcopy(network)
        try:
            spec = vib.get(transition.transition_id)
            harmonic = harmonic_by_id.get(transition.transition_id, {})
            add_candidate_transition(staged, transition, reuse_states=True)
            events = attach_neb_result(
                staged,
                transition,
                result,
                attempt_frequency_hz=config.attempt_frequency_hz,
                prefactor_note=config.prefactor_note,
                artifacts={"record": str(path)},
                attempt_frequencies_hz=harmonic,
            )
            sources = []
            for event in events:
                direction = event.provenance.get("direction", "forward")
                if direction in harmonic:
                    source = HARMONIC
                    note = (
                        "harmonic TST (Vineyard) prefactor from supplied frequencies"
                        + (f" [{spec.source}]" if spec and spec.source else "")
                        + "; high-T limit, no tunnelling/anharmonicity"
                    )
                elif event.attempt_frequency_hz is not None:
                    source, note = FIXED, event.prefactor_note
                else:
                    source, note = NONE_SOURCE, None
                sources.append(source)
                prov = {**event.provenance, PREFACTOR_SOURCE_KEY: source}
                if source == HARMONIC:
                    prov["vineyard_prefactor_hz"] = f"{event.attempt_frequency_hz:.6e}"
                staged.replace_transition(
                    event.model_copy(update={"provenance": prov, "prefactor_note": note})
                )
        except ValueError as exc:
            skipped.append({"record": str(path), "reason": str(exc)})
            continue
        network = staged
        used += 1
        for source in sources:
            counts[source] += 1
    if used == 0:
        raise KineticsError(f"no record gave barrier evidence; skipped: {skipped}")
    target = write_network(network, out)
    return target, {
        "n_records": len(loaded),
        "n_used": used,
        "skipped": skipped,
        "prefactor_sources": counts,
    }


def _resolve_initial(network: TransitionNetwork, key: str) -> str:
    matches = [s.state_id for s in network.states if key in (s.state_id, s.config_id)]
    if len(matches) != 1:
        raise KineticsError(f"initial_state {key!r} matches {len(matches)} states")
    return matches[0]


def _arrhenius(points: list[tuple[float, float]]) -> dict[str, float] | None:
    """Least-squares ln(rate) = ln(nu) - Ea/(kB T) over (T, rate) with rate > 0."""
    xs = [-1.0 / (K_B_EV_PER_K * t) for t, r in points if r > 0]
    ys = [math.log(r) for _, r in points if r > 0]
    if len(xs) < 2 or len(set(xs)) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )
    return {"effective_barrier_eV": slope, "prefactor_hz": math.exp(my - slope * mx)}


def run_kmc(config: KmcConfig, out_dir: str | Path) -> Path:
    network = read_network(config.network)
    initial = _resolve_initial(network, config.initial_state)
    # The fallback frequency is honoured by exploratory rates only; qualified stays strict.
    fallback = config.fallback_attempt_frequency_hz if config.require == "exploratory" else None
    report = validate_network(network, initial, fallback_attempt_frequency_hz=fallback)
    if config.require == "qualified" and not report.ready_for_qualified_kmc:
        raise KineticsError(
            "qualified KMC refused: the network lacks qualified evidence "
            f"({'; '.join(report.issues) or 'not ready'})"
        )
    if not report.ready_for_exploratory_kmc:
        raise KineticsError(f"network not ready for exploratory KMC: {'; '.join(report.issues)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    horizon = math.inf if config.horizon_s is None else config.horizon_s
    rows: list[dict[str, Any]] = []
    points: list[tuple[float, float]] = []
    for temperature in config.temperatures_K:
        passages: list[float] = []
        absorbed = total = 0
        files: list[str] = []
        for seed in config.seeds:
            result = run_ensemble(
                network,
                initial,
                temperature,
                n_trajectories=config.n_trajectories,
                seed=seed,
                horizon_s=horizon,
                max_events=config.max_events,
                require=config.require,
                fallback_attempt_frequency_hz=config.fallback_attempt_frequency_hz,
            )
            name = f"ensemble-T{temperature:g}-seed{seed}.json"
            atomic_write_text(
                out / name,
                json.dumps(json.loads(result.model_dump_json()), indent=2, sort_keys=True) + "\n",
            )
            files.append(name)
            passages.extend(result.first_passage_times_s)
            absorbed += len(result.first_passage_times_s)
            total += result.n_trajectories
        mean = sum(passages) / len(passages) if passages else None
        rate = 1.0 / mean if mean else 0.0
        points.append((temperature, rate))
        rows.append(
            {
                "temperature_K": temperature,
                "n_trajectories": total,
                "n_absorbed": absorbed,
                "mean_first_passage_s": mean,
                "first_passage_rate_hz": rate if mean else None,
                "biased_by_censoring": absorbed < total,
                "files": files,
            }
        )
    path = out / "summary.json"
    atomic_write_text(
        path,
        json.dumps(
            {
                "status": "exploratory",
                "require": config.require,
                "initial_state_id": initial,
                "network": str(config.network),
                "validation": json.loads(report.model_dump_json()),
                "temperatures": rows,
                "arrhenius_first_passage": _arrhenius(points),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
    )
    return path


def validate_network_file(path: str | Path, initial_state: str) -> dict[str, Any]:
    network = read_network(path)
    report = validate_network(network, _resolve_initial(network, initial_state))
    return json.loads(report.model_dump_json())
