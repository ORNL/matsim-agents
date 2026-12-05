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

"""Separately approved, budgeted endpoint checks and QE NEB execution."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.io.jsonio import decode, encode
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from matsim_agents.backends.dft.base import DFTJobSpec, DFTResult, make_backend
from matsim_agents.backends.dft.config import DFTConfig, QEBackendConfig
from matsim_agents.backends.dft.qe_neb import QENebConfig
from matsim_agents.backends.dft.qe_neb_run import RECORD_SUFFIX
from matsim_agents.backends.dft.qe_neb_stages import load_history
from matsim_agents.backends.dft.runner import run_dft_batch
from matsim_agents.backends.mlip.pool import driver_on_mlip_device, release_device_memory
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file, sha256_json
from matsim_agents.science.defects.point_defects import geometry_fingerprint
from matsim_agents.science.defects.wigner_seitz import wigner_seitz_analysis
from matsim_agents.science.neb.endpoints import MigrationPair
from matsim_agents.science.neb.serialization import read_pathway
from matsim_agents.workflows.active_learning.config import ALConfig, NebSamplingConfig
from matsim_agents.workflows.active_learning.dft_attempts import (
    create_attempt,
    read_attempts,
    update_attempt,
)
from matsim_agents.workflows.active_learning.neb_sampler import (
    _endpoint_settings,
    _relax_endpoints,
    _transition_for_images,
    _validate_endpoint_settings_match,
    _validate_endpoint_settings_preserved,
    _validate_moving_atoms_survive_relaxation,
)
from matsim_agents.workflows.neb.workflow import (
    dispatch_neb_workflow,
    read_neb_plan,
    run_neb_workflow,
)


class NebExecutionSpec(BaseModel):
    """Explicit limits and tolerances for the separately approved QE NEB stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_endpoint_checks: StrictInt = Field(ge=2)
    max_neb_attempts: StrictInt = Field(ge=1)
    mlip_fmax_eV_per_A: float = Field(gt=0, allow_inf_nan=False)
    mlip_max_steps: StrictInt = Field(ge=1)
    qe_fmax_eV_per_A: float = Field(gt=0, allow_inf_nan=False)
    neb_timeout_sec: float = Field(gt=0, allow_inf_nan=False)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _qe_config(neb: QENebConfig, al: ALConfig) -> DFTConfig:
    if al.dft.backend != "qe" or al.dft.qe is None:
        raise ValueError("NEB endpoint checks require the configured QE backend")
    base = al.dft.qe
    settings = QEBackendConfig(
        pw_bin=base.pw_bin,
        pw_wrapper=base.pw_wrapper,
        pseudo_dir=Path(neb.pseudo_dir),
        pseudo_manifest=Path(neb.pseudo_manifest) if neb.pseudo_manifest else None,
        pseudopotentials=dict(neb.pseudopotentials),
        functional=neb.functional,
        cutoff_override_reason=neb.cutoff_override_reason,
        ecutwfc_ry=neb.ecutwfc_ry,
        ecutrho_ry=neb.ecutrho_ry,
        kpts=neb.kpts,
        koffset=neb.koffset,
        occupations=neb.occupations,
        smearing=neb.smearing,
        degauss_ry=neb.degauss_ry if neb.degauss_ry is not None else 0.0,
        extra_system=dict(neb.extra_system),
        extra_electrons={
            "conv_thr": neb.conv_thr_ry,
            "mixing_beta": neb.mixing_beta,
            **neb.extra_electrons,
        },
        timeout_sec=base.timeout_sec,
    )
    return DFTConfig(backend="qe", qe=settings)


def _check_mechanism(
    parent: Atoms, initial: Atoms, final: Atoms, record: dict, moving_atom_id: int
) -> None:
    before = wigner_seitz_analysis(parent, initial)
    after = wigner_seitz_analysis(parent, final)
    expected_site = record["wigner_seitz"]["vacant_sites"]
    initial_ids = initial.get_array("atom_id")
    if (
        before.n_ambiguous
        or list(before.vacant_sites) != expected_site
        or len(before.interstitial_atoms) != 1
        or int(initial_ids[before.interstitial_atoms[0]]) != moving_atom_id
        or before.antisites
    ):
        raise ValueError("relaxed initial endpoint no longer represents the selected Frenkel pair")
    if after.n_ambiguous or after.vacant_sites or after.interstitial_atoms or after.antisites:
        raise ValueError("relaxed final endpoint is not a recombined structure")


def _check_result(
    result: DFTResult, atoms: Atoms, threshold: float
) -> tuple[bool, str, float | None]:
    if result.return_code != 0 or not result.converged or result.backend != "qe":
        return False, result.notes or "QE single-point calculation did not converge", None
    try:
        forces = np.asarray(result.forces_eV_per_A, dtype=float)
    except (TypeError, ValueError):
        return False, "QE returned malformed or non-finite forces", None
    if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
        return False, "QE returned malformed or non-finite forces", None
    if result.energy_eV is None or not np.isfinite(result.energy_eV):
        return False, "QE returned a missing or non-finite energy", None
    final = result.final_atoms
    if (
        final is None
        or result.n_atoms != len(atoms)
        or final.get_chemical_symbols() != atoms.get_chemical_symbols()
        or not np.array_equal(final.pbc, atoms.pbc)
        or not np.allclose(final.cell.array, atoms.cell.array, atol=1e-6, rtol=0)
        or not np.allclose(final.positions, atoms.positions, atol=1e-6, rtol=0)
    ):
        return False, "QE output geometry does not match the endpoint", None
    maximum = float(np.linalg.norm(forces, axis=1).max(initial=0.0))
    if maximum > threshold:
        return False, f"QE maximum force {maximum:.6g} exceeds {threshold:.6g} eV/Angstrom", maximum
    return True, "QE single-point force check passed", maximum


def _verified_files(attempt: dict, root: Path, *, required: tuple[str, ...]) -> None:
    files = attempt.get("artifact_sha256")
    if not isinstance(files, dict) or not set(required).issubset(files):
        raise ValueError(f"{root}: completed NEB attempt has no artifact hashes")
    for name, digest in files.items():
        path = root / attempt["attempt_id"] / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"{path}: NEB attempt artifact is missing or changed")


def _relaxed_pair(
    root: Path,
    source,
    parent: Atoms,
    record: dict,
    al: ALConfig,
    spec: NebExecutionSpec,
    identity: str,
) -> MigrationPair:
    attempts = read_attempts(root, kind="neb_mlip_relax")
    for attempt in reversed(attempts):
        if attempt["identity"] == identity and attempt["status"] == "converged":
            _verified_files(
                attempt,
                root / "dft_attempts",
                required=(
                    "initial.extxyz",
                    "final.extxyz",
                    "endpoints/initial/initial_optimization.csv",
                    "endpoints/final/final_optimization.csv",
                ),
            )
            directory = root / "dft_attempts" / attempt["attempt_id"]
            initial = ase_read(directory / "initial.extxyz")
            final = ase_read(directory / "final.extxyz")
            break
    else:
        directory = create_attempt(root, iteration=0, kind="neb_mlip_relax", identity=identity)
        inputs = directory / "inputs"
        inputs.mkdir()
        for role, atoms in (("initial", source.initial), ("final", source.final)):
            ase_write(inputs / f"{role}.extxyz", atoms)
        sampling = NebSamplingConfig(
            initial_path=inputs / "initial.extxyz",
            final_path=inputs / "final.extxyz",
            endpoint_fmax_eV_per_A=spec.mlip_fmax_eV_per_A,
            endpoint_max_steps=spec.mlip_max_steps,
        )
        try:
            try:
                initial, final = _relax_endpoints(
                    sampling.initial_path,
                    sampling.final_path,
                    directory,
                    mlip_config=al.mlip,
                    config=sampling,
                )
            finally:
                release_device_memory()
            forces = {}
            for role in ("initial", "final"):
                log = directory / "endpoints" / role / f"{role}_optimization.csv"
                with log.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                if not rows or "max_force_eV_per_A" not in rows[-1]:
                    raise ValueError(f"{role} endpoint relaxation has no force evidence")
                force = float(rows[-1]["max_force_eV_per_A"])
                if not np.isfinite(force) or force > spec.mlip_fmax_eV_per_A:
                    raise ValueError(f"{role} endpoint MLIP force exceeds the configured threshold")
                forces[role] = force
            for role, original, relaxed in (
                ("initial", source.initial, initial),
                ("final", source.final, final),
            ):
                if not np.allclose(original.cell.array, relaxed.cell.array, atol=1e-6, rtol=0):
                    raise ValueError(f"{role} endpoint relaxation changed the cell")
                if not np.array_equal(original.pbc, relaxed.pbc):
                    raise ValueError(f"{role} endpoint relaxation changed periodicity")
                original_species = dict(
                    zip(original.get_array("atom_id"), original.get_chemical_symbols(), strict=True)
                )
                relaxed_species = dict(
                    zip(relaxed.get_array("atom_id"), relaxed.get_chemical_symbols(), strict=True)
                )
                if original_species != relaxed_species:
                    raise ValueError(f"{role} endpoint relaxation changed atomic identities")
                _validate_endpoint_settings_preserved(_endpoint_settings(original), relaxed, role)
            _validate_endpoint_settings_match(initial, final)
            _validate_moving_atoms_survive_relaxation(source.transition, initial, final)
            moving = source.transition.mechanism.moving_atom_ids
            if len(moving) != 1:
                raise ValueError("only a single-atom Frenkel recombination is supported")
            _check_mechanism(parent, initial, final, record, moving[0])
            ase_write(directory / "initial.extxyz", initial)
            ase_write(directory / "final.extxyz", final)
            initial = ase_read(directory / "initial.extxyz")
            final = ase_read(directory / "final.extxyz")
            _check_mechanism(parent, initial, final, record, moving[0])
            update_attempt(
                directory,
                status="converged",
                max_force_eV_per_A=forces,
                artifact_sha256={
                    name: sha256_file(directory / name)
                    for name in (
                        "initial.extxyz",
                        "final.extxyz",
                        "endpoints/initial/initial_optimization.csv",
                        "endpoints/final/final_optimization.csv",
                    )
                },
            )
        except (ValueError, RuntimeError, OSError, TypeError) as error:
            update_attempt(directory, status="failed", error=str(error))
            raise
    transition = _transition_for_images(
        source.transition,
        initial,
        final,
        model_id=al.mlip.model_identifier(),
        endpoints_relaxed=True,
    )
    if transition is None:
        raise ValueError("relaxed pathway has no transition")
    return MigrationPair(initial=initial, final=final, transition=transition, final_config=None)


def _endpoint_check(
    root: Path,
    atoms: Atoms,
    neb: QENebConfig,
    al: ALConfig,
    placement,
    spec: NebExecutionSpec,
    identity: str,
) -> dict[str, Any]:
    attempts = read_attempts(root, kind="neb_endpoint_check")
    for attempt in attempts:
        if attempt["identity"] == identity and attempt.get("status") == "passed":
            _verified_files(
                attempt, root / "dft_attempts", required=("structure.json", "qe/pw.in", "qe/pw.out")
            )
            return {"status": "passed", "attempt_id": attempt["attempt_id"], "reused": True}
    if len(attempts) >= spec.max_endpoint_checks:
        return {"status": "budget_exhausted", "reason": "QE endpoint-check budget exhausted"}
    attempt = create_attempt(root, iteration=0, kind="neb_endpoint_check", identity=identity)
    atomic_write_text(attempt / "structure.json", encode(atoms))
    backend = make_backend(_qe_config(neb, al))
    job = DFTJobSpec(
        job_id="endpoint",
        atoms=atoms,
        work_dir=str(attempt / "qe"),
        magnetic_config=neb.magnetic_config,
    )
    results = run_dft_batch([job], backend, placement.pool("dft"))
    if len(results) != 1:
        raise RuntimeError("QE endpoint dispatch did not return exactly one result")
    result = results[0]
    passed, reason, maximum = _check_result(result, atoms, spec.qe_fmax_eV_per_A)
    files = ("structure.json", "qe/pw.in", "qe/pw.out")
    if passed and not all((attempt / name).is_file() for name in files):
        passed, reason = False, "QE endpoint output or input is missing"
    hashes = {name: sha256_file(attempt / name) for name in files if (attempt / name).is_file()}
    update_attempt(
        attempt,
        status="passed" if passed else "failed",
        backend="qe",
        max_force_eV_per_A=maximum,
        energy_eV=(
            result.energy_eV
            if result.energy_eV is not None and np.isfinite(result.energy_eV)
            else None
        ),
        reason=reason,
        artifact_sha256=hashes,
    )
    return {
        "status": "passed" if passed else "failed",
        "attempt_id": attempt.name,
        "max_force_eV_per_A": maximum,
        "reason": reason,
        "reused": False,
    }


def _neb_run(
    root: Path,
    pair: MigrationPair,
    config: QENebConfig,
    placement,
    spec: NebExecutionSpec,
    identity: str,
) -> dict[str, Any]:
    attempts = read_attempts(root, kind="radiation_neb")
    for attempt in attempts:
        if attempt["identity"] == identity and attempt.get("status") == "converged":
            _verified_files(
                attempt,
                root / "dft_attempts",
                required=(
                    "neb/neb-workflow.json",
                    "neb/neb-result.json",
                    "neb/pathway/pathway.json",
                    "neb/pathway/initial.extxyz",
                    "neb/pathway/final.extxyz",
                    "neb/pathway/images.extxyz",
                ),
            )
            return {
                "status": "converged_unqualified",
                "attempt_id": attempt["attempt_id"],
                "reused": True,
            }
    if len(attempts) >= spec.max_neb_attempts:
        return {"status": "budget_exhausted", "reason": "QE NEB attempt budget exhausted"}
    attempt = create_attempt(root, iteration=0, kind="radiation_neb", identity=identity)
    try:
        prepared = run_neb_workflow(pair, config, attempt / "neb")
        if prepared.plan.status != "planned":
            reason = "; ".join(prepared.plan.reasons)
            update_attempt(attempt, status="failed", error=reason)
            return {"status": "rejected", "attempt_id": attempt.name, "reason": reason}
        launch = placement.pool("dft").launches[0]
        outcome = dispatch_neb_workflow(
            prepared.plan,
            config,
            timeout_sec=spec.neb_timeout_sec,
            env=launch.environment(local=not config.launcher),
        )
        if outcome.result is None:
            raise RuntimeError("QE NEB did not produce a result")
        state = outcome.result.state
        if state != "converged_unqualified":
            update_attempt(attempt, status="failed", result_state=state)
            return {"status": state, "attempt_id": attempt.name, "reused": False}
        stage = outcome.stage
        if stage is None or not stage.record_path or not prepared.plan.input_path:
            raise ValueError("QE NEB result is missing stage provenance")
        log = Path(stage.record_path.removesuffix(RECORD_SUFFIX))
        files = [
            Path(prepared.plan.input_path),
            Path(stage.record_path),
            log,
            attempt / "neb" / "neb-workflow.json",
            attempt / "neb" / "neb-result.json",
            attempt / "neb" / "pathway" / "pathway.json",
            attempt / "neb" / "pathway" / "initial.extxyz",
            attempt / "neb" / "pathway" / "final.extxyz",
            attempt / "neb" / "pathway" / "images.extxyz",
            attempt / "neb" / "qe" / f"{config.prefix}.dat",
        ]
        if any(not path.is_file() for path in files):
            raise ValueError("QE NEB result is missing input, output or pathway artifacts")
        update_attempt(
            attempt,
            status="converged",
            result_state=state,
            artifact_sha256={str(path.relative_to(attempt)): sha256_file(path) for path in files},
        )
        return {"status": state, "attempt_id": attempt.name, "reused": False}
    except (ValueError, RuntimeError, OSError, TypeError) as error:
        update_attempt(attempt, status="failed", error=str(error))
        raise


def _selected_paths(root: Path, rounds: list[dict]) -> list[dict[str, Any]]:
    selected = []
    seen = set()
    for round_ in rounds:
        index = round_["iteration"]
        directory = root if index == 0 else root / "rounds" / f"round-{index:04d}"
        selections = json.loads((directory / "selection.json").read_text())
        saved = json.loads((directory / "selected-records.json").read_text())
        records = {record["id"]: record for record in saved["records"]}
        report = json.loads((directory / "selection-report.json").read_text())
        by_candidate = {
            entry["candidate_id"]: records[entry["provenance"]["cascade_task_id"]]
            for entry in selections
        }
        for item in report["neb_pathways"]:
            mode = item.get("magnetic_state")
            if mode is None:
                selected.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "mode": None,
                        "status": item["status"],
                        "reason": item.get("reason"),
                    }
                )
                continue
            key = (item["candidate_id"], mode)
            if key in seen:
                continue
            seen.add(key)
            record = by_candidate[item["candidate_id"]]
            artifact = record["defect_structures"]["reference"]
            parent_file = Path(saved["tasks_dir"]) / artifact["path"]
            if not parent_file.is_file() or sha256_file(parent_file) != artifact["sha256"]:
                raise ValueError(f"{parent_file}: reference structure is missing or changed")
            parent = decode(parent_file.read_text())
            if not isinstance(parent, Atoms):
                raise ValueError(f"{parent_file}: reference is not an ASE structure")
            path = root / "neb" / f"{item['candidate_id']}-{mode}"
            if str(path) != item["directory"]:
                raise ValueError(f"{path}: saved NEB directory changed")
            plan = read_neb_plan(path)
            selected.append(
                {
                    "candidate_id": item["candidate_id"],
                    "mode": mode,
                    "directory": path,
                    "plan": plan,
                    "parent": parent,
                    "record": record,
                    "reference_sha256": artifact["sha256"],
                }
            )
    return selected


def _identity(selected: list[dict[str, Any]], al: ALConfig, spec: NebExecutionSpec) -> str:
    if al.dft.qe is None:
        raise ValueError("NEB execution requires QE")
    files = [*al.mlip.model_files(), al.dft.qe.pw_bin, al.dft.qe.pw_wrapper]
    plans = []
    for item in selected:
        plan = item.get("plan")
        if plan is None:
            plans.append(
                {
                    "candidate_id": item["candidate_id"],
                    "status": item["status"],
                    "reason": item["reason"],
                }
            )
            continue
        if plan.status != "planned":
            continue
        if not plan.input_path or not plan.input_sha256:
            raise ValueError(f"{item['directory']}: planned NEB has no input")
        if sha256_file(plan.input_path) != plan.input_sha256:
            raise ValueError(f"{plan.input_path}: planned NEB input changed")
        pathway = read_pathway(item["directory"] / "pathway")
        if pathway.pathway_id != plan.pathway_id:
            raise ValueError(f"{item['directory']}: planned NEB pathway changed")
        history = load_history(item["directory"] / "qe")
        if not history.stages:
            raise ValueError(f"{item['directory']}: planned NEB has no QE stage")
        stage = history.stages[0]
        config = QENebConfig.model_validate(stage.config)
        if (
            config.config_hash() != plan.config_hash
            or stage.config_hash != plan.config_hash
            or stage.input_path != plan.input_path
            or stage.input_sha256 != plan.input_sha256
        ):
            raise ValueError(f"{item['directory']}: planned QE stage does not match the plan")
        files.extend(Path(config.pseudo_dir) / name for name in config.pseudopotentials.values())
        if config.pseudo_manifest:
            files.append(Path(config.pseudo_manifest))
        executable = shutil.which(config.neb_executable)
        if executable is None:
            raise ValueError(f"NEB executable {config.neb_executable!r} is not available")
        files.append(Path(executable))
        plans.append(
            {
                "candidate_id": item["candidate_id"],
                "mode": item["mode"],
                "plan": plan.model_dump(mode="json"),
                "reference_sha256": item["reference_sha256"],
                "config": config.model_dump(mode="json"),
            }
        )
    return sha256_json(
        {
            "plans": plans,
            "model": al.mlip.model_dump(mode="json"),
            "resources": al.resources.model_dump(mode="json"),
            "qe_execution": al.dft.qe.model_dump(mode="json"),
            "spec": spec.model_dump(mode="json"),
            "files": {str(path): sha256_file(path) for path in sorted(set(files))},
        }
    )


def run_checked_neb(
    discovery: Path,
    rounds: list[dict],
    al: ALConfig,
    spec: NebExecutionSpec,
    *,
    approved_by: str | None,
) -> dict[str, Any]:
    """Run only selected, checked paths under a separate immutable approval and attempt caps."""
    root = discovery / "neb_execution"
    selected = _selected_paths(discovery, rounds)
    if not any(item.get("plan") and item["plan"].status == "planned" for item in selected):
        return {
            "state": "no_eligible_paths",
            "n_selected_paths": len(selected),
            "paths": [
                {
                    "candidate_id": item["candidate_id"],
                    "magnetic_state": item["mode"],
                    "status": item["plan"].status if item.get("plan") else item["status"],
                    "reason": (
                        "; ".join(item["plan"].reasons)
                        if item.get("plan")
                        else item.get("reason") or item["status"]
                    ),
                }
                for item in selected
            ],
            "reasons": [
                reason
                for item in selected
                for reason in (
                    item["plan"].reasons
                    if item.get("plan")
                    else (item.get("reason") or item["status"],)
                )
            ],
        }
    if not approved_by or not approved_by.strip():
        return {
            "state": "awaiting_approval",
            "n_selected_paths": len(selected),
            "max_endpoint_checks": spec.max_endpoint_checks,
            "max_neb_attempts": spec.max_neb_attempts,
        }
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = _identity(selected, al, spec)
    approval_file = root / "approval.json"
    if approval_file.exists():
        approval = json.loads(approval_file.read_text())
        if approval.get("fingerprint") != fingerprint:
            raise ValueError("NEB approval does not match the selected paths, model or settings")
        if approval.get("approved_by") != approved_by.strip():
            raise ValueError("NEB approval belongs to a different approver")
    else:
        _write_json(
            approval_file,
            {"approved_by": approved_by.strip(), "fingerprint": fingerprint},
        )
    placement = al.resources.place(root)
    outcomes = []
    with driver_on_mlip_device(placement):
        for item in selected:
            outcome = {"candidate_id": item["candidate_id"], "magnetic_state": item["mode"]}
            plan = item.get("plan")
            if plan is None:
                outcome.update(status=item["status"], reason=item.get("reason"))
                outcomes.append(outcome)
                continue
            if plan.status != "planned":
                outcome.update(status="rejected", reason="; ".join(plan.reasons))
                outcomes.append(outcome)
                continue
            try:
                identity = sha256_json([fingerprint, item["candidate_id"], item["mode"]])
                prior = read_attempts(root, kind="radiation_neb")
                if len(prior) >= spec.max_neb_attempts and not any(
                    attempt["identity"] == identity and attempt.get("status") == "converged"
                    for attempt in prior
                ):
                    outcome.update(
                        status="budget_exhausted", reason="QE NEB attempt budget exhausted"
                    )
                    outcomes.append(outcome)
                    continue
                source = read_pathway(item["directory"] / "pathway")
                config = QENebConfig.model_validate(
                    load_history(item["directory"] / "qe").stages[0].config
                )
                if config.magnetic_config is None:
                    raise ValueError(
                        "selected NEB path has no atom-specific magnetic configuration"
                    )
                pair = _relaxed_pair(
                    root, source, item["parent"], item["record"], al, spec, identity
                )
                checks = {}
                for role, atoms in (("initial", pair.initial), ("final", pair.final)):
                    checks[role] = _endpoint_check(
                        root,
                        atoms,
                        config,
                        al,
                        placement,
                        spec,
                        sha256_json([identity, role, geometry_fingerprint(atoms)]),
                    )
                    if checks[role]["status"] != "passed":
                        break
                outcome["endpoint_checks"] = checks
                if any(check["status"] != "passed" for check in checks.values()):
                    outcome["status"] = "endpoint_check_failed"
                else:
                    outcome.update(_neb_run(root, pair, config, placement, spec, identity))
            except (ValueError, RuntimeError, OSError, TypeError) as error:
                outcome.update(status="failed", reason=str(error))
            outcomes.append(outcome)
            _write_json(
                root / "report.json",
                {"state": "running", "approved_by": approved_by.strip(), "paths": outcomes},
            )
    state = (
        "complete"
        if outcomes and all(item["status"] == "converged_unqualified" for item in outcomes)
        else "partial"
    )
    result = {"state": state, "approved_by": approved_by.strip(), "paths": outcomes}
    _write_json(root / "report.json", result)
    return result
