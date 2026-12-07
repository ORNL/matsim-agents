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

"""Full-parent-supercell QE campaign for transmutation and H/He vacancy-complex configurations.

Every configuration starts from the full parent supercell. Its atom count follows
``N_atoms = N_parent - N_vac + N_He + N_H`` (transmutation substitutes and keeps the count). A cell
is never shrunk. Per configuration the manifest records the configuration identity, numerical
settings, input hash, requested and actual cost and the job id. Status values:

* ``INPUT_BLOCKED``: a pseudopotential is missing or fails its header check; no input is written.
* ``RESOURCE_BLOCKED``: the input is written and kept, but the queue limits or the node-hour
  ledger cannot cover the request.
* ``READY``: input verified and the request fits.
* ``SUBMITTING`` / ``SUBMITTED`` / ``NEEDS_MANUAL_CHECK``: dispatch states; nothing is polled.

Nothing here is a validated numerical result: no job has been run, the k-mesh and cutoffs are
whatever the campaign file states, and their convergence is ``not_run``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import get_distances
from ase.io import write as ase_write

from matsim_agents.backends.dft.pseudo_validation import load_manifest
from matsim_agents.backends.dft.qe_relax import QESettings, write_pw_input
from matsim_agents.backends.dft.qe_scf_profiles import get_scf_profile, scf_settings_kwargs
from matsim_agents.backends.dft.qe_sidecars import write_workload
from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.hashing import sha256_file as _sha256
from matsim_agents.core.methods import method_signature
from matsim_agents.execution.budget import BudgetLedger
from matsim_agents.science.defects.gas import (
    GasComplexSpec,
    GasPlacement,
    generate_gas_complex,
)
from matsim_agents.science.irradiation.transmutation import (
    TransmutationScenario,
    apply_transmutation,
)
from matsim_agents.science.structures.alloy_ensemble import occupation_fingerprint
from matsim_agents.science.structures.species_support import assess_pseudopotentials
from matsim_agents.workflows.full_supercell_campaign import (
    FullSupercellCampaign,
    build_parent,
)
from matsim_agents.workflows.hierarchy.engine import DispatchOutcome
from matsim_agents.workflows.hierarchy.qe_plan import (
    ResourceLimits,
    ResourceRequest,
    resource_problems,
)

GAS_MANIFEST_FILE = "gas_campaign_manifest.json"
GAS_LEDGER_FILE = "gas_campaign_ledger.json"
LEDGER_CATEGORY = "defect"
NUMERICAL_NOTE = (
    "k-mesh and cutoffs are not convergence-tested for this alloy; no result is validated"
)


def _gas_numerical_status(
    cfg: FullSupercellCampaign,
    structure_hash: str,
    settings: Mapping[str, Any],
    composition: Mapping[str, int],
    pseudopotential_hashes: Mapping[str, str],
    pseudopotentials: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    report_path = cfg.numerical_qualification.convergence_report
    if not report_path:
        return {"status": "not_run", "reason": NUMERICAL_NOTE}
    path = Path(report_path)
    if not path.is_file():
        return {"status": "incomplete", "reason": f"convergence report is missing: {path}"}
    try:
        report = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "incomplete", "reason": f"cannot read convergence report: {exc}"}
    if report.get("label"):
        return {
            "status": "software_verification_only",
            "reason": f"convergence report is labelled {report['label']!r}, not production data",
            "report_sha256": _sha256(path),
        }
    campaign_method_signature = method_signature(
        {
            "backend": "qe",
            "functional": cfg.qe.functional,
            "pseudopotentials": dict(pseudopotentials or cfg.qe.pseudopotentials),
            "pseudo_manifest": cfg.qe.pseudo_manifest,
            "hubbard_u_eV": dict(cfg.qe.hubbard_u_eV),
            "hubbard_manifold": dict(cfg.qe.hubbard_manifold),
            "hubbard_projector": cfg.qe.hubbard_projector,
        }
    )
    report_method_signature = report.get("method_signature")
    if report_method_signature and report_method_signature != campaign_method_signature:
        return {
            "status": "incomplete",
            "reason": "gas convergence report method_signature differs from gas settings",
            "report_sha256": _sha256(path),
        }
    if report.get("status") != "qualified":
        return {
            "status": report.get("status", "not_converged"),
            "reason": "cutoff and k-point scans must be qualified",
            "report_sha256": _sha256(path),
        }
    scans = {
        item.get("parameter"): item for item in report.get("scans", []) if isinstance(item, Mapping)
    }
    if any(
        scans.get(parameter, {}).get("status") != "qualified" for parameter in ("cutoff", "kpoints")
    ):
        return {
            "status": "not_converged",
            "reason": "both cutoff and k-point scans must be present and qualified",
            "report_sha256": _sha256(path),
        }
    report_cases = report.get("case_structure_sha256", {})
    case_name = next(
        (name for name, digest in report_cases.items() if digest == structure_hash),
        None,
    )
    if case_name is None:
        return {
            "status": "incomplete",
            "reason": "gas structure is absent from the convergence report",
            "report_sha256": _sha256(path),
        }
    magnetic = report.get("case_magnetic_treatment", {}).get(case_name)
    if not isinstance(magnetic, Mapping) or magnetic.get("spin_polarized") is not False:
        return {
            "status": "incomplete",
            "reason": "gas convergence case is not explicitly non-spin-polarized",
            "report_sha256": _sha256(path),
        }

    accepted = report.get("accepted_settings", {})
    settings_to_match = (
        "ecutwfc_ry",
        "ecutrho_ry",
        "kpts",
        "functional",
        "smearing",
        "degauss_ry",
        "conv_thr_ry",
        "hubbard_u_eV",
        "hubbard_manifold",
        "hubbard_projector",
    )
    for parameter in ("cutoff", "kpoints"):
        options = accepted.get(parameter, {}).get(case_name, [])
        if not options:
            return {
                "status": "incomplete",
                "reason": f"accepted {parameter} settings are missing for {case_name}",
                "report_sha256": _sha256(path),
            }
        if not any(
            _gas_settings_match(
                option, settings, composition, pseudopotential_hashes, settings_to_match
            )
            for option in options
        ):
            return {
                "status": "incomplete",
                "reason": f"accepted {parameter} settings differ from gas campaign settings",
                "report_sha256": _sha256(path),
            }
    return {"status": "qualified", "report_sha256": _sha256(path)}


def _gas_settings_match(
    observed: Mapping[str, Any],
    expected: Mapping[str, Any],
    composition: Mapping[str, int],
    pseudopotential_hashes: Mapping[str, str],
    settings_to_match: Sequence[str],
) -> bool:
    for setting in settings_to_match:
        wanted = expected.get(setting)
        actual = observed.get(setting)
        if setting in ("hubbard_u_eV", "hubbard_manifold"):
            wanted = {
                element: value
                for element, value in (wanted or {}).items()
                if element in composition
            }
        if setting in ("ecutwfc_ry", "ecutrho_ry", "degauss_ry", "conv_thr_ry"):
            if wanted is None or actual is None:
                return False
            if not math.isclose(float(wanted), float(actual), rel_tol=1e-12, abs_tol=0.0):
                return False
        elif actual != wanted:
            return False
    return observed.get("pseudopotential_sha256") == {
        element: digest
        for element, digest in pseudopotential_hashes.items()
        if element in composition
    }


class GasCampaignError(ValueError):
    """The campaign cannot be prepared without breaking a full-size invariant."""


def expected_gas_atoms(n_parent: int, n_vacancies: int, n_he: int, n_h: int) -> int:
    return n_parent - n_vacancies + n_he + n_h


@dataclass(frozen=True)
class GasExample:
    """One configuration with its identity and an exact atom-count record."""

    calc_id: str
    atoms: Atoms
    config_id: str
    notation: str
    n_vacancies: int
    n_he: int
    n_h: int
    products: Mapping[str, int] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)


def _nearest_neighbors(parent: Atoms, site: int, a: float, count: int) -> list[int]:
    nn = a * math.sqrt(3.0) / 2.0
    _, d = get_distances(parent.positions[site], parent.positions, cell=parent.cell, pbc=True)
    close = [int(i) for i in np.flatnonzero(np.abs(d[0] - nn) < 0.05 * nn) if int(i) != site]
    if len(close) < count:
        raise GasCampaignError(f"site {site} has only {len(close)} nearest neighbours")
    return close[:count]


def _gas(parent: Atoms, a: float, calc_id: str, parent_id: str, spec: GasComplexSpec, base: Atoms):
    atoms, config = generate_gas_complex(base, parent_id, spec)
    n_parent = len(parent)
    want = expected_gas_atoms(n_parent, config.n_vacancies, config.n_he, config.n_h)
    if len(atoms) != want or config.n_atoms != want:
        raise GasCampaignError(f"{calc_id}: {len(atoms)} atoms, expected {want}")
    return atoms, config


def build_gas_examples(cfg: FullSupercellCampaign) -> list[GasExample]:
    """Gas complexes on the full parent plus the configured transmutation examples."""
    parent = build_parent(cfg)
    a = cfg.parent_supercell.lattice_parameter
    parent_id = f"{cfg.campaign_id}-parent"
    n_parent = len(parent)
    nbr = _nearest_neighbors(parent, 0, a, 4)

    def gas(name: str, spec: GasComplexSpec) -> GasExample:
        atoms, config = _gas(parent, a, name, parent_id, spec, parent)
        return GasExample(
            calc_id=name,
            atoms=atoms,
            config_id=config.config_id,
            notation=config.notation,
            n_vacancies=config.n_vacancies,
            n_he=config.n_he,
            n_h=config.n_h,
            provenance={"parent_ordering_id": config.parent_ordering_id},
        )

    def spec(vac: Sequence[int] = (), *placements: GasPlacement) -> GasComplexSpec:
        return GasComplexSpec(vacancy_sites=tuple(vac), gas=placements, lattice_parameter=a)

    he_cav = GasPlacement(species="He", placement="vacancy", anchor_site=0)
    out = [
        gas("V1", spec((0,))),
        gas("He1", spec((), GasPlacement(species="He", placement="tetrahedral", anchor_site=0))),
        gas("H1", spec((), GasPlacement(species="H", placement="tetrahedral", anchor_site=0))),
        gas("V1He1", spec((0,), he_cav)),
        gas("V1H1", spec((0,), GasPlacement(species="H", placement="vacancy", anchor_site=0))),
        gas(
            "V2He2",
            spec(
                (0, nbr[0]),
                GasPlacement(species="He", placement="cluster_centroid"),
                GasPlacement(species="He", placement="cluster_centroid"),
            ),
        ),
        gas(
            "V1He2H1",
            spec(
                (0,),
                he_cav,
                he_cav,
                GasPlacement(species="H", placement="tetrahedral", anchor_site=nbr[1]),
            ),
        ),
    ]

    trans = cfg.transmutation
    trans_items = trans.examples if trans is not None else ()
    for item in trans_items:
        assert trans is not None
        scenario = TransmutationScenario(
            scenario_id=item.name.lower(),
            parent_alloy_id=parent_id,
            exposure_scenario="synthetic-example",
            host=trans.host,
            products=dict(item.products),
            seed=item.seed,
        )
        host_atoms, rec = apply_transmutation(parent, parent_id, scenario, lattice_parameter=a)
        if not item.with_vacancy_he:
            out.append(
                GasExample(
                    calc_id=item.name,
                    atoms=host_atoms,
                    config_id=f"transmutation-{rec.geometry_fingerprint[:12]}",
                    notation=item.name,
                    n_vacancies=0,
                    n_he=0,
                    n_h=0,
                    products=dict(item.products),
                    provenance={
                        "scenario": rec.scenario.scenario_id,
                        "evidence_level": "synthetic",
                    },
                )
            )
            continue
        name = f"{item.name}_V1He1"
        atoms, config = _gas(parent, a, name, parent_id, spec((0,), he_cav), host_atoms)
        out.append(
            GasExample(
                calc_id=name,
                atoms=atoms,
                # The gas-complex id does not see the transmuted host, so the host is appended.
                config_id=f"{config.config_id}-{rec.geometry_fingerprint[:12]}",
                notation=f"{item.name}+V1He1",
                n_vacancies=1,
                n_he=1,
                n_h=0,
                products=dict(item.products),
                provenance={
                    "scenario": rec.scenario.scenario_id,
                    "transmuted_parent_ordering_id": occupation_fingerprint(host_atoms),
                },
            )
        )
    for ex in out:
        want = expected_gas_atoms(n_parent, ex.n_vacancies, ex.n_he, ex.n_h)
        if ex.n_atoms != want:
            raise GasCampaignError(f"{ex.calc_id}: {ex.n_atoms} atoms, expected {want}")
    return out


def _composition(atoms: Atoms) -> dict[str, int]:
    symbols, counts = np.unique(atoms.get_chemical_symbols(), return_counts=True)
    return {str(s): int(n) for s, n in zip(symbols, counts, strict=True)}


def _atomic_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def prepare_gas_campaign(
    cfg: FullSupercellCampaign,
    root: str | os.PathLike,
    *,
    git_revision: str,
    request: ResourceRequest,
    limits: ResourceLimits,
    ledger: BudgetLedger | None = None,
    extra_pseudopotentials: Mapping[str, str] | None = None,
    examples: Sequence[GasExample] | None = None,
) -> list[dict[str, Any]]:
    """Validate, write inputs where pseudopotentials exist, gate resources and write a manifest.

    Nothing is submitted. A blocked configuration keeps its structure (and its input when it
    exists) at full size.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    examples = list(examples) if examples is not None else build_gas_examples(cfg)
    files = {**cfg.qe.pseudopotentials, **(extra_pseudopotentials or {})}
    pseudo_manifest = load_manifest(cfg.qe.pseudo_manifest) if cfg.qe.pseudo_manifest else None
    n_parent = cfg.parent_supercell.expected_parent_atoms
    resource_blockers = resource_problems(request, limits)
    settings = {
        "calculation": "scf",
        "functional": cfg.qe.functional,
        "ecutwfc_ry": cfg.qe.ecutwfc_ry,
        "ecutrho_ry": cfg.qe.ecutrho_ry,
        "occupations": "smearing",
        "smearing": cfg.qe.smearing,
        "degauss_ry": cfg.qe.degauss_ry,
        "kpts": list(cfg.qe.kpts),
        "conv_thr_ry": cfg.qe.conv_thr_ry,
        "mixing_beta": cfg.qe.mixing_beta,
        "nspin": 1,
        "hubbard_u_eV": dict(cfg.qe.hubbard_u_eV),
        "hubbard_manifold": dict(cfg.qe.hubbard_manifold),
        "hubbard_projector": cfg.qe.hubbard_projector,
    }
    scf_kwargs = scf_settings_kwargs(cfg.qe.scf_profile, cfg.qe.mixing_beta)
    if not get_scf_profile(cfg.qe.scf_profile).is_default():
        settings.update({"scf_profile": cfg.qe.scf_profile, **scf_kwargs})
    entries: list[dict[str, Any]] = []
    for ex in examples:
        want = expected_gas_atoms(n_parent, ex.n_vacancies, ex.n_he, ex.n_h)
        if ex.n_atoms != want:
            raise GasCampaignError(f"{ex.calc_id}: {ex.n_atoms} atoms, expected {want}")
        d = root / ex.calc_id
        d.mkdir(exist_ok=True)
        ase_write(d / "structure.extxyz", ex.atoms, format="extxyz")
        composition = _composition(ex.atoms)
        structure_hubbard_u = {
            symbol: value for symbol, value in cfg.qe.hubbard_u_eV.items() if symbol in composition
        }
        structure_hubbard_manifold = {
            symbol: value
            for symbol, value in cfg.qe.hubbard_manifold.items()
            if symbol in composition
        }
        pseudo = assess_pseudopotentials(composition, cfg.qe.pseudo_dir, files)
        entry: dict[str, Any] = {
            "calc_id": ex.calc_id,
            "config_id": ex.config_id,
            "notation": ex.notation,
            "campaign_id": cfg.campaign_id,
            "n_parent_atoms": n_parent,
            "n_vacancies": ex.n_vacancies,
            "n_he": ex.n_he,
            "n_h": ex.n_h,
            "transmutation_products": dict(ex.products),
            "qe_atoms": ex.n_atoms,
            "composition": composition,
            "atom_count_rule": "N_atoms = N_parent - N_vac + N_He + N_H",
            "provenance": dict(ex.provenance),
            "settings": {
                **settings,
                "hubbard_u_eV": structure_hubbard_u,
                "hubbard_manifold": structure_hubbard_manifold,
            },
            "magnetic_treatment": "nonmagnetic",
            "pseudopotentials": {r.species: r.file for r in pseudo.records},
            "pseudopotential_sha256": {r.species: r.sha256 for r in pseudo.records if r.sha256},
            "git_revision": git_revision,
            "output_dir": str(d),
            "input_sha256": None,
            "job_id": None,
            "cost": {
                "requested_node_hours": request.node_hours,
                "actual_node_hours": None,
                "nodes": request.nodes,
                "walltime_hours": request.walltime_hours,
            },
            "structure_sha256": _sha256(d / "structure.extxyz"),
            "numerical_qualification": "not_run",
            "numerical_note": NUMERICAL_NOTE,
        }
        numerical = _gas_numerical_status(
            cfg,
            entry["structure_sha256"],
            entry["settings"],
            composition,
            entry["pseudopotential_sha256"],
            files,
        )
        entry["numerical_qualification"] = numerical["status"]
        entry["numerical_note"] = numerical.get("reason", NUMERICAL_NOTE)
        if numerical["status"] not in ("not_run", "qualified"):
            entry["status"] = "NUMERICAL_BLOCKED"
            entry["blockers"] = [numerical["reason"]]
            entries.append(entry)
            continue
        if not pseudo.ready:
            entry["status"] = "INPUT_BLOCKED"
            entry["blockers"] = list(pseudo.blockers)
            entries.append(entry)
            continue
        qs = QESettings(
            pseudo_dir=cfg.qe.pseudo_dir,
            calculation="scf",
            functional=cfg.qe.functional,
            ecutwfc_ry=cfg.qe.ecutwfc_ry,
            ecutrho_ry=cfg.qe.ecutrho_ry,
            occupations="smearing",
            smearing=cfg.qe.smearing,
            degauss_ry=cfg.qe.degauss_ry,
            kpts=cfg.qe.kpts,
            conv_thr_ry=cfg.qe.conv_thr_ry,
            hubbard_u_eV=structure_hubbard_u,
            hubbard_manifold=structure_hubbard_manifold,
            hubbard_projector=cfg.qe.hubbard_projector,
            pseudopotentials={r.species: r.file for r in pseudo.records if r.file is not None},
            pseudo_manifest=pseudo_manifest,
            **scf_kwargs,
        )
        path = Path(
            write_pw_input(ex.atoms, qs, str(d / "pw.in"), prefix=ex.calc_id, outdir="./tmp")
        )
        entry["input_sha256"] = _sha256(path)
        write_workload(d, calc_id=ex.calc_id, commit=git_revision)
        blockers = list(resource_blockers)
        if ledger is not None and not ledger.can_dispatch(LEDGER_CATEGORY, request.node_hours):
            blockers.append(
                f"{request.node_hours:.1f} node-hours exceeds available "
                f"{ledger.available(LEDGER_CATEGORY):.1f} in {LEDGER_CATEGORY}"
            )
        if blockers:
            entry["status"] = "RESOURCE_BLOCKED"
            entry["blockers"] = blockers
        else:
            entry["status"] = "READY"
        entries.append(entry)
    _atomic_json(root / GAS_MANIFEST_FILE, entries)
    return entries


def load_gas_manifest(root: str | os.PathLike) -> list[dict[str, Any]]:
    return json.loads((Path(root) / GAS_MANIFEST_FILE).read_text())


GasSubmitter = Callable[[dict[str, Any]], str]


def _hhmmss(hours: float) -> str:
    total = int(round(hours * 3600))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def sbatch_gas_submitter(account: str, qos: str, job_script: str) -> GasSubmitter:
    """``sbatch --parsable`` with the calculation directory passed as ``CALC_DIR``."""

    def submit(entry: dict[str, Any]) -> str:
        cost = entry["cost"]
        proc = subprocess.run(
            [
                "sbatch",
                "--parsable",
                "-q",
                qos,
                "-A",
                account,
                f"--job-name={entry['calc_id'][:40]}",
                "-N",
                str(cost["nodes"]),
                "-t",
                _hhmmss(cost["walltime_hours"]),
                f"--export=ALL,CALC_DIR={entry['output_dir']}",
                job_script,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip().split(";")[0]

    return submit


def dispatch_gas_campaign(
    root: str | os.PathLike,
    ledger: BudgetLedger,
    submitter: GasSubmitter,
    *,
    dry_run: bool = True,
    approved_by: str | None = None,
    expected_approver: str | None = None,
    max_jobs: int = 1,
) -> DispatchOutcome:
    """Submit ``READY`` entries once each, writing state before the scheduler is contacted.

    Dry-run (the default), a missing or wrong approver or an exhausted ledger stops it. There is no
    polling: submitted entries stay ``SUBMITTED`` until a later, explicit refresh.
    """
    root = Path(root)
    out = DispatchOutcome()
    if dry_run:
        out.stopped_because = "dry_run is true; nothing was submitted"
        return out
    if not approved_by or not approved_by.strip() or approved_by != expected_approver:
        out.stopped_because = "approved_by does not match the expected approver"
        return out
    entries = load_gas_manifest(root)
    for e in entries:
        if e["status"] == "SUBMITTING":
            e["status"] = "NEEDS_MANUAL_CHECK"
        if e["status"] == "NEEDS_MANUAL_CHECK":
            out.needs_manual_check.append(e["calc_id"])
    n = 0
    for e in entries:
        if e["status"] != "READY":
            if e["status"] in ("INPUT_BLOCKED", "RESOURCE_BLOCKED"):
                out.blocked[e["calc_id"]] = e["status"]
            elif e["status"] == "SUBMITTED":
                out.skipped_duplicates.append(e["calc_id"])
            continue
        if n >= max_jobs:
            out.stopped_because = f"max_jobs={max_jobs} reached"
            break
        hours = e["cost"]["requested_node_hours"]
        if not ledger.can_dispatch(LEDGER_CATEGORY, hours):
            e["status"] = "RESOURCE_BLOCKED"
            e["blockers"] = ["node-hour ledger exhausted"]
            out.blocked[e["calc_id"]] = "RESOURCE_BLOCKED"
            continue
        ledger.reserve(e["calc_id"], LEDGER_CATEGORY, hours)
        e["status"] = "SUBMITTING"
        _atomic_json(root / GAS_MANIFEST_FILE, entries)
        try:
            job_id = submitter(e)
        except Exception:  # noqa: BLE001 - unconfirmed submission must not be retried blindly
            e["status"] = "NEEDS_MANUAL_CHECK"
            out.needs_manual_check.append(e["calc_id"])
            out.stopped_because = f"submitter failed for {e['calc_id']}"
            _atomic_json(root / GAS_MANIFEST_FILE, entries)
            break
        ledger.commit(e["calc_id"], job_id)
        e["status"], e["job_id"] = "SUBMITTED", job_id
        out.submitted.append(e["calc_id"])
        n += 1
        _atomic_json(root / GAS_MANIFEST_FILE, entries)
    _atomic_json(root / GAS_MANIFEST_FILE, entries)
    _atomic_json(root / GAS_LEDGER_FILE, json.loads(ledger.model_dump_json()))
    return out


__all__ = [
    "GAS_MANIFEST_FILE",
    "GasCampaignError",
    "GasExample",
    "build_gas_examples",
    "dispatch_gas_campaign",
    "expected_gas_atoms",
    "load_gas_manifest",
    "prepare_gas_campaign",
    "sbatch_gas_submitter",
]
