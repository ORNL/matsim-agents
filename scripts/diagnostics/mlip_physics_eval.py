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

"""Physics benchmark of an MLIP on elemental crystals: cell, E(V), elasticity, phonons, QHA.

    python scripts/diagnostics/mlip_physics_eval.py --mlip-config mlip.yaml \
        --crystal W:bcc:3.17 --crystal Hf:hcp:3.20:1.58 [--reference refs.yaml] --out eval.json

``--crystal SYMBOL:LATTICE:A[:C_OVER_A][:MAG]`` (repeatable, one per element). ``MAG`` is the
magnetic state the model is evaluated in, given as per-site ``initial_magmoms`` (a model
without moment inputs ignores them):

- ``nm`` (default), or no field: no moments, on the primitive cell;
- ``fm=M``: moment ``M`` (muB) on every site of the primitive cell;
- ``afm=M`` (``bcc`` only): the two-site simple-cubic cell with ``+M`` and ``-M`` on its two
  sublattices (Cr's commensurate AFM). Its special points are those of the simple-cubic
  zone, and ``--supercell`` repeats the two-site cell.

Per crystal:

1. Cell relaxed with the model's stress (FrechetCellFilter), giving ``a0`` (and ``c/a``).
2. E(V) over linear strains, third-order Birch-Murnaghan fit (``ase.eos``): ``B_EOS``.
3. Elastic tensor from stress-strain central differences
   (:func:`~matsim_agents.science.properties.elasticity.compute_elastic_tensor`) with its
   amplitude-spread and symmetry checks; ``B_Voigt`` is compared with ``B_EOS`` (consistency
   of stress and energy).
4. Phonons by finite displacements on a supercell (``ase.phonons``, acoustic sum rule):
   frequencies at the lattice's special points and the lowest frequency on a dense mesh
   (dynamical stability). The force-constant linearity is checked by repeating at a second
   displacement amplitude.
5. QHA (:func:`~matsim_agents.science.phonons.qha.quasi_harmonic`) from phonon frequencies on
   a Gamma-free Monkhorst-Pack mesh at several volumes (``Nq`` q-points of a one-atom cell are
   the modes of an ``Nq``-atom supercell, so ``n_atoms = Nq * natoms``). Linear thermal
   expansion ``alpha_L = alpha_V / 3`` (isotropic for cubic cells only).

``--reference`` (YAML: ``SYMBOL: {property: value}``, property names as in the output) adds
signed relative errors. It is repeatable: the first fills ``vs_reference`` (read by
``mlip_qualification_gate.py``), and every one fills ``vs_references[<path>]``, so one run
compares with, e.g., the PBE literature and the campaign's own QE labels. The model must
implement stress. No thresholds are applied here: the output records the numbers and the
numerical checks; interpretation belongs to the report.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

THZ_PER_EV = 1.0 / 4.135667696e-3  # E = h f, h in eV ps
GPA_PER_EV_A3 = 160.21766208


def _magnetic_state(field: str | None) -> tuple[str, float]:
    if field is None or field == "nm":
        return "nm", 0.0
    kind, sep, value = field.partition("=")
    if kind not in ("fm", "afm") or not sep:
        raise ValueError(f"magnetic state must be nm, fm=M or afm=M; got {field!r}")
    moment = float(value)
    if not np.isfinite(moment) or moment <= 0:
        raise ValueError(f"magnetic moment must be positive; got {field!r}")
    return kind, moment


def _crystal(spec: str):
    """The cell of ``SYMBOL:LATTICE:A[:C_OVER_A][:MAG]``, with its moments as initial_magmoms."""
    from ase.build import bulk

    parts = spec.split(":")
    symbol, lattice, a = parts[0], parts[1], float(parts[2])
    rest = parts[3:]
    mag_field = rest.pop() if rest and rest[-1][:1].isalpha() else None
    kind, moment = _magnetic_state(mag_field)
    if kind == "afm" and lattice != "bcc":
        raise ValueError(f"{spec}: afm is defined for bcc only")
    if lattice == "hcp":
        covera = float(rest[0]) if rest else 1.633
        atoms = bulk(symbol, "hcp", a=a, covera=covera)
    elif rest:
        raise ValueError(f"{spec}: only hcp takes a c/a field")
    elif kind == "afm":
        atoms = bulk(symbol, "bcc", a=a, cubic=True)  # corner and body centre: two sublattices
    else:
        atoms = bulk(symbol, lattice, a=a)
    if kind == "afm":
        atoms.set_initial_magnetic_moments([moment, -moment])
    else:  # explicit zeros for nm: a magnetic model reads per-site moments, not element defaults
        atoms.set_initial_magnetic_moments([moment] * len(atoms))
    return atoms


def _magnetic_summary(spec: str) -> dict:
    parts = spec.split(":")[3:]
    kind, moment = _magnetic_state(parts[-1] if parts and parts[-1][:1].isalpha() else None)
    return {"state": kind, "moment_muB": moment}


def _relax_cell(atoms, calc, fmax: float, steps: int):
    from ase.optimize import BFGS

    try:
        from ase.filters import FrechetCellFilter as CellFilter
    except ImportError:  # older ASE
        from ase.constraints import ExpCellFilter as CellFilter
    atoms = atoms.copy()
    atoms.calc = calc
    opt = BFGS(CellFilter(atoms), logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    return atoms, converged


def _lattice_summary(atoms, lattice: str) -> dict:
    par = atoms.cell.cellpar()
    if lattice == "bcc":
        a = float(np.cbrt(2 * atoms.get_volume() / len(atoms)))
        return {"a_A": a}
    if lattice == "fcc":
        return {"a_A": float(np.cbrt(4 * atoms.get_volume() / len(atoms)))}
    if lattice == "hcp":
        return {"a_A": float(par[0]), "c_over_a": float(par[2] / par[0])}
    return {"cellpar": par.tolist()}


def _eos(atoms, calc, strains, workdir=None):
    from ase.eos import EquationOfState
    from ase.io import write

    vols, ens = [], []
    for s in strains:
        a = atoms.copy()
        a.set_cell(atoms.cell.array * (1 + s), scale_atoms=True)
        a.calc = calc
        vols.append(a.get_volume())
        ens.append(a.get_potential_energy())
        if workdir is not None:
            write(Path(workdir) / "eos-structures.extxyz", a, append=True)
    eos = EquationOfState(vols, ens, eos="birchmurnaghan")
    v0, e0, b = eos.fit()
    fit = eos.func(np.array(vols), *eos.eos_parameters)
    return {
        "B_EOS_GPa": float(b * GPA_PER_EV_A3),
        "V0_per_atom_A3": float(v0 / len(atoms)),
        "E0_per_atom_eV": float(e0 / len(atoms)),
        "fit_rms_meV_per_atom": float(np.sqrt(np.mean((fit - ens) ** 2)) * 1e3 / len(atoms)),
        "volumes_A3": vols,
        "energies_eV": ens,
        "fitted_energies_eV": np.asarray(fit).tolist(),
        "residuals_eV": (np.asarray(ens) - fit).tolist(),
    }


def _elastic(atoms, calc, relax_ions: bool, workdir=None):
    from ase.optimize import BFGS

    from matsim_agents.science.properties.elasticity import (
        ElasticSettings,
        ase_stress_fn,
        compute_elastic_tensor,
    )

    def relax(a):
        a = a.copy()
        a.calc = calc
        ok = bool(BFGS(a, logfile=None).run(fmax=1e-4, steps=300))
        return a, ok

    stress_samples = []
    original_stress = ase_stress_fn(lambda: calc)

    def recorded_stress(probe):
        from ase.io import write

        values, ok = original_stress(probe)
        stress_samples.append(
            {"cell_A": probe.cell.array.tolist(), "stress_GPa": list(values), "converged": ok}
        )
        if workdir is not None:
            write(Path(workdir) / "elastic-structures.extxyz", probe, append=True)
        return values, ok

    res = compute_elastic_tensor(
        atoms,
        recorded_stress,
        ElasticSettings(amplitudes=[0.0025, 0.005, 0.01], relax_ions=relax_ions),
        relax_fn=relax if relax_ions else None,
    )
    c = np.asarray(res.stiffness_GPa)
    out = {
        "C_GPa": c.tolist(),
        "C11_GPa": float(c[0, 0]),
        "C12_GPa": float(c[0, 1]),
        "C13_GPa": float(c[0, 2]),
        "C33_GPa": float(c[2, 2]),
        "C44_GPa": float(c[3, 3]),
        "C66_GPa": float(c[5, 5]),
        "B_Voigt_GPa": float((c[0, 0] + c[1, 1] + c[2, 2] + 2 * (c[0, 1] + c[0, 2] + c[1, 2])) / 9),
        "moduli": res.moduli,
        "mechanically_stable": res.mechanically_stable,
        "converged": res.converged,
        "convergence": res.convergence,
        "residual_stress_GPa": res.residual_stress_GPa,
        "problems": res.problems,
        "stress_samples": stress_samples,
    }
    return out


def _phonon_object(atoms, calc, supercell, delta, workdir):
    from ase.phonons import Phonons

    name = str(Path(workdir) / f"ph-{delta:g}-{atoms.get_volume():.6f}")
    ph = Phonons(atoms, calc, supercell=tuple(supercell), delta=delta, name=name)
    ph.run()
    ph.read(acoustic=True)
    return ph


def _freqs_thz(ph, kpts_scaled):
    e = ph.band_structure(np.asarray(kpts_scaled))  # eV; imaginary modes come back negative
    return np.asarray(e) * THZ_PER_EV


def _mp_mesh(n: int):
    # Shifted by half a step and wrapped into [-0.5, 0.5): Gamma-free for odd and even n
    # ((k + 1/2) / n is never an integer), so no acoustic zero mode reaches the QHA.
    if n < 1:
        raise ValueError(f"mesh size must be >= 1; got {n}")
    g = (np.arange(n) + 0.5) / n
    g -= np.round(g)
    return np.array([[x, y, z] for x in g for y in g for z in g])


def _phonons(atoms, calc, supercell, deltas, mesh, workdir):
    special = atoms.cell.bandpath(npoints=0).special_points
    names = sorted(special)
    kpts = [special[k] for k in names]
    by_delta = {}
    for d in deltas:
        ph = _phonon_object(atoms, calc, supercell, d, workdir)
        f = _freqs_thz(ph, kpts)
        by_delta[d] = {k: sorted(np.round(f[i], 4).tolist()) for i, k in enumerate(names)}
        if d == deltas[0]:
            fm = _freqs_thz(ph, _mp_mesh(mesh)).ravel()
            primary = {
                "special_points_THz": by_delta[d],
                "mesh": mesh,
                "min_mesh_THz": float(fm.min()),
                "max_mesh_THz": float(fm.max()),
                "dynamically_stable": bool(fm.min() > -0.05),
            }
    if len(deltas) > 1:
        diffs = [
            abs(a - b)
            for k in names
            for a, b in zip(by_delta[deltas[0]][k], by_delta[deltas[-1]][k], strict=True)
        ]
        primary["linearity_max_dTHz"] = float(max(diffs))
        primary["linearity_deltas_A"] = [deltas[0], deltas[-1]]
    return primary


def _qha(atoms, calc, supercell, delta, mesh, strains, temps, workdir):
    from matsim_agents.science.phonons.qha import QHAInput, VolumePoint, quasi_harmonic

    points, problems = [], []
    kq = _mp_mesh(mesh)
    for s in strains:
        a = atoms.copy()
        a.set_cell(atoms.cell.array * (1 + s), scale_atoms=True)
        a.calc = calc
        e0 = a.get_potential_energy()
        ph = _phonon_object(a, calc, supercell, delta, workdir)
        f = _freqs_thz(ph, kq).ravel()
        if f.min() <= 0:
            problems.append(f"strain {s:+.4f}: imaginary/zero modes ({f.min():.3f} THz); dropped")
            continue
        points.append(
            VolumePoint(
                volume_A3=a.get_volume() * len(kq),
                static_energy_eV=e0 * len(kq),
                frequencies_hz=(f * 1e12).tolist(),
            )
        )
    n_atoms = len(atoms) * len(kq)
    try:
        res = quasi_harmonic(QHAInput(n_atoms=n_atoms, volumes=points), temps)
    except ValueError as exc:
        return {
            "points": [],
            "problems": [*problems, f"QHA not possible: {exc}"],
            "strains": strains,
            "mesh": mesh,
        }
    rows = []
    for p in res.points:
        v_atom = p.volume_A3 / n_atoms
        rows.append(
            {
                "T_K": p.temperature_K,
                "V_per_atom_A3": v_atom,
                "B_T_GPa": p.bulk_modulus_GPa,
                "alpha_V_per_K": p.thermal_expansion_per_K,
                "alpha_L_1e-6_per_K": None
                if p.thermal_expansion_per_K is None
                else p.thermal_expansion_per_K / 3 * 1e6,
                "Cp_kB_per_atom": None
                if p.heat_capacity_p_eV_K is None
                else p.heat_capacity_p_eV_K / n_atoms / 8.617333262e-5,
                "extrapolated": p.extrapolated,
            }
        )
    return {
        "points": rows,
        "problems": problems + res.problems,
        "limitations": res.limitations,
        "strains": strains,
        "mesh": mesh,
    }


def _compare(result: dict, ref: dict) -> dict:
    flat = {}
    eq = result.get("equilibrium", {})
    flat.update({k: v for k, v in eq.items() if isinstance(v, float)})
    flat.update({k: v for k, v in result.get("eos", {}).items() if isinstance(v, float)})
    flat.update({k: v for k, v in result.get("elastic", {}).items() if isinstance(v, float)})
    for k, v in result.get("phonons", {}).get("special_points_THz", {}).items():
        flat[f"nu_{k}_max_THz"] = max(v)
        flat[f"nu_{k}_min_THz"] = min(v)
    for row in result.get("qha", {}).get("points", []):
        if row["alpha_L_1e-6_per_K"] is not None:
            flat[f"alpha_L_{row['T_K']:g}K_1e-6_per_K"] = row["alpha_L_1e-6_per_K"]
    out = {}
    for k, r in ref.items():
        if k in flat and r:
            out[k] = {"model": flat[k], "reference": r, "rel_err": (flat[k] - r) / abs(r)}
    return out


@contextmanager
def _evaluation_evidence(args, report, cfg):
    import shutil
    import subprocess

    from matsim_agents.backends.mlip.config import HydraGNNConfig
    from matsim_agents.core.fileio import atomic_write_text
    from matsim_agents.core.hashing import sha256_file

    parent = args.out.parent / (args.out.stem + "-evidence")
    parent.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        directory = parent / f"attempt-{index:04d}"
        try:
            directory.mkdir()
            break
        except FileExistsError:
            index += 1
    inputs = [args.mlip_config, *(args.reference or [])]
    provenance = {str(path): sha256_file(path) for path in inputs}
    for number, path in enumerate(inputs):
        shutil.copy2(path, directory / f"input-{number:03d}-{path.name}")
    try:
        model_files = cfg.model_files()
    except ValueError:
        if not isinstance(cfg, HydraGNNConfig) or cfg.checkpoint is not None:
            raise
        from inference_random_structures import find_checkpoint

        checkpoint = find_checkpoint(str(cfg.logdir), None)
        model_files = cfg.model_copy(update={"checkpoint": str(checkpoint)}).model_files()
    model_hashes = {str(path): sha256_file(path) for path in model_files}
    revision = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    worktree = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    report["evidence_manifest"] = str(directory / "manifest.json")
    status, error = "completed", None
    try:
        yield directory
    except BaseException as exc:
        status, error = "failed", repr(exc)
        raise
    finally:
        atomic_write_text(
            directory / "partial-report.json", json.dumps(report, indent=2, default=str) + "\n"
        )
        files = {
            str(path.relative_to(directory)): sha256_file(path)
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema": "matsim-physics-evidence/1",
            "status": status,
            "error": error,
            "input_sha256": provenance,
            "files": files,
            "engine_commit": revision.stdout.strip() or None,
            "engine_dirty": bool(worktree.stdout.strip()) if worktree.returncode == 0 else None,
            "model_artifact_sha256": model_hashes,
            "units": {"energy": "eV", "positions": "angstrom", "stress": "GPa"},
        }
        atomic_write_text(directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")


def _recording_calculator(calc, workdir, model_identifier=None):
    from copy import deepcopy

    from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes

    from matsim_agents.core.fileio import append_line

    class MagneticEvidenceCalculator(Calculator):
        implemented_properties = list(calc.implemented_properties)

        def __init__(self):
            super().__init__()
            self.evaluation_count = 0
            self.magnetic_prediction = None

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {}
            for name in properties:
                calc.get_property(name, atoms)
            self.results = deepcopy(calc.results)
            prediction = {
                "units": "muB",
                "label_source": "mlip_prediction",
                "model_identifier": model_identifier,
                "atom_indices": list(range(len(atoms))),
                "symbols": atoms.get_chemical_symbols(),
                "status": "unavailable",
                "convention": None,
                "values": None,
            }
            if "magmoms" in self.implemented_properties:
                try:
                    moments = calc.get_property("magmoms", atoms)
                except PropertyNotImplementedError:
                    moments = None
                values = np.asarray(moments, dtype=float)
                if moments is None:
                    prediction["reason"] = "calculator returned no per-atom magmoms"
                elif values.shape in {(len(atoms),), (len(atoms), 3)} and np.isfinite(values).all():
                    prediction.update(
                        status="available",
                        convention="signed_collinear" if values.ndim == 1 else "cartesian_vector",
                        values=values.tolist(),
                    )
                else:
                    prediction.update(
                        status="invalid", reason="nonfinite values or wrong per-atom shape"
                    )
            else:
                prediction["reason"] = "calculator does not implement per-atom magmoms"
            if prediction["status"] == "available":
                self.results["magmoms"] = values.copy()
            else:
                self.results.pop("magmoms", None)
            self.magnetic_prediction = prediction
            append_line(
                Path(workdir) / "magnetic-predictions.jsonl",
                json.dumps(
                    {
                        "schema": "matsim-diagnostic-moments/1",
                        "evaluation_index": self.evaluation_count,
                        "positions_A": atoms.positions.tolist(),
                        "cell_A": atoms.cell.array.tolist(),
                        "pbc": atoms.pbc.tolist(),
                        "requested_properties": list(properties),
                        "initial_magmoms_muB": atoms.get_initial_magnetic_moments().tolist(),
                        "predicted_magnetic_moments": prediction,
                    },
                    allow_nan=False,
                ),
            )
            self.evaluation_count += 1

    return MagneticEvidenceCalculator()


def evaluate(calc, spec: str, args, workdir, model_identifier=None) -> dict:
    from ase.io import write

    from matsim_agents.core.fileio import atomic_write_text

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    calc = _recording_calculator(calc, workdir, model_identifier)
    symbol, lattice = spec.split(":")[:2]
    atoms, ok = _relax_cell(_crystal(spec), calc, args.fmax, args.relax_steps)
    stress = atoms.get_stress() * GPA_PER_EV_A3
    result = {
        "spec": spec,
        "magnetic": _magnetic_summary(spec),
        "cell_sites": len(atoms),
        "equilibrium": {
            **_lattice_summary(atoms, lattice),
            "relax_converged": ok,
            "residual_stress_GPa": stress.tolist(),
            "predicted_magnetic_moments": calc.magnetic_prediction,
        },
        "magnetic_prediction_evidence": {
            "path": str(workdir / "magnetic-predictions.jsonl"),
            "units": "muB",
            "scope": (
                "Every calculator evaluation, including relaxation and phonon/QHA displacements"
            ),
        },
    }
    write(workdir / "relaxed.extxyz", atoms)
    atomic_write_text(workdir / "properties.json", json.dumps(result, indent=2) + "\n")
    result["eos"] = _eos(atoms, calc, args.eos_strains, workdir)
    atomic_write_text(workdir / "properties.json", json.dumps(result, indent=2) + "\n")
    try:
        result["elastic"] = _elastic(atoms, calc, relax_ions=len(atoms) > 1, workdir=workdir)
    except Exception as exc:  # recorded, the other properties still run
        result["elastic"] = {"error": repr(exc)}
    atomic_write_text(workdir / "properties.json", json.dumps(result, indent=2) + "\n")
    reps = args.hcp_supercell if lattice == "hcp" else args.supercell
    result["phonons"] = _phonons(atoms, calc, reps, args.deltas, args.mesh, workdir)
    atomic_write_text(workdir / "properties.json", json.dumps(result, indent=2) + "\n")
    if args.qha:
        result["qha"] = _qha(
            atoms,
            calc,
            reps,
            args.deltas[0],
            args.qha_mesh,
            args.qha_strains,
            args.qha_temperatures,
            workdir,
        )
    atomic_write_text(workdir / "properties.json", json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None) -> int:
    import yaml

    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.backends.mlip.gate import report_model_sha256

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mlip-config", required=True, type=Path)
    ap.add_argument("--crystal", action="append", required=True)
    ap.add_argument("--reference", type=Path, action="append", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fmax", type=float, default=1e-4)
    ap.add_argument("--relax-steps", type=int, default=300)
    ap.add_argument(
        "--eos-strains",
        type=float,
        nargs="+",
        default=[-0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03],
    )
    ap.add_argument("--supercell", type=int, nargs=3, default=[5, 5, 5])
    ap.add_argument("--hcp-supercell", type=int, nargs=3, default=[4, 4, 3])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.01, 0.03])
    ap.add_argument("--mesh", type=int, default=16)
    ap.add_argument("--no-qha", dest="qha", action="store_false")
    ap.add_argument("--qha-mesh", type=int, default=12)
    ap.add_argument(
        "--qha-strains",
        type=float,
        nargs="+",
        default=[-0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02],
    )
    ap.add_argument(
        "--qha-temperatures",
        type=float,
        nargs="+",
        default=[10, 50, 100, 200, 300, 500, 700, 1000, 1300, 1600, 2000],
    )
    args = ap.parse_args(argv)

    cfg = load_mlip_config(args.mlip_config)
    model_sha256 = report_model_sha256(cfg)
    calc = make_mlip_calculator(cfg)
    if "stress" not in getattr(calc, "implemented_properties", ()):
        raise SystemExit("the MLIP does not implement stress")
    symbols = [spec.split(":")[0] for spec in args.crystal]
    if len(set(symbols)) != len(symbols):
        raise SystemExit(f"one --crystal per element; got {symbols}")
    for spec in args.crystal:
        _crystal(spec)  # refuse a malformed spec before any model evaluation
    references = {str(p): yaml.safe_load(p.read_text()) or {} for p in args.reference or []}
    report = {
        "mlip_config": str(args.mlip_config),
        "model_sha256": model_sha256,
        "settings": vars(args)
        | {
            "mlip_config": str(args.mlip_config),
            "out": str(args.out),
            "reference": [str(p) for p in args.reference] if args.reference else None,
        },
        "crystals": {},
    }
    with _evaluation_evidence(args, report, cfg) as workdir:
        for index, spec in enumerate(args.crystal):
            symbol = spec.split(":")[0]
            res = evaluate(
                calc, spec, args, workdir / f"crystal-{index:03d}-{symbol}", cfg.model_identifier()
            )
            for i, (path, refs) in enumerate(references.items()):
                if symbol not in refs:
                    continue
                cmp = _compare(res, refs[symbol] or {})
                res.setdefault("vs_references", {})[path] = cmp
                if i == 0:
                    res["vs_reference"] = cmp
            report["crystals"][symbol] = res
            print(
                json.dumps(
                    {
                        symbol: {k: res[k] for k in ("equilibrium",)}
                        | {
                            "B_EOS_GPa": res["eos"]["B_EOS_GPa"],
                            "elastic": {
                                k: res["elastic"].get(k)
                                for k in ("C11_GPa", "C12_GPa", "C44_GPa", "B_Voigt_GPa")
                            },
                            "phonons": res["phonons"],
                        }
                    },
                    default=str,
                ),
                flush=True,
            )
    from matsim_agents.core.fileio import atomic_write_text

    atomic_write_text(args.out, json.dumps(report, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
