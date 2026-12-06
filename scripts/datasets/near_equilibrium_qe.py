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

"""Near-equilibrium DFT dataset for elastic, phonon and QHA fitting of an MLIP.

The OMat24 frames of the refractory metals sample expanded and hot structures but hardly
any compressed or near-equilibrium cells and carry no stress. This builds the cells that
pin down the curvature of the energy surface and labels them with Quantum ESPRESSO
(energy, forces and stress) through the engine's ``QEBackend``:

* ``eos``      -- the conventional cell at linear strains (volume from about -12% to +12%);
* ``elastic``  -- each of the six Voigt strains at +-0.5% and +-1% at V0, plus the
  normal and shear strain at +-1% at -2%/+2% volume (pressure dependence of C_ij);
* ``rattle``   -- supercells with Gaussian displacements (phonon force constants) at
  three volumes, some with a small random cell strain;
* ``anchor``   -- frames taken from the training subset and recomputed with QE, to fit
  the per-element offset between the QE and the training-set (VASP) energies.

Subcommands::

    near_equilibrium_qe.py build   --element W --lattice bcc --a 3.18 --out DIR \
                                   [--anchors trainset.extxyz] [--rattle-kspacing 0.22]
    near_equilibrium_qe.py label   --structures DIR/structures.extxyz --qe-config qe.yaml \
                                   --workdir DIR/runs --slots 6 --ranks 16 [--gpu]
    near_equilibrium_qe.py collect --structures DIR/structures.extxyz --workdir DIR/runs \
                                   --out DIR/labelled.extxyz
    near_equilibrium_qe.py offsets --labelled W/labelled.extxyz Ta/labelled.extxyz \
                                   --out offsets.json

``label`` runs inside a Slurm allocation. Each slot is one ``pw.x`` step through the
``pw_wrapper`` of the QE config (``--gpu``: one GPU per slot). It is resumable: a frame
is skipped only when its ``result.json`` is converged, has energy, forces and stress, and
records the fingerprints of the same structure (cell, positions, k-mesh) and the same QE
physics settings (everything but the ``pw.x`` binary, wrapper and timeout, so the CPU and
GPU builds share results, plus the contents of ``pw_template``, the pseudopotential manifest
and the UPF files). Any other result is recomputed. ``collect`` attaches a result
only when its structure fingerprint matches and all results share one settings
fingerprint, so a rebuild with another lattice constant or seed cannot reuse stale labels.
``build`` fixes the k-mesh of each frame from one k-spacing (one mesh per strained family;
``--rattle-kspacing`` sets a separate one for the rattled supercells).
"""

from __future__ import annotations

import argparse
import json
import math
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY

VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
EOS_STRAINS = (-0.04, -0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03, 0.04)
ELASTIC_AMPS = (-0.01, -0.005, 0.005, 0.01)
ELASTIC_VOLUME_STRAINS = (-0.02 / 3, 0.02 / 3)  # linear strains giving about -2%/+2% volume
RATTLE_VOLUME_STRAINS = (-0.01, 0.0, 0.01)
RATTLE_SIGMAS = (0.02, 0.05, 0.10)
KREF_FAMILY = "kref"  # unit cells for the k-point correction of the rattled supercells
# Per-atom QE starting_magnetization of a spin-polarized frame (absent or all zero: NM).
START_MAG_ARRAY = STARTING_MOMENTS_ARRAY


def _strained(atoms, eps):
    out = atoms.copy()
    out.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
    return out


def _voigt_strain(k, amp):
    i, j = VOIGT[k]
    e = np.zeros((3, 3))
    if i == j:
        e[i, i] = amp
    else:
        e[i, j] = e[j, i] = amp / 2  # engineering shear amp
    return e


def _tag(atoms, family, **info):
    atoms.info.update({"family": family, **info})
    return atoms


def _anchor_frames(path, element, n, rng):
    """Up to ``n`` small frames of the training subset containing ``element``."""
    from ase.io import read

    frames = [
        f
        for f in read(path, index=":", format="extxyz")
        if element in f.get_chemical_symbols() and len(f) <= 16
    ]
    pure = [f for f in frames if set(f.get_chemical_symbols()) == {element}]
    mixed = [f for f in frames if len(set(f.get_chemical_symbols())) > 1]
    picked = []
    for pool, k in ((pure, n), (mixed, n // 2)):
        if pool:
            idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
            picked += [pool[i] for i in sorted(idx)]
    out = []
    for f in picked:
        a = f.copy()
        a.calc = None
        out.append(
            _tag(
                a,
                "anchor",
                anchor_source_index=int(f.info["source_index"]),
                anchor_source_split=str(f.info["source_split"]),
                anchor_dft_total_energy=float(f.info["dft_total_energy"]),
            )
        )
    return out


def build(args) -> list:
    from ase.build import bulk

    rng = np.random.default_rng(args.seed)
    kw = {"a": args.a, "cubic": args.lattice != "hcp"}
    if args.lattice == "hcp":
        kw = {"a": args.a, "c": args.a * args.c_over_a}
    cell0 = bulk(args.element, args.lattice, **kw)
    frames = []
    for s in EOS_STRAINS:
        frames.append(_tag(_strained(cell0, s * np.eye(3)), "eos", linear_strain=s))
    for k in range(6):
        for amp in ELASTIC_AMPS:
            frames.append(
                _tag(_strained(cell0, _voigt_strain(k, amp)), "elastic", voigt=k, amp=amp, vol=0.0)
            )
    for vs in ELASTIC_VOLUME_STRAINS:
        base = _strained(cell0, vs * np.eye(3))
        for k in (0, 3):
            for amp in (-0.01, 0.01):
                frames.append(
                    _tag(
                        _strained(base, _voigt_strain(k, amp)), "elastic", voigt=k, amp=amp, vol=vs
                    )
                )
    sc = cell0.repeat(tuple(args.supercell))
    rattles = []  # (frame, strain of cell0) for the k-point references
    for vs in RATTLE_VOLUME_STRAINS:
        for sigma in RATTLE_SIGMAS:
            a = _strained(sc, vs * np.eye(3))
            a.positions += rng.normal(scale=sigma, size=a.positions.shape)
            frames.append(_tag(a, "rattle", linear_strain=vs, sigma=sigma, cell_strain=0.0))
            rattles.append((a, vs * np.eye(3)))
    for _ in range(args.n_sheared_rattles):
        e = rng.normal(scale=0.005, size=(3, 3))
        a = _strained(sc, 0.5 * (e + e.T))
        a.positions += rng.normal(scale=0.05, size=a.positions.shape)
        frames.append(_tag(a, "rattle", linear_strain=0.0, sigma=0.05, cell_strain=0.005))
        rattles.append((a, 0.5 * (e + e.T)))
    if args.anchors:
        frames += _anchor_frames(args.anchors, args.element, args.n_anchors, rng)
    # One mesh per family of strained cells (from the unstrained cell), so the k-mesh does
    # not jump along an EOS or strain series; anchors take their own.
    # The rattled supercells may take a coarser spacing (--rattle-kspacing): their SCF and stress
    # dominate the labelling cost, which grows with the number of k-points.
    rattle_spacing = args.rattle_kspacing or args.kspacing
    for f in frames:
        if f.info["family"] == "rattle":
            f.info["kpts"] = " ".join(map(str, kmesh(sc, rattle_spacing)))
        elif f.info["family"] != "anchor":
            f.info["kpts"] = " ".join(map(str, kmesh(cell0, args.kspacing)))
        else:
            f.info["kpts"] = " ".join(map(str, kmesh(f, args.kspacing)))
    if args.rattle_kspacing:
        # Appended last, so the ids (and fingerprints) of the other frames do not change.
        frames += _kpoint_references(cell0, rattles, args, start=len(frames))
    for i, f in enumerate(frames):
        f.info.setdefault("frame_id", f"{args.element}-{f.info['family']}-{i:03d}")
        f.info["element"] = args.element
        f.pbc = True
    return frames


def _kpoint_references(cell0, rattles, args, start):
    """Unit cells that carry the rattled supercells' energy and stress to the dense mesh.

    A supercell of ``n`` cells at the mesh ``m`` samples the Brillouin zone like the unit cell
    at ``n * m``, so for small displacements its k-point error is that of the strained unit
    cell: ``collect`` adds ``N * (e_dense - e_coarse)`` (per-atom energies of the two reference
    cells) to the energy and ``s_dense - s_coarse`` to the stress. Forces are left as they are.
    """
    coarse = tuple(
        m * n
        for m, n in zip(
            kmesh(cell0.repeat(tuple(args.supercell)), args.rattle_kspacing),
            args.supercell,
            strict=True,
        )
    )
    dense = kmesh(cell0, args.kspacing)
    if coarse == dense:
        return []
    refs, by_strain = [], {}
    for frame, eps in rattles:
        key = tuple(np.round(eps, 12).ravel())
        if key not in by_strain:
            pair = []
            for role, mesh in (("coarse", coarse), ("dense", dense)):
                ref = _tag(_strained(cell0, eps), KREF_FAMILY, kref_role=role)
                ref.info["kpts"] = " ".join(map(str, mesh))
                ref.info["frame_id"] = f"{args.element}-{KREF_FAMILY}-{start + len(refs):03d}"
                refs.append(ref)
                pair.append(ref.info["frame_id"])
            by_strain[key] = pair
        frame.info["kref_coarse"], frame.info["kref_dense"] = by_strain[key]
    return refs


def kmesh(atoms, spacing):
    """Monkhorst-Pack divisions with |b_i| / n_i <= ``spacing`` (1/Å, 2π included)."""
    recip = 2 * math.pi * np.linalg.norm(atoms.cell.reciprocal(), axis=1)
    return tuple(max(1, math.ceil(b / spacing - 1e-9)) for b in recip)


# QE settings that do not change the result: the binary (CPU or GPU build), its wrapper, the
# timeout and the checkpoint/restart policy (a resumed SCF reaches the same conv_thr). ``kpts``
# is per frame and part of the structure fingerprint instead.
_NON_PHYSICS_QE_FIELDS = {
    "pw_bin",
    "pw_wrapper",
    "timeout_sec",
    "kpts",
    "checkpoint",
    "fm_collapse",
}


def _frame_kpts(f) -> tuple[int, int, int]:
    # extxyz reads "18 18 18" back as an int array; a hand-written file may keep a string.
    raw = f.info["kpts"]
    return tuple(int(x) for x in (raw.split() if isinstance(raw, str) else raw))


def structure_fingerprint(f) -> str:
    """SHA-256 of what a frame's QE result depends on besides the QE settings."""
    from matsim_agents.core.hashing import sha256_json

    payload = {
        "numbers": [int(z) for z in f.numbers],
        "positions_A": np.round(f.positions, 6).tolist(),
        "cell_A": np.round(f.cell.array, 6).tolist(),
        "pbc": [bool(x) for x in f.pbc],
        "kpts": list(_frame_kpts(f)),
    }
    start = _start_magnetization(f)
    if start is not None:  # only spin-polarized frames carry it, so NM fingerprints are unchanged
        payload["qe_start_mag"] = np.round(start, 6).tolist()
    return sha256_json(payload)


def _start_magnetization(f):
    """Per-atom QE ``starting_magnetization`` of a spin-polarized frame, or None (NM)."""
    if START_MAG_ARRAY not in f.arrays:
        return None
    start = np.asarray(f.arrays[START_MAG_ARRAY], dtype=float)
    return start if np.any(start != 0) else None


def magnetic_config(f):
    """Collinear start of a frame with ``qe_start_mag`` (per-atom fraction in [-1, 1]), or None.

    QE groups atoms of one element with the same start into one atomic type
    (``backends/dft/qe_magnetic.py``), so FM, AFM and random-sign starts all map exactly.
    """
    from matsim_agents.science.magnetism.generators import custom_collinear

    start = _start_magnetization(f)
    if start is None:
        return None
    atoms = f.copy()
    if "atom_id" not in atoms.arrays:
        atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
    ids = [int(i) for i in atoms.arrays["atom_id"]]
    fid = f.info["frame_id"]
    cfg = custom_collinear(atoms, fid, dict(zip(ids, start.tolist(), strict=True)), config_id=fid)
    return atoms, cfg.model_copy(update={"qe_starting_magnetization": tuple(start.tolist())})


def _input_file_hashes(cfg) -> dict[str, str]:
    """Content hashes of the files the QE input is built from.

    ``model_dump`` holds only their paths and names, so an in-place edit of the template or a
    replaced UPF would otherwise leave the fingerprint unchanged. Without an explicit
    ``pseudopotentials`` mapping the backend picks a UPF from ``pseudo_dir``, so all are hashed.
    """
    from matsim_agents.core.hashing import sha256_file

    files: dict[str, Path] = {}
    for key in ("pw_template", "pseudo_manifest"):
        if getattr(cfg, key) is not None:
            files[key] = Path(getattr(cfg, key))
    pdir = Path(cfg.pseudo_dir)
    if cfg.pseudopotentials:
        upfs = sorted(set(cfg.pseudopotentials.values()))
    else:
        upfs = sorted(p.name for p in pdir.iterdir() if p.name.lower().endswith(".upf"))
    for name in upfs:
        files[f"pseudo/{name}"] = pdir / name
    return {k: sha256_file(v) for k, v in files.items()}


def qe_settings_fingerprint(cfg) -> str:
    """SHA-256 of the QE physics settings (see ``_NON_PHYSICS_QE_FIELDS``) and input files."""
    from matsim_agents.core.hashing import sha256_json

    return sha256_json(
        {
            "settings": cfg.model_dump(mode="json", exclude=_NON_PHYSICS_QE_FIELDS),
            "files": _input_file_hashes(cfg),
        }
    )


def _complete(rec) -> bool:
    return bool(rec.get("converged")) and all(
        rec.get(k) is not None for k in ("energy_eV", "forces_eV_per_A", "stress_eV_per_A3")
    )


def _read_result(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def reusable_result(path, structure_sha256: str, qe_settings_sha256: str) -> bool:
    """True when ``path`` holds a complete result of this structure with these settings."""
    rec = _read_result(path)
    return (
        rec is not None
        and _complete(rec)
        and rec.get("structure_sha256") == structure_sha256
        and rec.get("qe_settings_sha256") == qe_settings_sha256
    )


def collapsed_result(path, structure_sha256: str, qe_settings_sha256: str) -> bool:
    """True when ``path`` records a ferromagnetic start of this structure and these settings
    that was stopped because its total moment collapsed (backends/dft/qe_fm_collapse.py).

    Such a frame is final: it is not rerun and gives no label.
    """
    from matsim_agents.backends.dft.qe_fm_collapse import STOP_REASON

    rec = _read_result(path)
    return (
        rec is not None
        and rec.get("stop_reason") == STOP_REASON
        and rec.get("structure_sha256") == structure_sha256
        and rec.get("qe_settings_sha256") == qe_settings_sha256
    )


def _classify_collapsed(path, f, structure_sha256, settings_sha, cfg) -> bool:
    """Mark an unconverged result of a ferromagnetic start as collapsed when its ``pw.out``
    already shows the collapse (runs from before the watch existed); True when it did."""
    from matsim_agents.backends.dft.qe_fm_collapse import (
        STOP_REASON,
        find_collapse,
        is_ferromagnetic_start,
    )
    from matsim_agents.core.fileio import atomic_write_text

    if not cfg.enabled:
        return False
    rec = _read_result(path)
    if (
        rec is None
        or rec.get("converged")
        or rec.get("structure_sha256") != structure_sha256
        or rec.get("qe_settings_sha256") != settings_sha
    ):
        return False
    magnetic = magnetic_config(f)
    if magnetic is None or not is_ferromagnetic_start(magnetic[1]):
        return False
    out = Path(path).parent / "pw.out"
    found = find_collapse(out.read_text(errors="replace"), cfg) if out.is_file() else None
    if found is None:
        return False
    rec["stop_reason"] = STOP_REASON
    note = f"{found.note(cfg)}; classified from the existing pw.out"
    rec["notes"] = f"{note}; {rec['notes']}" if rec.get("notes") else note
    atomic_write_text(Path(path), json.dumps(rec, indent=1) + "\n")
    return True


def _foreign_result(workdir, f, settings_sha) -> bool:
    """True when the frame's run dir holds a result of another structure or QE protocol."""
    rec = _read_result(Path(workdir) / f.info["frame_id"] / "result.json")
    if rec is None:
        return False
    return (
        rec.get("structure_sha256") != structure_fingerprint(f)
        or rec.get("qe_settings_sha256") != settings_sha
    )


def _launch(slot, args):
    from matsim_agents.execution.placement import ProcessLaunch

    # --host: the node the QE steps go to (a multi-node job runs one label process per node)
    host = getattr(args, "host", None) or socket.gethostname().split(".")[0]
    if args.gpu:
        return ProcessLaunch(
            hosts=(host,),
            devices=tuple(
                args.device_offset + slot * args.gpus_per_slot + i
                for i in range(args.gpus_per_slot)
            ),
            ranks_per_node=args.ranks,
            threads_per_rank=args.threads,
            node_devices=args.node_devices,
        )
    return ProcessLaunch(
        hosts=(host,), devices=(), ranks_per_node=args.ranks, threads_per_rank=args.threads
    )


def label(args) -> int:
    from ase.io import read

    from matsim_agents.backends.dft.base import DFTJobSpec
    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.backends.dft.qe import QEBackend
    from matsim_agents.core.fileio import atomic_write_text
    from matsim_agents.core.yamlio import load_yaml_mapping

    base_cfg = QEBackendConfig(**load_yaml_mapping(args.qe_config))
    frames = read(args.structures, index=":", format="extxyz")
    frames = [f for f in frames if args.min_atoms <= len(f) <= args.max_atoms]
    wanted = set(args.frames or [])
    if getattr(args, "frames_file", None):
        wanted |= {ln.strip() for ln in Path(args.frames_file).read_text().splitlines()}
        wanted.discard("")
        if not wanted:
            raise SystemExit(f"{args.frames_file}: no frame ids")
    if wanted:
        unknown = wanted - {f.info["frame_id"] for f in frames}
        if unknown and getattr(args, "frames_file", None):
            raise SystemExit(
                f"{len(unknown)} frame ids not in {args.structures}: {sorted(unknown)[:5]}"
            )
        frames = [f for f in frames if f.info["frame_id"] in wanted]
    if getattr(args, "shard", None):
        # Concurrent jobs on one workdir take disjoint frames: shard i of n runs frames i, i+n, ...
        index, count = (int(x) for x in args.shard.split("/"))
        if not 0 <= index < count:
            raise SystemExit(f"--shard {args.shard}: need 0 <= i < n")
        frames = frames[index::count]
    if args.gpu and args.device_offset + args.slots * args.gpus_per_slot > args.node_devices:
        raise SystemExit(f"{args.slots} slots x {args.gpus_per_slot} GPUs > {args.node_devices}")
    workdir = Path(args.workdir).resolve()
    settings_sha = qe_settings_fingerprint(base_cfg)
    todo, collapsed = [], []
    for f in frames:
        path = workdir / f.info["frame_id"] / "result.json"
        sha = structure_fingerprint(f)
        if reusable_result(path, sha, settings_sha):
            continue
        if collapsed_result(path, sha, settings_sha) or _classify_collapsed(
            path, f, sha, settings_sha, base_cfg.fm_collapse
        ):
            collapsed.append(f.info["frame_id"])
            continue
        todo.append(f)
    if getattr(args, "refuse_stale", False):
        # A run directory belongs to one structure and one QE protocol: a result written for
        # another one is not overwritten (move the run to superseded/ first).
        stale = [f.info["frame_id"] for f in todo if _foreign_result(workdir, f, settings_sha)]
        if stale:
            print(f"[label] refused: {len(stale)} run dirs hold results of another structure "
                  f"or QE protocol: {stale[:10]}")  # fmt: skip
            return 2
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"[label] {len(frames)} frames in range, {len(todo)} to run, {args.slots} slots, "
          f"{len(collapsed)} collapsed FM starts not rerun")  # fmt: skip

    def run(slot_frame):
        slot, f = slot_frame
        fid = f.info["frame_id"]
        kpts = _frame_kpts(f)
        cfg = base_cfg.model_copy(update={"kpts": kpts})
        wd = workdir / fid
        magnetic = magnetic_config(f)
        atoms, mag_cfg = magnetic if magnetic is not None else (f, None)
        res = QEBackend(cfg).run_one(
            DFTJobSpec(
                job_id=fid,
                atoms=atoms,
                work_dir=str(wd),
                launch=_launch(slot, args),
                magnetic_config=mag_cfg,
            )
        )
        rec = {
            "frame_id": fid,
            "structure_sha256": structure_fingerprint(f),
            "qe_settings_sha256": settings_sha,
            "magnetic_state": f.info.get("mag", "nm" if mag_cfg is None else "custom"),
            "magmoms_muB": None
            if res.magmoms_muB is None
            else np.asarray(res.magmoms_muB, dtype=float).tolist(),
            "converged": bool(res.converged),
            "return_code": res.return_code,
            "energy_eV": res.energy_eV,
            "forces_eV_per_A": None
            if res.forces_eV_per_A is None
            else res.forces_eV_per_A.tolist(),
            "stress_eV_per_A3": None
            if res.stress_eV_per_A3 is None
            else np.asarray(res.stress_eV_per_A3).tolist(),
            "kpts": list(kpts),
            "wall_time_sec": res.wall_time_sec,
            "notes": res.notes,
            "stop_reason": res.stop_reason,
        }
        atomic_write_text(wd / "result.json", json.dumps(rec, indent=1) + "\n")
        print(f"[label] {fid} converged={res.converged} t={res.wall_time_sec:.0f}s", flush=True)
        return rec

    # Each slot keeps its device: slot i runs frames i, i+slots, ...
    def worker(slot):
        return [run((slot, f)) for f in todo[slot :: args.slots]]

    with ThreadPoolExecutor(max_workers=args.slots) as pool:
        results = [r for rs in pool.map(worker, range(args.slots)) for r in rs]
    stopped = [r["frame_id"] for r in results if r.get("stop_reason")]
    failed = [r["frame_id"] for r in results if not r["converged"] and not r.get("stop_reason")]
    print(f"[label] done: {len(results) - len(failed) - len(stopped)} converged, "
          f"collapsed FM starts (no label): {stopped}, failed: {failed}")  # fmt: skip
    return 1 if failed else 0


def _voigt(stress):
    stress = np.asarray(stress, dtype=float)
    return np.array([stress[i, j] for i, j in VOIGT]) if stress.shape == (3, 3) else stress


def _kref_terms(f) -> list[tuple[str, str, float]]:
    """``(coarse_id, dense_id, weight)`` of a frame's k-point references.

    ``kref_coarse``/``kref_dense`` name one pair of weight 1 (pure-element frames);
    ``kref_terms`` is ``"coarse:dense:weight ..."``, a composition-weighted sum over elements.
    """
    if "kref_terms" in f.info:
        out = []
        for term in str(f.info["kref_terms"]).split():
            coarse, dense, weight = term.split(":")
            out.append((coarse, dense, float(weight)))
        return out
    return [(f.info["kref_coarse"], f.info["kref_dense"], 1.0)]


def collect(args) -> int:
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write

    frames = read(args.structures, index=":", format="extxyz")
    out, missing, failed, stale, settings = [], [], [], [], set()
    collapsed = []
    records = {}
    for f in frames:
        fid = f.info["frame_id"]
        path = Path(args.workdir) / fid / "result.json"
        if not path.exists():
            missing.append(fid)
            continue
        rec = _read_result(path)
        if (
            rec is not None
            and rec.get("stop_reason")
            and rec.get("structure_sha256") == structure_fingerprint(f)
        ):
            collapsed.append(fid)  # stopped on purpose (qe_fm_collapse): final, no label
            continue
        if rec is None or not _complete(rec):
            failed.append(fid)
            continue
        # A result of another structure (rebuilt with another a, seed or k-spacing) or
        # without both fingerprints cannot be attached to this frame.
        settings_sha = rec.get("qe_settings_sha256")
        if (
            rec.get("structure_sha256") != structure_fingerprint(f)
            or not isinstance(settings_sha, str)
            or not settings_sha
        ):
            stale.append(fid)
            continue
        settings.add(settings_sha)
        records[fid] = rec
    for f in frames:
        fid = f.info["frame_id"]
        if fid not in records or f.info["family"] == KREF_FAMILY:
            continue  # the references serve the correction only: the coarse one is unconverged
        rec = records[fid]
        energy, stress = rec["energy_eV"], _voigt(rec["stress_eV_per_A3"])
        a = f.copy()
        if "kref_coarse" in f.info or "kref_terms" in f.info:
            terms = _kref_terms(f)
            pairs = [(records.get(c), records.get(d), w) for c, d, w in terms]
            if any(c is None or d is None for c, d, _ in pairs):
                failed.append(fid)  # cannot be put on the dense mesh yet
                continue
            de, ds = 0.0, np.zeros(6)
            for c, d, w in pairs:
                nc, nd = len(c["forces_eV_per_A"]), len(d["forces_eV_per_A"])
                de += w * len(f) * (d["energy_eV"] / nd - c["energy_eV"] / nc)
                ds += w * (_voigt(d["stress_eV_per_A3"]) - _voigt(c["stress_eV_per_A3"]))
            energy, stress = energy + de, stress + ds
            a.info["kpoint_correction_eV"] = float(de)
            a.info["kpoint_correction_stress_eV_per_A3"] = " ".join(f"{x:.10g}" for x in ds)
        results = {"energy": energy, "forces": np.asarray(rec["forces_eV_per_A"]), "stress": stress}
        # Site moments label magnetic models (backends/mlip/hydragnn_magnetic.py), which refuse
        # frames without them: a spin-polarized run gives its moments, an NM (nspin 1) run zeros.
        if rec.get("magmoms_muB") is not None:
            results["magmoms"] = np.asarray(rec["magmoms_muB"], dtype=float)
        elif _start_magnetization(f) is None:
            results["magmoms"] = np.zeros(len(a))
        else:
            failed.append(fid)  # spin-polarized run whose site moments were not parsed
            continue
        a.calc = SinglePointCalculator(a, **results)
        a.info["dft_backend"] = "qe"
        # The settings fingerprint becomes the dataset's DFT method signature
        # (scripts/datasets/finetune_training_set.py).
        a.info["qe_settings_sha256"] = rec["qe_settings_sha256"]
        out.append(a)
    if len(settings) > 1:
        error = {"error": "results use different QE settings", "settings": sorted(settings)}
        print(json.dumps(error, indent=1))
        return 1
    write(args.out, out, format="extxyz")
    print(
        json.dumps(
            {
                "written": len(out),
                "missing": missing,
                "failed": failed,
                "stale": stale,
                "collapsed_fm_no_label": collapsed,
            },
            indent=1,
        )
    )
    return 0 if not (failed or stale) else 1


def offsets(args) -> int:
    from ase.io import read

    from matsim_agents.backends.mlip.training.hydragnn_supplement import (
        ANCHOR_FAMILY,
        fit_code_offsets,
    )
    from matsim_agents.core.fileio import atomic_write_text

    anchors = [
        a
        for path in args.labelled
        for a in read(path, index=":", format="extxyz")
        if a.info.get("family") == ANCHOR_FAMILY
    ]
    record = fit_code_offsets(anchors, code=args.code)
    record["labelled"] = [str(Path(p).resolve()) for p in args.labelled]
    text = json.dumps(record, indent=1)
    atomic_write_text(args.out, text + "\n")
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--element", required=True)
    b.add_argument("--lattice", required=True, choices=["bcc", "fcc", "hcp"])
    b.add_argument("--a", type=float, required=True, help="Lattice constant near the DFT minimum")
    b.add_argument("--c-over-a", type=float, default=None)
    b.add_argument("--supercell", type=int, nargs=3, default=[3, 3, 3])
    b.add_argument("--n-sheared-rattles", type=int, default=3)
    b.add_argument("--anchors", default=None, help="Training-subset extxyz to draw anchors from")
    b.add_argument("--n-anchors", type=int, default=6)
    b.add_argument("--kspacing", type=float, default=0.11, help="1/Å, 2π included")
    b.add_argument(
        "--rattle-kspacing", type=float, default=None, help="k-spacing of the rattled supercells"
    )
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", required=True, type=Path)
    lab = sub.add_parser("label")
    lab.add_argument("--structures", required=True)
    lab.add_argument("--qe-config", required=True, help="YAML of a dft.qe block")
    lab.add_argument("--workdir", required=True)
    lab.add_argument("--slots", type=int, default=1)
    lab.add_argument("--ranks", type=int, default=1)
    lab.add_argument("--threads", type=int, default=1)
    lab.add_argument("--gpu", action="store_true")
    lab.add_argument("--node-devices", type=int, default=8)
    lab.add_argument("--host", default=None, help="Node for the QE steps (default: this host)")
    lab.add_argument("--gpus-per-slot", type=int, default=1, help="GPUs per frame (--gpu)")
    lab.add_argument("--device-offset", type=int, default=0, help="First GPU index (--gpu)")
    lab.add_argument("--frames", nargs="+", default=None, help="Only these frame ids")
    lab.add_argument("--min-atoms", type=int, default=1)
    lab.add_argument("--max-atoms", type=int, default=10**6)
    lab.add_argument("--limit", type=int, default=None, help="Run at most this many frames")
    lab.add_argument("--shard", default=None, help="i/n: only frames i, i+n, ... (concurrent jobs)")
    lab.add_argument("--frames-file", default=None, help="File of frame ids, one per line")
    lab.add_argument(
        "--refuse-stale",
        action="store_true",
        help="Stop instead of rerunning a run dir whose result is of another structure/protocol",
    )
    col = sub.add_parser("collect")
    col.add_argument("--structures", required=True)
    col.add_argument("--workdir", required=True)
    col.add_argument("--out", required=True)
    off = sub.add_parser("offsets", help="Fit per-element QE - VASP offsets from anchor frames")
    off.add_argument("--labelled", nargs="+", required=True)
    off.add_argument("--code", default="qe-pslibrary-1.0.0-paw-pbe")
    off.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        if args.lattice == "hcp" and args.c_over_a is None:
            ap.error("--c-over-a is required for hcp")
        from ase.io import write

        frames = build(args)
        args.out.mkdir(parents=True, exist_ok=True)
        write(args.out / "structures.extxyz", frames, format="extxyz")
        counts = {}
        for f in frames:
            counts[f.info["family"]] = counts.get(f.info["family"], 0) + 1
        print(json.dumps({"frames": len(frames), **counts}))
        return 0
    if args.cmd == "label":
        return label(args)
    if args.cmd == "offsets":
        return offsets(args)
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
