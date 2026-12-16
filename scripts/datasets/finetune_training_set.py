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
"""Turn collected fine-tuning rounds into the inputs of a formation-energy HydraGNN fine-tune.

    finetune_training_set.py build \\
        --round round-0/labelled.extxyz round-0/manifest.json [--round ... ...] \\
        [--validation-sets 0-F 0-G] [--moment-head] --out training/ft1

``labelled.extxyz`` is the output of ``near_equilibrium_qe.py collect`` on the round's
``structures.extxyz``. ``manifest.json`` is the round manifest of ``finetune_round0.py build``.
The rounds are defined in ``docs/hydragnn-finetune-dataset-protocol.md``.

Writes into ``--out`` (which must not exist):
- ``train.extxyz``, plus ``validation.extxyz`` when ``--validation-sets`` is given. Each has a
  ``.manifest.json`` sidecar (``data.governance.write_dataset_manifest``): DFT backend ``qe``,
  native total-energy labels, the hash, and the method signature.
- ``references/manifest.json``: the elemental reference manifest
  (``core.energy_references.load_elemental_reference_manifest``), with one ``<El>.extxyz``
  geometry per element and ``references/audit.json`` listing every candidate.
- ``physics-reference.yaml`` and ``eval-crystals.txt``: each element's reference state as
  QE values at the campaign settings (``a_A``, ``c_over_a``, ``B_EOS_GPa`` of the EOS fit) and as
  a ``mlip_physics_eval.py --crystal`` spec in the same magnetic state (e.g. ``afm=M``, with
  ``M`` the mean DFT |moment|). The fine-tuned model is then checked against its own labels.
- ``summary.json``: the counts per set and split, and the rejected and duplicate labels.

Frames:
- A frame is used only if the round manifest lists it with ``training: true``.
- Every frame must carry the same ``qe_settings_sha256``, written by ``collect``, or the same
  ``qe_physics_sha256`` (also written by the AL loop; ``--qe-config`` supplies it for older rounds, so labels
  differing only in the SCF path, i.e. mixing or the iteration cap, are one method). That
  fingerprint is the method signature of the data and of the references, so one
  ``finetune_hydragnn_newhead --energy-labels formation`` run cannot mix QE protocols.
  Rounds whose configs differ only in the UPFs listed for elements a frame lacks (e.g. one adds
  Ti) are one method when each fingerprint has its ``--qe-config``: every element must then use
  the same UPF wherever it appears.
- Frames with a k-point correction are refused: the protocol labels are used as computed.
- Exact duplicate labels are dropped (``data.governance.label_identity``). For example, an AFM
  start that converged to zero moments duplicates the NM label of the same geometry. With
  ``--moment-head`` (a ``finetune_hydragnn_newhead --magnetic-moment-head`` dataset) the
  starting directions are part of the key: there the start is a model input, and the collapsed
  frame is the zero-size target of that input.
- A training label that duplicates a validation label is dropped from training (counted in the
  training summary's ``duplicate``).

References: for each element the candidates are its pure-element frames whose variant is
``eq`` or ``eos-*``, grouped by structure (e.g. ``Hf-bcc``, ``Hf-hcp``) and magnetic state.
- A group with at least ``--min-eos-points`` volumes is fitted with a Birch–Murnaghan EOS, and
  its energy is the fitted minimum.
- A group with fewer volumes, or whose fitted minimum lies outside the sampled volumes, uses its
  lowest frame.
- The reference is the group of lowest energy per atom: the element's ground state at these
  settings (protocol: Cr BCC AFM, Hf HCP, the others BCC NM).
- Its geometry is the group's ``eq`` frame, scaled isotropically to the fitted volume. It carries
  the DFT moments of that frame for the record.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

DEFAULT_MIN_EOS_POINTS = 5
EOS_VARIANTS = ("eq", "eos-")


def _manifest_frames(path: Path) -> dict[str, dict]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    frames = manifest.get("frames")
    if not isinstance(frames, dict) or not frames:
        raise ValueError(f"{path} has no frames record")
    return frames


def load_rounds(rounds) -> list:
    """The labelled frames of every ``(labelled, manifest)`` pair that are training data.

    Each frame gains its manifest record under ``info['round_record']`` (not written out).
    """
    from ase.io import read

    out = []
    for labelled, manifest in rounds:
        records = _manifest_frames(Path(manifest))
        for a in read(labelled, index=":", format="extxyz"):
            fid = a.info.get("frame_id")
            rec = records.get(fid)
            if rec is None:
                raise ValueError(f"{labelled}: frame {fid!r} is not in {manifest}")
            if not rec.get("training", False):
                continue
            if "kpoint_correction_eV" in a.info:
                raise ValueError(f"{fid} carries a k-point correction; the protocol uses none")
            a.info["round_record"] = rec
            out.append(a)
    if not out:
        raise ValueError("no labelled training frames")
    return out


def method_signature(frames, qe_configs=()) -> str:
    """The single QE method fingerprint shared by all frames.

    Frames carrying ``qe_physics_sha256`` (collect, the AL loop) are compared on it; frames with
    only the older ``qe_settings_sha256`` get their physics fingerprint from the ``qe_configs``
    they were labelled with. Settings that differ only in the SCF path (mixing, iteration cap) are
    one method, and so are configs that differ only in the UPFs of elements a frame lacks (see
    ``_per_element_signature``); any other difference is refused.
    """
    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.backends.dft.qe_fingerprint import (
        legacy_label_fingerprints,
        qe_physics_components,
        qe_physics_fingerprint,
        qe_settings_fingerprint,
    )
    from matsim_agents.core.yamlio import load_yaml_mapping

    if not qe_configs and not any(a.info.get("qe_physics_sha256") for a in frames):
        return _single_settings_signature(frames)
    bridge, components = {}, {}
    legacy = {}
    for path in qe_configs:
        cfg = QEBackendConfig(**load_yaml_mapping(path))
        bridge[qe_settings_fingerprint(cfg)] = qe_physics_fingerprint(cfg)
        components[qe_physics_fingerprint(cfg)] = qe_physics_components(cfg)
        legacy.update(legacy_label_fingerprints(cfg))
    bridge.update(legacy)
    physics, unresolved = defaultdict(set), []
    for a in frames:
        sha = a.info.get("qe_physics_sha256") or bridge.get(a.info.get("qe_settings_sha256"))
        sha = legacy.get(sha, sha)
        if sha:
            physics[sha].update(a.get_chemical_symbols())
        else:
            unresolved.append(a.info.get("frame_id"))
    if unresolved:
        raise ValueError(
            f"{len(unresolved)} frames have no qe_physics_sha256 and their qe_settings_sha256 is in no "
            f"--qe-config, e.g. {unresolved[:3]}"
        )
    if len(physics) == 1:
        return next(iter(physics))
    return _per_element_signature(physics, components)


def _per_element_signature(physics: dict[str, set[str]], components: dict) -> str:
    """One signature for rounds whose QE configs differ only in UPFs of elements they lack.

    Each fingerprint needs a ``--qe-config`` with an explicit ``pseudopotentials`` mapping. The
    settings and files other than the UPFs must agree, and every element must use one UPF in all
    rounds whose frames contain it.
    """
    from matsim_agents.core.hashing import sha256_json

    refused = f"frames use {len(physics)} QE physics fingerprints: {sorted(physics)}"
    if any(components.get(sha) is None for sha in physics):
        raise ValueError(
            f"{refused}; give each its --qe-config, with a pseudopotentials mapping, to compare "
            "them per element"
        )
    bases = {components[sha][0] for sha in physics}
    if len(bases) != 1:
        raise ValueError(f"{refused}; they differ in more than the UPFs")
    upfs: dict[str, set[str]] = defaultdict(set)
    for sha, elements in physics.items():
        for element in elements:
            if element not in components[sha][1]:
                raise ValueError(f"{refused}; {sha} has no UPF for {element}")
            upfs[element].add(components[sha][1][element])
    clash = sorted(e for e, shas in upfs.items() if len(shas) > 1)
    if clash:
        raise ValueError(f"{refused}; {clash} use different UPFs across rounds")
    return sha256_json(
        {"base": bases.pop(), "upf_sha256": {e: shas.pop() for e, shas in sorted(upfs.items())}}
    )


def _single_settings_signature(frames) -> str:
    shas = {a.info.get("qe_settings_sha256") for a in frames}
    if None in shas or "" in shas:
        missing = [a.info.get("frame_id") for a in frames if not a.info.get("qe_settings_sha256")]
        raise ValueError(
            f"{len(missing)} frames have no qe_settings_sha256 (collect them again), "
            f"e.g. {missing[:3]}"
        )
    if len(shas) != 1:
        raise ValueError(f"frames use {len(shas)} QE settings fingerprints: {sorted(shas)}")
    return shas.pop()


def _is_eos_variant(variant: str) -> bool:
    return variant == "eq" or variant.startswith(EOS_VARIANTS[1])


def reference_candidates(frames) -> dict[str, dict[tuple[str, str], list]]:
    """Pure-element ``eq``/``eos-*`` frames, as ``{element: {(structure, mag): [frames]}}``."""
    out: dict[str, dict[tuple[str, str], list]] = defaultdict(lambda: defaultdict(list))
    for a in frames:
        rec = a.info["round_record"]
        species = set(a.get_chemical_symbols())
        if len(species) != 1 or not _is_eos_variant(str(rec.get("variant", ""))):
            continue
        out[species.pop()][(str(rec["structure"]), str(rec["mag"]))].append(a)
    return out


def fit_group(frames, min_points: int) -> dict:
    """Energy per atom of one structure and magnetic state: EOS minimum, else lowest frame."""
    from ase import units
    from ase.eos import EquationOfState

    n = len(frames[0])
    vols = np.array([a.get_volume() / len(a) for a in frames])
    eners = np.array([a.get_potential_energy() / len(a) for a in frames])
    lowest = int(np.argmin(eners))
    record = {
        "frames": [a.info["frame_id"] for a in frames],
        "n_points": len(frames),
        "lowest_frame": frames[lowest].info["frame_id"],
        "lowest_energy_eV_per_atom": float(eners[lowest]),
        "n_atoms": n,
    }
    if len(set(np.round(vols, 6))) >= min_points:
        try:
            v0, e0, b = EquationOfState(vols, eners, eos="birchmurnaghan").fit()
        except (RuntimeError, ValueError) as exc:
            record["eos_error"] = str(exc)
        else:
            inside = bool(vols.min() <= v0 <= vols.max())
            record["eos"] = {
                "V0_A3_per_atom": float(v0),
                "E0_eV_per_atom": float(e0),
                "B_GPa": float(b / units.GPa),
                "inside_sampled_range": inside,
            }
            if inside:
                record["energy_eV_per_atom"] = float(e0)
                record["volume_A3_per_atom"] = float(v0)
                record["source"] = "eos-fit"
                return record
    record["energy_eV_per_atom"] = float(eners[lowest])
    record["volume_A3_per_atom"] = float(vols[lowest])
    record["source"] = "lowest-frame"
    return record


def _reference_geometry(group: list, volume_per_atom: float):
    """The group's ``eq`` frame (else its lowest frame) scaled to ``volume_per_atom``."""
    from ase import Atoms

    eq = [a for a in group if a.info["round_record"].get("variant") == "eq"]
    base = eq[0] if eq else min(group, key=lambda a: a.get_potential_energy() / len(a))
    scale = (volume_per_atom * len(base) / base.get_volume()) ** (1.0 / 3.0)
    atoms = Atoms(
        symbols=base.get_chemical_symbols(),
        cell=np.asarray(base.cell) * scale,
        scaled_positions=base.get_scaled_positions(wrap=False),
        pbc=True,
    )
    results = getattr(base.calc, "results", {}) or {}
    if "magmoms" in results:  # the DFT state, recorded as the start moments of the geometry
        atoms.set_initial_magnetic_moments(np.asarray(results["magmoms"], dtype=float))
    atoms.info["reference_of"] = base.info["frame_id"]
    return atoms


def physics_state(group: list, fit: dict, mag: str) -> tuple[str | None, dict]:
    """The ``--crystal`` spec and the QE reference values of one selected group.

    ``a_A`` is the lattice constant of the selected volume per atom (the geometry of
    :func:`_reference_geometry`, which may come from a strained ``eos-*`` frame); hcp keeps the
    manifest's c/a. A lattice other than bcc/fcc/hcp gives no spec. An FM or AFM group whose
    moments converged to zero (``LABEL_MOMENT_DECIMALS``) is evaluated as nm (no field).
    """
    from matsim_agents.data.governance import LABEL_MOMENT_DECIMALS

    eq = [a for a in group if a.info["round_record"].get("variant") == "eq"]
    base = eq[0] if eq else min(group, key=lambda a: a.get_potential_energy() / len(a))
    rec = base.info["round_record"]
    lattice, symbol = rec.get("lattice"), base.get_chemical_symbols()[0]
    if lattice not in ("bcc", "fcc", "hcp") or "a_A" not in rec:
        return None, {}
    volume = float(fit["volume_A3_per_atom"])
    if lattice == "hcp":
        covera = float(rec["c_A"]) / float(rec["a_A"])
        a = np.cbrt(4.0 * volume / (np.sqrt(3.0) * covera))  # 2 atoms in (sqrt(3)/2) a^2 c
    else:
        a = np.cbrt({"bcc": 2.0, "fcc": 4.0}[lattice] * volume)  # atoms per cubic cell
    ref = {"a_A": round(float(a), 5)}
    fields = [symbol, lattice, f"{ref['a_A']:.5f}"]
    if lattice == "hcp":
        ref["c_over_a"] = round(covera, 5)
        fields.append(f"{ref['c_over_a']:.5f}")
    eos = fit.get("eos")
    if fit["source"] == "eos-fit" and eos:
        ref["B_EOS_GPa"] = round(float(eos["B_GPa"]), 2)
    moments = np.abs(np.asarray(getattr(base.calc, "results", {}).get("magmoms", [0.0])))
    if mag in ("fm", "afm") and np.round(moments, LABEL_MOMENT_DECIMALS).any():
        fields.append(f"{mag}={float(moments.mean()):.6g}")
    elif mag not in ("nm", "fm", "afm"):
        return None, ref
    return ":".join(fields), ref


def write_references(frames, out_dir: Path, signature: str, min_points: int) -> dict:
    """Write ``references/``: one geometry per element, the manifest and the audit."""
    from ase.io import write

    from matsim_agents.core.fileio import atomic_write_text
    from matsim_agents.core.hashing import sha256_file

    elements = sorted({s for a in frames for s in a.get_chemical_symbols()})
    candidates = reference_candidates(frames)
    missing = [e for e in elements if e not in candidates]
    if missing:
        raise ValueError(f"no eq/eos pure-element frames for {missing}")
    out_dir.mkdir(parents=True)
    references, audit, physics, specs = {}, {}, {}, []
    for element in elements:
        fits = {
            f"{structure}/{mag}": fit_group(group, min_points)
            for (structure, mag), group in sorted(candidates[element].items())
        }
        key = min(fits, key=lambda k: (fits[k]["energy_eV_per_atom"], k))
        structure, mag = key.split("/")
        geometry = _reference_geometry(
            candidates[element][(structure, mag)], fits[key]["volume_A3_per_atom"]
        )
        path = out_dir / f"{element}.extxyz"
        write(path, geometry, format="extxyz")
        references[element] = {
            "structure_path": path.name,
            "structure_sha256": sha256_file(path),
            "energy_eV": fits[key]["energy_eV_per_atom"] * len(geometry),
            "structure": structure,
            "magnetic_state": mag,
            "source": fits[key]["source"],
        }
        audit[element] = {"selected": key, "candidates": fits}
        spec, physics[element] = physics_state(
            candidates[element][(structure, mag)], fits[key], mag
        )
        if spec:
            specs.append(spec)
    manifest = {"backend": "qe", "method_signature": signature, "references": references}
    atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=1) + "\n")
    atomic_write_text(out_dir / "audit.json", json.dumps(audit, indent=1) + "\n")
    header = (
        f"# QE values of each element's reference state (method signature {signature}),\n"
        "# from scripts/datasets/finetune_training_set.py; see references/audit.json.\n"
    )
    atomic_write_text(
        out_dir.parent / "physics-reference.yaml",
        header + yaml.safe_dump(physics, sort_keys=True),
    )
    atomic_write_text(out_dir.parent / "eval-crystals.txt", "\n".join(specs) + "\n")
    return manifest


def _validated(frames, expected_numbers, existing=(), start_pattern=False):
    from matsim_agents.data.governance import validate_labelled_frames

    wrapped = [
        SimpleNamespace(
            atoms=a,
            energy_eV=a.get_potential_energy(),
            forces_eV_per_A=a.get_forces(apply_constraint=False),
        )
        for a in frames
    ]
    accepted, summary = validate_labelled_frames(
        wrapped,
        existing_frames=existing,
        expected_atomic_numbers=expected_numbers,
        start_pattern=start_pattern,
    )
    return [w.atoms for w in accepted], summary


def write_split(
    frames,
    path: Path,
    signature: str,
    role: str,
    expected_numbers,
    existing=(),
    start_pattern=False,
):
    """Write one split and its dataset sidecar; returns the validation summary.

    Labels duplicating one of ``existing`` (an already written split) are dropped.
    """
    from ase.io import write

    from matsim_agents.core.energy_conventions import native_total_energy
    from matsim_agents.data.governance import write_dataset_manifest

    accepted, summary = _validated(frames, expected_numbers, existing, start_pattern)
    for a in accepted:
        a.info.pop("round_record", None)
    write(path, accepted, format="extxyz")
    write_dataset_manifest(
        path,
        dft_backend="qe",
        energy_reference=native_total_energy("qe"),
        validation=summary,
        method_signature=signature,
        split_role=role,
    )
    return accepted, summary


def build(args) -> int:
    from matsim_agents.core.fileio import atomic_write_text

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new directory")
    frames = load_rounds([(Path(lab), Path(man)) for lab, man in args.round])
    signature = method_signature(frames, args.qe_config or ())
    held_out = set(args.validation_sets or ())
    unknown = held_out - {a.info["round_record"].get("set") for a in frames}
    if unknown:
        raise SystemExit(f"--validation-sets {sorted(unknown)} match no labelled frame")
    expected = {int(z) for a in frames for z in a.numbers}
    out.mkdir(parents=True)
    refs = write_references(frames, out / "references", signature, args.min_eos_points)
    train = [a for a in frames if a.info["round_record"].get("set") not in held_out]
    valid = [a for a in frames if a.info["round_record"].get("set") in held_out]
    sets = {
        "train": Counter(a.info["round_record"].get("set") for a in train),
        "validation": Counter(a.info["round_record"].get("set") for a in valid),
    }
    summary = {
        "method_signature": signature,
        "moment_head": bool(args.moment_head),
        "sets": sets,
        "references": {},
    }
    for element, spec in refs["references"].items():
        summary["references"][element] = {
            k: spec[k] for k in ("structure", "magnetic_state", "source", "energy_eV")
        }
    # Validation first: a training label equal to a validation label is dropped from training,
    # so no label selects the epoch it was trained on.
    written = []
    for name, split, role in (
        ("validation", valid, "validation"),
        ("train", train, "training_pool"),
    ):
        if not split:
            continue
        accepted, check = write_split(
            split, out / f"{name}.extxyz", signature, role, expected, written, args.moment_head
        )
        written = written + accepted
        summary[name] = {"frames": len(accepted), **check.model_dump(mode="json")}
    atomic_write_text(out / "summary.json", json.dumps(summary, indent=1, default=dict) + "\n")
    print(json.dumps(summary, indent=1, default=dict))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write train/validation sets and elemental references")
    b.add_argument(
        "--round",
        nargs=2,
        action="append",
        required=True,
        metavar=("LABELLED", "MANIFEST"),
        help="collected labelled.extxyz and the round's manifest.json (repeatable)",
    )
    b.add_argument("--validation-sets", nargs="+", default=None, help="sets held out, e.g. 0-F 0-G")
    b.add_argument("--min-eos-points", type=int, default=DEFAULT_MIN_EOS_POINTS)
    b.add_argument(
        "--moment-head",
        action="store_true",
        help="a moment-size-head dataset: the starting directions are part of the duplicate key",
    )
    b.add_argument(
        "--qe-config",
        action="append",
        default=None,
        help="YAML of a dft.qe block that labelled a round without qe_physics_sha256 (repeatable); "
        "its physics fingerprint stands for that round's qe_settings_sha256",
    )
    b.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"build": build}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
