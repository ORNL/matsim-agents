#!/usr/bin/env python3
"""Round 0 of the HydraGNN fine-tuning dataset for W-Ta-Cr-V-Hf-Mo (geometric, no MLIP).

Implements section 5 of ``docs/hydragnn-finetune-dataset-protocol.md``: sets 0-A to 0-H as
single-point frames for ``near_equilibrium_qe.py label``, and set 0-I (QE vc-relaxations of the
x = 1/2 binary SQS in their magnetic ground state from 0-D) as the ``relax`` subcommand.

    python scripts/datasets/finetune_round0.py build --round-dir <dataset>/round-0
    python scripts/datasets/finetune_round0.py relax --round-dir <dataset>/round-0 \
        --qe-config qe-gpu.yaml --slots 8 [--host <node>] [--shard i/n]

``build`` writes into ``round-dir``:
- ``structures.extxyz``: every training frame (pilot frames first, then 0a = A-D, then
  0b = E-H), each with ``frame_id``, ``kpts`` "6 6 6" and, for spin-polarized frames, the
  per-atom QE start ``qe_start_mag`` and ``atom_id``;
- ``pilot-checks.extxyz``: the 8x8x8 k-point check frame (not a training frame);
- ``manifest.json``: frame_id -> set, family, formula, ordering, variant, magnetic state,
  counts, lattice constant, strain, rattle, seed, SQS result, structure fingerprint, plus the
  generator commit;
- ``sets/<set>.txt`` and ``pilot.txt``: frame-id lists for ``label --frames-file``;
- ``runs/<frame_id>/structure.extxyz``: written once; a different existing structure is refused.

Rebuilding is deterministic (fixed master seed and per-structure streams): an unchanged
rebuild rewrites identical files, a changed one is refused for frames that already have a run
directory. Frame ids follow ``r<round>-<family>-<formula>-<ordering><n>-<variant>-<mag>``
and are checked for uniqueness across every ``round-*/manifest.json`` next to ``round-dir``.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nq = _load("near_equilibrium_qe")
vs = _load("validation_sets")

ROUND = 0
MASTER_SEED = 20261205
N_SITES = 54  # 3x3x3 conventional BCC
# k-points no coarser than 6x6x6 on the 54-site cell (owner decision 2026-12-05: on a six-element
# SQS 4x4x4 was 16.6 meV/A from 8x8x8 in force, 6x6x6 4.1). The check frame is the 8x8x8 point.
KPTS = (6, 6, 6)
CHECK_KPTS = (8, 8, 8)
ELEMENTS = ("W", "Ta", "Cr", "V", "Hf", "Mo")  # protocol order; also the formula order
FORMULA_ORDER = (*ELEMENTS, "H", "He", "Re", "Os")
MAGNETIC = "Cr"
START_MAG = 0.1  # QE starting_magnetization (valence fraction), as in qe_protocol_check.py
A_BCC = dict(vs.A_PBE)
HCP_A, HCP_C = vs.HF_HCP_A, vs.HF_HCP_C
BINARY_FIRST_COUNTS = (1, 14, 27, 40, 53)
TERNARY_COUNTS = ((18, 18, 18), (28, 13, 13), (13, 28, 13), (13, 13, 28))
RANDOM_BINARY_COUNTS = (14, 27, 40)
FAMILIES = ("el", "bin", "ter", "hea", "def", "neb", "pair", "gas", "tm", "md", "al")
MAGS = ("nm", "fm", "afm", "frs")
NAME_RE = re.compile(
    r"^r(?P<round>[0-2])-(?P<family>[a-z]+)-(?P<formula>(?:[A-Z][a-z]?\d+)+)-"
    r"(?P<ordering>[a-z]+\d*)-(?P<variant>[a-z0-9]+(?:-[a-z0-9]+)*)-(?P<mag>[a-z]+)$"
)
SETS_0A = ("0-A", "0-B", "0-C", "0-D")
SETS_0B = ("0-E", "0-F", "0-G", "0-H")


# ----------------------------------------------------------------------------- names


def signed(x_percent: float) -> str:
    """+1.0 -> 'p010', -2.0 -> 'm020' (tenths of a percent, 3 digits)."""
    tenths = round(x_percent * 10)
    return f"{'p' if tenths >= 0 else 'm'}{abs(tenths):03d}"


def formula(symbols) -> str:
    counts = {s: 0 for s in FORMULA_ORDER}
    for s in symbols:
        if s not in counts:
            raise ValueError(f"element {s} not in the formula order {FORMULA_ORDER}")
        counts[s] += 1
    return "".join(f"{s}{n}" for s, n in counts.items() if n)


def parse_formula(text: str) -> dict[str, int]:
    return {m[1]: int(m[2]) for m in re.finditer(r"([A-Z][a-z]?)(\d+)", text)}


def frame_name(family, symbols, ordering, variant, mag, round_=ROUND) -> str:
    fid = f"r{round_}-{family}-{formula(symbols)}-{ordering}-{variant}-{mag}"
    check_name(fid, symbols)
    return fid


def check_name(fid: str, symbols) -> None:
    m = NAME_RE.match(fid)
    if m is None or not re.fullmatch(r"[A-Za-z0-9-]+", fid):
        raise ValueError(f"frame id {fid!r} does not follow the naming convention")
    if m["family"] not in FAMILIES or m["mag"] not in MAGS:
        raise ValueError(f"frame id {fid!r}: unknown family or magnetic state")
    counts = {s: 0 for s in FORMULA_ORDER}
    for s in symbols:
        counts[s] += 1
    if parse_formula(m["formula"]) != {s: n for s, n in counts.items() if n}:
        raise ValueError(f"frame id {fid!r}: formula does not match the atoms")
    if m["formula"] != formula(symbols):
        raise ValueError(f"frame id {fid!r}: formula not in the order {FORMULA_ORDER}")


# ----------------------------------------------------------------------------- cells


def vegard(counts: dict[str, int]) -> float:
    n = sum(counts.values())
    return sum(A_BCC[el] * k / n for el, k in counts.items())


def bcc_cell(a: float):
    from ase.build import bulk

    atoms = bulk("W", "bcc", a=a, cubic=True).repeat((3, 3, 3))
    atoms.pbc = True
    return atoms


def hcp_cell():
    from ase.build import bulk

    atoms = bulk("Hf", "hcp", a=HCP_A, c=HCP_C).repeat((3, 3, 3))
    atoms.pbc = True
    return atoms


def strained(atoms, eps):
    """Copy with the cell and positions deformed by F = I + eps (eps symmetric, 3x3)."""
    out = atoms.copy()
    out.set_cell(atoms.cell.array @ (np.eye(3) + np.asarray(eps)).T, scale_atoms=True)
    return out


def iso(e):
    return np.eye(3) * e


VOIGT = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "yz": (1, 2), "xz": (0, 2), "xy": (0, 1)}


def voigt(component: str, value: float):
    """Symmetric small strain for one Voigt component; shears are engineering strains."""
    i, j = VOIGT[component]
    eps = np.zeros((3, 3))
    if i == j:
        eps[i, i] = value
    else:
        eps[i, j] = eps[j, i] = value / 2
    return eps


# ----------------------------------------------------------------------------- magnetism


def sublattice_sign(atoms, a):
    """+1 on the BCC corner sublattice, -1 on the body-centre one (the B2 colouring)."""
    from matsim_agents.science.magnetism.generators import bcc_two_sublattices

    tmp = atoms.copy()
    tmp.set_array("atom_id", np.arange(len(tmp), dtype=np.int64))
    labels = bcc_two_sublattices(tmp, a)
    return np.array([1.0 if labels[i] == "A" else -1.0 for i in range(len(tmp))])


def start_moments(ideal, a, mag, rng=None, all_atoms=False):
    """Per-atom QE start for state ``mag``, from the ideal (unstrained, unrattled) cell."""
    sym = np.array(ideal.get_chemical_symbols())
    on = np.ones(len(sym), bool) if all_atoms else sym == MAGNETIC
    start = np.zeros(len(sym))
    if mag == "nm":
        return start
    if mag == "fm":
        start[on] = START_MAG
    elif mag == "afm":
        start[on] = START_MAG * sublattice_sign(ideal, a)[on]
    elif mag == "frs":
        start[on] = START_MAG * rng.choice([-1.0, 1.0], size=int(on.sum()))
    else:
        raise ValueError(mag)
    return start


def mag_states(ideal, a):
    """NM, FM, AFM for Cr cells; NM, FM with one Cr; AFM only if both sublattices hold Cr."""
    sym = np.array(ideal.get_chemical_symbols())
    n_cr = int((sym == MAGNETIC).sum())
    if n_cr == 0:
        return ("nm",)
    if n_cr == 1:
        return ("nm", "fm")
    if a is None:  # HCP: no B2 colouring
        return ("nm", "fm")
    signs = sublattice_sign(ideal, a)[sym == MAGNETIC]
    return ("nm", "fm", "afm") if len(set(signs)) == 2 else ("nm", "fm")


# ----------------------------------------------------------------------------- builder


class Round:
    def __init__(self, seed=MASTER_SEED):
        self.seed = seed
        self.frames = []  # (set, atoms)
        self.meta = {}
        self.structures = {}  # structure key -> (ideal atoms, a, info)

    def rng(self, *key):
        from matsim_agents.core.seeding import numpy_rng

        return numpy_rng(self.seed, "round0", *key)

    def stream_seed(self, *key):
        from matsim_agents.core.seeding import stream_seed

        return stream_seed(self.seed, "round0", *key)

    # --- structures (ideal cells) ---

    def element(self, el, lattice):
        key = f"{el}-{lattice}"
        if key not in self.structures:
            if lattice == "bcc":
                a = A_BCC[el]
                atoms = bcc_cell(a)
                atoms.set_chemical_symbols([el] * len(atoms))
            else:
                a = None
                atoms = hcp_cell()
                atoms.set_chemical_symbols([el] * len(atoms))
            info = {"ordering": lattice, "lattice": lattice, "a_A": a or HCP_A}
            if lattice == "hcp":
                info["c_A"] = HCP_C
            self.structures[key] = (atoms, a, info)
        return key

    def alloy(self, counts: dict[str, int], kind: str, index: int):
        """kind: 'sqs' (alpha = 0 in shells 1-2), 'rnd' (random), 'sub' (single substitution)."""
        counts = {el: counts[el] for el in ELEMENTS if counts.get(el)}
        key = f"{formula(_expand(counts))}-{kind}{index:02d}"
        if key in self.structures:
            return key
        a = vegard(counts)
        atoms = bcc_cell(a)
        info = {"ordering": f"{kind}{index:02d}", "lattice": "bcc", "a_A": round(a, 6)}
        if kind == "sub":
            host = max(counts, key=counts.get)
            solute = min(counts, key=counts.get)
            if counts[solute] != 1:
                raise ValueError("sub ordering needs a single solute atom")
            sym = [host] * len(atoms)
            sym[0] = solute
            atoms.set_chemical_symbols(sym)
        else:
            rng = self.rng(key, "shuffle")
            sym = np.array(_expand(counts))
            atoms.set_chemical_symbols(list(rng.permutation(sym)))
            if kind == "sqs":
                from matsim_agents.science.structures.alloys import (
                    SROTarget,
                    generate_targeted_sro,
                )

                pairs = list(itertools.combinations(counts, 2))
                targets = [SROTarget(shell=s, pair=p, alpha=0.0) for s in (1, 2) for p in pairs]
                seed = self.stream_seed(key, "sqs")
                res = generate_targeted_sro(atoms, a, targets, seed=seed, max_attempts=20_000)
                atoms = res.atoms
                info["sqs"] = {
                    "targets": "alpha=0, shells 1-2, all pairs",
                    "objective": float(res.objective),
                    "initial_objective": float(res.initial_objective),
                    "attempts": int(res.attempts),
                    "converged": bool(res.converged),
                    "seed": int(seed),
                    "alpha": _alphas(res.sro),
                }
            elif kind != "rnd":
                raise ValueError(kind)
        self.structures[key] = (atoms, a, info)
        return key

    # --- frames ---

    def add(
        self,
        set_id,
        family,
        key,
        variant,
        mag,
        *,
        eps=None,
        rattle=None,
        disp=None,
        start=None,
        kpts=KPTS,
        training=True,
        extra=None,
    ):
        ideal, a, info = self.structures[key]
        atoms = ideal.copy()
        if eps is not None:
            atoms = strained(atoms, eps)
        if rattle is not None:
            sigma, idx = rattle
            rng = self.rng(key, variant, "rattle")
            atoms.positions = atoms.positions + rng.normal(0.0, sigma, atoms.positions.shape)
        if disp is not None:
            i, vec = disp
            atoms.positions[i] = atoms.positions[i] + np.asarray(vec)
        fid = frame_name(family, atoms.get_chemical_symbols(), info["ordering"], variant, mag)
        if fid in self.meta:
            raise ValueError(f"duplicate frame id {fid}")
        if start is None:
            start = start_moments(ideal, a, mag, rng=self.rng(key, "frs"))
        atoms.info.clear()
        atoms.info.update(
            {
                "frame_id": fid,
                "family": family,
                "set": set_id,
                "mag": mag,
                "kpts": " ".join(map(str, kpts)),
            }
        )
        atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
        if np.any(start != 0):
            atoms.set_array(nq.START_MAG_ARRAY, np.asarray(start, dtype=float))
        sym = atoms.get_chemical_symbols()
        self.meta[fid] = {
            "set": set_id,
            "training": training,
            "family": family,
            "formula": formula(sym),
            "counts": {el: sym.count(el) for el in FORMULA_ORDER if sym.count(el)},
            "structure": key,
            **info,
            "variant": variant,
            "mag": mag,
            "start_magnetization": None if not np.any(start != 0) else _rle(start),
            "strain": None if eps is None else np.round(np.asarray(eps), 6).tolist(),
            "rattle_sigma_A": None if rattle is None else rattle[0],
            "displacement": None
            if disp is None
            else {"atom": disp[0], "vector_A": [float(x) for x in disp[1]]},
            "kpts": list(kpts),
            "structure_sha256": nq.structure_fingerprint(atoms),
            **(extra or {}),
        }
        self.frames.append((set_id, atoms))
        return fid

    def states(self, key):
        ideal, a, _ = self.structures[key]
        return mag_states(ideal, a)


def _expand(counts):
    return [el for el, n in counts.items() for _ in range(n)]


def _rle(start):
    """Compact record of a per-atom start: {value: count}."""
    vals, n = np.unique(np.round(start, 6), return_counts=True)
    return {f"{v:g}": int(k) for v, k in zip(vals, n, strict=True)}


def _alphas(sro):
    out = {}
    sp = sro.species
    for n, shell in ((1, sro.first_shell), (2, sro.second_shell)):
        alpha = np.asarray(shell.alpha)
        for i, j in itertools.combinations(range(len(sp)), 2):
            out[f"{sp[i]}-{sp[j]}-s{n}"] = round(float(alpha[i, j]), 6)
    return out


# ----------------------------------------------------------------------------- sets


def eos_variant(e_percent, eq_name="eq"):
    return eq_name if abs(e_percent) < 1e-9 else f"eos-{signed(e_percent)}"


def build_sets(r: Round):
    # 0-A elemental references: BCC elements + HCP Hf
    for el, lattice in [*((e, "bcc") for e in ELEMENTS), ("Hf", "hcp")]:
        key = r.element(el, lattice)
        states = ("nm", "fm", "afm") if el == MAGNETIC else ("nm",)
        rattles = [(0.02, 1), (0.02, 2), (0.05, 3), (0.05, 4), (0.10, 5), (0.10, 6)]
        elastic = ["xx", "yz"] + (["zz"] if lattice == "hcp" else [])
        for mag in states:
            for e in (-3, -2, -1, 0, 1, 2, 3):
                r.add("0-A", "el", key, eos_variant(e), mag, eps=iso(e / 100))
            for comp in elastic:
                for s in (1, -1):
                    r.add(
                        "0-A",
                        "el",
                        key,
                        f"strain-{comp}-{signed(s)}",
                        mag,
                        eps=voigt(comp, s / 100),
                    )
            for sigma, k in rattles:
                r.add("0-A", "el", key, f"rat{k:02d}", mag, rattle=(sigma, k))
    # 0-B phonon/QHA references: +-0.01 A on atom 0 at 5 volumes
    for el, lattice in [*((e, "bcc") for e in ELEMENTS), ("Hf", "hcp")]:
        key = r.element(el, lattice)
        mag = "afm" if el == MAGNETIC else "nm"
        dirs = [(0, 1), (0, -1)] + ([(2, 1), (2, -1)] if lattice == "hcp" else [])
        for v, e in enumerate((-2, -1, 0, 1, 2), start=1):
            for n, (axis, s) in enumerate(dirs, start=1):
                vec = np.zeros(3)
                vec[axis] = 0.01 * s
                r.add(
                    "0-B",
                    "el",
                    key,
                    f"disp-v{v}-a{n:02d}",
                    mag,
                    eps=iso(e / 100),
                    disp=(0, vec),
                    extra={"volume_index": v, "linear_strain": e / 100},
                )
    # 0-C FM screen of the non-Cr elements and the Cr-free x = 1/2 binaries (0.1 on all atoms)
    for el in ELEMENTS:
        if el == MAGNETIC:
            continue
        key = r.element(el, "bcc")
        ideal, a, _ = r.structures[key]
        r.add("0-C", "el", key, "eq", "fm", start=start_moments(ideal, a, "fm", all_atoms=True))
    for x, y in itertools.combinations(ELEMENTS, 2):
        if MAGNETIC in (x, y):
            continue
        key = r.alloy({x: 27, y: 27}, "sqs", 1)
        ideal, a, _ = r.structures[key]
        r.add("0-C", "bin", key, "eq", "fm", start=start_moments(ideal, a, "fm", all_atoms=True))
    # 0-D binary SQS (dilute cells: one substitution)
    for x, y in itertools.combinations(ELEMENTS, 2):
        for n1 in BINARY_FIRST_COUNTS:
            counts = {x: n1, y: N_SITES - n1}
            key = r.alloy(counts, "sub" if min(counts.values()) == 1 else "sqs", 1)
            for mag in r.states(key):
                for e in (-2, -1, 0, 1, 2):
                    r.add("0-D", "bin", key, eos_variant(e), mag, eps=iso(e / 100))
                for k in (1, 2):
                    r.add("0-D", "bin", key, f"rat{k:02d}", mag, rattle=(0.05, k))
                if n1 == N_SITES // 2:
                    for comp in ("xx", "yz"):
                        for s in (1, -1):
                            r.add(
                                "0-D",
                                "bin",
                                key,
                                f"strain-{comp}-{signed(s)}",
                                mag,
                                eps=voigt(comp, s / 100),
                            )
    # 0-E binary random orderings
    for x, y in itertools.combinations(ELEMENTS, 2):
        for n1 in RANDOM_BINARY_COUNTS:
            for idx in (1, 2):
                key = r.alloy({x: n1, y: N_SITES - n1}, "rnd", idx)
                for mag in r.states(key):
                    r.add("0-E", "bin", key, "eq", mag)
                    r.add("0-E", "bin", key, "rat01", mag, rattle=(0.05, 1))
    # 0-F ternary SQS
    for tri in itertools.combinations(ELEMENTS, 3):
        for cts in TERNARY_COUNTS:
            key = r.alloy(dict(zip(tri, cts, strict=True)), "sqs", 1)
            for mag in r.states(key):
                r.add("0-F", "ter", key, "eq", mag)
                r.add("0-F", "ter", key, "rat01", mag, rattle=(0.05, 1))
                if cts == TERNARY_COUNTS[0]:
                    for e in (-1, 1):
                        r.add("0-F", "ter", key, eos_variant(e), mag, eps=iso(e / 100))
    # 0-G ternary random orderings
    for tri in itertools.combinations(ELEMENTS, 3):
        for cts in TERNARY_COUNTS:
            key = r.alloy(dict(zip(tri, cts, strict=True)), "rnd", 1)
            for mag in r.states(key):
                r.add("0-G", "ter", key, "eq", mag)
                r.add("0-G", "ter", key, "rat01", mag, rattle=(0.05, 1))
    # 0-H random-sign starts on the Cr SQS (binaries with more than one Cr, ternaries) at V0
    for x, y in itertools.combinations(ELEMENTS, 2):
        if MAGNETIC not in (x, y):
            continue
        for n1 in BINARY_FIRST_COUNTS:
            counts = {x: n1, y: N_SITES - n1}
            if counts[MAGNETIC] < 2:
                continue
            key = r.alloy(counts, "sub" if min(counts.values()) == 1 else "sqs", 1)
            r.add("0-H", "bin", key, "eq", "frs")
    for tri in itertools.combinations(ELEMENTS, 3):
        if MAGNETIC not in tri:
            continue
        for cts in TERNARY_COUNTS:
            r.add("0-H", "ter", r.alloy(dict(zip(tri, cts, strict=True)), "sqs", 1), "eq", "frs")


def pilot_ids():
    """Round-0 frames run first (their results are reused) and the 8x8x8 check frame."""
    ids = []
    for m in ("nm", "fm", "afm"):
        ids += [
            f"r0-bin-W27Cr27-sqs01-eq-{m}",
            f"r0-bin-W27Cr27-rnd01-eq-{m}",
            f"r0-ter-W18Ta18Cr18-sqs01-eq-{m}",
            f"r0-el-Cr54-bcc-eq-{m}",
        ]
    ids += [
        "r0-bin-W27Mo27-sqs01-eq-nm",
        "r0-el-W54-bcc-eq-nm",
        "r0-el-Hf54-hcp-eq-nm",
        "r0-bin-W27Cr27-sqs01-eos-m020-afm",
        "r0-bin-W27Cr27-sqs01-eos-p020-afm",
        "r0-bin-W53Cr1-sub01-eq-nm",
        "r0-bin-W53Cr1-sub01-eq-fm",
    ]
    return ids


CHECK_ID = "r0-bin-W27Mo27-sqs01-k888-nm"


def relax_targets():
    """0-I: the x = 1/2 binary SQS, as (structure key, candidate eq frame ids)."""
    out = []
    for x, y in itertools.combinations(ELEMENTS, 2):
        f = formula(_expand({x: 27, y: 27}))
        mags = ("nm", "fm", "afm") if MAGNETIC in (x, y) else ("nm", "fm")
        out.append((f"{f}-sqs01", [f"r0-bin-{f}-sqs01-eq-{m}" for m in mags]))
    return out


# ----------------------------------------------------------------------------- build


def _git_commit():
    try:
        sha = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--", "src", "scripts"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def other_round_ids(round_dir: Path) -> set[str]:
    ids = set()
    for m in sorted(round_dir.resolve().parent.glob("round-*/manifest.json")):
        if m.parent.resolve() == round_dir.resolve():
            continue
        ids |= set(json.loads(m.read_text()).get("frames", {}))
    return ids


def build(args) -> int:
    from ase.io import read, write

    from matsim_agents.core.fileio import atomic_write_text

    round_dir = Path(args.round_dir)
    r = Round(args.seed)
    build_sets(r)
    # The 8x8x8 check frame: same geometry as the W27Mo27 SQS at V0, not for training.
    key = r.alloy({"W": 27, "Mo": 27}, "sqs", 1)
    ideal, a, info = r.structures[key]
    check = ideal.copy()
    check.info.update(
        {
            "frame_id": CHECK_ID,
            "family": "bin",
            "set": "pilot-check",
            "mag": "nm",
            "kpts": " ".join(map(str, CHECK_KPTS)),
        }
    )
    check_name(CHECK_ID, check.get_chemical_symbols())
    r.meta[CHECK_ID] = {
        "set": "pilot-check",
        "training": False,
        "family": "bin",
        "formula": formula(check.get_chemical_symbols()),
        "structure": key,
        **info,
        "variant": "k888",
        "mag": "nm",
        "kpts": list(CHECK_KPTS),
        "structure_sha256": nq.structure_fingerprint(check),
        "compare_with": "r0-bin-W27Mo27-sqs01-eq-nm",
    }
    pilot = pilot_ids()
    missing = [p for p in pilot if p not in r.meta]
    if missing:
        raise SystemExit(f"pilot frames not in round 0: {missing}")
    clash = set(r.meta) & other_round_ids(round_dir)
    if clash:
        raise SystemExit(f"frame ids already used in another round: {sorted(clash)[:5]}")

    by_id = {a.info["frame_id"]: a for _, a in r.frames}
    order = pilot + [
        fid
        for s in (*SETS_0A, *SETS_0B)
        for fid in (a.info["frame_id"] for st, a in r.frames if st == s)
        if fid not in pilot
    ]
    # Fingerprints are taken of the frames as `label` will read them back from extxyz (8
    # decimals), so the manifest, the run dirs and result.json all agree.
    frames = _roundtrip([by_id[fid] for fid in order])
    (check,) = _roundtrip([check])
    for at in [*frames, check]:
        r.meta[at.info["frame_id"]]["structure_sha256"] = nq.structure_fingerprint(at)

    runs = round_dir / "runs"
    conflicts = []
    for at in [*frames, check]:
        path = runs / at.info["frame_id"] / "structure.extxyz"
        if path.exists():
            old = read(path, format="extxyz")
            if nq.structure_fingerprint(old) != nq.structure_fingerprint(at):
                conflicts.append(at.info["frame_id"])
    if conflicts:
        raise SystemExit(f"{len(conflicts)} run dirs hold another structure: {conflicts[:5]}")
    if args.dry_run:
        _summary(r)
        return 0

    round_dir.mkdir(parents=True, exist_ok=True)
    write(round_dir / "structures.extxyz", frames, format="extxyz")
    write(round_dir / "pilot-checks.extxyz", [check], format="extxyz")
    for at in [*frames, check]:
        path = runs / at.info["frame_id"] / "structure.extxyz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            write(path, at, format="extxyz")
    (round_dir / "sets").mkdir(exist_ok=True)
    for s in (*SETS_0A, *SETS_0B):
        ids = [a.info["frame_id"] for st, a in r.frames if st == s]
        atomic_write_text(round_dir / "sets" / f"{s}.txt", "\n".join(ids) + "\n")
    atomic_write_text(round_dir / "pilot.txt", "\n".join(pilot) + "\n")
    manifest = {
        "schema": "matsim-finetune-round/1",
        "round": ROUND,
        "generator": "scripts/datasets/finetune_round0.py",
        "generator_commit": _git_commit(),
        "protocol": "docs/hydragnn-finetune-dataset-protocol.md",
        "master_seed": args.seed,
        "kpts": list(KPTS),
        "start_magnetization": START_MAG,
        "lattice_constants_A": {"bcc": A_BCC, "hcp_Hf": {"a": HCP_A, "c": HCP_C}},
        "order": "pilot, then 0a (0-A..0-D), then 0b (0-E..0-H)",
        "deferred": {
            "0-I": "QE vc-relaxations of the x = 1/2 binary SQS in the lowest-energy "
            "magnetic state of their 0-D/0-C eq frames: `finetune_round0.py relax`"
        },
        "counts": _counts(r),
        "frames": r.meta,
    }
    atomic_write_text(round_dir / "manifest.json", json.dumps(manifest, indent=1) + "\n")
    _summary(r)
    return 0


def _roundtrip(frames):
    import io

    from ase.io import read, write

    buf = io.StringIO()
    write(buf, frames, format="extxyz")
    buf.seek(0)
    return read(buf, index=":", format="extxyz")


def _counts(r):
    out = {}
    for s in (*SETS_0A, *SETS_0B):
        ids = [fid for fid, m in r.meta.items() if m["set"] == s]
        sp = [fid for fid in ids if r.meta[fid]["mag"] != "nm"]
        out[s] = {
            "calcs": len(ids),
            "spin_polarized": len(sp),
            "structures": len({r.meta[f]["structure"] for f in ids}),
        }
    out["total"] = {k: sum(v[k] for v in out.values()) for k in ("calcs", "spin_polarized")}
    return out


def _summary(r):
    c = _counts(r)
    for s, v in c.items():
        print(f"[round0] {s}: {v}")
    bad = [m for m in r.meta.values() if m.get("sqs") and not m["sqs"]["converged"]]
    print(f"[round0] SQS cells with objective > tolerance: {len({m['structure'] for m in bad})}")


# ----------------------------------------------------------------------------- relax (0-I)


def relax_record_matches(rec: dict, ground: str, frame, settings_sha: str) -> bool:
    """True when a relaxation result was started from ``frame`` (``ground``) with these settings."""
    return (
        rec.get("from_frame") == ground
        and rec.get("start_structure_sha256") == nq.structure_fingerprint(frame)
        and rec.get("qe_settings_sha256") == settings_sha
    )


def relax(args) -> int:
    from ase.io import read

    from matsim_agents.backends.dft.config import QEBackendConfig
    from matsim_agents.backends.dft.qe import QEBackend
    from matsim_agents.backends.dft.qe_relax import run_pw, write_pw_input
    from matsim_agents.core.fileio import atomic_write_text
    from matsim_agents.core.yamlio import load_yaml_mapping
    from matsim_agents.execution.placement import ProcessLaunch

    round_dir = Path(args.round_dir).resolve()
    cfg = QEBackendConfig(**load_yaml_mapping(args.qe_config))
    cfg = cfg.model_copy(update={"kpts": KPTS})
    settings_sha = nq.qe_settings_fingerprint(cfg)
    frames = {
        a.info["frame_id"]: a
        for a in read(round_dir / "structures.extxyz", index=":", format="extxyz")
    }
    targets = relax_targets()
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        targets = targets[i::n]
    jobs, waiting = [], []
    for key, cands in targets:
        recs, collapsed = {}, 0
        for fid in cands:
            path = round_dir / "runs" / fid / "result.json"
            if nq._read_result(path) is None:
                continue
            sha = nq.structure_fingerprint(frames[fid])
            if nq.reusable_result(path, sha, settings_sha):
                recs[fid] = nq._read_result(path)
            elif nq.collapsed_result(path, sha, settings_sha) or nq._classify_collapsed(
                path, frames[fid], sha, settings_sha, cfg.fm_collapse
            ):
                collapsed += 1  # a collapsed FM start is not a candidate ground state
        if not recs or len(recs) + collapsed != len(cands):
            waiting.append(key)
            continue
        ground = min(recs, key=lambda f: recs[f]["energy_eV"])
        jobs.append((key, ground))
    print(f"[relax] {len(jobs)} ready, {len(waiting)} waiting for their eq frames: {waiting}")
    # A relaxation of another start frame, structure or QE protocol is refused, not reused or
    # overwritten (as label --refuse-stale does for single points).
    stale = []
    for _key, ground in jobs:
        wd = round_dir / "runs" / ground.replace("-eq-", "-relax-")
        rec = nq._read_result(wd / "result.json")
        if rec is not None and not relax_record_matches(rec, ground, frames[ground], settings_sha):
            stale.append(wd.name)
    if stale:
        print(f"[relax] refusing: results of another start frame or QE protocol: {stale}")
        return 2
    host = args.host or socket.gethostname().split(".")[0]

    def run(slot, key, ground):
        f = frames[ground]
        mag = f.info["mag"]
        fid = ground.replace("-eq-", "-relax-")
        wd = round_dir / "runs" / fid
        done = nq._read_result(wd / "result.json")
        if done and done.get("converged"):
            return done
        wd.mkdir(parents=True, exist_ok=True)
        magnetic = nq.magnetic_config(f)
        atoms, mcfg = magnetic if magnetic is not None else (f, None)
        s = QEBackend(cfg)._settings_for(atoms)
        s.calculation = "vc-relax"
        s.forc_conv_thr_ry_au = 1.0e-4
        s.etot_conv_thr_ry = 1.0e-5
        s.extra_cell = {"cell_dofree": "all", "press_conv_thr": 0.2}
        inp = wd / "pw.in"  # written fresh each segment (qe_checkpoint)
        write_pw_input(atoms, s, str(inp), prefix="pwscf", outdir="./tmp", magnetic_config=mcfg)
        launch = ProcessLaunch(
            hosts=(host,),
            ranks_per_node=args.ranks,
            threads_per_rank=args.threads,
            devices=tuple(slot * args.gpus_per_slot + i for i in range(args.gpus_per_slot)),
            node_devices=args.node_devices,
        )
        argv = [
            "bash",
            str(cfg.pw_wrapper),
            str(wd),
            str(cfg.pw_bin),
            "{input}",
            *launch.wrapper_args(),
        ]
        res = run_pw(
            str(inp),
            str(wd),
            argv,
            timeout_sec=cfg.timeout_sec,
            env=launch.environment(),
            checkpoint=cfg.checkpoint,
        )
        final = None
        try:
            final = read(wd / "pw.out", index=-1, format="espresso-out")
        except Exception:  # noqa: BLE001 - a stopped segment may end mid-step
            final = None
        rec = {
            "frame_id": fid,
            "from_frame": ground,
            "structure_key": key,
            "mag": mag,
            "qe_settings_sha256": settings_sha,
            "start_structure_sha256": nq.structure_fingerprint(f),
            "converged": bool(res.converged),
            "checkpoint_status": res.checkpoint_status,
            "return_code": res.return_code,
            "energy_eV": res.final_energy_ev,
            "bfgs_steps": res.bfgs_steps,
            "final_cell_A": None if final is None else final.cell.array.tolist(),
            "final_positions_A": None if final is None else final.positions.tolist(),
            "final_volume_A3_per_atom": None if final is None else final.get_volume() / len(final),
            "wall_time_sec": res.wall_time_sec,
        }
        if final is not None and final.calc is not None:
            try:
                rec["final_stress_eV_per_A3"] = final.get_stress().tolist()
                rec["final_magmoms_muB"] = final.get_magnetic_moments().tolist()
            except Exception:  # noqa: BLE001
                pass
        atomic_write_text(wd / "result.json", json.dumps(rec, indent=1) + "\n")
        print(f"[relax] {fid} converged={res.converged} status={res.checkpoint_status}", flush=True)
        return rec

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=args.slots) as ex:
        futs = [
            ex.submit(lambda s: [run(s, *j) for j in jobs[s :: args.slots]], s)
            for s in range(args.slots)
        ]
        recs = [r for f in futs for r in f.result()]
    bad = [r["frame_id"] for r in recs if not r.get("converged")]
    print(f"[relax] {len(recs)} run, {len(bad)} not converged: {bad}")
    return 1 if bad or waiting else 0


# ----------------------------------------------------------------------------- smoke test

# Infrastructure check before a round is labelled (not training data; its own directory):
# 2-atom cells that must finish, with the magnetic starts and moments of the round, and one
# round-0 54-atom AFM cell that must stop at its checkpoint in the first job and resume in the
# second.
SMOKE_SMALL = (("Cr", "afm"), ("Cr", "fm"), ("W", "nm"))
SMOKE_BIG = "r0-bin-W27Cr27-sqs01-eq-afm"


def smoke(args) -> int:
    from ase.build import bulk
    from ase.io import write

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for el, mag in SMOKE_SMALL:
        a = A_BCC[el]
        atoms = bulk(el, "bcc", a=a, cubic=True)
        start = start_moments(atoms, a, mag)
        atoms.info.update(
            {"frame_id": f"smoke-{el}2-bcc-eq-{mag}", "family": "el", "mag": mag, "kpts": "4 4 4"}
        )
        atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
        if np.any(start != 0):
            atoms.set_array(nq.START_MAG_ARRAY, start)
        frames.append(atoms)
    r = Round()
    key = r.alloy({"W": 27, "Cr": 27}, "sqs", 1)
    r.add("0-D", "bin", key, "eq", "afm")
    big = r.frames[-1][1]
    assert big.info["frame_id"] == SMOKE_BIG
    big.info["frame_id"] = "smoke-" + SMOKE_BIG
    frames.append(big)
    write(out / "structures.extxyz", _roundtrip(frames), format="extxyz")
    print(f"[smoke] {len(frames)} frames in {out}")
    return 0


def moment_error(mag: str, moments, n_atoms: int) -> str | None:
    """Why a labelled frame's moments are unsound, or None. NM runs (nspin 1) report no moments
    or zeros; spin-polarized runs report one moment per atom. A spin-polarized run may still
    converge to zero moments: that is a physical result, not an infrastructure error."""
    if mag == "nm":
        if moments is not None and np.any(np.abs(np.asarray(moments, dtype=float)) > 0):
            return f"NM run has moments {moments}"
        return None
    if moments is None or len(moments) != n_atoms:
        return f"moments {moments}"
    return None


def smoke_check(args) -> int:
    """Stage 'first': small cells done with sound moments, big cell stopped with saved state.
    Stage 'resumed': the big cell's later segment restarted from the saved state."""
    out = Path(args.out)
    runs = out / "runs"
    errors = []
    if args.stage == "first":
        for el, mag in SMOKE_SMALL:
            fid = f"smoke-{el}2-bcc-eq-{mag}"
            rec = nq._read_result(runs / fid / "result.json")
            if rec is None or not nq._complete(rec):
                errors.append(f"{fid}: not complete: {rec and rec.get('notes')}")
                continue
            if rec.get("magnetic_state") != mag:
                errors.append(f"{fid}: magnetic_state {rec.get('magnetic_state')}")
            m = rec.get("magmoms_muB")
            err = moment_error(mag, m, 2)
            if err:
                errors.append(f"{fid}: {err}")
            else:
                print(f"[smoke] {fid}: moments {m}")
            pw_in = (runs / fid / "pw.in").read_text()
            if mag != "nm" and "nspin" not in pw_in:
                errors.append(f"{fid}: pw.in has no nspin")
        coll = out / "labelled.extxyz"
        small = out / "small.extxyz"
        from ase.io import read, write

        write(small, read(out / "structures.extxyz", index=":3"), format="extxyz")
        rc = nq.main(
            ["collect", "--structures", str(small), "--workdir", str(runs), "--out", str(coll)]
        )
        if rc != 0:
            errors.append(f"collect returned {rc}")
    state_path = runs / ("smoke-" + SMOKE_BIG) / "qe_checkpoint.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else None
    segs = state["segments"] if state else []
    print(f"[smoke] big-cell segments: {json.dumps(segs)}")
    if not segs:
        errors.append("big cell: no checkpoint segments")
    elif args.stage == "first":
        if segs[-1]["status"] not in ("stopped", "done"):
            errors.append(f"big cell: first segment {segs[-1]['status']}")
        if not (runs / ("smoke-" + SMOKE_BIG) / "tmp" / "pwscf.save").is_dir():
            errors.append("big cell: no tmp/pwscf.save after the stop")
    else:
        if len(segs) < 2 or not segs[1].get("restart"):
            errors.append("big cell: second segment did not restart from the saved state")
        if segs[-1]["status"] == "failed":
            errors.append("big cell: resumed segment failed")
    for e in errors:
        print(f"[smoke] ERROR {e}")
    print(f"[smoke] stage {args.stage}: {'PASS' if not errors else 'FAIL'}")
    return 1 if errors else 0


# ----------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write structures, manifest and run dirs")
    b.add_argument("--round-dir", required=True)
    b.add_argument("--seed", type=int, default=MASTER_SEED)
    b.add_argument("--dry-run", action="store_true")
    rl = sub.add_parser("relax", help="set 0-I: vc-relax the x = 1/2 binary SQS")
    rl.add_argument("--round-dir", required=True)
    rl.add_argument("--qe-config", required=True)
    rl.add_argument("--slots", type=int, default=8)
    rl.add_argument("--ranks", type=int, default=1)
    rl.add_argument("--threads", type=int, default=4)
    rl.add_argument("--gpus-per-slot", type=int, default=1)
    rl.add_argument("--node-devices", type=int, default=8)
    rl.add_argument("--host", default=None)
    rl.add_argument("--shard", default=None)
    sm = sub.add_parser("smoke", help="write the infrastructure smoke-test frames")
    sm.add_argument("--out", required=True)
    sc = sub.add_parser("smoke-check", help="check a smoke-test stage")
    sc.add_argument("--out", required=True)
    sc.add_argument("--stage", choices=("first", "resumed"), required=True)
    args = ap.parse_args(argv)
    return {"build": build, "relax": relax, "smoke": smoke, "smoke-check": smoke_check}[args.cmd](
        args
    )


if __name__ == "__main__":
    raise SystemExit(main())
