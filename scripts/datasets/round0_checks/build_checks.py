"""Build the k-point and cutoff checks of round 0.

User-approved 2026-12-05, after the W-ALLOY-LUX report.

Run with the checks worktree (matsim-agents-checks, detached at the round-0 commit d993d883):

    cd .../matsim-agents-checks
    .venv/bin/python <this file> <checks dir>

kpts/     100/1200 Ry, 54-site cells at 4x4x4, 6x6x6, 8x8x8:
          W27Mo27 sqs01 eq NM (the 6x6x6 point is job 462540,
          round-0/runs/r0-bin-W27Mo27-sqs01-k666-nm),
          Cr54 rat03 (sigma 0.05 A) AFM, and a new six-element W9Ta9Cr9V9Hf9Mo9 SQS eq NM.
ecut100/  100/1200 Ry, 2-atom element cells at 12x12x12 (the sampling of a 54-site cell at 4x4x4).
ecut140/  140/1680 Ry, the same element cells plus W27Mo27 and the six-element SQS at 4x4x4.
The W27Mo27 and Cr54 structures are taken unchanged from round-0/structures.extxyz.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.io import read, write

REPO = Path.cwd()
OUT = Path(sys.argv[1]).resolve()
ROUND0 = OUT.parent / "round-0"


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, REPO / "scripts" / "datasets" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fr0 = _load("finetune_round0")
nq = fr0.nq
round0 = {a.info["frame_id"]: a for a in read(ROUND0 / "structures.extxyz", ":")}
manifest0 = json.loads((ROUND0 / "manifest.json").read_text())["frames"]


def retag(atoms, fid, kpts, set_id):
    out = atoms.copy()
    mag = out.info["mag"]
    family = out.info["family"]
    out.info.clear()
    out.info.update(frame_id=fid, family=family, set=set_id, mag=mag, kpts=" ".join(map(str, kpts)))
    return out


def k(n):
    return (n, n, n)


# --- six-element SQS through the round-0 generator (same seed scheme, SQS objective, cell) ---
r = fr0.Round()
key = r.alloy({el: 9 for el in fr0.ELEMENTS}, "sqs", 1)
sqs_info = r.structures[key][2]["sqs"]
hea = {}
for n in (4, 6, 8):
    fid = r.add("check-kpts", "hea", key, f"k{n}{n}{n}", "nm", kpts=k(n), training=False)
    hea[n] = r.frames[-1][1]
    assert hea[n].info["frame_id"] == fid

W = round0["r0-bin-W27Mo27-sqs01-eq-nm"]
CR = round0["r0-el-Cr54-bcc-rat03-afm"]
assert manifest0["r0-el-Cr54-bcc-rat03-afm"]["rattle_sigma_A"] == 0.05
w = {n: retag(W, f"r0-bin-W27Mo27-sqs01-k{n}{n}{n}-nm", k(n), "check-kpts") for n in (4, 8)}
cr = {n: retag(CR, f"r0-el-Cr54-bcc-rat03-k{n}{n}{n}-afm", k(n), "check-kpts") for n in (4, 6, 8)}
for a in cr.values():
    assert nq.START_MAG_ARRAY in a.arrays

# Shard s of a 4-node job runs frames s, s+4: Cr k8 alone with W k4 (the longest pair).
kpts_frames = [cr[8], cr[6], hea[8], w[8], w[4], hea[4], hea[6], cr[4]]


# --- 2-atom element cells for the cutoff offset per element ---
def element_cell(el):
    if el == "Hf":
        atoms = bulk("Hf", "hcp", a=fr0.HCP_A, c=fr0.HCP_C)
        lattice = "hcp"
    else:
        atoms = bulk(el, "bcc", a=fr0.A_BCC[el], cubic=True)
        lattice = "bcc"
    mag = "afm" if el == fr0.MAGNETIC else "nm"
    atoms.pbc = True
    atoms.info.update(
        frame_id=fr0.frame_name("el", atoms.get_chemical_symbols(), lattice, "eq", mag),
        family="el",
        set="check-ecut",
        mag=mag,
        kpts="12 12 12",
    )
    atoms.set_array("atom_id", np.arange(len(atoms), dtype=np.int64))
    if mag == "afm":  # cubic 2-atom cell: corner +, body centre -
        atoms.set_array(nq.START_MAG_ARRAY, np.array([fr0.START_MAG, -fr0.START_MAG]))
    return atoms


elements = [element_cell(el) for el in fr0.ELEMENTS]
alloys_k4 = [w[4], hea[4]]

sets = {"kpts": kpts_frames, "ecut100": elements, "ecut140": elements + alloys_k4}
record = {
    "purpose": "k-point (4/6/8) and cutoff (100/1200 vs 140/1680 Ry) checks of round 0",
    "generator_commit": json.loads((ROUND0 / "manifest.json").read_text())["generator_commit"],
    "hea_sqs": sqs_info,
    "reused": {"W27Mo27 k666": "round-0/runs/r0-bin-W27Mo27-sqs01-k666-nm (job 462540)"},
    "sets": {},
}
for name, frames in sets.items():
    d = OUT / name
    (d / "jobs").mkdir(parents=True, exist_ok=True)
    write(d / "structures.extxyz", frames, format="extxyz")
    record["sets"][name] = [
        {
            "frame_id": a.info["frame_id"],
            "kpts": a.info["kpts"],
            "n_atoms": len(a),
            "structure_sha256": nq.structure_fingerprint(a),
        }
        for a in frames
    ]
(OUT / "checks.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({n: [f["frame_id"] for f in v] for n, v in record["sets"].items()}, indent=1))
print("hea sqs objective", sqs_info["objective"], "converged", sqs_info["converged"])
