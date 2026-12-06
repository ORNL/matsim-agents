"""Second batch of round-0 checks.

User-approved 2026-12-05: "get them done and submitted immediately".

Accuracy is not compromised: these find the cutoff and smearing that meet the tolerances.

    cd .../matsim-agents-checks
    .venv/bin/python <this file> <checks dir>

ecut180/       180/2160 Ry, the six 2-atom element cells at 12x12x12 (denser reference for
               140/1680).
ecut180-alloy/ 180/2160 Ry, W27Mo27 sqs01 eq NM at 4x4x4 (force reference for the cutoff).
smear0005/, smear0020/   100/1200 Ry, degauss 0.005 and 0.020 Ry: the element cells and
               Cr54 rat03 AFM at 4x4x4 (0.010 Ry results exist in ecut100/ and kpts/).
Frames are copied unchanged from ecut100/ and kpts/structures.extxyz (same frame ids and hashes).
"""

import importlib.util
import json
import sys
from pathlib import Path

from ase.io import read, write

REPO = Path.cwd()
C = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("fr0", REPO / "scripts/datasets/finetune_round0.py")
fr0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fr0)
nq = fr0.nq

elements = read(C / "ecut100" / "structures.extxyz", ":")
kpts = {a.info["frame_id"]: a for a in read(C / "kpts" / "structures.extxyz", ":")}
w4 = kpts["r0-bin-W27Mo27-sqs01-k444-nm"]
cr4 = kpts["r0-el-Cr54-bcc-rat03-k444-afm"]
assert len(elements) == 6 and nq.START_MAG_ARRAY in cr4.arrays

sets = {
    "ecut180": elements,
    "ecut180-alloy": [w4],
    "smear0005": elements,
    "smear0005-cr54": [cr4],
    "smear0020": elements,
    "smear0020-cr54": [cr4],
}
record = {
    "purpose": "denser cutoff reference (180/2160) and smearing scan (0.005/0.020 Ry)",
    "sets": {},
}
for name, frames in sets.items():
    d = C / name
    if (d / "structures.extxyz").exists():
        raise SystemExit(f"{d} exists; not overwriting")
    (d / "jobs").mkdir(parents=True)
    write(d / "structures.extxyz", frames, format="extxyz")
    record["sets"][name] = [
        {
            "frame_id": a.info["frame_id"],
            "kpts": " ".join(map(str, list(a.info["kpts"]))),
            "n_atoms": len(a),
            "structure_sha256": nq.structure_fingerprint(a),
        }
        for a in frames
    ]
(C / "checks2.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({n: [f["frame_id"] for f in v] for n, v in record["sets"].items()}, indent=1))
