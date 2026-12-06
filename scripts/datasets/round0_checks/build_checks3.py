"""Third batch of round-0 checks: Cr starting-magnetization sensitivity (user request 2026-12-05).

QE starting_magnetization is a fraction of the valence charge (Cr: 14 e). The round-0 frames start
at +-0.1 (about 1.4 muB); converged commensurate AFM Cr is about 0.9 muB. This batch reruns four
Cr54 bcc frames (eq and rat03, FM and AFM, 4x4x4, 100/1200) with the same sign pattern at
+-0.05 (about 0.7 muB) and +-0.30 (about 4.2 muB), and at +-0.10 as the reference run from the
same commit (electron_maxstep 300). Labels are classified by the final moments; this checks that
the final state (moments and energy) does not depend on the starting magnitude.

    cd .../matsim-agents-checks3        # detached at 71ce33d5
    .venv/bin/python <this file> <checks dir>

startmag005/ startmag010/ startmag030/: the same four frame ids, positions and cells as
round-0/structures.extxyz; only the qe_start_mag array is rescaled (signs kept).
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

REPO = Path.cwd()
C = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("fr0", REPO / "scripts/datasets/finetune_round0.py")
fr0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fr0)
nq = fr0.nq

IDS = [
    "r0-el-Cr54-bcc-eq-fm",
    "r0-el-Cr54-bcc-eq-afm",
    "r0-el-Cr54-bcc-rat03-fm",
    "r0-el-Cr54-bcc-rat03-afm",
]
frames = {
    a.info["frame_id"]: a
    for a in read(C.parent / "round-0" / "structures.extxyz", ":")
    if a.info["frame_id"] in IDS
}
assert sorted(frames) == sorted(IDS), sorted(frames)
for a in frames.values():
    m = a.arrays[nq.START_MAG_ARRAY]
    assert np.allclose(np.abs(m), 0.1), (a.info["frame_id"], np.unique(m))

record = {
    "purpose": "Cr54 starting-magnetization sensitivity (+-0.05, +-0.10, +-0.30)",
    "repo_commit": "71ce33d5",
    "sets": {},
}
for name, mag in (("startmag005", 0.05), ("startmag010", 0.10), ("startmag030", 0.30)):
    d = C / name
    if (d / "structures.extxyz").exists():
        raise SystemExit(f"{d} exists; not overwriting")
    out = []
    for fid in IDS:
        a = frames[fid].copy()
        a.arrays[nq.START_MAG_ARRAY] = np.sign(frames[fid].arrays[nq.START_MAG_ARRAY]) * mag
        out.append(a)
    (d / "jobs").mkdir(parents=True)
    write(d / "structures.extxyz", out, format="extxyz")
    record["sets"][name] = [
        {
            "frame_id": a.info["frame_id"],
            "kpts": " ".join(map(str, list(a.info["kpts"]))),
            "n_atoms": len(a),
            "start_mag": sorted(set(a.arrays[nq.START_MAG_ARRAY].tolist())),
            "structure_sha256": nq.structure_fingerprint(a),
        }
        for a in out
    ]
(C / "checks3.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record, indent=1))
