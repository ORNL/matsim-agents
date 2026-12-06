"""Compare the round-0 k-point and cutoff checks (build_checks.py). Writes checks/compare.json.

    python3 compare_checks.py <checks dir>

k-points: each system against its 8x8x8 result: energy per atom (meV/atom), forces (max and RMS
component difference, meV/A), stress (max component difference, GPa) and, for spin-polarized
frames, the max moment difference (muB).
Cutoff: E(140/1680) - E(100/1200) per atom for each element cell and alloy; the spread of the
element offsets is what does not cancel in formation energies.
"""

import json
import sys
from pathlib import Path

import numpy as np

EV_A3_TO_GPA = 160.21766208
C = Path(sys.argv[1]).resolve()
ROUND0 = C.parent / "round-0" / "runs"


def load(path):
    p = Path(path) / "result.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if r.get("converged") else None


def diff(a, b):
    n = len(a["forces_eV_per_A"])
    f = np.asarray(a["forces_eV_per_A"]) - np.asarray(b["forces_eV_per_A"])
    s = np.asarray(a["stress_eV_per_A3"]) - np.asarray(b["stress_eV_per_A3"])
    m = np.asarray(a["magmoms_muB"]) - np.asarray(b["magmoms_muB"])
    return {
        "dE_meV_per_atom": 1e3 * (a["energy_eV"] - b["energy_eV"]) / n,
        "dF_max_meV_per_A": 1e3 * float(np.abs(f).max()),
        "dF_rms_meV_per_A": 1e3 * float(np.sqrt((f**2).mean())),
        "dS_max_GPa": EV_A3_TO_GPA * float(np.abs(s).max()),
        "dM_max_muB": float(np.abs(m).max()),
        "F_rms_ref_meV_per_A": 1e3 * float(np.sqrt((np.asarray(b["forces_eV_per_A"]) ** 2).mean())),
        "wall_s": a.get("wall_time_sec"),
    }


out = {"kpts": {}, "ecut": {}}
systems = {
    "W27Mo27 eq NM": "r0-bin-W27Mo27-sqs01-k{n}-nm",
    "W9Ta9Cr9V9Hf9Mo9 SQS eq NM": "r0-hea-W9Ta9Cr9V9Hf9Mo9-sqs01-k{n}-nm",
    "Cr54 rattled 0.05 A AFM": "r0-el-Cr54-bcc-rat03-k{n}-afm",
}
for name, pat in systems.items():
    res = {}
    for n in ("444", "666", "888"):
        fid = pat.format(n=n)
        r = load(C / "kpts" / "runs" / fid)
        if r is None and n == "666":
            r = load(ROUND0 / fid)
        res[n] = r
    ref = res["888"]
    out["kpts"][name] = {
        n: (diff(res[n], ref) if res[n] is not None and ref is not None else None)
        for n in ("444", "666")
    }
    if ref is not None:
        out["kpts"][name]["888_wall_s"] = ref.get("wall_time_sec")

ids = (
    sorted(p.name for p in (C / "ecut140" / "runs").glob("*") if p.is_dir())
    if (C / "ecut140" / "runs").exists()
    else []
)
for fid in ids:
    hi = load(C / "ecut140" / "runs" / fid)
    lo = load(C / "ecut100" / "runs" / fid) or load(C / "kpts" / "runs" / fid)
    out["ecut"][fid] = diff(hi, lo) if hi is not None and lo is not None else None
el = [v["dE_meV_per_atom"] for k, v in out["ecut"].items() if v and "-el-" in k]
if el:
    out["ecut_element_offset_spread_meV_per_atom"] = max(el) - min(el)
# What reaches a formation-energy label: alloy offset minus the composition-weighted element
# offsets.
offsets = {
    k.split("-")[2].rstrip("0123456789"): v["dE_meV_per_atom"]
    for k, v in out["ecut"].items()
    if v and "-el-" in k
}
alloys = {
    "r0-bin-W27Mo27-sqs01-k444-nm": {"W": 0.5, "Mo": 0.5},
    "r0-hea-W9Ta9Cr9V9Hf9Mo9-sqs01-k444-nm": {e: 1 / 6 for e in ("W", "Ta", "Cr", "V", "Hf", "Mo")},
}
for fid, x in alloys.items():
    v = out["ecut"].get(fid)
    if v and all(e in offsets for e in x):
        v["formation_offset_meV_per_atom"] = v["dE_meV_per_atom"] - sum(
            x[e] * offsets[e] for e in x
        )


# Batch 2 (build_checks2.py): 180/2160 as the denser reference for 140/1680 and 100/1200, and the
# smearing scan against 0.010 Ry. Missing sets or unfinished frames give None.
def runs(set_name):
    d = C / set_name / "runs"
    return sorted(p.name for p in d.glob("*") if p.is_dir()) if d.exists() else []


out["ecut180"] = {}
for fid in runs("ecut180") + runs("ecut180-alloy"):
    ref = load(C / "ecut180" / "runs" / fid) or load(C / "ecut180-alloy" / "runs" / fid)
    lo100 = load(C / "ecut100" / "runs" / fid) or load(C / "kpts" / "runs" / fid)
    lo140 = load(C / "ecut140" / "runs" / fid)
    out["ecut180"][fid] = {
        "100_vs_180": diff(lo100, ref) if lo100 and ref else None,
        "140_vs_180": diff(lo140, ref) if lo140 and ref else None,
    }
for cut in ("100_vs_180", "140_vs_180"):
    el = [v[cut]["dE_meV_per_atom"] for k, v in out["ecut180"].items() if v[cut] and "-el-" in k]
    if len(el) > 1:
        out[f"ecut180_element_offset_spread_{cut}_meV_per_atom"] = max(el) - min(el)
out["smearing"] = {}
for deg, sets in (
    ("0.005", ("smear0005", "smear0005-cr54")),
    ("0.020", ("smear0020", "smear0020-cr54")),
):
    for s in sets:
        for fid in runs(s):
            r = load(C / s / "runs" / fid)
            ref = load(C / "ecut100" / "runs" / fid) or load(C / "kpts" / "runs" / fid)
            out["smearing"][f"{deg} {fid}"] = diff(r, ref) if r and ref else None

# Batch 3 (build_checks3.py): Cr54 starting magnetization 0.05 and 0.30 against 0.10 from the same
# commit; the 0.10 run is also compared with the batch-1 run (kpts/, electron_maxstep 200).
out["startmag"] = {}
for fid in runs("startmag010"):
    ref = load(C / "startmag010" / "runs" / fid)
    row = {
        s: (
            diff(load(C / f"startmag{s}" / "runs" / fid), ref)
            if ref and load(C / f"startmag{s}" / "runs" / fid)
            else None
        )
        for s in ("005", "030")
    }
    for s in ("005", "010", "030"):
        r = load(C / f"startmag{s}" / "runs" / fid)
        if r:
            m = np.asarray(r["magmoms_muB"])
            row[f"{s}_final"] = {
                "state": r.get("magnetic_state"),
                "abs_mean_muB": float(np.abs(m).mean()),
                "total_muB": float(m.sum()),
            }
    old = load(C / "kpts" / "runs" / fid.replace("-rat03-", "-rat03-k444-"))
    if fid.endswith("rat03-afm"):
        row["010_vs_batch1"] = diff(ref, old) if ref and old else None
    out["startmag"][fid] = row

(C / "compare.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
