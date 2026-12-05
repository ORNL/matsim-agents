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

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "alloy_gas_labels", ROOT / "scripts/datasets/alloy_gas_labels.py"
)
agl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agl)
CAMPAIGN = ROOT / "examples/fusion_bcc_1024/campaign.yaml"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("agl")
    args = ["build", "--campaign", str(CAMPAIGN), "--orderings", "2", "--out", str(out)]
    assert agl.main(args) == 0
    return read(out / "structures.extxyz", index=":", format="extxyz")


def test_frames_are_labellable_by_near_equilibrium_qe(built):
    ids = [f.info["frame_id"] for f in built]
    assert len(ids) == len(set(ids))
    for f in built:
        assert {"family", "frame_id", "kpts"} <= set(f.info)
        agl.vs.nq.structure_fingerprint(f)  # must not raise


def test_covers_alloy_transmutation_and_gas_species(built):
    present = {s for f in built for s in f.get_chemical_symbols()}
    assert present == {"W", "Ta", "Cr", "V", "Hf", "Mo", "Re", "Os", "H", "He"}


def test_alloy_cells_follow_campaign_composition_on_fixed_mesh(built):
    alloy = [f for f in built if f.info["family"] == "alloy"]
    assert alloy
    for f in alloy:
        assert len(f) == 54
        assert tuple(agl.vs.nq._frame_kpts(f)) == agl.SUPERCELL_KPTS
        assert Counter(f.get_chemical_symbols()) == {
            "W": 34, "Ta": 7, "V": 5, "Mo": 3, "Cr": 3, "Hf": 2
        }  # fmt: skip


def test_gas_counts_follow_vacancy_and_insertion_bookkeeping(built):
    by_id = {f.info["frame_id"]: f for f in built}
    assert len(by_id["gas-W-V1"]) == 53
    assert len(by_id["gas-W-He-tet"]) == 55
    assert len(by_id["gas-W-V2He2"]) == 54
    assert Counter(by_id["gas-alloy-V1He1H1"].get_chemical_symbols())["H"] == 1
    refs = [f for f in built if f.info["family"] == "gasref"]
    assert {f.info["kind"] for f in refs} == {"H2", "He"}
    assert all(tuple(agl.vs.nq._frame_kpts(f)) == (1, 1, 1) for f in refs)


def _result(work, f, energy=-10.0, stress=0.0):
    rec = {
        "frame_id": f.info["frame_id"],
        "structure_sha256": agl.vs.nq.structure_fingerprint(f),
        "qe_settings_sha256": "q",
        "converged": True,
        "energy_eV": energy,
        "forces_eV_per_A": np.zeros((len(f), 3)).tolist(),
        "stress_eV_per_A3": [stress] * 3 + [0.0] * 3,
    }
    path = work / f.info["frame_id"] / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def test_supercells_get_composition_weighted_kpoint_references(built):
    by_id = {f.info["frame_id"]: f for f in built}
    for f in built:
        if tuple(agl.vs.nq._frame_kpts(f)) != agl.SUPERCELL_KPTS:
            assert "kref_terms" not in f.info
            continue
        terms = agl.vs.nq._kref_terms(f)
        assert sum(w for _, _, w in terms) == pytest.approx(1.0)
        for coarse, dense, _ in terms:
            c, d = by_id[coarse], by_id[dense]
            assert tuple(agl.vs.nq._frame_kpts(c)) == agl.KREF_COARSE
            assert tuple(agl.vs.nq._frame_kpts(d)) == agl.KREF_DENSE
            # the reference shares the frame's strain: same cell up to the 3x repeat
            assert c.cell.array * 3 == pytest.approx(f.cell.array, abs=1e-6)


def test_collect_applies_the_weighted_correction(tmp_path):
    from ase.io import write

    frames = read(Path(_built_path(tmp_path)), index=":")
    work = tmp_path / "runs"
    alloy = next(f for f in frames if f.info["family"] == "alloy")
    terms = agl.vs.nq._kref_terms(alloy)
    dense = {d for _, d, _ in terms}
    for f in frames:  # dense references 0.1 eV/atom lower and 0.01 eV/A^3 higher
        is_dense = f.info["frame_id"] in dense
        _result(work, f, energy=-10.2 if is_dense else -10.0, stress=0.01 if is_dense else 0.0)
    out = tmp_path / "labelled.extxyz"
    path = tmp_path / "structures.extxyz"
    write(path, frames, format="extxyz")
    args = ["collect", "--structures", str(path), "--workdir", str(work), "--out", str(out)]
    assert agl.vs.nq.main(args) == 0
    got = {f.info["frame_id"]: f for f in read(out, index=":")}
    a = got[alloy.info["frame_id"]]
    de = len(alloy) * (-10.2 - -10.0) / 2  # weights sum to 1, each pair 0.1 eV/atom
    assert a.get_potential_energy() == pytest.approx(-10.0 + de)
    assert a.get_stress()[:3] == pytest.approx([0.01] * 3)


def _built_path(tmp_path):
    out = tmp_path / "built"
    args = ["build", "--campaign", str(CAMPAIGN), "--orderings", "1", "--families", "alloy",
            "--out", str(out)]  # fmt: skip
    assert agl.main(args) == 0
    return out / "structures.extxyz"


def test_label_shards_are_disjoint_and_cover_the_set(tmp_path, monkeypatch):
    nq = agl.vs.nq
    path = _built_path(tmp_path)
    qe = tmp_path / "qe.yaml"
    (tmp_path / "W.pbe.UPF").write_text("<UPF version=1/>\n")
    qe.write_text(
        f"pw_bin: /x/pw.x\npw_wrapper: /x/w.sh\npseudo_dir: {tmp_path}\necutwfc_ry: 80.0\n"
    )
    seen = []
    monkeypatch.setattr(nq, "qe_settings_fingerprint", lambda cfg: "q")
    monkeypatch.setattr(
        nq, "reusable_result", lambda p, s, q: seen.append(Path(p).parent.name) or True
    )
    for i in range(3):
        nq.main(["label", "--structures", str(path), "--qe-config", str(qe),
                 "--workdir", str(tmp_path / "runs"), "--shard", f"{i}/3"])  # fmt: skip
    ids = [f.info["frame_id"] for f in read(path, index=":")]
    assert sorted(seen) == sorted(ids)
