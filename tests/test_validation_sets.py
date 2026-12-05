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
from pathlib import Path

import pytest
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "validation_sets", ROOT / "scripts/datasets/validation_sets.py"
)
vs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vs)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("val")
    assert vs.main(["build", "--out", str(out)]) == 0
    return read(out / "structures.extxyz", index=":", format="extxyz")


def test_frames_are_labellable_by_near_equilibrium_qe(built):
    ids = [f.info["frame_id"] for f in built]
    assert len(ids) == len(set(ids))
    for f in built:
        assert {"family", "frame_id", "kpts"} <= set(f.info)
        assert len(vs.nq._frame_kpts(f)) == 3
        vs.nq.structure_fingerprint(f)  # must not raise


def test_families_and_sizes(built):
    fam = {f.info["family"] for f in built}
    assert {"mixing", "mixref", "defects", "defref", "collision"} <= fam
    assert max(len(f) for f in built) == 55  # small DFT cells (54 + the dumbbell atom)
    kinds = {f.info.get("kind") for f in built if f.info["family"] == "defects"}
    assert {"vacancy", "divacancy", "dumbbell", "solute", "solute_vacancy", "saddle"} <= kinds


def test_references_resolve_and_cover_every_element(built):
    ids = {f.info["frame_id"]: f for f in built}
    for f in built:
        for t in str(f.info.get("ref_terms", "")).split():
            rid, n = t.rsplit(":", 1)
            assert rid in ids and int(n) > 0
        if "ref_terms" in f.info and f.info["family"] != "collision":
            total = sum(int(t.rsplit(":", 1)[1]) for t in f.info["ref_terms"].split())
            assert total == len(f)
            for t in f.info["ref_terms"].split():  # a reference of the same element
                rid = t.rsplit(":", 1)[0]
                (el,) = set(ids[rid].get_chemical_symbols())
                assert el in f.get_chemical_symbols()


def test_target_composition_is_kept_and_complete():
    c = vs.counts_for(16, {k: v / 1024 for k, v in vs.TARGET.items()})
    assert sum(c.values()) == 16 and set(c) == set(vs.TARGET) and c["W"] > 8


def test_defect_atom_counts(built):
    n = {f.info["frame_id"]: len(f) for f in built}
    assert (
        n["def-vac"] == 53
        and n["def-divac-1nn"] == 52
        and n["def-sia-111"] == 55
        and n["def-vsol-Ta"] == 53
    )


def test_collision_distance_is_set(built):
    for f in built:
        if f.info.get("kind") == "pushed" and f.info["direction"] == "111":
            r = float(f.info["frame_id"].rsplit("r", 1)[1])
            assert f.info["nn_distance"] <= r + 1e-6 and f.info["nn_distance"] > 0.5


def test_excess_energy_cancels_a_constant_offset(built):
    """A model that is the DFT plus a per-atom constant has zero excess-energy error."""
    atoms_by = {f.info["frame_id"]: f for f in built}
    dft = {k: 0.01 * len(f) + 0.3 * i for i, (k, f) in enumerate(atoms_by.items())}
    # a constant per-atom offset: unchanged excess energies, since references are per atom
    mlip = {k: v + 0.5 * len(atoms_by[k]) for k, v in dft.items()}
    ed, em = vs._excess(dict(dft), built), vs._excess(dict(mlip), built)
    assert ed.keys() == em.keys() and ed
    assert all(em[k] == pytest.approx(ed[k]) for k in ed)


def test_hf_constant_is_bcc_at_the_hcp_volume():
    """pbe.yaml lists HCP Hf; the BCC constant must carry the HCP atomic volume, not the HCP a."""
    v_hcp = (3**0.5 / 2) * vs.HF_HCP_A**2 * vs.HF_HCP_C / 2
    assert vs.A_PBE["Hf"] ** 3 / 2 == pytest.approx(v_hcp, rel=1e-3)
    assert vs.A_PBE["Hf"] == pytest.approx(3.5567, abs=1e-4)
