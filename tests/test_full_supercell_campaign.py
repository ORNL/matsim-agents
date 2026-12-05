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

"""Full-size (1,024-atom) invariants of the QE campaign gates."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from matsim_agents.science.structures.alloy_ensemble import occupation_fingerprint
from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy
from matsim_agents.workflows import full_supercell_campaign as fsc
from tests.synthetic_upf import write_synthetic_upf

CONFIG = Path(__file__).parents[1] / "examples/fusion_bcc_1024/campaign.yaml"


@pytest.fixture(scope="module")
def cfg():
    return fsc.FullSupercellCampaign.from_yaml(CONFIG)


@pytest.fixture(scope="module")
def structures(cfg):
    return fsc.build_structures(cfg)


def test_config_fields(cfg):
    p = cfg.parent_supercell
    assert p.conventional_repeats == (8, 8, 8)
    assert p.expected_parent_atoms == 1024
    assert p.composition == {"W": 640, "Ta": 128, "Cr": 64, "V": 96, "Hf": 32, "Mo": 64}
    assert cfg.numerical_qualification.require_full_parent_supercell
    assert cfg.numerical_qualification.prohibit_smaller_cell_substitution


def test_inconsistent_parent_rejected():
    with pytest.raises(ValueError, match="inconsistent"):
        fsc.ParentSupercell(
            conventional_repeats=(8, 8, 8),
            expected_parent_atoms=1024,
            composition={"W": 15, "Mo": 1},
            lattice_parameter=3.16,
        )


def test_parent_exact(structures, cfg):
    parent = structures["parent"]
    assert len(parent) == 1024
    assert fsc._composition(parent) == cfg.parent_supercell.composition
    assert np.allclose(parent.cell.lengths(), 8 * 3.16)


def test_smaller_cell_rejected(cfg):
    small = generate_alloy(
        AlloySpec(
            counts={"W": 10, "Ta": 2, "Cr": 1, "V": 1, "Hf": 1, "Mo": 1}, repeats=(2, 2, 2), seed=0
        )
    )
    with pytest.raises(ValueError, match="smaller-cell substitution"):
        fsc.validate_parent(small, cfg)


def test_chemical_order_preserved(structures, cfg):
    fp = structures["parent_fingerprint"]
    assert occupation_fingerprint(fsc.build_parent(cfg)) == fp
    for atoms, config in structures["defects"].values():
        assert config.parent_ordering_id == fp
        ids = atoms.get_array("atom_id")
        parent_syms = np.array(structures["parent"].get_chemical_symbols())
        kept = ids < 1024
        syms = np.array(atoms.get_chemical_symbols())
        assert (syms[kept] == parent_syms[ids[kept]]).all()


@pytest.mark.parametrize(
    "kind,n",
    [("vacancy", 1023), ("interstitial", 1025), ("frenkel_pair", 1024), ("divacancy", 1022)],
)
def test_defect_atom_counts(structures, kind, n):
    atoms, config = structures["defects"][kind]
    assert len(atoms) == n and config.n_parent_atoms == 1024


def test_defect_gate_rejects_wrong_parent(structures, cfg):
    atoms, config = structures["defects"]["vacancy"]
    with pytest.raises(ValueError, match="parent_ordering_id"):
        fsc.validate_defect(atoms, config, cfg, "not-the-parent")


@pytest.mark.parametrize(
    "key,n", [("neb_vacancy", 1023), ("neb_interstitial", 1025), ("neb_recombination", 1024)]
)
def test_neb_endpoints_compatible(structures, key, n):
    pair = structures["nebs"][key]
    fsc.validate_neb_pair(pair, n)
    assert not np.allclose(pair.initial.positions, pair.final.positions)


def test_magnetic_atom_id_mapping(structures):
    from matsim_agents.science.magnetism.policies import configurations_for_policy, select_policy

    parent = structures["parent"]
    policy = select_policy(parent)
    mags = configurations_for_policy(parent, "p", policy)
    assert {m.mode for m in mags} >= {"nonmagnetic"}
    for m in mags:
        fsc.validate_magnetic(parent, m)
    fm = next(m for m in mags if m.spin_polarized)
    cr = {i for i, s in zip(fm.atom_ids, fm.species, strict=True) if s == "Cr"}
    moments = dict(zip(fm.atom_ids, fm.initial_moments_muB, strict=True))
    assert len(cr) == 64 and all(moments[i] > 0 for i in cr)


def test_manifest_blocked_without_pseudos(cfg, tmp_path):
    blocked = cfg.model_copy(update={"qe": cfg.qe.model_copy(update={"pseudo_dir": str(tmp_path)})})
    entries = fsc.prepare_campaign(blocked, tmp_path / "run", git_revision="abc")
    assert all(e["status"].startswith("INPUT_BLOCKED") for e in entries)
    assert all(e["job_id"] is None and e["input_sha256"] is None for e in entries)
    assert json.loads((tmp_path / "run" / fsc.MANIFEST_FILE).read_text()) == entries


def test_full_size_inputs_and_manifest(cfg, tmp_path):
    import hashlib

    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    for el in cfg.parent_supercell.composition:
        write_synthetic_upf(pseudo, f"{el}.pbe.UPF", el)
    missing_hint = pseudo / "Mo.pbe.UPF"
    missing_hint.write_text(
        missing_hint.read_text().replace('wfc_cutoff="30.0" rho_cutoff="240.0"', "")
    )
    manifest = tmp_path / "pseudo-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "pseudopotentials": {
                    el: {
                        "filename": f"{el}.pbe.UPF",
                        "sha256": hashlib.sha256(
                            (pseudo / f"{el}.pbe.UPF").read_bytes()
                        ).hexdigest(),
                        "recommended_ecutwfc_ry": 30,
                        "recommended_ecutrho_ry": 240,
                    }
                    for el in cfg.parent_supercell.composition
                }
            }
        )
    )
    qe = cfg.qe.model_copy(
        update={
            "pseudo_dir": str(pseudo),
            "pseudo_manifest": str(manifest),
            "pseudopotentials": {el: f"{el}.pbe.UPF" for el in cfg.parent_supercell.composition},
            "hubbard_u_eV": {"Cr": 3.0},
            "hubbard_manifold": {"Cr": "3d"},
        }
    )
    ready = cfg.model_copy(update={"qe": qe})
    entries = fsc.prepare_campaign(ready, tmp_path / "run", git_revision="abc")
    by_id = {e["calc_id"]: e for e in entries}
    assert by_id["pristine_nonmagnetic"]["qe_atoms"] == 1024
    sizes = {"vacancy": 1023, "interstitial": 1025, "frenkel_pair": 1024, "divacancy": 1022}
    for state in ("nonmagnetic", "ferromagnetic", "antiferromagnetic"):
        assert by_id[f"pristine_{state}"]["qe_atoms"] == 1024
        for kind, n in sizes.items():
            entry = by_id[f"{kind}_{state}"]
            assert entry["qe_atoms"] == n and entry["structure_key"] == kind
            assert entry["magnetic_config"]["mode"] in (state, "custom_collinear")
    for e in entries:
        assert e["parent_atoms"] == 1024
        assert e["status"] == "PREPARED"
        if e["kind"] == "scf":
            text = (Path(e["output_dir"]) / "pw.in").read_text()
            assert re.search(rf"\bnat\s*=\s*{e['qe_atoms']}\b", text)
            assert len(e["input_sha256"]) == 64
            cr_types = set(re.findall(r"^  (Cr\d*)\s+\d", text, re.MULTILINE))
            u_types = set(re.findall(r"^\s*U (Cr\d*)-3d\s+3\.0$", text, re.MULTILINE))
            assert "HUBBARD {ortho-atomic}" in text
            assert cr_types and u_types == cr_types
            assert e["settings"]["hubbard_u_eV"] == {"Cr": 3.0}
    afm = (Path(by_id["vacancy_antiferromagnetic"]["output_dir"]) / "pw.in").read_text()
    pols = [
        float(m.replace("d", "e").replace("D", "e"))
        for m in re.findall(r"starting_magnetization\(\d+\)\s*=\s*([-0-9.dDeE+]+)", afm)
    ]
    assert any(p > 0 for p in pols) and any(p < 0 for p in pols)


def test_magnetism_elements_must_be_in_parent(cfg):
    with pytest.raises(ValueError, match="not in the parent composition"):
        fsc.FullSupercellCampaign.model_validate(
            {
                **cfg.model_dump(),
                "magnetism": {
                    "elements": {"Fe": {"moment_muB": 2.0, "qe_starting_magnetization": 0.5}}
                },
            }
        )


def test_campaign_hubbard_elements_and_manifolds_are_validated(cfg):
    data = cfg.model_dump()
    data["qe"]["hubbard_u_eV"] = {"Fe": 3.0}
    data["qe"]["hubbard_manifold"] = {"Fe": "3d"}
    with pytest.raises(ValueError, match="absent from the structure"):
        fsc.FullSupercellCampaign.model_validate(data)

    data["qe"]["hubbard_u_eV"] = {"Cr": 3.0}
    data["qe"]["hubbard_manifold"] = {"Cr": "invalid"}
    with pytest.raises(ValueError, match="needs an orbital"):
        fsc.FullSupercellCampaign.model_validate(data)


def test_collects_magnetic_states_and_blocks_incomplete_results(cfg, tmp_path):
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    for element in cfg.parent_supercell.composition:
        write_synthetic_upf(pseudo, f"{element}.pbe.UPF", element)
    qe = cfg.qe.model_copy(
        update={
            "pseudo_dir": str(pseudo),
            "pseudopotentials": {
                element: f"{element}.pbe.UPF" for element in cfg.parent_supercell.composition
            },
        }
    )
    root = tmp_path / "campaign"
    entries = fsc.prepare_campaign(cfg.model_copy(update={"qe": qe}), root, git_revision="test")
    pristine = {e["calc_id"]: e for e in entries if e.get("structure_key") == "pristine"}

    def moments(antiferromagnetic):
        return (
            "     Magnetic moment per site  (integrated on atomic sphere of radius R)\n"
            + "".join(
                f"     atom{i + 1:4d} (R=0.168)  charge= 15.4309  "
                f"magn={-1.0 if antiferromagnetic and i % 2 else 1.0:8.4f}\n"
                for i in range(cfg.parent_supercell.expected_parent_atoms)
            )
        )

    for state, energy in (("nonmagnetic", -100.0), ("ferromagnetic", -101.0)):
        entry = pristine[f"pristine_{state}"]
        (root / entry["calc_id"] / "pw.out").write_text(
            f"!    total energy = {energy:.6f} Ry\n"
            + (moments(False) if state == "ferromagnetic" else "")
            + "convergence has been achieved in 9 iterations\nJOB DONE.\n"
        )
    afm = root / "pristine_antiferromagnetic" / "pw.out"
    afm.write_text(
        "!    total energy = -102.000000 Ry\n"
        "convergence NOT achieved after 100 iterations: stopping\nJOB DONE.\n"
    )
    report = fsc.collect_magnetic_survey(root)["structures"]["pristine"]
    assert report["selected_calc_id"] == "pristine_ferromagnetic"
    assert report["status"] == "provisional"
    assert not report["downstream_allowed"]
    assert any(e["calc_id"] == "pristine_antiferromagnetic" for e in report["incomplete"])

    afm.write_text(
        "!    total energy = -102.000000 Ry\n"
        "convergence has been achieved in 9 iterations\nJOB DONE.\n"
    )
    report = fsc.collect_magnetic_survey(root)["structures"]["pristine"]
    assert report["selected_calc_id"] == "pristine_antiferromagnetic"
    assert report["status"] == "complete"
    assert not report["downstream_allowed"]
    assert any("site moments missing" in note for note in report["missing_evidence"])
    afm.write_text(
        "!    total energy = -102.000000 Ry\n"
        + moments(True)
        + "convergence has been achieved in 9 iterations\nJOB DONE.\n"
    )
    report = fsc.collect_magnetic_survey(root)["structures"]["pristine"]
    assert report["selected_calc_id"] == "pristine_antiferromagnetic"
    assert report["ready_for_review"]
    assert not report["downstream_allowed"]
    assert {observation["requested_mode"] for observation in report["observations"]} == {
        "nonmagnetic",
        "ferromagnetic",
        "antiferromagnetic",
    }
    input_path = root / "pristine_antiferromagnetic" / "pw.in"
    input_path.write_text(input_path.read_text() + "\n")
    report = fsc.collect_magnetic_survey(root)["structures"]["pristine"]
    assert report["status"] == "provisional"
    assert not report["downstream_allowed"]
    manifest_path = root / fsc.MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(
        json.dumps(
            [entry for entry in manifest if entry["calc_id"] != "pristine_antiferromagnetic"]
        )
    )
    report = fsc.collect_magnetic_survey(root)["structures"]["pristine"]
    assert any("missing from manifest" in item["reason"] for item in report["incomplete"])
    structure_path = root / "pristine_ferromagnetic" / "structure.extxyz"
    structure_path.write_text(structure_path.read_text() + "\n")
    with pytest.raises(ValueError, match="structure is missing or changed"):
        fsc.collect_magnetic_survey(root)


def test_defect_and_pristine_magnetic_classes_must_match(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(
        fsc,
        "_numerical_qualification",
        lambda entries: {"status": "qualified", "report_sha256": "fixture"},
    )
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    for element in cfg.parent_supercell.composition:
        write_synthetic_upf(pseudo, f"{element}.pbe.UPF", element)
    qe = cfg.qe.model_copy(
        update={
            "pseudo_dir": str(pseudo),
            "pseudopotentials": {
                element: f"{element}.pbe.UPF" for element in cfg.parent_supercell.composition
            },
        }
    )
    root = tmp_path / "campaign"
    entries = fsc.prepare_campaign(cfg.model_copy(update={"qe": qe}), root, git_revision="test")
    keys = sorted({e["structure_key"] for e in entries if e.get("structure_key")} - {"pristine"})
    kind = keys[0]

    def write(entry, moment, energy):
        sites = "".join(
            f"     atom{i + 1:4d} (R=0.168)  charge= 15.4309  magn={moment:8.4f}\n"
            for i in range(entry["qe_atoms"])
        )
        header = "     Magnetic moment per site  (integrated on atomic sphere of radius R)\n"
        (root / entry["calc_id"] / "pw.out").write_text(
            f"!    total energy = {energy:.6f} Ry\n"
            + (header + sites if entry["magnetic_config"]["spin"] else "")
            + "convergence has been achieved in 9 iterations\nJOB DONE.\n"
        )

    for entry in entries:
        if entry.get("structure_key") not in ("pristine", kind):
            continue
        lowest = entry["calc_id"] in ("pristine_ferromagnetic", f"{kind}_nonmagnetic")
        write(entry, 1.0, -102.0 if lowest else -100.0)
    report = fsc.collect_magnetic_survey(root)["structures"][kind]
    check = report["defect_vs_pristine_magnetic"]
    assert check["verdict"] == "inconsistent"
    assert not report["ready_for_review"]
    assert not report["physics_ready"]
    assert any("not comparable" in note for note in report["missing_evidence"])

    manifest_path = root / fsc.MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(
        json.dumps([entry for entry in manifest if entry.get("structure_key") != "pristine"])
    )
    report = fsc.collect_magnetic_survey(root)["structures"][kind]
    assert report["defect_vs_pristine_magnetic"]["verdict"] == "insufficient_evidence"
    assert not report["ready_for_review"] and not report["physics_ready"]


def test_neb_entries_name_their_source_defect_and_receive_its_magnetic_state(cfg, tmp_path):
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    for element in cfg.parent_supercell.composition:
        write_synthetic_upf(pseudo, f"{element}.pbe.UPF", element)
    qe = cfg.qe.model_copy(
        update={
            "pseudo_dir": str(pseudo),
            "pseudopotentials": {
                element: f"{element}.pbe.UPF" for element in cfg.parent_supercell.composition
            },
        }
    )
    root = tmp_path / "campaign"
    entries = fsc.prepare_campaign(cfg.model_copy(update={"qe": qe}), root, git_revision="test")
    nebs = {e["calc_id"]: e for e in entries if e["kind"] == "neb"}
    assert {k: e["source_defect"] for k, e in nebs.items()} == fsc.NEB_SOURCE_DEFECT

    for entry in entries:
        if entry.get("structure_key") not in ("pristine", "vacancy"):
            continue
        sites = "".join(
            f"     atom{i + 1:4d} (R=0.168)  charge= 15.4309  magn={1.0:8.4f}\n"
            for i in range(entry["qe_atoms"])
        )
        header = "     Magnetic moment per site  (integrated on atomic sphere of radius R)\n"
        energy = -102.0 if entry["calc_id"].endswith("ferromagnetic") else -100.0
        (root / entry["calc_id"] / "pw.out").write_text(
            f"!    total energy = {energy:.6f} Ry\n"
            + (header + sites if entry["magnetic_config"]["spin"] else "")
            + "convergence has been achieved in 9 iterations\nJOB DONE.\n"
        )
    report = fsc.collect_magnetic_survey(root)
    handoffs = report["neb_magnetic_handoffs"]
    assert set(handoffs) == set(nebs)
    vacancy = handoffs["neb_vacancy"]
    assert vacancy["magnetic_config"]["mode"] == "ferromagnetic"
    assert vacancy["selected_calc_id"] == "vacancy_ferromagnetic"
    assert vacancy["hubbard"] == {
        "u_eV": {},
        "manifold": {},
        "projector": "ortho-atomic",
    }
    assert handoffs["neb_interstitial"]["magnetic_config"] is None
    assert not handoffs["neb_interstitial"]["ready_for_review"]
