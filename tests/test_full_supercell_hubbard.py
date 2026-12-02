import json

import pytest

from matsim_agents.workflows.full_supercell_campaign import (
    FullSupercellCampaign,
    _numerical_qualification,
    prepare_campaign,
)
from tests.synthetic_upf import write_synthetic_upf


def _campaign(tmp_path, *, u_eV=None, manifold=None):
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    for element in ("Cr", "W"):
        write_synthetic_upf(pseudo, f"{element}.UPF", element)
    return FullSupercellCampaign.model_validate(
        {
            "campaign_id": "test",
            "parent_supercell": {
                "lattice": "bcc",
                "conventional_repeats": [2, 2, 2],
                "expected_parent_atoms": 16,
                "composition": {"Cr": 8, "W": 8},
                "lattice_parameter": 3.16,
                "seed": 1,
            },
            "defects": {
                "vacancy_site": 0,
                "interstitial_site": 0,
                "interstitial_species": "W",
                "frenkel_site": 5,
                "frenkel_anchor": 0,
                "divacancy_site": 0,
                "divacancy_shell": 1,
            },
            "qe": {
                "pseudo_dir": str(pseudo),
                "pseudopotentials": {element: f"{element}.UPF" for element in ("Cr", "W")},
                "hubbard_u_eV": u_eV or {},
                "hubbard_manifold": manifold or {},
            },
            "slurm": {"account": "test", "job_name": "test"},
        }
    )


def test_campaign_generates_hubbard_decks_and_records_method_settings(tmp_path):
    campaign = _campaign(tmp_path, u_eV={"Cr": 3.0}, manifold={"Cr": "3d"})

    entries = prepare_campaign(campaign, tmp_path / "campaign", git_revision="test")
    scf = next(entry for entry in entries if entry["kind"] == "scf")
    text = (tmp_path / "campaign" / scf["calc_id"] / "pw.in").read_text()

    assert "HUBBARD {ortho-atomic}\n  U Cr-3d 3.0" in text
    assert scf["settings"]["hubbard_u_eV"] == {"Cr": 3.0}
    assert set(scf["composition"]) == {"Cr", "W"}
    assert json.loads((tmp_path / "campaign" / "campaign_manifest.json").read_text()) == entries


def test_campaign_rejects_hubbard_elements_absent_from_parent(tmp_path):
    with pytest.raises(ValueError, match="absent from the structure"):
        _campaign(tmp_path, u_eV={"Fe": 3.0}, manifold={"Fe": "3d"})


def test_competition_skips_are_not_dispatchable_campaign_entries(tmp_path):
    base = _campaign(tmp_path)
    data = base.model_dump()
    data["magnetism"] = {
        "elements": {"Cr": {"moment_muB": 1.0, "qe_starting_magnetization": 0.1}},
        "alternative_states": 64,
        "seed": 9,
    }
    campaign = FullSupercellCampaign.model_validate(data)

    entries = prepare_campaign(campaign, tmp_path / "campaign", git_revision="test")
    skipped = [entry for entry in entries if entry.get("competition_skipped")]

    assert skipped
    assert all(entry["status"] == "COMPETITION_SKIPPED" for entry in skipped)
    assert all(entry["input_sha256"] is None for entry in skipped)
    assert len({entry["calc_id"] for entry in entries}) == len(entries)


def test_numerical_gate_requires_matching_converged_scans(tmp_path):
    settings = {
        "ecutwfc_ry": 70.0,
        "ecutrho_ry": 560.0,
        "kpts": [2, 2, 2],
        "functional": "PBE",
        "smearing": "mv",
        "degauss_ry": 0.01,
        "conv_thr_ry": 1e-8,
        "hubbard_u_eV": {"Mo": 2.0},
        "hubbard_manifold": {"Mo": "3d"},
        "hubbard_projector": "ortho-atomic",
        "pseudopotential_sha256": {"Mo": "pseudo-hash"},
    }
    report_path = tmp_path / "convergence.json"
    report_path.write_text(
        json.dumps(
            {
                "status": "qualified",
                "scans": [
                    {"parameter": parameter, "status": "qualified"}
                    for parameter in ("cutoff", "kpoints")
                ],
                "case_structure_sha256": {"pristine": "structure-hash"},
                "selected_settings": {
                    parameter: {"pristine": settings} for parameter in ("cutoff", "kpoints")
                },
            }
        )
    )
    entry = {
        "kind": "scf",
        "numerical_convergence_report": str(report_path),
        "structure_sha256": "structure-hash",
        "composition": {"Mo": 1},
        "settings": {
            key: value for key, value in settings.items() if key != "pseudopotential_sha256"
        },
        "pseudopotential_sha256": {"Mo": "pseudo-hash"},
    }

    assert _numerical_qualification([entry])["status"] == "qualified"

    report_path.write_text(
        json.dumps(
            {
                "status": "qualified",
                "label": "software verification only",
                "scans": [
                    {"parameter": parameter, "status": "qualified"}
                    for parameter in ("cutoff", "kpoints")
                ],
                "case_structure_sha256": {"pristine": "structure-hash"},
                "selected_settings": {
                    parameter: {"pristine": settings} for parameter in ("cutoff", "kpoints")
                },
            }
        )
    )
    labelled = _numerical_qualification([entry])
    assert labelled["status"] == "software_verification_only"
    assert "not production" in labelled["reason"]

    report_path.write_text(json.dumps({"status": "not_converged", "scans": []}))
    result = _numerical_qualification([entry])
    assert result["status"] == "not_converged"
