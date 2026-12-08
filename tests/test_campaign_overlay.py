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

"""The campaign overlay: allow-listed ``--set`` overrides and environment substitution."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from matsim_agents.workflows.campaign_overlay import (
    ALLOWED_OVERRIDES,
    PHYSICS,
    SITE,
    SOLVER,
    OverlayError,
    load_campaign,
    parse_set_arguments,
)
from matsim_agents.workflows.full_supercell_campaign import FullSupercellCampaign

ROOT = Path(__file__).parents[1]
UPSTREAM = ROOT / "examples/fusion_bcc_1024/campaign.yaml"
PROFILE = "hard-metal-conservative"

# The values a site copy of the campaign file changes, as data: campaign id, the Slurm block
# (metadata only), the convergence threshold, and no pinned mixing_beta (the SCF profile sets it).
SITE_DELTAS = {
    "campaign_id": "wtacrvhfmo-1024-site",
    "slurm": {
        "account": "acct1",
        "qos": "normal",
        "partition": "batch",
        "walltime": "12:00:00",
        "job_name": "qe-1024-site",
    },
    "qe": {"conv_thr_ry": 1.0e-9},
}
SITE_SET_ARGS = [
    "campaign_id=wtacrvhfmo-1024-site",
    "slurm.account=acct1",
    "slurm.qos=normal",
    "slurm.partition=batch",
    "slurm.walltime=12:00:00",
    "slurm.job_name=qe-1024-site",
    "qe.conv_thr_ry=1e-9",
]


def _site_copy(tmp_path: Path, name: str = "site.yaml") -> Path:
    """The upstream file with the site deltas applied the way a private copy would."""
    data = yaml.safe_load(UPSTREAM.read_text())
    data["campaign_id"] = SITE_DELTAS["campaign_id"]
    data["slurm"].update(SITE_DELTAS["slurm"])
    data["qe"].update(SITE_DELTAS["qe"])
    data["qe"].pop("mixing_beta")
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture(autouse=True)
def _pseudo_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MATSIM_PSEUDO_DIR", str(tmp_path / "pseudo"))


def test_no_overrides_equals_from_yaml():
    loaded = load_campaign(UPSTREAM)
    assert loaded.campaign == FullSupercellCampaign.from_yaml(UPSTREAM)
    assert loaded.overrides == []
    # the file's own `pseudo_dir: ${MATSIM_PSEUDO_DIR}` is the only substitution
    assert loaded.env_substitutions == [
        {"key": "qe.pseudo_dir", "variable": "MATSIM_PSEUDO_DIR", "used_default": False}
    ]


def test_every_key_has_a_kind_and_the_physics_keys_are_the_expected_ones():
    assert {s.kind for s in ALLOWED_OVERRIDES.values()} == {SITE, SOLVER, PHYSICS}
    physics = {k for k, s in ALLOWED_OVERRIDES.items() if s.kind == PHYSICS}
    assert physics == {
        "qe.ecutwfc_ry",
        "qe.ecutrho_ry",
        "qe.degauss_ry",
        "qe.smearing",
        "qe.kpts",
        "qe.conv_thr_ry",
    }
    for forbidden in ("qe.functional", "qe.pseudopotentials", "parent_supercell.composition"):
        assert forbidden not in ALLOWED_OVERRIDES


def test_overlay_plus_upstream_equals_the_site_copy(tmp_path):
    overlaid = load_campaign(UPSTREAM, set_values=SITE_SET_ARGS, scf_profile=PROFILE)
    copy = FullSupercellCampaign.from_yaml(_site_copy(tmp_path)).with_scf_profile(PROFILE)
    assert overlaid.campaign == copy
    assert overlaid.campaign.qe.conv_thr_ry == 1.0e-9
    assert overlaid.campaign.qe.scf_profile == PROFILE


def test_overrides_are_recorded_with_kind_file_value_and_source():
    overlaid = load_campaign(
        UPSTREAM, set_values=["qe.conv_thr_ry=1e-9", "slurm.account=acct1"], scf_profile=PROFILE
    )
    by_key = {o["key"]: o for o in overlaid.overrides}
    assert by_key["qe.conv_thr_ry"] == {
        "key": "qe.conv_thr_ry",
        "kind": "physics",
        "value": 1.0e-9,
        "file_value": 1.0e-7,
        "source": "--set",
    }
    assert by_key["slurm.account"]["kind"] == "site"
    assert by_key["slurm.account"]["file_value"] == "LRN110"
    assert by_key["qe.scf_profile"] == {
        "key": "qe.scf_profile",
        "kind": "solver",
        "value": PROFILE,
        "file_value": None,
        "source": "--scf-profile",
    }


def test_scf_profile_option_and_set_are_equivalent_and_must_agree():
    a = load_campaign(UPSTREAM, scf_profile=PROFILE)
    b = load_campaign(UPSTREAM, set_values=[f"qe.scf_profile={PROFILE}"])
    assert a.campaign == b.campaign
    assert b.overrides[0]["source"] == "--set"
    with pytest.raises(OverlayError, match="contradicts"):
        load_campaign(UPSTREAM, set_values=[f"qe.scf_profile={PROFILE}"], scf_profile="default")


def test_values_are_coerced_and_validated():
    cfg = load_campaign(
        UPSTREAM,
        set_values=["qe.kpts=2,2,2", "qe.ecutwfc_ry=100", "qe.ecutrho_ry=1200", "slurm.nodes=4"],
    ).campaign
    assert cfg.qe.kpts == (2, 2, 2)
    assert (cfg.qe.ecutwfc_ry, cfg.qe.ecutrho_ry, cfg.slurm.nodes) == (100.0, 1200.0, 4)
    assert load_campaign(UPSTREAM, set_values=["qe.kpts=[4, 4, 4]"]).campaign.qe.kpts == (4,) * 3
    assert load_campaign(UPSTREAM, set_values=["qe.kpts=3x3x3"]).campaign.qe.kpts == (3,) * 3


@pytest.mark.parametrize(
    "item, message",
    [
        ("qe.ecutwfc_ry=-1", "positive"),
        ("qe.ecutwfc_ry=abc", "not a number"),
        ("qe.ecutwfc_ry=nan", "positive finite"),
        ("qe.kpts=3,3", "three positive integers"),
        ("qe.kpts=0,3,3", "positive integer"),
        ("qe.mixing_beta=1.5", r"\(0, 1\]"),
        ("qe.smearing=bogus", "unknown smearing"),
        ("slurm.walltime=soon", "walltime"),
        ("slurm.nodes=0", "positive integer"),
        ("slurm.account=", "must not be empty"),
        ("qe.scf_profile=nope", "unknown scf_profile"),
    ],
)
def test_bad_values_name_the_key(item, message):
    with pytest.raises(OverlayError, match=message) as err:
        load_campaign(UPSTREAM, set_values=[item])
    assert item.split("=")[0] in str(err.value)


@pytest.mark.parametrize(
    "key",
    [
        "qe.functional",
        "qe.pseudopotentials",
        "qe.hubbard_u_eV",
        "qe.neb_images",
        "parent_supercell.composition",
        "parent_supercell.seed",
        "magnetism.elements",
        "defects.vacancy_site",
        "numerical_qualification.require_full_parent_supercell",
        "transmutation.host",
    ],
)
def test_species_structure_and_functional_keys_are_refused(key):
    with pytest.raises(OverlayError, match=f"{key!r} is not allowed"):
        load_campaign(UPSTREAM, set_values=[f"{key}=x"])


def test_unknown_key_is_refused_and_lists_the_allowed_keys():
    with pytest.raises(OverlayError, match="unknown override key 'qe.ecut'") as err:
        load_campaign(UPSTREAM, set_values=["qe.ecut=1"])
    assert "qe.ecutwfc_ry" in str(err.value)
    with pytest.raises(OverlayError, match="unknown override key 'nonsense'"):
        load_campaign(UPSTREAM, set_values=["nonsense=1"])


def test_malformed_and_repeated_set_arguments():
    with pytest.raises(OverlayError, match="KEY=VALUE"):
        parse_set_arguments(["qe.conv_thr_ry"])
    with pytest.raises(OverlayError, match="more than once"):
        parse_set_arguments(["qe.kpts=1,1,1", "qe.kpts=2,2,2"])


def test_a_refused_key_changes_nothing_even_with_valid_ones():
    with pytest.raises(OverlayError, match="qe.functional"):
        load_campaign(UPSTREAM, set_values=["qe.conv_thr_ry=1e-9", "qe.functional=PBEsol"])


def test_environment_substitution_in_the_file(tmp_path, monkeypatch):
    data = yaml.safe_load(UPSTREAM.read_text())
    data["slurm"]["account"] = "${SITE_ACCOUNT}"
    data["slurm"]["qos"] = "${SITE_QOS:-normal}"
    data["qe"]["ecutwfc_ry"] = "${SITE_CUT:-120}"
    path = tmp_path / "env.yaml"
    path.write_text(yaml.safe_dump(data))
    monkeypatch.setenv("SITE_ACCOUNT", "acct2")
    monkeypatch.delenv("SITE_QOS", raising=False)
    monkeypatch.delenv("SITE_CUT", raising=False)
    loaded = load_campaign(path)
    assert loaded.campaign.slurm.account == "acct2"
    assert loaded.campaign.slurm.qos == "normal"
    assert loaded.campaign.qe.ecutwfc_ry == 120.0
    assert loaded.overrides == []
    assert {"key": "qe.ecutwfc_ry", "variable": "SITE_CUT", "used_default": True} in (
        loaded.env_substitutions
    )
    monkeypatch.setenv("SITE_CUT", "140")
    assert load_campaign(path).campaign.qe.ecutwfc_ry == 140.0


def test_unset_variable_without_default_is_an_error_naming_key_and_variable(tmp_path, monkeypatch):
    data = yaml.safe_load(UPSTREAM.read_text())
    data["slurm"]["account"] = "${NO_SUCH_ACCOUNT_VAR}"
    path = tmp_path / "env.yaml"
    path.write_text(yaml.safe_dump(data))
    monkeypatch.delenv("NO_SUCH_ACCOUNT_VAR", raising=False)
    with pytest.raises(OverlayError, match=r"slurm.account.*NO_SUCH_ACCOUNT_VAR"):
        load_campaign(path)


def test_set_value_can_reference_the_environment(monkeypatch):
    monkeypatch.setenv("SITE_ACCOUNT", "acct3")
    loaded = load_campaign(UPSTREAM, set_values=["slurm.account=${SITE_ACCOUNT}"])
    assert loaded.campaign.slurm.account == "acct3"
    assert loaded.overrides[0]["value"] == "acct3"
    assert {"key": "slurm.account", "variable": "SITE_ACCOUNT", "used_default": False} in (
        loaded.env_substitutions
    )


def test_pseudo_dir_reference_follows_the_existing_rule(monkeypatch, tmp_path):
    assert load_campaign(UPSTREAM).campaign.qe.pseudo_dir == str(tmp_path / "pseudo")
    monkeypatch.delenv("MATSIM_PSEUDO_DIR")
    # unset and no default: stays literal so the missing-pseudopotential gate blocks the inputs
    assert load_campaign(UPSTREAM).campaign.qe.pseudo_dir == "${MATSIM_PSEUDO_DIR}"
    loaded = load_campaign(UPSTREAM, set_values=["qe.pseudo_dir=${MATSIM_PSEUDO_DIR:-/fallback}"])
    assert loaded.campaign.qe.pseudo_dir == "/fallback"


def test_pseudo_dir_default_syntax_in_the_model_validator(monkeypatch):
    monkeypatch.delenv("MATSIM_PSEUDO_DIR", raising=False)
    data = yaml.safe_load(UPSTREAM.read_text())
    data["qe"]["pseudo_dir"] = "${MATSIM_PSEUDO_DIR:-/pseudo/default}"
    cfg = FullSupercellCampaign.model_validate(data)
    assert cfg.qe.pseudo_dir == "/pseudo/default"
