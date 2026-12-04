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

"""Named QE SCF-solver profiles: selectable by name, default output unchanged."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from matsim_agents.backends.dft.qe_relax import QESettings, write_pw_input
from matsim_agents.backends.dft.qe_scf_profiles import (
    SCF_PROFILES,
    get_scf_profile,
    scf_settings_kwargs,
)
from matsim_agents.workflows import full_supercell_campaign as fsc
from tests.synthetic_upf import write_synthetic_upf

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "examples/fusion_bcc_1024/campaign.yaml"
PROFILE = "hard-metal-conservative"
ELEMENTS = ("W", "Ta", "Cr", "V", "Hf", "Mo")


def _config(tmp_path: Path, **qe_extra) -> fsc.FullSupercellCampaign:
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir(exist_ok=True)
    for el in ELEMENTS:
        write_synthetic_upf(pseudo, f"{el}.UPF", el)
    data = fsc.FullSupercellCampaign.from_yaml(CONFIG).model_dump()
    data["qe"]["pseudo_dir"] = str(pseudo)
    data["qe"]["pseudo_manifest"] = None
    data["qe"]["pseudopotentials"] = {el: f"{el}.UPF" for el in ELEMENTS}
    data["qe"].pop("scf_profile")  # absent from the YAML unless a test selects one
    if "scf_profile" in qe_extra and "mixing_beta" not in qe_extra:
        data["qe"].pop(
            "mixing_beta"
        )  # the file does not pin a beta that the profile would contradict
    data["qe"].update(qe_extra)
    return fsc.FullSupercellCampaign.model_validate(data)


def _kconv_module():
    spec = importlib.util.spec_from_file_location(
        "qe_kpoint_convergence", ROOT / "scripts/qe_kpoint_convergence.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _kconv(cfg: fsc.FullSupercellCampaign, tmp_path: Path, out: Path, profile: str | None = None):
    path = tmp_path / "campaign.json"
    path.write_text(cfg.model_dump_json(exclude_unset=True))
    return _kconv_module().prepare(path, out, profile)


def _electrons(text: str) -> str:
    return re.search(r"&ELECTRONS\n(.*?)\n/\n", text, re.S).group(1)


def _kv(block: str) -> dict[str, str]:
    return {k.strip(): v.strip() for k, v in (ln.split("=", 1) for ln in block.splitlines())}


# --- registry ---------------------------------------------------------------------------------


def test_default_profile_has_no_overrides():
    assert get_scf_profile(None) is get_scf_profile("default")
    assert get_scf_profile("default").is_default()
    assert scf_settings_kwargs("default", 0.2) == {"mixing_beta": 0.2}


def test_lux_profile_values():
    p = get_scf_profile(PROFILE)
    assert (p.mixing_beta, p.extra_electrons) == (0.1, {"mixing_ndim": 12, "electron_maxstep": 150})
    assert set(SCF_PROFILES) == {"default", PROFILE}


def test_unknown_profile_fails_loudly():
    with pytest.raises(ValueError, match="unknown scf_profile 'nope'.*default.*hard-metal"):
        get_scf_profile("nope")


def test_config_rejects_unknown_profile_and_contradictory_beta(tmp_path):
    with pytest.raises(ValidationError, match="unknown scf_profile"):
        _config(tmp_path, scf_profile="nope")
    with pytest.raises(ValidationError, match="contradicts scf_profile"):
        _config(tmp_path, scf_profile=PROFILE, mixing_beta=0.3)
    assert _config(tmp_path, scf_profile=PROFILE, mixing_beta=0.1).qe.scf_profile == PROFILE


# --- generated inputs -------------------------------------------------------------------------


def test_profile_matches_the_old_post_generation_patch(tmp_path):
    """The three &ELECTRONS values equal what apply_scf_overrides.py wrote."""
    out = tmp_path / "k"
    manifest = _kconv(_config(tmp_path, scf_profile=PROFILE), tmp_path, out)
    assert manifest["scf_profile"] == PROFILE
    kv = _kv(_electrons((out / "k4/pw.in").read_text()))
    assert float(kv["mixing_beta"].replace("d", "e")) == 0.1
    assert (kv["mixing_ndim"], kv["electron_maxstep"]) == ("12", "150")


def test_profile_selected_by_name_overrides_the_files_beta(tmp_path):
    """with_scf_profile / --scf-profile: explicit selection wins over qe.mixing_beta."""
    cfg = _config(tmp_path)  # example file pins mixing_beta 0.2
    assert cfg.qe.mixing_beta == 0.2
    out = tmp_path / "k"
    _kconv(cfg, tmp_path, out, PROFILE)
    kv = _kv(_electrons((out / "k4/pw.in").read_text()))
    assert float(kv["mixing_beta"].replace("d", "e")) == 0.1 and kv["mixing_ndim"] == "12"
    assert cfg.with_scf_profile(None) is cfg and cfg.with_scf_profile("") is cfg
    with pytest.raises(ValueError, match="unknown scf_profile"):
        cfg.with_scf_profile("nope")
    with pytest.raises(ValueError, match="unknown scf_profile"):
        _kconv(cfg, tmp_path, tmp_path / "bad", "nope")


def test_no_profile_kconv_cell_is_byte_identical_to_the_pre_profile_writer(tmp_path):
    from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy

    cfg = _config(tmp_path)
    out = tmp_path / "k"
    manifest = _kconv(cfg, tmp_path, out)
    assert "scf_profile" not in manifest
    new = (out / "k4/pw.in").read_text()

    # Reference: the writer called exactly as before profiles existed (no extra_electrons).
    p, q = cfg.parent_supercell, cfg.qe
    counts = {k: v // 8 for k, v in p.composition.items()}
    atoms = generate_alloy(
        AlloySpec(
            counts=counts,
            repeats=(4, 4, 4),
            lattice_parameter=p.lattice_parameter,
            ordering="random",
            seed=p.seed,
        )
    )
    ref = tmp_path / "ref.in"
    write_pw_input(
        atoms,
        QESettings(
            pseudo_dir=q.pseudo_dir,
            calculation="scf",
            ecutwfc_ry=q.ecutwfc_ry,
            ecutrho_ry=q.ecutrho_ry,
            occupations="smearing",
            smearing=q.smearing,
            degauss_ry=q.degauss_ry,
            kpts=(4, 4, 4),
            conv_thr_ry=q.conv_thr_ry,
            mixing_beta=q.mixing_beta,
            hubbard_u_eV={},
            hubbard_manifold={},
            hubbard_projector=q.hubbard_projector,
            pseudopotentials=dict(q.pseudopotentials),
        ),
        str(ref),
        prefix="k4",
        outdir="./tmp",
    )
    assert new == ref.read_text()
    assert "electron_maxstep = 200" in new and "mixing_ndim" not in new


@pytest.fixture(scope="module")
def pristine_inputs(tmp_path_factory):
    """1,024-atom pristine pw.in with no profile, 'default', and the Lux profile."""
    base = tmp_path_factory.mktemp("full")
    texts = {}
    for label, extra in (
        ("none", {}),
        ("default", {"scf_profile": "default"}),
        ("lux", {"scf_profile": PROFILE}),
    ):
        d = base / label
        d.mkdir()
        cfg = _config(d, **extra)
        entries = fsc.prepare_campaign(cfg, d / "out", git_revision="test")
        entry = next(e for e in entries if e["calc_id"] == "pristine_nonmagnetic")
        texts[label] = ((d / "out/pristine_nonmagnetic/pw.in").read_text(), entry)
    return texts


def test_no_profile_1024_pristine_unchanged(pristine_inputs):
    none, entry = pristine_inputs["none"]
    default, entry_default = pristine_inputs["default"]
    assert none.replace("/none/", "/default/") == default
    assert _electrons(none).splitlines() == [
        "  conv_thr         = 1.00000000d-07",
        "  mixing_beta      = 2.00000000d-01",
        "  electron_maxstep = 200",
    ]
    assert "scf_profile" not in entry["settings"] and "extra_electrons" not in entry["settings"]
    assert "scf_profile" not in entry_default["settings"]


def test_lux_profile_1024_pristine_differs_only_in_the_three_solver_lines(pristine_inputs):
    none, _ = pristine_inputs["none"]
    lux, entry = pristine_inputs["lux"]
    a, b = none.replace("/none/", "/lux/").splitlines(), lux.splitlines()
    removed = [x for x in a if x not in b]
    added = [x for x in b if x not in a]
    assert removed == ["  mixing_beta      = 2.00000000d-01", "  electron_maxstep = 200"]
    assert added == [
        "  mixing_beta      = 1.00000000d-01",
        "  electron_maxstep = 150",
        "  mixing_ndim      = 12",
    ]
    assert entry["settings"]["scf_profile"] == PROFILE
    assert entry["settings"]["extra_electrons"] == {"mixing_ndim": 12, "electron_maxstep": 150}
