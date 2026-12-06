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

"""NEB CLI registration, dry run, and error paths (no QE needed)."""

import copy
import json
import re
from pathlib import Path

import numpy as np
import yaml
from typer.testing import CliRunner

from matsim_agents.cli import app
from tests.synthetic_upf import write_synthetic_upf

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/radiation_damage/neb_vacancy_hop.example.yaml"
runner = CliRunner()


def _config(tmp_path, mutate=None):
    data = yaml.safe_load(EXAMPLE.read_text())
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir(exist_ok=True)
    data["qe"]["pseudo_dir"] = str(pseudo)
    for element, filename in data["qe"]["pseudopotentials"].items():
        write_synthetic_upf(pseudo, filename, element)
    if mutate:
        mutate(data)
    path = tmp_path / "neb.yaml"
    path.write_text(yaml.safe_dump(copy.deepcopy(data)))
    return path


def test_neb_group_and_commands_are_registered():
    result = runner.invoke(app, ["neb", "--help"])
    assert result.exit_code == 0
    for command in ("prepare", "validate", "inspect", "resume"):
        assert command in result.output
    prepare_help = runner.invoke(app, ["neb", "prepare", "--help"]).output
    assert "--dispatch" in re.sub(r"\x1b\[[0-9;]*m", "", prepare_help)


def test_prepare_is_a_dry_run_and_writes_expected_artifacts(tmp_path):
    out = tmp_path / "w"
    result = runner.invoke(app, ["neb", "prepare", str(_config(tmp_path)), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "dry run" in result.output
    assert (out / "pathway" / "pathway.json").is_file()
    assert (out / "qe" / "neb.stage1.in").is_file()
    assert (out / "neb-workflow.json").is_file()
    assert not (out / "qe" / "neb.stage1.out").exists()
    checked = runner.invoke(app, ["neb", "validate", str(out)])
    assert checked.exit_code == 0 and "endpoint_relaxation_pending" in checked.output


def test_prepare_consumes_ready_campaign_magnetic_handoff(tmp_path):
    from matsim_agents.cli.neb import _load
    from matsim_agents.science.magnetism import generators as gen

    config_path = _config(tmp_path)
    _, pair, _ = _load(config_path)
    magnetic = gen.ferromagnetic(pair.initial, "campaign", {"Mo": 1.0, "W": 1.0})
    magnetic = magnetic.model_copy(
        update={
            "qe_starting_magnetization": tuple(
                0.2 if value else 0.0 for value in magnetic.initial_moments_muB
            )
        }
    )
    selection = tmp_path / "magnetic_selection.json"
    selection.write_text(
        json.dumps(
            {
                "neb_magnetic_handoffs": {
                    "hop": {
                        "ready_for_review": True,
                        "magnetic_config": magnetic.model_dump(mode="json"),
                    }
                }
            }
        )
    )
    out = tmp_path / "magnetic-neb"
    result = runner.invoke(
        app,
        [
            "neb",
            "prepare",
            str(config_path),
            "--out",
            str(out),
            "--magnetic-selection",
            str(selection),
            "--magnetic-handoff",
            "hop",
        ],
    )
    assert result.exit_code == 0, result.output
    history = json.loads((out / "qe" / "neb_stages.json").read_text())
    assert history["stages"][0]["config"]["magnetic_config"]["spin_polarized"] is True

    selection.write_text(
        json.dumps(
            {
                "neb_magnetic_handoffs": {
                    "hop": {
                        "ready_for_review": True,
                        "magnetic_config": magnetic.model_dump(mode="json"),
                        "hubbard": {
                            "u_eV": {"Mo": 3.0},
                            "manifold": {"Mo": "3d"},
                            "projector": "ortho-atomic",
                        },
                    }
                }
            }
        )
    )
    result = runner.invoke(
        app,
        [
            "neb",
            "prepare",
            str(config_path),
            "--out",
            str(tmp_path / "mismatched-hubbard"),
            "--magnetic-selection",
            str(selection),
            "--magnetic-handoff",
            "hop",
        ],
    )
    assert result.exit_code == 1
    assert "Hubbard settings do not match" in result.output


def test_prepare_refuses_campaign_handoff_that_is_not_ready(tmp_path):
    config_path = _config(tmp_path)
    selection = tmp_path / "magnetic_selection.json"
    selection.write_text(
        json.dumps({"neb_magnetic_handoffs": {"hop": {"ready_for_review": False}}})
    )
    result = runner.invoke(
        app,
        [
            "neb",
            "prepare",
            str(config_path),
            "--out",
            str(tmp_path / "not-ready"),
            "--magnetic-selection",
            str(selection),
            "--magnetic-handoff",
            "hop",
        ],
    )
    assert result.exit_code == 1
    assert "not ready for review" in result.output


def _surveyed(data):
    # Seed 2 puts the four Mo atoms on both BCC sublattices (seed 1 has them all on one).
    data["parent"]["seed"] = 2
    data["magnetism"] = {"elements": {"Mo": {"moment_muB": 1.0, "qe_starting_magnetization": 0.1}}}


def _prepare_state(tmp_path, mode, mutate=_surveyed, name=None):
    out = tmp_path / (name or mode)
    result = runner.invoke(
        app,
        [
            "neb",
            "prepare",
            str(_config(tmp_path, mutate)),
            "--out",
            str(out),
            "--magnetic-state",
            mode,
        ],
    )
    return result, out


def test_prepare_builds_each_surveyed_magnetic_state(tmp_path):
    """NM, FM and two-sublattice AFM paths from the same survey as the campaign."""
    from matsim_agents.cli.neb import _load
    from matsim_agents.science.magnetism.generators import bcc_nn_cutoff, bipartite_sublattices

    polarizations = {}
    for mode in ("nonmagnetic", "ferromagnetic", "antiferromagnetic"):
        result, out = _prepare_state(tmp_path, mode)
        assert result.exit_code == 0, result.output
        config = json.loads((out / "qe" / "neb_stages.json").read_text())["stages"][0]["config"]
        magnetic = config["magnetic_config"]
        assert config["nspin"] == (1 if mode == "nonmagnetic" else 2)
        assert magnetic["spin_polarized"] is (mode != "nonmagnetic")
        polarizations[mode] = dict(
            zip(magnetic["atom_ids"], magnetic["qe_starting_magnetization"] or (), strict=False)
        )
        species = dict(zip(magnetic["atom_ids"], magnetic["species"], strict=True))

    assert polarizations["nonmagnetic"] == {}
    mo = [atom_id for atom_id, symbol in species.items() if symbol == "Mo"]
    others = [atom_id for atom_id in species if atom_id not in mo]
    assert all(polarizations["ferromagnetic"][atom_id] == 0.1 for atom_id in mo)
    assert all(
        polarizations[m][a] == 0.0 for m in ("ferromagnetic", "antiferromagnetic") for a in others
    )
    # AFM signs follow the parent's two BCC sublattices; the vacancy-hop atoms keep their ids.
    data, pair, _ = _load(_config(tmp_path, _surveyed))
    from matsim_agents.science.structures.alloys import AlloySpec, generate_alloy

    parent = generate_alloy(AlloySpec(**data["parent"]))
    parent.set_array("atom_id", np.arange(len(parent)))
    sublattice = bipartite_sublattices(parent, bcc_nn_cutoff(parent.cell.lengths()[0] / 2))
    afm = polarizations["antiferromagnetic"]
    signs = {sublattice[atom_id]: afm[atom_id] > 0 for atom_id in mo}
    assert set(signs) == {"A", "B"} and signs["A"] != signs["B"]
    assert all((afm[atom_id] > 0) == signs[sublattice[atom_id]] for atom_id in mo)
    assert all(abs(afm[atom_id]) == 0.1 for atom_id in mo)
    assert len(pair.initial) == len(species)


def test_magnetic_state_refusals(tmp_path):
    result, _ = _prepare_state(tmp_path, "ferromagnetic", mutate=None, name="no-survey")
    assert result.exit_code == 1 and "needs a magnetism" in result.output

    result, _ = _prepare_state(tmp_path, "ferrimagnetic", name="bad-mode")
    assert result.exit_code == 1 and "must be one of" in result.output

    def single_mo(data):
        _surveyed(data)
        data["parent"]["counts"] = {"Mo": 1, "Ta": 7, "W": 8}

    # One Mo atom sits on one sublattice: no two-sublattice AFM, but NM and FM still exist.
    result, _ = _prepare_state(tmp_path, "antiferromagnetic", mutate=single_mo, name="afm-1")
    assert result.exit_code == 1 and "both sublattices" in " ".join(result.output.split())
    result, _ = _prepare_state(tmp_path, "ferromagnetic", mutate=single_mo, name="fm-1")
    assert result.exit_code == 0, result.output

    def no_surveyed_element(data):
        data["magnetism"] = {
            "elements": {"Cr": {"moment_muB": 1.0, "qe_starting_magnetization": 0.1}}
        }

    result, _ = _prepare_state(tmp_path, "ferromagnetic", mutate=no_surveyed_element, name="nocr")
    assert result.exit_code == 1 and "no ferromagnetic state" in result.output

    selection = tmp_path / "magnetic_selection.json"
    selection.write_text("{}")
    result = runner.invoke(
        app,
        [
            "neb",
            "prepare",
            str(_config(tmp_path, _surveyed)),
            "--out",
            str(tmp_path / "both"),
            "--magnetic-state",
            "ferromagnetic",
            "--magnetic-selection",
            str(selection),
            "--magnetic-handoff",
            "hop",
        ],
    )
    assert result.exit_code == 1 and "mutually exclusive" in result.output


def test_inspect_before_any_run_fails_cleanly(tmp_path):
    out = tmp_path / "w"
    runner.invoke(app, ["neb", "prepare", str(_config(tmp_path)), "--out", str(out)])
    result = runner.invoke(app, ["neb", "inspect", str(out)])
    assert result.exit_code == 1 and "no stage has been run" in result.output


def test_inspect_imports_explicit_per_image_magnetic_results(tmp_path):
    from matsim_agents.workflows.neb.workflow import run_neb_workflow
    from tests.test_neb_workflow import _cfg as workflow_config
    from tests.test_neb_workflow import _fake, _pair

    out = tmp_path / "workflow"
    run_neb_workflow(
        _pair(),
        workflow_config(tmp_path),
        out,
        dispatch=True,
        allow_unrelaxed_endpoints=True,
        launcher=_fake(),
    )
    results_file = tmp_path / "magnetic-results.json"
    results_file.write_text(json.dumps([None] * 6))
    result = runner.invoke(
        app,
        [
            "neb",
            "inspect",
            str(out),
            "--magnetic-results",
            str(results_file),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["magnetic"]["applicable"] is False
    saved = json.loads((out / "neb-result.json").read_text())
    assert saved["magnetic_results"] == [None] * 6


def test_invalid_configs_are_rejected(tmp_path):
    def bad_key(data):
        data["surprise"] = 1

    def bad_mechanism(data):
        data["defect"]["mechanism"] = "teleport"

    def too_few_images(data):
        data["qe"]["n_images"] = 3

    for mutate, text in (
        (bad_key, "unknown keys"),
        (bad_mechanism, "unsupported mechanism"),
        (too_few_images, "n_images"),
    ):
        result = runner.invoke(
            app, ["neb", "prepare", str(_config(tmp_path, mutate)), "--out", str(tmp_path / "x")]
        )
        assert result.exit_code == 1 and text in result.output, result.output


def test_rejected_pathway_exits_nonzero_without_input(tmp_path):
    def tiny_step(data):
        data["images"]["max_step"] = 0.01

    out = tmp_path / "w"
    result = runner.invoke(
        app, ["neb", "prepare", str(_config(tmp_path, tiny_step)), "--out", str(out)]
    )
    assert result.exit_code == 1 and "rejected" in result.output
    assert not list(out.glob("qe/neb.stage*.in"))


def test_resume_without_a_run_stage_is_refused(tmp_path):
    out = tmp_path / "w"
    runner.invoke(app, ["neb", "prepare", str(_config(tmp_path)), "--out", str(out)])
    result = runner.invoke(app, ["neb", "resume", str(out), "--nstep-path", "200"])
    assert result.exit_code == 1 and "not been run" in result.output


def test_example_config_is_valid_yaml_with_known_keys():
    data = yaml.safe_load(EXAMPLE.read_text())
    assert set(data) <= {"parent", "defect", "hop_distance", "qe", "images", "method_id"}
