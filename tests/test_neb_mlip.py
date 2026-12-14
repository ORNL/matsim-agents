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

"""Defect moves and the MLIP NEB route (EMT stands in for the MLIP; no GPU)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from ase.calculators.emt import EMT
from ase.io import read, write

from matsim_agents.science.defects.catalog import CatalogSpec
from matsim_agents.science.neb.defect_moves import (
    generate_hop_into_vacancy,
    vacant_sites,
)
from matsim_agents.workflows import neb_mlip
from matsim_agents.workflows.defect_catalog import CatalogConfig, generate_catalog
from matsim_agents.workflows.neb_mlip import (
    NebMlipConfig,
    NebMlipError,
    NebSettings,
    build_transitions,
    plan_neb_mlip,
    run_neb_mlip,
)


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    out = tmp_path_factory.mktemp("cat")
    spec = CatalogSpec(
        host="Cu",
        lattice_parameter_A=2.9,
        supercell=3,
        vacancy_clusters={"max_size": 2},
        sia_dumbbells={},
    )
    generate_catalog(CatalogConfig(catalog=spec), out)
    return out


def _config(catalog, transitions, **extra):
    return NebMlipConfig.model_validate(
        {"mlip": {"backend": "stand-in"}, "catalog": str(catalog), "transitions": transitions}
        | extra
    )


def test_hops_enumerated_and_typed(catalog):
    cfg = _config(catalog, [{"label": "v", "hops": {"entry": "V1", "max_hops": 3}}])
    pairs = build_transitions(cfg)
    assert 1 <= len(pairs) <= 3
    for _, pair in pairs:
        t = pair.transition
        assert t.mechanism.kind == "vacancy_hop"
        assert len(t.mechanism.moving_atom_ids) == 1
        assert t.initial.defect_config_id != t.final.defect_config_id
    plan = plan_neb_mlip(cfg)
    assert plan["magnetic_verdict"] == "not_assessed"
    assert len(plan["transitions"]) == len(pairs)


def test_hop_validation_errors(catalog):
    with pytest.raises(NebMlipError):
        build_transitions(_config(catalog, [{"label": "v", "hops": {"entry": "nope"}}]))
    with pytest.raises(ValueError):
        _config(catalog, [{"label": "v"}])


def test_vacant_sites_of_monovacancy(catalog):
    from matsim_agents.workflows.neb_mlip import _open_catalog

    cat = _open_catalog(_config(catalog, [{"label": "v", "hops": {"entry": "V1"}}]))
    atoms = cat.atoms(cat.entry("V1"))
    assert len(vacant_sites(atoms, cat.parent, 0.8)) == 1
    with pytest.raises(ValueError):
        generate_hop_into_vacancy(
            atoms,
            cat.parent,
            mover_atom_id=-5,
            into_site=0,
            kind="vacancy_hop",
            parent_id="p",
            defect_type="vacancy",
            initial_state="s",
        )


def stand_in_mlip(monkeypatch, seen=None):
    """Patch calculator, endpoint relaxation and model id: EMT checks bookkeeping, not physics."""
    import matsim_agents.backends.mlip.calculator as calc
    import matsim_agents.backends.mlip.pool as pool
    import matsim_agents.backends.mlip.relaxation as relaxation

    def fake_relax(args, calculators=None):
        if seen is not None:
            seen.append(args)
        atoms = read(args.structure_path)
        atoms.calc = EMT()
        target = Path(args.output_dir) / "relaxed.extxyz"
        target.parent.mkdir(parents=True, exist_ok=True)
        write(target, atoms)
        return SimpleNamespace(
            final_energy_eV=float(atoms.get_potential_energy()),
            final_max_force_eV_per_A=0.0,
            converged=True,
            optimized_structure_path=str(target),
        )

    monkeypatch.setattr(calc, "make_mlip_calculator", lambda cfg: EMT())
    monkeypatch.setattr(pool, "release_device_memory", lambda: None)
    monkeypatch.setattr(relaxation, "relax_with_mlip", fake_relax)
    monkeypatch.setattr(relaxation, "RelaxStructureInput", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(relaxation, "CalculatorCache", lambda: None)
    monkeypatch.setattr(neb_mlip, "_model_identifier", lambda mlip: "stand-in")


def test_run_with_stand_in_calculator(catalog, tmp_path, monkeypatch):
    stand_in_mlip(monkeypatch)
    cfg = _config(
        catalog,
        [{"label": "v", "hops": {"entry": "V1", "max_hops": 1}}],
        neb={"n_images": 5, "max_steps": 40, "interpolation": "linear", "fmax_eV_per_A": 0.3},
    )
    summary = json.loads(run_neb_mlip(cfg, tmp_path / "out").read_text())
    (item,) = summary["transitions"]
    if item["state"] == "failed":
        pytest.fail(item["error"])
    assert item["state"] != "qualified"
    record = json.loads((tmp_path / "out" / item["record"]).read_text())
    assert record["magnetic_verdict"] == "not_assessed"
    assert record["transition"]["calculation"]["method_id"].endswith("stand-in")


def test_endpoint_force_growth_threshold_reaches_the_relaxer(catalog, tmp_path, monkeypatch):
    seen = []
    stand_in_mlip(monkeypatch, seen)
    cfg = _config(
        catalog,
        [{"label": "v", "hops": {"entry": "V1", "max_hops": 1}}],
        neb={
            "n_images": 5,
            "max_steps": 40,
            "interpolation": "linear",
            "fmax_eV_per_A": 0.3,
            "endpoint_force_growth_threshold": None,
        },
    )
    run_neb_mlip(cfg, tmp_path / "out")
    assert seen and all(a.relative_increase_threshold is None for a in seen)
    assert NebSettings().endpoint_force_growth_threshold == 0.2


def test_cli_dry_run(catalog, tmp_path):
    from typer.testing import CliRunner

    from matsim_agents.cli import app

    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "mlip": {"backend": "stand-in"},
                "catalog": str(catalog),
                "transitions": [{"label": "v", "hops": {"entry": "V1", "max_hops": 2}}],
            }
        )
    )
    result = CliRunner().invoke(app, ["neb", "mlip", str(path)])
    assert result.exit_code == 0, result.output
    assert "dry" in result.output.lower()


def test_solute_vacancy_hops_type_each_mover(tmp_path):
    """The solute exchanges with the vacancy; a host atom moving in is a plain vacancy hop."""
    spec = CatalogSpec(
        host="Cu", lattice_parameter_A=2.9, supercell=3, solutes=["Ni"], solute_vacancy={}
    )
    generate_catalog(CatalogConfig(catalog=spec), tmp_path)
    entry = next(
        e for e in json.loads((tmp_path / "manifest.json").read_text())["entries"]
        if e["family"] == "solute_vacancy"
    )  # fmt: skip
    pairs = build_transitions(
        _config(tmp_path, [{"label": "sv", "hops": {"entry": entry["label"], "max_hops": 20}}])
    )
    kinds = {}
    for _, pair in pairs:
        (mover,) = pair.transition.mechanism.moving_atom_ids
        index = list(pair.initial.get_array("atom_id")).index(mover)
        kinds.setdefault(pair.initial.get_chemical_symbols()[index], set()).add(
            pair.transition.mechanism.kind
        )
    assert kinds == {"Ni": {"solute_vacancy_exchange"}, "Cu": {"vacancy_hop"}}


def test_run_refuses_a_non_empty_output_directory(catalog, tmp_path, monkeypatch):
    stand_in_mlip(monkeypatch)
    out = tmp_path / "out"
    (out / "old").mkdir(parents=True)
    (out / "old" / neb_mlip.RECORD_NAME).write_text("{}")
    cfg = _config(catalog, [{"label": "v", "hops": {"entry": "V1", "max_hops": 1}}])
    with pytest.raises(NebMlipError, match="not empty"):
        run_neb_mlip(cfg, out)


def test_resume_keeps_finished_transitions_and_redoes_stale_ones(catalog, tmp_path, monkeypatch):
    stand_in_mlip(monkeypatch)
    cfg = _config(
        catalog,
        [{"label": "v", "hops": {"entry": "V1", "max_hops": 1}}],
        neb={"n_images": 5, "max_steps": 40, "interpolation": "linear", "fmax_eV_per_A": 0.3},
    )
    out = tmp_path / "out"
    first = json.loads(run_neb_mlip(cfg, out).read_text())["transitions"]
    record_files = [out / t["record"] for t in first]
    stamps = [p.stat().st_mtime_ns for p in record_files]
    calls = {"n": 0}
    real = neb_mlip._run_one

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(neb_mlip, "_run_one", counting)
    again = json.loads(run_neb_mlip(cfg, out, resume=True).read_text())["transitions"]
    assert calls["n"] == 0  # every transition finished with the same model: nothing recomputed
    assert [p.stat().st_mtime_ns for p in record_files] == stamps
    assert [t["transition_id"] for t in again] == [t["transition_id"] for t in first]
    # A record written by another model is stale: resume recomputes that transition.
    stale = json.loads(record_files[0].read_text())
    stale["model_identifier"] = "older-model"
    record_files[0].write_text(json.dumps(stale))
    run_neb_mlip(cfg, out, resume=True)
    assert calls["n"] == 1
    assert json.loads(record_files[0].read_text())["model_identifier"] == "stand-in"


def test_loader_expands_mlip_and_resolves_paths_against_the_file(catalog, tmp_path, monkeypatch):
    from matsim_agents.workflows.neb_mlip import load_neb_mlip_config

    monkeypatch.setenv("NEB_TEST_LOGDIR", str(tmp_path / "weights"))
    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "cfg"
    config_dir.mkdir()
    write(config_dir / "a.extxyz", read(catalog / "parent.extxyz"))
    path = config_dir / "neb.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "mlip": {
                    "backend": "hydragnn",
                    "logdir": "${NEB_TEST_LOGDIR}",
                    "hydragnn_root": "${ROOT_DIR}",
                    "inference_head": "OMat24",
                },
                "vars": {"ROOT_DIR": "src-tree"},
                "catalog": str(catalog),
                "transitions": [
                    {
                        "label": "s",
                        "mechanism": "vacancy_hop",
                        "structures": {"initial": {"path": "a.extxyz"}, "final": {"entry": "V1"}},
                    }
                ],
            }
        )
    )
    cfg = load_neb_mlip_config(path)
    assert cfg.mlip["logdir"] == str(tmp_path / "weights")
    assert cfg.mlip["hydragnn_root"] == str(config_dir / "src-tree")
    assert cfg.transitions[0].structures.initial.path == config_dir / "a.extxyz"


def test_parent_is_a_prepared_frenkel_recombination_endpoint(tmp_path):
    spec = CatalogSpec(host="Cu", lattice_parameter_A=2.9, supercell=3, vi_pairs={})
    generate_catalog(CatalogConfig(catalog=spec), tmp_path)
    entry = next(
        e for e in json.loads((tmp_path / "manifest.json").read_text())["entries"]
        if e["family"] == "vi_pair"
    )  # fmt: skip
    cfg = _config(
        tmp_path,
        [
            {
                "label": "rec",
                "mechanism": "frenkel_recombination",
                "structures": {
                    "initial": {"entry": entry["label"]},
                    "final": {"path": str(tmp_path / "parent.extxyz"), "state": "pristine"},
                },
            }
        ],
    )
    ((_, pair),) = build_transitions(cfg)
    assert pair.transition.final.defect_config_id == "pristine"


def test_resume_detects_replaced_weights_under_the_same_identifier(catalog, tmp_path, monkeypatch):
    stand_in_mlip(monkeypatch)
    weights = tmp_path / "logdir"
    weights.mkdir()
    (weights / "ft_model.pk").write_bytes(b"v1")
    monkeypatch.setattr(neb_mlip, "_model_files", lambda mlip: [weights / "ft_model.pk"])
    cfg = _config(
        catalog,
        [{"label": "v", "hops": {"entry": "V1", "max_hops": 1}}],
        neb={"n_images": 5, "max_steps": 40, "interpolation": "linear", "fmax_eV_per_A": 0.3},
    )
    out = tmp_path / "out"
    run_neb_mlip(cfg, out)
    calls = {"n": 0}
    real = neb_mlip._run_one

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(neb_mlip, "_run_one", counting)
    run_neb_mlip(cfg, out, resume=True)
    assert calls["n"] == 0
    (weights / "ft_model.pk").write_bytes(b"v2")  # same path and identifier, new weights
    run_neb_mlip(cfg, out, resume=True)
    assert calls["n"] >= 1


def test_resume_refuses_records_outside_the_requested_plan(catalog, tmp_path, monkeypatch):
    stand_in_mlip(monkeypatch)
    cfg = _config(
        catalog,
        [{"label": "v", "hops": {"entry": "V1", "max_hops": 1}}],
        neb={"n_images": 5, "max_steps": 40, "interpolation": "linear", "fmax_eV_per_A": 0.3},
    )
    out = tmp_path / "out"
    run_neb_mlip(cfg, out)
    (out / "old-label").mkdir()
    (out / "old-label" / neb_mlip.RECORD_NAME).write_text("{}")
    with pytest.raises(NebMlipError, match="outside the requested transitions"):
        run_neb_mlip(cfg, out, resume=True)


def test_failed_model_load_leaves_no_stale_record(catalog, tmp_path, monkeypatch):
    import matsim_agents.backends.mlip.calculator as calc

    stand_in_mlip(monkeypatch)
    cfg = _config(
        catalog,
        [{"label": "v", "hops": {"entry": "V1", "max_hops": 1}}],
        neb={"n_images": 5, "max_steps": 40, "interpolation": "linear", "fmax_eV_per_A": 0.3},
    )
    out = tmp_path / "out"
    first = json.loads(run_neb_mlip(cfg, out).read_text())["transitions"]
    record = out / first[0]["record"]
    stale = json.loads(record.read_text())
    stale["model_identifier"] = "older-model"
    record.write_text(json.dumps(stale))

    def broken(cfg):
        raise RuntimeError("cannot load the new model")

    monkeypatch.setattr(calc, "make_mlip_calculator", broken)
    summary = json.loads(run_neb_mlip(cfg, out, resume=True).read_text())["transitions"]
    assert summary[0]["state"] == "failed"
    assert not record.exists()  # the old model's barrier is no longer readable downstream


def test_cli_dispatch_exits_nonzero_when_a_transition_fails(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from matsim_agents.cli import app

    out = tmp_path / "out"
    out.mkdir()
    summary = out / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "transitions": [
                    {"label": "ok", "state": "converged"},
                    {"label": "v-hop", "state": "failed", "error": "RuntimeError: x"},
                ]
            }
        )
    )
    monkeypatch.setattr(neb_mlip, "load_neb_mlip_config", lambda c: object())
    monkeypatch.setattr(neb_mlip, "plan_neb_mlip", lambda cfg: {})
    monkeypatch.setattr(neb_mlip, "run_neb_mlip", lambda cfg, o, resume=False: summary)
    cfg = tmp_path / "neb.yaml"
    cfg.write_text("{}\n")
    r = CliRunner().invoke(app, ["neb", "mlip", str(cfg), "--dispatch", "--out", str(out)])
    assert r.exit_code == 1, r.output
    assert "v-hop" in r.output
