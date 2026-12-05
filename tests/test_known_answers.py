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

"""Known-answer benchmark: replay tier, grader, ledger verdicts, replayer, and CLI."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from matsim_agents.execution.ledger import EvidenceLedger
from matsim_agents.workflows.evaluation.known_answers import (
    REPLAYER,
    KnownAnswerSuite,
    load_suite,
    run_known_answers,
)

SUITE = Path(__file__).resolve().parents[1] / "benchmarks" / "known_answers"


@pytest.fixture(scope="module")
def replay_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("known-answers")
    ledger = EvidenceLedger(output / "ledger.jsonl")
    return run_known_answers(SUITE, tier="replay", output_dir=output, ledger=ledger), ledger


def _copy_suite(tmp_path: Path) -> Path:
    suite = tmp_path / "suite"
    shutil.copytree(SUITE, suite, ignore=shutil.ignore_patterns("record.py", "__pycache__"))
    return suite


def test_suite_lists_five_cases_with_contracts_and_recordings():
    suite = load_suite(SUITE)
    assert len(suite.cases) == 5
    for case in suite.cases:
        assert (SUITE / case.contract).is_file()
        assert list((SUITE / "replay" / case.case_id).glob("relax-*/pw.out"))


def test_replay_tier_passes_every_case(replay_run):
    result, _ = replay_run
    assert result.tier == "replay"
    assert [v.case_id for v in result.verdicts] == [c.case_id for c in load_suite(SUITE).cases]
    assert result.passed, {v.case_id: v.reasons for v in result.verdicts if not v.passed}


def test_step_limited_case_is_graded_inconclusive(replay_run):
    result, _ = replay_run
    verdict = next(v for v in result.verdicts if v.case_id == "si-step-limited")
    assert verdict.status.value == "inconclusive"
    assert verdict.passed


def test_verdicts_are_ledger_decisions_citing_evidence(replay_run):
    result, ledger = replay_run
    decisions = {d.subject: d for d in ledger.decisions() if d.action.startswith("known_answer_")}
    assert set(decisions) == {v.case_id for v in result.verdicts}
    for verdict in result.verdicts:
        decision = decisions[verdict.case_id]
        assert decision.decision_id == verdict.decision_id
        assert decision.action == "known_answer_pass"
        assert decision.evidence_ids and set(decision.evidence_ids) == set(verdict.evidence_ids)
        assert all(ledger.get(eid) is not None for eid in decision.evidence_ids)
        assert not ledger.problems(decision)


def test_grader_fails_a_wrong_answer(tmp_path):
    suite = _copy_suite(tmp_path)
    data = yaml.safe_load((suite / "cases.yaml").read_text())
    case = next(c for c in data["cases"] if c["case_id"] == "si-diamond-vs-beta-tin")
    case["expected_ground_state"] = "Si-beta-tin.vasp"
    (suite / "cases.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    result = run_known_answers(
        suite, tier="replay", output_dir=tmp_path / "out", cases=["si-diamond-vs-beta-tin"]
    )
    (verdict,) = result.verdicts
    assert not result.passed
    assert any("ground state Si-diamond.vasp" in reason for reason in verdict.reasons)
    ledger = EvidenceLedger(Path(result.run_dir) / "known-answer-ledger.jsonl")
    assert [d.action for d in ledger.decisions() if d.subject == verdict.case_id] == [
        "known_answer_fail"
    ]


@pytest.mark.parametrize("case_id", ["sic-3c-on-hull", "sic-rocksalt-above-hull"])
def test_grader_checks_the_hull_answer(tmp_path, case_id):
    suite = _copy_suite(tmp_path)
    data = yaml.safe_load((suite / "cases.yaml").read_text())
    case = next(c for c in data["cases"] if c["case_id"] == case_id)
    case["expected_on_hull"] = not case["expected_on_hull"]
    (suite / "cases.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    (verdict,) = run_known_answers(
        suite, tier="replay", output_dir=tmp_path / "out", cases=[case_id]
    ).verdicts
    assert not verdict.passed
    assert [r for r in verdict.reasons if r.endswith("the hull")]


def test_grader_fails_a_conclusion_with_the_wrong_hull_relation(tmp_path, monkeypatch):
    from matsim_agents.workflows.evaluation import known_answers

    real = known_answers.run_characterization

    def on_hull_conclusion(contract, **kwargs):
        report = real(contract, **kwargs)
        wrong = "SiC (SiC-rocksalt.vasp) is on the convex hull of the declared phases."
        return report.model_copy(update={"conclusion": wrong})

    monkeypatch.setattr(known_answers, "run_characterization", on_hull_conclusion)
    (verdict,) = run_known_answers(
        SUITE, tier="replay", output_dir=tmp_path, cases=["sic-rocksalt-above-hull"]
    ).verdicts
    assert verdict.reasons == [
        "conclusion places the structure on the hull: True, above it: False; "
        "expected above the hull"
    ]


def test_grader_fails_a_conclusion_that_ranks_the_wrong_structure_lowest(tmp_path, monkeypatch):
    from matsim_agents.workflows.evaluation import known_answers

    real = known_answers.run_characterization

    def inverted_conclusion(contract, **kwargs):
        report = real(contract, **kwargs)
        wrong = "Si-beta-tin.vasp is the lowest-energy phase, below Si-diamond.vasp."
        return report.model_copy(update={"conclusion": wrong})

    monkeypatch.setattr(known_answers, "run_characterization", inverted_conclusion)
    (verdict,) = run_known_answers(
        SUITE, tier="replay", output_dir=tmp_path, cases=["si-diamond-vs-beta-tin"]
    ).verdicts
    assert verdict.reasons == [
        "ground state Si-diamond.vasp, conclusion names ['Si-beta-tin.vasp', "
        "'Si-diamond.vasp'], expected Si-diamond.vasp"
    ]


def test_each_run_uses_a_fresh_directory(tmp_path):
    first = run_known_answers(SUITE, tier="replay", output_dir=tmp_path, cases=["si-step-limited"])
    second = run_known_answers(SUITE, tier="replay", output_dir=tmp_path, cases=["si-step-limited"])
    assert first.run_dir != second.run_dir
    assert Path(first.run_dir).parent == Path(second.run_dir).parent == tmp_path.resolve()
    assert second.passed


def test_invalid_tier_is_rejected_before_running(tmp_path):
    with pytest.raises(ValueError, match="tier"):
        run_known_answers(SUITE, tier="cloud", output_dir=tmp_path / "out")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="live tier only"):
        run_known_answers(SUITE, tier="replay", output_dir=tmp_path / "out", launcher=["x"])
    assert not (tmp_path / "out").exists()


def test_live_tier_uses_the_launcher_override(tmp_path):
    suite = _copy_suite(tmp_path)
    contract_path = suite / "contracts" / "si-step-limited.yaml"
    contract = yaml.safe_load(contract_path.read_text())
    original = contract["methods"]["dft"]["pseudo_dir"]
    pseudo = str(suite / "replay" / "pseudopotentials")
    contract["methods"]["dft"]["pseudo_dir"] = pseudo
    contract_path.write_text(yaml.safe_dump(contract, sort_keys=False))
    fake = tmp_path / "fake_pw.py"
    replay = suite / "replay" / "si-step-limited"
    fake.write_text(
        "import runpy, sys\n"
        f"sys.argv = [sys.argv[0], {str(replay)!r}, *sys.argv[1:], {original!r}, {pseudo!r}]\n"
        f"runpy.run_path({str(REPLAYER)!r}, run_name='__main__')\n"
    )
    result = run_known_answers(
        suite,
        tier="live",
        output_dir=tmp_path / "out",
        cases=["si-step-limited"],
        launcher=[sys.executable, str(fake), "{work_dir}", "{input}"],
    )
    assert result.tier == "live" and result.passed


def test_replay_rejects_non_path_input_changes_with_relocated_pseudopotentials(tmp_path):
    recorded = SUITE / "replay" / "si-step-limited" / "relax-dft-000"
    work = tmp_path / recorded.name
    work.mkdir()
    original = "/global/common/software/nersc9/espresso/pseudo"
    pseudo = str(tmp_path / "pseudo")
    input_path = work / "pw.in"
    input_path.write_text(
        (recorded / "pw.in")
        .read_text()
        .replace(original, pseudo)
        .replace("ecutwfc     = 45", "ecutwfc     = 46")
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(REPLAYER),
            str(recorded.parent),
            str(work),
            str(input_path),
            original,
            pseudo,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0 and "differs from the recorded" in proc.stderr


def test_replay_fails_if_synthetic_pseudopotential_is_missing(tmp_path):
    suite = _copy_suite(tmp_path)
    (suite / "replay" / "pseudopotentials" / "Si.pbe-nl-rrkjus_psl.1.0.0.UPF").unlink()
    result = run_known_answers(
        suite, tier="replay", output_dir=tmp_path / "out", cases=["si-step-limited"]
    )
    assert not result.passed
    assert result.verdicts[0].status.value == "failed_infrastructure"
    assert any("pseudopotential" in reason.lower() for reason in result.verdicts[0].reasons)


def test_out_of_window_observable_fails(tmp_path):
    suite = _copy_suite(tmp_path)
    data = yaml.safe_load((suite / "cases.yaml").read_text())
    case = next(c for c in data["cases"] if c["case_id"] == "si-lattice-constant")
    lattice = next(o for o in case["observables"] if o.get("lattice_constant"))
    lattice["minimum"], lattice["maximum"] = 5.0, 5.1
    (suite / "cases.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    result = run_known_answers(
        suite, tier="replay", output_dir=tmp_path / "out", cases=["si-lattice-constant"]
    )
    (verdict,) = result.verdicts
    assert not verdict.passed
    assert any(reason.startswith("lattice_constant(") for reason in verdict.reasons)


def test_unknown_case_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown known-answer cases"):
        run_known_answers(SUITE, tier="replay", output_dir=tmp_path, cases=["nope"])


def test_suite_rejects_duplicate_case_ids():
    case = load_suite(SUITE).cases[0].model_dump()
    with pytest.raises(ValueError, match="unique"):
        KnownAnswerSuite(suite_id="dup", cases=[case, case])


@pytest.mark.parametrize("work_dir", [".", "runs/nested"])
def test_recorder_rejects_a_work_directory_inside_the_suite(work_dir):
    proc = subprocess.run(
        [sys.executable, str(SUITE / "record.py"), work_dir, "--pw-x", "/nonexistent/pw.x"],
        cwd=SUITE,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0 and "is inside the suite" in proc.stderr
    assert not (SUITE / "runs").exists()


def test_recorder_resolves_a_relative_pw_x_from_the_invocation_directory(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("record", SUITE / "record.py")
    record = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(record)
    (tmp_path / "bin").mkdir()
    exe = tmp_path / "bin" / "pw.x"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    assert record.resolve_executable("./bin/pw.x") == str(exe.resolve())
    assert record.resolve_executable("sh") == str(Path(shutil.which("sh")).resolve())
    with pytest.raises(SystemExit, match="not found"):
        record.resolve_executable("./bin/missing")


def test_replayer_rejects_a_changed_input(tmp_path):
    recorded = next((SUITE / "replay" / "si-lattice-constant").glob("relax-*"))
    work = tmp_path / recorded.name / "calculations" / "qe"
    work.mkdir(parents=True)
    changed = work / "pw.in"
    changed.write_text(recorded.joinpath("pw.in").read_text().replace("45", "46", 1))
    replay_dir = str(recorded.parent)

    proc = subprocess.run(
        [sys.executable, str(REPLAYER), replay_dir, str(work), str(changed)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0 and "differs from the recorded" in proc.stderr

    changed.write_text(recorded.joinpath("pw.in").read_text())
    proc = subprocess.run(
        [sys.executable, str(REPLAYER), replay_dir, str(work), str(changed)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout == recorded.joinpath("pw.out").read_text()


def test_replayer_uses_the_nearest_step_directory(tmp_path):
    recorded = SUITE / "replay" / "si-diamond-vs-beta-tin"
    work = tmp_path / "relax-dft-000" / "run" / "relax-dft-001" / "calculations" / "qe"
    work.mkdir(parents=True)
    pw_in = work / "pw.in"
    pw_in.write_text((recorded / "relax-dft-001" / "pw.in").read_text())

    proc = subprocess.run(
        [sys.executable, str(REPLAYER), str(recorded), str(work), str(pw_in)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == (recorded / "relax-dft-001" / "pw.out").read_text()


def test_cli_exit_codes(tmp_path):
    from typer.testing import CliRunner

    from matsim_agents.cli import app

    ok = CliRunner().invoke(
        app,
        ["benchmark", "known-answers", "--case", "si-step-limited", "-o", str(tmp_path / "a")],
    )
    assert ok.exit_code == 0, ok.output
    assert "PASS si-step-limited" in ok.output

    suite = _copy_suite(tmp_path)
    data = yaml.safe_load((suite / "cases.yaml").read_text())
    data["cases"][-1]["expected_status"] = "sufficiently_characterized"
    (suite / "cases.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    bad = CliRunner().invoke(
        app,
        [
            "benchmark",
            "known-answers",
            str(suite),
            "--case",
            data["cases"][-1]["case_id"],
            "-o",
            str(tmp_path / "b"),
        ],
    )
    assert bad.exit_code == 1
    assert "FAIL" in bad.output

    tier = CliRunner().invoke(app, ["benchmark", "known-answers", "--tier", "cloud"])
    assert tier.exit_code != 0
