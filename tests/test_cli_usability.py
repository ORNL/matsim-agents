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

"""Tests for repository-wide CLI usability guarantees."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from matsim_agents.cli import app, system
from matsim_agents.cli._app import package_version


def _help_text() -> str:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    # Typer colors help on CI (GITHUB_ACTIONS), splitting option names with ANSI codes.
    return re.sub(r"\x1b\[[0-9;]*m", "", result.output)


def test_cli_help_does_not_load_langgraph_or_print_warnings():
    probe = (
        "import sys; from matsim_agents.cli import app; "
        "from typer.testing import CliRunner; "
        "assert CliRunner().invoke(app, ['--help']).exit_code == 0; "
        "print(sorted(m for m in ('langgraph', 'langchain_core') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-W", "default", "-c", probe],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
    assert "Warning" not in result.stderr


def test_root_help_and_version_are_available_without_a_command():
    runner = CliRunner()
    help_text = _help_text()
    assert "validate" in help_text and "objective" in help_text
    assert "--debug" in help_text

    version_result = runner.invoke(app, ["--version"])
    assert version_result.exit_code == 0, version_result.output
    assert version_result.output.strip() == package_version()


def test_doctor_json_does_not_load_or_run_a_workflow(monkeypatch):
    class Capability:
        def __init__(self, kind, name, available, missing=()):
            self.kind = kind
            self.name = name
            self.available = available
            self.missing = missing

        def model_dump(self, mode="json"):
            return {
                "kind": self.kind,
                "name": self.name,
                "available": self.available,
                "missing": list(self.missing),
            }

    monkeypatch.setattr(
        system,
        "check_all",
        lambda: [Capability("mlip", "mace", True), Capability("llm", "openai", False, ("key",))],
    )
    result = CliRunner().invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["python_supported"] is True
    assert report["backends"]["mlip"] == {"available": 1, "configured": 1}
    assert report["required"] == {}


def test_doctor_required_backend_failure_is_explicit(monkeypatch):
    class Capability:
        kind = "llm"
        name = "openai"
        available = False
        missing = ("env OPENAI_API_KEY",)

        def model_dump(self, mode="json"):
            return {
                "kind": self.kind,
                "name": self.name,
                "available": False,
                "missing": list(self.missing),
            }

    monkeypatch.setattr(system, "check_all", lambda: [Capability()])
    result = CliRunner().invoke(app, ["doctor", "--require", "openai"])
    assert result.exit_code == 1


def test_unhandled_configuration_error_is_friendly(tmp_path):
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("{}\n")
    result = CliRunner().invoke(app, ["run", str(invalid)])
    assert result.exit_code == 2
    assert "Error:" in result.output
    assert "--debug" in result.output
    assert "Traceback" not in result.output

    debug_result = CliRunner().invoke(app, ["--debug", "run", str(invalid)])
    assert debug_result.exit_code != 0
    assert debug_result.exception is not None


def test_validation_errors_list_one_line_per_field(tmp_path):
    invalid = tmp_path / "relax.yaml"
    invalid.write_text("mode: bogus\nstructure_path: 5\nmax_steps: -1\n")
    result = CliRunner().invoke(app, ["validate", str(invalid)])
    assert result.exit_code == 2
    assert "invalid ScientificRelaxationConfig (3 problem(s)):" in result.output
    assert "  mode: Input should be 'mlip', 'dft' or 'mlip-dft'" in result.output
    assert "  structure_path: Input should be a valid string" in result.output
    assert "  max_steps: Input should be greater than or equal to 1" in result.output


def test_config_init_copies_templates_without_overwriting(tmp_path):
    from matsim_agents.cli.config_tools import CONFIG_KINDS, REPO

    runner = CliRunner()
    listed = runner.invoke(app, ["config", "list"])
    assert listed.exit_code == 0
    for kind, (_, example, _) in CONFIG_KINDS.items():
        assert kind in listed.output
        assert (REPO / example).is_file(), example
    target = tmp_path / "relax.yaml"
    created = runner.invoke(app, ["config", "init", "relax", str(target)])
    assert created.exit_code == 0, created.output
    assert "matsim-agents run" in created.output
    assert target.read_text() == (REPO / CONFIG_KINDS["relax"][1]).read_text()
    again = runner.invoke(app, ["config", "init", "relax", str(target)])
    assert again.exit_code != 0
    assert "refusing to overwrite" in again.output
    unknown = runner.invoke(app, ["config", "init", "nope", str(tmp_path / "x.yaml")])
    assert unknown.exit_code == 2


def test_config_schema_exports_every_kind(tmp_path):
    from matsim_agents.cli.config_tools import CONFIG_KINDS

    runner = CliRunner()
    for kind in CONFIG_KINDS:
        result = runner.invoke(app, ["config", "schema", kind])
        assert result.exit_code == 0, (kind, result.output)
        assert "properties" in json.loads(result.output)
    written = tmp_path / "relax.schema.json"
    assert runner.invoke(app, ["config", "schema", "relax", "-o", str(written)]).exit_code == 0
    assert json.loads(written.read_text())["title"] == "ScientificRelaxationConfig"


_STRUCTURE = Path(__file__).resolve().parents[1] / "examples/characterization/structures"


def _run_with(monkeypatch, tmp_path, text, module, entry, result):
    from matsim_agents.workflows import runner

    monkeypatch.setattr(module, entry, lambda cfg: result)
    monkeypatch.setattr(runner, "backend_blockers", lambda names: [])
    config = tmp_path / "config.yaml"
    config.write_text(text)
    args = ["run", str(config), "--runs-dir", str(tmp_path / "runs")]
    invoked = CliRunner().invoke(app, args)
    run_id = next(iter((tmp_path / "runs").iterdir())).name
    shown = CliRunner().invoke(app, ["evidence", run_id, "--runs-dir", str(tmp_path / "runs")])
    assert shown.exit_code == 0, shown.output
    return invoked, json.loads(shown.output)


def test_relax_run_records_a_summary_and_evidence(monkeypatch, tmp_path):
    from matsim_agents.core.contracts import EvidenceLevel, WorkflowStatus
    from matsim_agents.workflows import relaxation
    from matsim_agents.workflows.relaxation import (
        RelaxationMode,
        RelaxationStageResult,
        ScientificRelaxationResult,
    )

    result = ScientificRelaxationResult(
        run_id="r1",
        run_directory=str(tmp_path / "run"),
        mode=RelaxationMode.MLIP,
        status=WorkflowStatus.COMPLETE,
        stages=[
            RelaxationStageResult(
                stage="mlip",
                backend="mace",
                evidence_level=EvidenceLevel.MLIP_RELAXATION,
                input_structure_path="in.cif",
                energy_eV=-12.5,
                max_force_eV_per_A=0.01,
                steps=40,
                converged=True,
            )
        ],
        final_structure_path="out.cif",
    )
    text = (
        f"mode: mlip\nstructure_path: {_STRUCTURE / 'MgO-rocksalt.vasp'}\nmlip:\n  backend: mace\n"
    )
    invoked, record = _run_with(monkeypatch, tmp_path, text, relaxation, "run_relaxation", result)
    assert invoked.exit_code == 0, invoked.output
    assert "complete" in invoked.output
    assert record["state"] == "complete"
    assert record["native_run_directory"] == str(tmp_path / "run")
    assert record["summary"]["final_structure_path"] == "out.cif"
    assert record["summary"]["stages"] == [{"stage": "mlip", "converged": True, "energy_eV": -12.5}]


def test_llm_check_run_reports_failed_stages(monkeypatch, tmp_path):
    from matsim_agents.core.contracts import WorkflowStatus
    from matsim_agents.workflows import llm_check
    from matsim_agents.workflows.llm_check import LLMCheckResult

    result = LLMCheckResult(
        run_id="c1",
        run_directory=str(tmp_path / "run"),
        status=WorkflowStatus.FAILED,
        provider="vllm",
        model="qwen",
        stages={"server": True, "chat": False},
        failure_reason="chat timed out",
    )
    text = "provider: vllm\nmodel: qwen\n"
    invoked, record = _run_with(monkeypatch, tmp_path, text, llm_check, "run_llm_check", result)
    assert invoked.exit_code == 1
    assert "Failed: chat timed out" in invoked.output
    assert record["state"] == "failed"
    assert record["summary"]["stages"] == {"server": True, "chat": False}


def test_debate_run_points_to_the_native_run(monkeypatch, tmp_path):
    from matsim_agents.core.contracts import WorkflowStatus
    from matsim_agents.workflows import debate
    from matsim_agents.workflows.debate import ScientificDebateResult

    result = ScientificDebateResult(
        run_id="d1",
        run_directory=str(tmp_path / "run"),
        status=WorkflowStatus.COMPLETE,
        hypothesis="NbTaO5 is stable",
        rounds_completed=2,
        turns=[],
        verdicts=[],
        synthesis="",
        transcript_path=str(tmp_path / "run" / "transcript.md"),
        contributions_path=str(tmp_path / "run" / "contributions.jsonl"),
    )
    text = (
        "hypothesis: NbTaO5 is stable\nrounds: 2\n"
        "participants:\n"
        "  - {name: a, provider: vllm, model: m-a, base_url: 'http://a:8000/v1'}\n"
        "  - {name: b, provider: vllm, model: m-b, base_url: 'http://b:8000/v1'}\n"
    )
    invoked, record = _run_with(
        monkeypatch, tmp_path, text, debate, "run_scientific_debate", result
    )
    assert invoked.exit_code == 0, invoked.output
    assert "Native run:" in invoked.output
    assert record["summary"]["rounds_completed"] == 2


def test_every_registered_tool_module_has_a_main():
    import ast
    from importlib.util import find_spec

    from matsim_agents.cli.tools import TOOLS

    for name, (module, _) in TOOLS.items():
        spec = find_spec(module)
        assert spec is not None and spec.origin, (name, module)
        tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
        assert any(
            isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body
        ), (name, module)


@pytest.mark.parametrize("takes_argv", [True, False])
def test_tools_run_passes_arguments_and_exit_code(monkeypatch, takes_argv):
    import types

    from matsim_agents.cli import tools

    seen = {}
    if takes_argv:

        def main(argv=None):
            seen["args"], seen["prog"] = argv, sys.argv[0]
            return 3

    else:

        def main():
            seen["args"], seen["prog"] = sys.argv[1:], sys.argv[0]
            return 3

    fake = types.ModuleType("fake_tool")
    fake.main = main
    monkeypatch.setitem(tools.TOOLS, "fake", ("fake_tool", "test tool"))
    monkeypatch.setitem(sys.modules, "fake_tool", fake)
    result = CliRunner().invoke(app, ["tools", "run", "fake", "--dataset", "d.json", "--help"])
    assert result.exit_code == 3
    assert seen == {
        "args": ["--dataset", "d.json", "--help"],
        "prog": "matsim-agents tools run fake",
    }


def test_tools_list_and_unknown_tool():
    runner = CliRunner()
    listed = runner.invoke(app, ["tools", "list"])
    assert listed.exit_code == 0
    assert "finetune-mace" in listed.output
    unknown = runner.invoke(app, ["tools", "run", "nope"])
    assert unknown.exit_code == 2
    assert "unknown tool 'nope'" in unknown.output


def test_shell_completion_is_offered():
    help_text = _help_text()
    assert "--install-completion" in help_text
    assert "--show-completion" in help_text


def test_config_init_never_overwrites_a_file_created_concurrently(monkeypatch, tmp_path):
    target = tmp_path / "relax.yaml"
    target.write_text("another process's config\n")
    # Pretend the file appeared after any existence check.
    monkeypatch.setattr(Path, "exists", lambda self: False)
    result = CliRunner().invoke(app, ["config", "init", "relax", str(target)])
    assert result.exit_code != 0
    assert "refusing to overwrite" in result.output
    assert target.read_text() == "another process's config\n"


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CalledProcessError(7, ["python", "-m", "mace.cli.run_train"]),
        RuntimeError("MACE produced no model"),
    ],
)
def test_tool_execution_failures_exit_1(monkeypatch, failure):
    import types

    from matsim_agents.cli import tools

    def main(argv=None):
        raise failure

    fake = types.ModuleType("failing_tool")
    fake.main = main
    monkeypatch.setitem(tools.TOOLS, "failing", ("failing_tool", "test tool"))
    monkeypatch.setitem(sys.modules, "failing_tool", fake)
    result = CliRunner().invoke(app, ["tools", "run", "failing"])
    assert result.exit_code == 1, result.output
    assert "tool 'failing' failed" in result.output
    assert "Traceback" not in result.output
    debug = CliRunner().invoke(app, ["--debug", "tools", "run", "failing"])
    assert debug.exception is failure


@pytest.mark.parametrize("code,expected", [("missing dft block", 2), (0, 0), (2, 2)])
def test_tool_system_exits_keep_distinct_exit_codes(monkeypatch, code, expected):
    import types

    from matsim_agents.cli import tools

    def main(argv=None):
        raise SystemExit(code)

    fake = types.ModuleType("exiting_tool")
    fake.main = main
    monkeypatch.setitem(tools.TOOLS, "exiting", ("exiting_tool", "test tool"))
    monkeypatch.setitem(sys.modules, "exiting_tool", fake)
    result = CliRunner().invoke(app, ["tools", "run", "exiting"])
    assert result.exit_code == expected, result.output
    if isinstance(code, str):
        assert "Configuration error: missing dft block" in result.output
    if expected == 2:
        debug = CliRunner().invoke(app, ["--debug", "tools", "run", "exiting"])
        assert isinstance(debug.exception, SystemExit)
