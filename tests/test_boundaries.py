"""外部模型、测试进程和评测参数的边界行为。"""
import subprocess
from types import SimpleNamespace

import pytest

from testfixer.agent import AgentRunState, DiagnosticAgent, RepairAgent
from testfixer.cli import main
from testfixer.llm import OpenAICompatibleClient
from testfixer.runtime.validation import validate_result
from testfixer.schemas import ModelResponse, PatchProposal
from testfixer.tools.testing import run_tests


def _client(calls=None, tokens=15):
    message = SimpleNamespace(tool_calls=calls, content='{"diff":"a","rationale":"b"}')
    answer = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(total_tokens=tokens),
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: answer)))
    return OpenAICompatibleClient(model="fake", client=client, load_env=False)


def test_duplicate_tool_ids_reject_the_entire_batch():
    call = SimpleNamespace(id="same", function=SimpleNamespace(name="get_repo_status", arguments="{}"))
    result = _client([call, call]).complete([], response_kind="patch")
    assert result.error["code"] == "INVALID_TOOL_ARGUMENTS"
    assert result.usage.total_tokens == 15
    assert not result.tool_calls and not result.patch


@pytest.mark.parametrize("calls", [True, [{}], [SimpleNamespace(function=SimpleNamespace(name=" "))]])
def test_malformed_calls_are_not_treated_as_a_final_patch(calls):
    result = _client(calls).complete([], response_kind="patch")
    assert result.error["code"] == "INVALID_TOOL_ARGUMENTS"
    assert result.patch is None


@pytest.mark.parametrize("tokens", [-2, True, "unknown"])
def test_bad_usage_does_not_lose_the_patch_or_claim_complete_accounting(tokens):
    agent = DiagnosticAgent(_client(tokens=tokens))
    result = agent.diagnose_once(task="fix", test_command="pytest", test_result={})
    assert result.patch is not None and result.usage is None
    assert agent.usage_missing_calls == 1


@pytest.mark.parametrize(("xml", "exit_code", "code"), [
    ("", 0, "JUNIT_INVALID"),
    ('<testcase name="x" time="NaN"/>', 0, "JUNIT_INVALID"),
    ('<testcase name="x" time="oops"/>', 0, "JUNIT_INVALID"),
    ('<testcase name="x"><error/></testcase>', 0, "JUNIT_INVALID"),
    ('<testcase name="x"/>', 1, "JUNIT_INVALID"),
    ('<testcase name="x"><skipped/></testcase>', 0, "ALL_SKIPPED"),
])
def test_unusable_reports_do_not_pass(tmp_path, monkeypatch, xml, exit_code, code):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)

    def fake_container(*args, junit):
        junit.write_text(f"<testsuite>{xml}</testsuite>", encoding="utf-8")
        return subprocess.CompletedProcess([], exit_code, stdout="", stderr="")

    monkeypatch.setenv("TESTFIXER_TEST_BACKEND", "docker")
    monkeypatch.setattr("testfixer.tools.testing.run_container", fake_container)
    result = run_tests(tmp_path, "pytest -q")
    assert result["status"] != "passed"
    assert result["error"]["code"] == code


@pytest.mark.parametrize(("after", "expected"), [
    (["passed"], "verification_incomplete"),
    (["passed", "skipped"], "verification_incomplete"),
    (["passed", "passed", "passed"], "verified"),
])
def test_duplicate_test_names_preserve_coverage(after, expected):
    def report(outcomes):
        cases = [{"name": "check", "classname": "module", "outcome": o} for o in outcomes]
        return {"status": "passed", "data": {"testcases": cases}}

    state = AgentRunState("run", ".", "task", "pytest", "L2")
    status, _ = validate_result(state, report(["passed", "passed"]), report(after), offline=False)
    assert status == expected


def test_timeout_after_patch_is_not_feedback_for_another_attempt(tmp_path, monkeypatch):
    results = iter([{"status": "test_failed"}, {"status": "timeout", "error": {"code": "TIMEOUT"}}])
    agent = DiagnosticAgent(_client(), repo_path=tmp_path)
    proposal = ModelResponse(status="success", duration_seconds=0, patch=PatchProposal(diff="diff", rationale="fix"))
    monkeypatch.setattr(agent, "diagnose_once", lambda **kw: proposal)
    monkeypatch.setattr("testfixer.agent.apply_patch", lambda *_: {"status": "success", "data": {"files": []}})
    state = RepairAgent(agent, test_runner=lambda *_: next(results)).run(task="fix", test_command="pytest", dry_run=False)
    assert state.status == "infrastructure_failure" and state.attempts == 1
    assert state.report["error"]["code"] == "TIMEOUT"


@pytest.mark.parametrize("invalid", [["--jobs", "0"], ["--task-id", "unknown"], ["--mode", "L1", "--mode", "L1"]])
def test_bad_plan_leaves_no_experiment_directory(tmp_path, invalid):
    output = tmp_path / "results"
    assert main(["benchmark", "--file", "benchmarks/tasks-expanded-v3.jsonl", "--output", str(output), *invalid]) == 2
    assert not output.exists()
