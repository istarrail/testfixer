import pytest

from testfixer.agent import AgentBudget, DiagnosticAgent, RepairAgent
from testfixer.schemas import ModelResponse, PatchProposal


def _patch_response():
    return ModelResponse(status="success", duration_seconds=0, patch=PatchProposal(diff="diff --git a/src/x.py b/src/x.py\n--- a/src/x.py\n+++ b/src/x.py\n@@ -1 +1 @@\n-x\n+y\n", evidence=[], rationale="fix"))


class StubAgent(DiagnosticAgent):
    def __init__(self, repo_path, results):
        self.repo_path = repo_path
        self.results = iter(results)

    def diagnose_once(self, **kwargs):
        return _patch_response()


def result(status, failed=(), errors=()):
    return {"status": status, "data": {"failed_tests": list(failed), "error_tests": list(errors)}}


def test_dry_run_preserves_patch_and_state(tmp_path, monkeypatch):
    agent = StubAgent(tmp_path, [])
    calls = iter([result("test_failed", ["test_x"]), result("test_failed", ["test_x"])])
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: next(calls))
    state = RepairAgent(agent).run(task="fix", test_command="pytest tests/test_x.py -q", mode="L2", dry_run=True)
    assert state.status == "dry_run"
    assert state.report["patch"]["diff"].startswith("diff --git")
    assert state.attempts == 1


def test_existing_baseline_failures_are_not_new_regressions(tmp_path, monkeypatch):
    agent = StubAgent(tmp_path, [])
    calls = iter([
        result("test_failed", ["known_failure"]),
        result("test_failed", ["known_failure"]),
    ])
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: next(calls))
    state = RepairAgent(agent).run(task="fix", test_command="pytest tests/test_x.py -q", full_test_command="pytest tests -q", mode="L2", dry_run=True)
    assert state.baseline_failures == ["known_failure"]
    assert state.report["new_regressions"] == []


def test_budget_stops_before_model_call(tmp_path, monkeypatch):
    agent = StubAgent(tmp_path, [])
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: result("test_failed", ["x"]))
    state = RepairAgent(agent, budget=AgentBudget(max_rounds=0)).run(task="fix", test_command="pytest tests/test_x.py -q", mode="L2", dry_run=True)
    assert state.status == "budget_exhausted"
    assert state.attempts == 0


def test_target_only_pass_is_not_full_validation(tmp_path, monkeypatch):
    calls = iter([result("test_failed", ["test_x"]), result("passed")])
    agent = StubAgent(tmp_path, [])
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: next(calls))
    monkeypatch.setattr("testfixer.agent.apply_patch", lambda *args, **kwargs: {"status": "success", "data": {"files": []}})
    state = RepairAgent(agent).run(task="fix", test_command="pytest tests/test_x.py::test_x -q", target_test="tests/test_x.py::test_x", dry_run=False)
    assert state.status == "verification_incomplete"
    assert not state.report["full_validation"]
    assert [item["kind"] for item in state.test_results] == ["target", "target"]


def test_rejected_patch_with_null_data_is_reported(tmp_path, monkeypatch):
    failure = result("test_failed", ["test_x"])
    failure["data"]["evidence_symbols"] = ["target_symbol"]
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: failure)
    monkeypatch.setattr("testfixer.agent.apply_patch", lambda *args, **kwargs: {"status": "error", "data": None, "error": {"code": "INVALID_PATCH"}})
    state = RepairAgent(StubAgent(tmp_path, [])).run(task="fix", test_command="pytest", mode="L1", dry_run=False)
    assert state.attempts == 1
    assert state.test_results[-1]["result"]["observation"]["code"] == "INVALID_PATCH"
    assert state.test_results[-1]["result"]["data"] == failure["data"]


def test_target_file_known_baseline_failure_does_not_block_full_validation(tmp_path, monkeypatch):
    agent = StubAgent(tmp_path, [])
    calls = iter([
        result("test_failed", ["test_other"]),  # 全量测试的基线失败集 B
        result("test_failed", ["test_other"]),  # 复现目标失败
        result("passed"),                       # 应用补丁后运行目标测试
        result("test_failed", ["test_other"]),  # 目标文件仍有已知失败
        result("passed"),                       # 执行全量验证
    ])
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: next(calls))
    monkeypatch.setattr("testfixer.agent.apply_patch", lambda *args, **kwargs: {"status": "success", "data": {"files": []}})
    state = RepairAgent(agent).run(task="fix", test_command="pytest tests/test_x.py -q", full_test_command="pytest tests -q", target_test="tests/test_x.py", mode="L2", dry_run=False)
    assert state.status == "verified"
    assert state.report["new_regressions"] == []


@pytest.mark.parametrize(("outcome", "expected"), [
    ("passed", "benchmark_verified"),
    ("failed", "regression"),
    ("skipped", "verification_incomplete"),
])
def test_offline_regression_verification_checks_outcomes_and_coverage(tmp_path, monkeypatch, outcome, expected):
    target_results = iter([result("test_failed", ["target"]), result("passed")])
    monkeypatch.setattr("testfixer.agent.apply_patch", lambda *_: {"status": "success", "data": {"files": []}})

    def suite_result(kind):
        outcomes = {"passed_tests": [], "failed_tests": [], "error_tests": [], "skipped_tests": []}
        outcomes[f"{kind}_tests"] = ["suite.test_existing_behavior"]
        return {"status": "test_failed" if kind == "failed" else "passed", "data": outcomes}

    regression_results = iter([suite_result("passed"), suite_result(outcome)])
    runner = RepairAgent(StubAgent(tmp_path, []), test_runner=lambda *_: next(target_results))
    state = runner.run(task="fix", test_command="semantic", mode="L1", dry_run=False,
                       regression_suite=lambda *_: next(regression_results))
    assert state.status == expected
    assert state.report["full_validation"] is False
    assert state.report["validation"]["regression_executed"] is True
    assert state.report["new_regressions"] == (["suite.test_existing_behavior"] if outcome == "failed" else [])


def test_zero_tool_budget_still_allows_a_patch_without_tools(tmp_path):
    class NoTools:
        def complete(self, messages, *, tools, response_kind):
            assert tools is None
            return _patch_response()

    runner = RepairAgent(
        DiagnosticAgent(NoTools(), repo_path=tmp_path),
        budget=AgentBudget(max_tool_calls=0),
        test_runner=lambda *_: result("test_failed", ["target"]),
    )
    state = runner.run(task="fix", test_command="pytest", mode="L2", dry_run=True)
    assert state.status == "dry_run" and state.tool_calls == 0
    assert state.report["new_regressions"] == []


def test_empty_offline_suite_cannot_verify_a_repair(tmp_path, monkeypatch):
    target = iter([result("test_failed", ["target"]), result("passed")])
    monkeypatch.setattr("testfixer.agent.apply_patch", lambda *_: {"status": "success", "data": {"files": []}})
    state = RepairAgent(StubAgent(tmp_path, []), test_runner=lambda *_: next(target)).run(
        task="fix", test_command="semantic", dry_run=False,
        regression_suite=lambda *_: result("passed"),
    )
    assert state.status == "verification_incomplete"
    assert state.report["reason"] == "regression_coverage_changed"
