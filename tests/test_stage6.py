from types import SimpleNamespace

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


def test_stage6_dry_run_preserves_patch_and_state(tmp_path, monkeypatch):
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


def test_target_file_known_baseline_failure_does_not_block_full_validation(tmp_path, monkeypatch):
    agent = StubAgent(tmp_path, [])
    calls = iter([
        result("test_failed", ["test_other"]),  # full baseline B
        result("test_failed", ["test_other"]),  # target reproduction
        result("passed"),                       # target after patch
        result("test_failed", ["test_other"]),  # target file, known failure
        result("passed"),                       # full validation
    ])
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: next(calls))
    monkeypatch.setattr("testfixer.agent.apply_patch", lambda *args, **kwargs: {"status": "success", "data": {"files": []}})
    state = RepairAgent(agent).run(task="fix", test_command="pytest tests/test_x.py -q", full_test_command="pytest tests -q", target_test="tests/test_x.py", mode="L2", dry_run=False)
    assert state.status == "verified"
    assert state.report["new_regressions"] == []
