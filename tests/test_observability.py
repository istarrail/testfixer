import json
from pathlib import Path

from testfixer.agent import AgentBudget, DiagnosticAgent, RepairAgent
from testfixer.schemas import ModelResponse, PatchProposal


class StubAgent(DiagnosticAgent):
    def __init__(self, repo_path):
        self.repo_path = repo_path
        self.prompt_dir = None
        self.last_tool_call_count = 0
        self.last_messages = []
        self.last_retrieval = []
        self.context_policy = type("Policy", (), {"max_evidence_items": 8})()

    def diagnose_once(self, **kwargs):
        self.last_messages = []
        return ModelResponse(status="success", duration_seconds=0, patch=PatchProposal(diff="diff", evidence=[], rationale="root cause"))


def test_run_artifacts_are_replayable(tmp_path, monkeypatch):
    agent = StubAgent(tmp_path)
    results = iter([
        {"status": "test_failed", "data": {"failed_tests": ["test_x"]}},
        {"status": "test_failed", "data": {"failed_tests": ["test_x"]}},
    ])
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: next(results))
    monkeypatch.setattr("testfixer.agent.get_repo_status", lambda *_: {"status": "success", "data": {"diff": ""}})
    state = RepairAgent(agent, budget=AgentBudget(max_rounds=1)).run(task="fix", test_command="pytest", mode="L2", dry_run=True)
    root = Path(state.report["prompt_dir"]).parent
    assert {"input.json", "events.jsonl", "before.patch", "after.patch", "final_report.json"}.issubset({p.name for p in root.iterdir()})
    input_data = json.loads((root / "input.json").read_text(encoding="utf-8"))
    assert input_data["run_id"] == state.run_id
    events = [json.loads(line) for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "task_started"
    assert events[-1]["event"] == "task_finished"
    assert json.loads((root / "final_report.json").read_text(encoding="utf-8"))["run_id"] == state.run_id
