import json
from pathlib import Path
from types import SimpleNamespace

from testfixer.agent import AgentBudget, DiagnosticAgent, RepairAgent
from testfixer.context import ContextPolicy, compact_history, fit_context
from testfixer.schemas import ModelResponse, PatchProposal


def test_history_retention_is_configurable():
    history = [{"role": "system", "content": "rules"}] + [
        {"role": "user", "content": str(index)} for index in range(8)
    ]
    retained = compact_history(history, ContextPolicy(history_rounds=2))
    assert retained[0]["role"] == "system"
    assert [item["content"] for item in retained[1:]] == [str(index) for index in range(8)]


def test_context_trims_evidence_and_preserves_latest_failure():
    user = {
        "test_result": {"status": "test_failed", "error": {"code": "LATEST_FAILURE"}, "data": {"stderr": "x" * 5000}},
        "source_evidence": [{"text": "source" * 100} for _ in range(4)],
        "rag_evidence": [{"text": "rag" * 100} for _ in range(4)],
    }
    result, info = fit_context(user, ContextPolicy(max_tokens=300, max_evidence_items=8))
    assert result["test_result"]["error"]["code"] == "LATEST_FAILURE"
    assert info["removed_items"] > 0
    assert len(result["source_evidence"]) + len(result["rag_evidence"]) < 8


def test_l2_observation_is_structured_and_prompt_artifacts_are_redacted(tmp_path):
    class Client:
        model = "relay-model"
        base_url = "https://relay.invalid/v1"

        def __init__(self):
            self.calls = []

        def complete(self, messages, *, tools=None, response_kind="diagnostic"):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return ModelResponse(status="success", duration_seconds=0, tool_calls=[{"name": "read_file", "arguments": {"path": "src/a.py"}}])
            return ModelResponse(status="success", duration_seconds=0, patch=PatchProposal(diff="diff", evidence=[], rationale="fix"))

    client = Client()
    executions = []

    def execute(name, arguments):
        executions.append((name, arguments))
        return {"status": "success", "data": {"path": "src/a.py"}}

    agent = DiagnosticAgent(client, tool_executor=execute, prompt_dir=tmp_path / "prompts")
    result = agent.diagnose_once(task="fix", test_command="pytest", test_result={}, mode="L2", current_diff="tracked diff", output_kind="patch")
    assert result.status == "success"
    assert executions == [("read_file", {"path": "src/a.py"})]
    observation = next(item for item in agent.last_messages if item["role"] == "observation")
    assert observation["content"]["tool"] == "read_file"
    assert observation["content"]["status"] == "success"
    assert observation["content"]["duration_seconds"] >= 0
    assert all(message["role"] != "observation" for message in client.calls[-1])
    assert "tracked diff" in json.dumps(client.calls[-1])
    artifacts = list((tmp_path / "prompts").glob("*.json"))
    assert len(artifacts) == 4
    assert all("api_key" not in path.read_text(encoding="utf-8") for path in artifacts)


def test_repair_run_passes_history_diff_and_creates_prompt_archive(tmp_path, monkeypatch):
    class Agent(DiagnosticAgent):
        def __init__(self):
            self.repo_path = str(tmp_path)
            self.prompt_dir = None
            self.last_tool_call_count = 0
            self.last_messages = []
            self.last_retrieval = []
            self.context_policy = ContextPolicy()
            self.received = None

        def diagnose_once(self, **kwargs):
            self.received = kwargs
            self.last_messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "attempt"}]
            return ModelResponse(status="success", duration_seconds=0, patch=PatchProposal(diff="diff", evidence=[], rationale="fix"))

    agent = Agent()
    tests = iter([
        {"status": "test_failed", "data": {"failed_tests": ["test_x"]}},
        {"status": "test_failed", "data": {"failed_tests": ["test_x"]}},
    ])
    monkeypatch.setattr("testfixer.agent.run_tests", lambda *args, **kwargs: next(tests))
    monkeypatch.setattr("testfixer.agent.get_repo_status", lambda *_: {"status": "success", "data": {"diff": "existing diff"}})
    state = RepairAgent(agent, budget=AgentBudget(max_rounds=1)).run(task="fix", test_command="pytest", dry_run=True)
    assert state.status == "dry_run"
    assert agent.received["current_diff"] == "existing diff"
    assert agent.received["history"] == []
    assert Path(state.report["prompt_dir"]).is_dir()


def test_compact_profile_preserves_tool_pairs_and_reopens_summarized_source():
    client = SimpleNamespace()
    calls = []
    executions = []
    names = iter(["first.py", "second.py", "third.py", "first.py", None])

    def complete(messages, **kwargs):
        calls.append(messages)
        requested = next(names)
        if requested is not None:
            return ModelResponse(status="success", duration_seconds=0, tool_calls=[
                {"name": "read_file", "arguments": {"path": requested}}
            ])
        return ModelResponse(status="success", duration_seconds=0,
                             patch=PatchProposal(diff="diff", evidence=[], rationale="fix"))

    def execute(name, arguments):
        path = arguments["path"]
        executions.append(path)
        return {"status": "success", "data": {"path": path, "start_line": 1, "end_line": 1,
                "lines": [{"line": 1, "text": f"def {Path(path).stem}(): pass"}]}}

    client.complete = complete
    agent = DiagnosticAgent(client, tool_executor=execute, context_policy=ContextPolicy(profile="compact"))
    result = agent.diagnose_once(task="fix", test_command="pytest", mode="L2",
        test_result={"status": "test_failed", "data": {"stderr": "old log " * 3000 + "LATEST_FAILURE",
                     "testcases": [{"traceback": "DUPLICATE_LOG"}]}})
    assert result.status == "success"
    assert executions == ["first.py", "second.py", "third.py", "first.py"]
    for messages in calls:
        requests = [call["id"] for message in messages for call in message.get("tool_calls", [])]
        replies = [message["tool_call_id"] for message in messages if message["role"] == "tool"]
        assert requests == replies
        assert len(requests) <= 2
    compressed = json.dumps(calls[3])
    assert "earlier_tool_lookups" in compressed
    assert "def first()" not in compressed
    assert "LATEST_FAILURE" in compressed and "DUPLICATE_LOG" not in compressed
    assert "def first()" in json.dumps(calls[-1])
