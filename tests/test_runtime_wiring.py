"""Regression tests for the shared runtime used by CLI, API, and benchmarks."""
import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from testfixer.agent import AgentBudget, RepairAgent, build_fixed_queries, create_diagnostic_agent
from testfixer.schemas import ModelResponse, ModelUsage, PatchProposal, ToolCall
from testfixer.rag import IndexConfig, _line_chunks
from testfixer.tools.testing import validate_full_test_command, run_tests


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "tests" / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["src"]\ntestpaths = ["tests"]\n', encoding="utf-8")
    for arguments in (["init"], ["add", "."], ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "broken"]):
        subprocess.run(["git", *arguments], cwd=tmp_path, capture_output=True, check=True)
    return tmp_path


DIFF = "--- a/src/calc.py\n+++ b/src/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"


def test_blind_semantic_runner_keeps_only_repository_frames(tmp_path, monkeypatch):
    from testfixer.benchmark import BenchmarkTask
    from testfixer.benchmark_cli import _real_test_runner

    task = BenchmarkTask(task_id="holdout-hidden-01", source="real",
                         metadata={"evidence_symbol": "curated_symbol"})
    stderr = '  File "/harness/holdout_checks.py", line 10, in private_assertion\n'
    stderr += '  File "src/calc.py", line 2, in add\nAssertionError: private assertion source'
    monkeypatch.setattr("testfixer.benchmark_cli.controlled_real_check",
                        lambda *_: {"status": "test_failed", "stderr": stderr, "stdout": task.task_id})
    result = _real_test_runner(task, blind=True)(str(tmp_path), "semantic check", 1)
    assert result["data"] == {
        "failed_tests": ["behavior_check"], "error_tests": [],
        "traceback_frames": [{"path": "src/calc.py", "line": 2}],
    }
    assert "private" not in json.dumps(result)


def test_adaptive_retrieval_queries_when_source_is_missing_or_a_retry(repo, monkeypatch):
    monkeypatch.setenv("TESTFIXER_RAG_POLICY", "adaptive")
    monkeypatch.setenv("TESTFIXER_RAG_BACKEND", "bm25")
    path = repo / "src/calc.py"
    path.write_text("def add(a, b):\n    left = a\n    right = b\n    return left - right\n", encoding="utf-8")
    agent = create_diagnostic_agent(Client(), repo, "L1-RAG")
    evidence = {"data": {"traceback_frames": [{"path": "src/calc.py", "line": 4}]}}

    for result, retry, expected in ((evidence, False, "skipped"), ({}, False, "bm25"),
                                    (evidence, True, "bm25")):
        agent.last_retrieval = []
        agent._fixed_evidence(result, None, "L1-RAG", "add two numbers", retry=retry)
        assert agent.last_retrieval[0]["retrieval"] == expected


class Client:
    model = "fake"
    base_url = "https://relay.invalid/v1"

    def __init__(self, tools=False):
        self.calls = []
        self.tools = tools

    def complete(self, messages, *, tools=None, response_kind=None):
        self.calls.append(messages)
        usage = ModelUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        if self.tools and len(self.calls) == 1:
            return ModelResponse(status="success", duration_seconds=0, usage=usage, tool_calls=[ToolCall(name="read_file", arguments={"path": "src/calc.py", "start_line": 1, "end_line": 2})])
        return ModelResponse(status="success", duration_seconds=0, usage=usage, patch=PatchProposal(diff=DIFF, rationale="add numbers", evidence=[]))


@pytest.mark.parametrize(("tools", "attempts"), [(False, 1), (True, 1), (False, 3), (True, 3)])
def test_repair_ablation_controls_tools_and_feedback_independently(repo, tmp_path, tools, attempts):
    requests = []
    proposals = iter([
        DIFF.replace("+    return a + b", "+    return a * b"),
        DIFF.replace("-    return a - b", "-    return a * b"),
    ])

    class AblationClient(Client):
        def complete(self, messages, *, tools=None, response_kind=None):
            requests.append((messages, tools))
            if tools and len(requests) == 1:
                return ModelResponse(status="success", duration_seconds=0, tool_calls=[
                    ToolCall(name="read_file", arguments={"path": "src/calc.py"}),
                ])
            return ModelResponse(status="success", duration_seconds=0,
                                 patch=PatchProposal(diff=next(proposals), rationale="fix addition"))

    agent = create_diagnostic_agent(AblationClient(), repo, "L1")
    state = RepairAgent(agent, enable_tools=tools, max_repair_attempts=attempts).run(
        task="fix add", test_command="pytest tests/test_calc.py::test_add -q",
        full_test_command="pytest tests -q", mode="L1", dry_run=False, run_artifact_root=tmp_path / "ablation",
    )

    first_payload = json.loads(requests[0][0][1]["content"])
    assert first_payload["mode"] == "L1" and "rag_evidence" not in first_payload
    assert bool(requests[0][1]) is tools
    assert state.tool_calls == int(tools)
    assert state.attempts == (1 if attempts == 1 else 2)
    assert state.status == ("max_rounds" if attempts == 1 else "verified")
    if attempts > 1:
        assert "return a * b" in json.dumps(requests[-1][0])


def test_fixed_evidence_includes_definition_body_when_traceback_only_names_test(repo, monkeypatch):
    monkeypatch.setenv("TESTFIXER_CONTEXT_PROFILE", "compact")
    client = Client()
    agent = create_diagnostic_agent(client, repo, "L1")
    agent.diagnose_once(task="fix add", test_command="pytest tests/test_calc.py::test_add -q",
                        target_test="tests/test_calc.py::test_add", mode="L1",
                        test_result={"data": {"traceback_frames": [{"path": "tests/test_calc.py", "line": 4}]}})
    evidence = json.loads(client.calls[0][1]["content"])["source_evidence"]
    snippet = next(item for item in evidence if item["path"] == "src/calc.py" and "lines" in item)
    assert "1: def add(a, b):\n2:     return a - b" in snippet["lines"]


@pytest.mark.parametrize("policy", ["blind", "feedback"])
def test_retry_study_starts_each_candidate_from_the_same_source(repo, tmp_path, monkeypatch, policy):
    monkeypatch.setenv("TESTFIXER_CONTEXT_PROFILE", "compact")
    path = repo / "src/calc.py"
    original = path.read_bytes()
    wrong_patch = DIFF.replace("+    return a + b", "+    return a * b")

    class RetryClient(Client):
        def complete(self, messages, *, tools=None, response_kind=None):
            assert tools is None
            assert path.read_bytes() == original
            self.calls.append(messages)
            diff = DIFF if len(self.calls) == 3 else wrong_patch
            return ModelResponse(status="success", duration_seconds=0, patch=PatchProposal(diff=diff, rationale="repair"))

    client = RetryClient()
    agent = create_diagnostic_agent(client, repo, "L1")
    state = RepairAgent(agent, enable_tools=False, max_repair_attempts=3, retry_policy=policy).run(
        task="fix add", test_command="pytest tests/test_calc.py::test_add -q",
        full_test_command="pytest tests -q", mode="L1", dry_run=False, run_artifact_root=tmp_path / "retry-study",
    )
    assert state.status == "verified"
    assert state.attempts == len(client.calls) == 3
    if policy == "blind":
        assert client.calls[0] == client.calls[1] == client.calls[2]
    else:
        baseline, retry = [json.loads(messages[1]["content"]) for messages in client.calls[:2]]
        assert baseline["source_evidence"] == retry["source_evidence"]
        assert retry["current_diff"] == baseline["current_diff"] == ""
        observation = retry["test_result"].pop("observation")
        assert observation["kind"] == "candidate_test_failure"
        assert observation["status"] == "test_failed"
        assert observation["candidate_diff"] == wrong_patch
        assert retry["test_result"] == baseline["test_result"]


@pytest.mark.parametrize("mode", ["L0", "L1", "L1-RAG", "L2", "L2-RAG"])
def test_factory_runs_real_tools_and_verifies_whole_suite(repo, tmp_path, mode, monkeypatch):
    monkeypatch.delenv("TESTFIXER_MILVUS_URI", raising=False)
    client = Client(tools=mode.startswith("L2"))
    agent = create_diagnostic_agent(client, repo, mode)
    state = RepairAgent(agent, budget=AgentBudget(cost_per_1k_tokens=0.01)).run(
        task="fix add", test_command="pytest tests/test_calc.py::test_add -q",
        full_test_command="pytest tests -q", mode=mode, dry_run=False,
        run_artifact_root=tmp_path / "artifacts")
    assert state.status == "verified"
    assert state.report["full_validation"]
    assert state.report["validation"]["full_executed"]
    count = 2 if mode.startswith("L2") else 1
    assert state.model_calls == count
    assert state.total_tokens == 15 * count
    assert state.report["prompt_tokens"] == 10 * count
    assert state.report["completion_tokens"] == 5 * count
    assert state.report["estimated_cost_usd"] == pytest.approx(15 * count / 1000 * 0.01)
    payload = json.loads(client.calls[0][1]["content"])
    if mode.endswith("RAG"):
        assert payload["rag_evidence"]
        assert payload["rag_evidence"][0]["retrieval"] == "deterministic"
        assert agent.last_retrieval[0]["candidate_count"] > 0
    if mode.startswith("L2"):
        tool = next(item for item in client.calls[1] if item["role"] == "tool")
        assert "return a - b" in tool["content"]


def test_target_pass_does_not_claim_full_suite(repo, tmp_path):
    agent = create_diagnostic_agent(Client(), repo, "L1")
    state = RepairAgent(agent).run(task="fix", test_command="pytest tests/test_calc.py::test_add -q", mode="L1", dry_run=False, run_artifact_root=tmp_path / "reports")
    assert state.status == "verification_incomplete"
    assert state.report["validation"]["target_passed"] is True
    assert not state.report["full_validation"]


@pytest.mark.parametrize("command", ["pytest tests/test_calc.py -q", "pytest tests -x", "pytest tests::test_add"])
def test_filtered_commands_cannot_be_full_validation(command):
    with pytest.raises(ValueError):
        validate_full_test_command(command)


def test_api_rejects_filtered_full_command_before_queueing(repo):
    import testfixer.api as api
    response = TestClient(api.app).post("/api/runs", json={"repo_path": str(repo), "full_test_command": "pytest tests/test_calc.py -q"})
    assert response.status_code == 400


def test_nested_traceback_and_node_imports_are_fixed_evidence(repo):
    queries = build_fixed_queries(repo, {"data": {"traceback_frames": [{"path": "src/calc.py", "line": 2}]}}, "tests/test_calc.py::test_add")
    assert queries == ["calc", "add", "test_calc"]


def test_line_chunk_overlap_always_advances():
    chunks = _line_chunks("one\ntwo\nthree\nfour\n", "x.py", "repo", "sha", IndexConfig(chunk_tokens=1, overlap_tokens=50), "long_symbol")
    assert [chunk.start_line for chunk in chunks] == [1, 2, 3, 4]


def test_collection_error_is_infrastructure(repo):
    (repo / "src" / "calc.py").unlink()
    result = run_tests(repo, "pytest tests -q")
    assert result["status"] == "environment_error"
    assert result["data"]["exit_code"] == 2


def test_counters_do_not_include_previous_runs(repo, tmp_path):
    agent = create_diagnostic_agent(Client(tools=True), repo, "L2")
    runner = RepairAgent(agent)
    first = runner.run(task="fix", test_command="pytest tests -q", mode="L2", run_artifact_root=tmp_path / "reports")
    second = runner.run(task="fix", test_command="pytest tests -q", mode="L2", run_artifact_root=tmp_path / "reports")
    assert first.model_calls == 2 and first.total_tokens == 30
    assert second.model_calls == 1 and second.total_tokens == 15
    assert first.report["prompt_dir"] != second.report["prompt_dir"]


def test_cli_uses_wired_factory(repo, tmp_path, monkeypatch, capsys):
    from testfixer.cli import main
    monkeypatch.setattr("testfixer.llm.OpenAICompatibleClient", lambda: Client(tools=True))
    assert main(["run", "--repo", str(repo), "--test", "pytest tests/test_calc.py::test_add -q", "--full-test", "pytest tests -q", "--apply", "--mode", "L2", "--artifacts", str(tmp_path / "reports")]) == 0
    assert '"status": "verified"' in capsys.readouterr().out


def test_api_uses_wired_factory(repo, tmp_path, monkeypatch):
    import asyncio
    import testfixer.api as api
    monkeypatch.setattr(api, "OpenAICompatibleClient", lambda: Client(tools=True))
    monkeypatch.setattr(api, "RUN_ROOT", tmp_path / "reports")
    request = api.RunCreate(repo_path=str(repo), test_command="pytest tests/test_calc.py::test_add -q", full_test_command="pytest tests -q", mode="L2", dry_run=False, confirm_apply=True)
    asyncio.run(api._execute(request, repo, "api-wired"))
    report = json.loads((api.RUN_ROOT / "runs/api-wired/final_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "verified" and report["tool_calls"] == 1


def test_benchmark_executor_uses_wired_factory(repo, tmp_path, monkeypatch):
    import testfixer.benchmark_cli as cli
    from testfixer.benchmark import BenchmarkTask
    monkeypatch.setattr(cli, "OpenAICompatibleClient", lambda: Client(tools=True))
    task = BenchmarkTask(task_id="fake", source="synthetic", test_command="pytest tests/test_calc.py::test_add -q", expected_behavior="add numbers")
    report = cli.make_executor(tmp_path / "reports")(task, "L2", repo)
    assert report["status"] == "verified" and report["tool_calls"] == 1


def test_failure_set_uses_class_and_module_names():
    from testfixer.agent import _failure_ids
    baseline = {"status": "test_failed", "data": {"testcases": [{"classname": "tests.first", "name": "test_same", "outcome": "failed"}]}}
    current = {"status": "test_failed", "data": {"testcases": [{"classname": "tests.other", "name": "test_same", "outcome": "failed"}]}}
    assert _failure_ids(current) - _failure_ids(baseline) == {"tests.other::test_same"}


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_lf_patch_applies_to_both_newline_styles_and_reverts_exact_bytes(repo, newline):
    from testfixer.tools.patching import apply_patch, revert_agent_patch
    source = repo / "src/calc.py"
    original = b"def add(a, b):\n    return a - b\n".replace(b"\n", newline)
    source.write_bytes(original)
    result = apply_patch(repo, DIFF)
    assert result["status"] == "success", result
    assert source.read_bytes() == original.replace(b"a - b", b"a + b")
    assert revert_agent_patch(repo, result["data"]["run_id"])["status"] == "success"
    assert source.read_bytes() == original


def test_partial_pilot_cannot_report_missing_mode_gains_or_free_cost():
    from testfixer.benchmark import aggregate_results
    report = aggregate_results([{"task_id": "x", "mode": "L2-RAG", "status": "verified", "total_tokens": 20}])
    assert all(value is None for value in report["rag_gains"].values())
    assert report["by_mode"]["L2-RAG"]["cost"] is None


def test_relay_price_is_optional_and_explicit(monkeypatch):
    monkeypatch.setenv("TESTFIXER_COST_PER_1K_TOKENS", "0.02")
    assert AgentBudget().cost_per_1k_tokens == 0.02
    monkeypatch.setenv("TESTFIXER_COST_PER_1K_TOKENS", "nan")
    with pytest.raises(ValueError):
        AgentBudget()


def test_short_context_patch_without_final_newline_in_nested_git_tree(repo):
    from testfixer.tools.patching import apply_patch
    # Source continues after the edited function; model diffs need not invent
    # surrounding lines that are absent from traceback-only L0 evidence.
    source = repo / "src/calc.py"
    source.write_bytes(b"def add(a, b):\r\n    return a - b\r\n\r\ndef unrelated():\r\n    return 10\r\n")
    result = apply_patch(repo, DIFF.rstrip("\n"))
    assert result["status"] == "success", result
    assert source.read_bytes().startswith(b"def add(a, b):\r\n    return a + b\r\n")


def test_react_can_recover_schema_error_without_dropping_usage(repo, tmp_path):
    class RetryClient(Client):
        def complete(self, messages, **kwargs):
            if not self.calls:
                self.calls.append(messages)
                return ModelResponse(status="error", duration_seconds=0, usage=ModelUsage(total_tokens=7), error={"code": "SCHEMA_VALIDATION_ERROR", "message": "Remove unexpected fields; return a PatchProposal"})
            return super().complete(messages, **kwargs)
    agent = create_diagnostic_agent(RetryClient(), repo, "L2")
    state = RepairAgent(agent).run(task="fix", test_command="pytest tests -q", full_test_command="pytest tests -q", dry_run=False, mode="L2", run_artifact_root=tmp_path / "reports")
    assert state.status == "verified"
    assert state.model_calls == 2 and state.total_tokens == 22
    assert "model_observation" in agent.last_messages[-1]["content"]["test_result"]


def test_cost_cap_stops_before_applying_proposal(repo, tmp_path):
    agent = create_diagnostic_agent(Client(tools=True), repo, "L2")
    state = RepairAgent(agent, budget=AgentBudget(cost_per_1k_tokens=1, max_cost_usd=0.02)).run(task="fix", test_command="pytest tests -q", dry_run=False, run_artifact_root=tmp_path / "reports")
    assert state.status == "budget_exhausted"
    assert state.total_tokens == 30
    assert "return a - b" in (repo / "src/calc.py").read_text(encoding="utf-8")
