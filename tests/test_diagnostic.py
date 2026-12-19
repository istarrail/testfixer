from types import SimpleNamespace

import pytest

from testfixer.agent import DiagnosticAgent
from testfixer.agent import build_fixed_queries
from testfixer.llm import OpenAICompatibleClient
from testfixer.schemas import ModelResponse, ModelUsage, PatchProposal, ToolCall


def response(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


class FakeCompletions:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.result


class FakeClient:
    def __init__(self, result):
        self.chat = SimpleNamespace(completions=FakeCompletions(result))


def test_external_relay_and_diagnostic_schema():
    fake = FakeClient(response('{"root_cause":"bad conversion","evidence":[{"path":"src/parser.py","line":4,"detail":"input is None"}],"expected_behavior":"return empty","suggested_change":"guard None","confidence":0.9}'))
    client = OpenAICompatibleClient(api_key="relay-key", base_url="https://relay.invalid/v1", model="relay-model", client=fake, load_env=False)
    result = client.complete([{"role": "user", "content": "diagnose"}])
    assert result.status == "success"
    assert result.diagnostic.root_cause == "bad conversion"
    assert fake.chat.completions.kwargs["temperature"] == 0
    assert fake.chat.completions.kwargs["model"] == "relay-model"


def test_invalid_json_is_controlled_error():
    client = OpenAICompatibleClient(api_key="x", model="m", client=FakeClient(response("not json")), load_env=False)
    result = client.complete([])
    assert result.error["code"] == "INVALID_JSON"


def test_extra_schema_fields_are_rejected():
    payload = '{"root_cause":"x","evidence":[],"expected_behavior":"x","suggested_change":"x","confidence":0.5,"secret":"do not accept"}'
    client = OpenAICompatibleClient(api_key="x", model="m", client=FakeClient(response(payload)), load_env=False)
    result = client.complete([])
    assert result.error["code"] == "SCHEMA_VALIDATION_ERROR"


def test_unknown_tool_is_rejected_by_agent():
    call = SimpleNamespace(function=SimpleNamespace(name="delete_repo", arguments="{}"))
    client = OpenAICompatibleClient(api_key="x", model="m", client=FakeClient(response(tool_calls=[call])), load_env=False)
    result = DiagnosticAgent(client).diagnose_once(task="t", test_command="pytest tests/test_x.py", test_result={}, mode="L2")
    assert result.error["code"] == "UNKNOWN_TOOL"


@pytest.mark.parametrize("requests_another_tool", [False, True])
def test_final_tool_round_requests_patch_without_executing_more_tools(requests_another_tool):
    call = ToolCall(name="read_file", arguments={"path": "src/parser.py"})
    tool_response = ModelResponse(status="success", duration_seconds=0, tool_calls=[call])
    patch_response = ModelResponse(status="success", duration_seconds=0, patch=PatchProposal(diff="diff", rationale="repair"))
    requests = []
    executed = []

    def complete(messages, *, tools, response_kind):
        requests.append((messages, tools))
        if len(requests) == 1 or requests_another_tool:
            return tool_response
        return patch_response

    def execute(name, arguments):
        executed.append((name, arguments))
        return {"status": "success", "data": {"path": arguments["path"]}}

    agent = DiagnosticAgent(SimpleNamespace(complete=complete), tool_executor=execute)
    result = agent.diagnose_once(task="fix", test_command="pytest", test_result={},
                                 mode="L2", max_tool_rounds=1, max_tool_calls=1)
    assert requests[0][1]
    final_messages, final_tools = requests[1]
    assert final_tools is None
    assert "Return the final patch JSON" in final_messages[-1]["content"]
    assert any(message["role"] == "tool" for message in final_messages)
    assert executed == [("read_file", {"path": "src/parser.py"})]
    assert agent.last_tool_call_count == 1
    if requests_another_tool:
        assert result.error["code"] == "TOOL_ROUND_LIMIT"
    else:
        assert result.patch == patch_response.patch


def test_malformed_tool_arguments_are_controlled_error():
    call = SimpleNamespace(function=SimpleNamespace(name="search_code", arguments="not-json"))
    client = OpenAICompatibleClient(api_key="x", model="m", client=FakeClient(response(tool_calls=[call])), load_env=False)
    result = client.complete([])
    assert result.error["code"] == "INVALID_TOOL_ARGUMENTS"


def test_l1_context_does_not_include_rag_when_not_provided():
    agent = DiagnosticAgent.__new__(DiagnosticAgent)
    messages = agent._messages("t", "pytest tests/test_x.py", {}, "L1", None, [{"path": "src/x.py"}], [{"path": "src/rag.py"}])
    assert "source_evidence" in messages[1]["content"]
    assert "rag_evidence" not in messages[1]["content"]


def test_mode_isolation_drops_manual_evidence_for_l0():
    messages = DiagnosticAgent._messages("t", "pytest tests/test_x.py", {}, "L0", "tests/test_x.py", [{"path": "src/x.py"}], [{"path": "src/rag.py"}])
    content = messages[1]["content"]
    assert "target_test" not in content and "source_evidence" not in content and "rag_evidence" not in content


def test_fixed_queries_come_from_traceback_and_import(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("from parser import parse_value\nimport helpers\n", encoding="utf-8")
    queries = build_fixed_queries(tmp_path, {"traceback_frames": [{"path": "src/parser.py", "line": 4}]}, "tests/test_x.py")
    assert queries == ["parser", "parse_value", "helpers", "test_x"]


def test_single_turn_can_return_patch_proposal():
    payload = '{"diff":"diff --git a/src/x.py b/src/x.py\\n--- a/src/x.py\\n+++ b/src/x.py\\n@@ -1 +1 @@\\n-x\\n+y\\n","evidence":[],"rationale":"fix"}'
    client = OpenAICompatibleClient(api_key="x", model="m", client=FakeClient(response(payload)), load_env=False)
    result = DiagnosticAgent(client).diagnose_once(task="t", test_command="pytest tests/test_x.py", test_result={}, output_kind="patch")
    assert result.patch.diff.startswith("diff --git")


@pytest.mark.parametrize(("code", "token_limit", "recovers", "expected_calls"), [
    ("INVALID_JSON", 120, True, 2),
    ("SCHEMA_VALIDATION_ERROR", 120, False, 2),
    ("INVALID_JSON", 30, False, 1),
    ("MODEL_CALL_ERROR", 120, False, 1),
])
def test_single_proposal_format_recovery(code, token_limit, recovers, expected_calls):
    requests = []
    usage = ModelUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30)
    malformed = ModelResponse(status="error", duration_seconds=0, usage=usage,
                              error={"code": code, "message": "untrusted response text"})
    proposal = ModelResponse(status="success", duration_seconds=0, usage=usage,
                             patch=PatchProposal(diff="diff", rationale="repair"))

    def complete(messages, *, tools, response_kind):
        assert tools is None
        requests.append(messages)
        return proposal if len(requests) == 2 and recovers else malformed

    agent = DiagnosticAgent(SimpleNamespace(complete=complete))
    result = agent.diagnose_once(task="repair", test_command="pytest", test_result={},
                                 mode="L1-RAG", remaining_tokens=token_limit)

    assert len(requests) == agent.model_calls == expected_calls
    assert agent.total_tokens == 30 * expected_calls
    if expected_calls == 2:
        assert requests[1][:-1] == requests[0]
        assert "non-empty unified diff" in requests[1][-1]["content"]
        assert "untrusted response text" not in requests[1][-1]["content"]
    if recovers:
        assert result.patch == proposal.patch
    else:
        assert result.error["code"] == ("BUDGET_EXHAUSTED" if token_limit == 30 else code)


def test_explicit_evidence_and_empty_tool_set_are_respected():
    from testfixer.schemas import ModelResponse

    class Client:
        def complete(self, messages, *, tools, response_kind):
            assert tools is None
            return ModelResponse(status="success", duration_seconds=0)

    agent = DiagnosticAgent(Client(), allowed_tools=set())
    source = [{"path": "src/custom.py"}]
    agent.diagnose_once(task="repair", test_command="pytest", test_result={}, mode="L2-RAG",
                        source_evidence=source, rag_evidence=[])
    content = agent.last_messages[-1]["content"]
    assert content["source_evidence"] == source
    assert content["rag_evidence"] == []
    assert not agent.last_retrieval
