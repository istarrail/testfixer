from types import SimpleNamespace

from testfixer.agent import DiagnosticAgent
from testfixer.agent import build_fixed_queries
from testfixer.llm import OpenAICompatibleClient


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
