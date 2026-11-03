from types import SimpleNamespace

from testfixer.agent import DiagnosticAgent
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
    assert "rag_evidence" in messages[1]["content"]
