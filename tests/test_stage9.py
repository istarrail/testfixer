import inspect
from types import SimpleNamespace

from testfixer.agent import DiagnosticAgent, RepairAgent
from testfixer.llm import OpenAICompatibleClient
from testfixer.tools.testing import TestCommandError, validate_test_command


def test_stage9_rejects_shell_and_outside_test_commands():
    for command in ("pytest tests; whoami", "pytest tests | more", "pytest tests/../src", "pytest tests -o python_files=../../x"):
        try:
            validate_test_command(command)
        except TestCommandError:
            pass
        else:
            raise AssertionError(command)


def test_stage9_rejects_extra_tool_arguments():
    call = SimpleNamespace(function=SimpleNamespace(name="read_file", arguments='{"path":"src/a.py","repo_path":"C:/outside"}'))
    message = SimpleNamespace(content=None, tool_calls=[call])
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None))))
    client = OpenAICompatibleClient(api_key="x", model="m", client=fake, load_env=False)
    result = DiagnosticAgent(client).diagnose_once(task="t", test_command="pytest tests", test_result={}, mode="L2")
    assert result.error["code"] == "INVALID_TOOL_ARGUMENTS"


def test_stage9_dry_run_is_default_and_does_not_apply():
    assert inspect.signature(DiagnosticAgent.diagnose_once).parameters["dry_run"].default is True
    assert inspect.signature(RepairAgent.run).parameters["dry_run"].default is True
