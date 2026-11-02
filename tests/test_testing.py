from __future__ import annotations

import subprocess

from testfixer.tools.testing import TestCommandError, run_tests, validate_test_command


def test_validate_allow_list():
    assert validate_test_command("pytest tests/test_parser.py::test_scores_sort_descending -q")[0] == "pytest"
    for command in ("python -m pytest tests", "pytest tests; whoami", "pytest src/test.py", "pytest tests/../src"):
        try:
            validate_test_command(command)
        except TestCommandError:
            pass
        else:
            raise AssertionError(f"unsafe command accepted: {command}")


def test_failing_target_is_reported(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_bad.py").write_text("def test_bad():\n    assert False\n", encoding="utf-8")
    result = run_tests(tmp_path, "pytest tests/test_bad.py -q", timeout=60)
    assert result["status"] == "test_failed"
    assert result["data"]["failed_tests"]
    assert result["data"]["junit_xml"].endswith("junit.xml")


def test_run_target_passes(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ok.py").write_text("def test_ok():\n    assert 2 + 2 == 4\n", encoding="utf-8")
    result = run_tests(tmp_path, "pytest tests/test_ok.py -q", run_dir=".runs/pass")
    assert result["status"] == "passed"
    assert len(result["data"]["testcases"]) == 1


def test_failed_test_junit_and_repo_traceback(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_bad.py").write_text("def test_bad():\n    assert 2 + 2 == 5\n", encoding="utf-8")
    result = run_tests(tmp_path, "pytest tests/test_bad.py -q", run_dir=".runs/fail")
    assert result["status"] == "test_failed"
    assert result["data"]["failed_tests"] == ["test_bad"]
    assert result["data"]["testcases"][0]["outcome"] == "failed"
    assert any(frame["path"] == "tests/test_bad.py" and frame["line"] == 2 for frame in result["data"]["traceback_frames"])


def test_invalid_repository_and_read_limit(tmp_path):
    result = run_tests(tmp_path, "pytest tests -q")
    assert result["status"] == "command_error"
    assert result["error"]["code"] == "NOT_REPOSITORY"
    result = run_tests(".", "pytest tests -q", timeout=0)
    assert result["error"]["code"] == "INVALID_ARGUMENT"

