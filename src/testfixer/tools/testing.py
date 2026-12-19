"""按策略执行 pytest 并解析 JUnit 结果。"""

from __future__ import annotations

import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from testfixer.policy import PolicyError, resolve_repo_file, validate_repo_path
from testfixer.tools.docker_testing import PYTEST_IMAGE, run_container


class TestCommandError(ValueError):
    """测试命令超出 pytest 白名单时抛出。"""

    __test__ = False


_SHELL_META = set(";&|<>$`\n\r")
_ALLOWED_OPTIONS = {"-q", "-v", "-x", "--quiet", "--verbose", "--tb=short", "--tb=long"}
_TRACEBACK_RE = re.compile(
    r"(?:File|file) [\"'](?P<path>[^\"']+)[\"'], line (?P<line>\d+)"
    r"|(?P<pytest_path>(?:[A-Za-z]:)?[^:\r\n]+\.py):(?P<pytest_line>\d+):"
)


def validate_test_command(command: str) -> list[str]:
    """解析 pytest 命令并校验支持的参数。"""
    if not isinstance(command, str) or not command.strip():
        raise TestCommandError("Test command must be a non-empty string")
    if any(char in command for char in _SHELL_META):
        raise TestCommandError("Shell operators, redirection, and command substitution are forbidden")
    try:
        parts = shlex.split(command, posix=False)
    except ValueError as exc:
        raise TestCommandError(f"Invalid command quoting: {exc}") from exc
    parts = [part.strip("\"'") for part in parts]
    if not parts or Path(parts[0]).name.lower() not in {"pytest", "pytest.exe"}:
        raise TestCommandError("Only pytest commands are allowed")
    for part in parts[1:]:
        if part in _ALLOWED_OPTIONS:
            continue
        if part.startswith("-"):
            raise TestCommandError(f"pytest option is not allow-listed: {part}")
        target = part.replace("\\", "/")
        if target.startswith("/") or ".." in Path(target).parts:
            raise TestCommandError("Test paths must remain inside the repository")
        if not (target == "tests" or target.startswith("tests/") or target.startswith("tests::")):
            raise TestCommandError("Only tests/... pytest targets are allowed")
    return parts


def _result(status: str, data: dict[str, Any], error: dict[str, str] | None = None) -> dict[str, Any]:
    return {"status": status, "data": data, "error": error}


def validate_full_test_command(command: str) -> list[str]:
    """全量验证须覆盖整个测试集并运行至结束。"""
    arguments = validate_test_command(command)
    for arg in arguments[1:]:
        if arg == "-x" or (not arg.startswith("-") and arg.replace("\\", "/").rstrip("/") != "tests"):
            raise TestCommandError("Full validation requires an unfiltered pytest suite without -x")
    return arguments


def _truncate(value: str, limit: int = 20_000) -> str:
    if len(value) <= limit:
        return value
    head = limit // 2
    tail = limit - head
    return value[:head] + f"\n... [truncated {len(value) - limit} chars] ...\n" + value[-tail:]


def _kill_process_tree(process: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, shell=False)
    else:  # pragma: no cover - Linux 开发环境的备用实现
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def _traceback_frames(output: str, root: Path) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for match in _TRACEBACK_RE.finditer(output):
        raw = Path(match.group("path") or match.group("pytest_path"))
        raw = (raw if raw.is_absolute() else root / raw).resolve()
        try:
            relative = raw.relative_to(root)
        except ValueError:
            continue
        line = match.group("line") or match.group("pytest_line")
        frames.append({"path": relative.as_posix(), "line": int(line)})
    return frames


def _parse_junit(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        tree = ET.parse(path)
    except (OSError, ET.ParseError) as exc:
        return None, str(exc)
    cases: list[dict[str, Any]] = []
    for case in tree.getroot().iter("testcase"):
        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")
        failure_text = failure.text if failure is not None else error.text if error is not None else None
        try:
            elapsed = float(case.attrib.get("time") or 0)
        except ValueError:
            return None, "Invalid JUnit testcase duration"
        if not math.isfinite(elapsed) or elapsed < 0:
            return None, "Invalid JUnit testcase duration"
        if not case.attrib.get("name", "").strip():
            return None, "Missing JUnit testcase name"
        item = {
            "name": case.attrib["name"],
            "classname": case.attrib.get("classname", ""),
            "time": elapsed,
            "outcome": "skipped" if skipped is not None else "failed" if failure is not None else "error" if error is not None else "passed",
            "traceback": failure_text,
        }
        cases.append(item)
    return {
        "testcases": cases,
        "failed_tests": [case["name"] for case in cases if case["outcome"] == "failed"],
        "error_tests": [case["name"] for case in cases if case["outcome"] == "error"],
        "skipped_tests": [case["name"] for case in cases if case["outcome"] == "skipped"],
    }, None


def run_tests(
    repo_path: str | Path,
    command: str,
    run_dir: str | Path | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """运行通过校验的 pytest 命令并返回结构化诊断信息。"""
    started = time.monotonic()
    try:
        args = validate_test_command(command)
    except TestCommandError as exc:
        return _result("command_error", {}, {"code": "INVALID_COMMAND", "message": str(exc)})
    try:
        root = validate_repo_path(repo_path)
    except PolicyError as exc:
        return _result("command_error", {}, {"code": exc.code, "message": exc.message})
    if timeout <= 0:
        return _result("command_error", {}, {"code": "INVALID_ARGUMENT", "message": "timeout must be positive"})
    if run_dir is None:
        output_dir = root / ".testfixer-runs" / str(int(time.time() * 1000))
    else:
        try:
            output_dir = resolve_repo_file(root, run_dir)
        except PolicyError as exc:
            return _result("command_error", {}, {"code": exc.code, "message": exc.message})
    output_dir.mkdir(parents=True, exist_ok=True)
    junit_path = output_dir / "junit.xml"
    executed = [sys.executable, "-m", "pytest", *args[1:], f"--junitxml={junit_path}"]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("OPENAI_API_KEY", None)
    timed_out = False
    try:
        if os.getenv("TESTFIXER_TEST_BACKEND") == "docker":
            executed = ["python", "-m", "pytest", *args[1:], "--junitxml=/report/junit.xml"]
            process = run_container(root, PYTEST_IMAGE, executed, timeout, junit=junit_path)
            if process.returncode in {125, 126, 127}:
                return _result("environment_error", {}, {"code": "DOCKER_TEST_FAILED", "message": _truncate(process.stderr)})
            stdout, stderr = process.stdout, process.stderr
        else:
            process = subprocess.Popen(
                executed, cwd=root, env=env, encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            )
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_process_tree(process)
                process.communicate()
                raise
        exit_code = process.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = None
        stdout, stderr = (value.decode("utf-8", "replace") if isinstance(value, bytes) else value or ""
                          for value in (exc.stdout, exc.stderr))
    except OSError as exc:
        return _result("environment_error", {}, {"code": "TEST_EXECUTION_FAILED", "message": str(exc)})
    elapsed = time.monotonic() - started
    data: dict[str, Any] = {
        "data_boundary": "UNTRUSTED_TEST_OUTPUT",
        "command": command,
        "argv": executed,
        "exit_code": exit_code,
        "stdout": _truncate(stdout),
        "stderr": _truncate(stderr),
        "duration_seconds": round(elapsed, 3),
        "junit_xml": str(junit_path),
        "traceback_frames": _traceback_frames(stdout + "\n" + stderr, root),
        "failed_tests": [],
        "error_tests": [],
        "skipped_tests": [],
        "testcases": [],
    }
    if timed_out:
        return _result("timeout", data, {"code": "TIMEOUT", "message": f"Test command exceeded {timeout} seconds"})
    if "No module named pytest" in stderr or "No module named pytest" in stdout:
        return _result("environment_error", data, {"code": "PYTEST_UNAVAILABLE", "message": "pytest is not installed in the active Python environment"})
    parsed, parse_error = _parse_junit(junit_path)
    if parse_error or parsed is None:
        return _result("result_parse_error", data, {"code": "JUNIT_INVALID", "message": parse_error or "JUnit result missing"})
    data.update(parsed)
    if exit_code == 2:
        return _result("environment_error", data, {"code": "COLLECTION_FAILED", "message": "pytest collection failed or the run was interrupted"})
    if exit_code in (0, 1):
        has_failure = bool(data["failed_tests"] or data["error_tests"])
        if not data["testcases"] or has_failure != (exit_code == 1):
            return _result("result_parse_error", data, {"code": "JUNIT_INVALID", "message": "Empty or inconsistent pytest report"})
        if not has_failure and all(case["outcome"] == "skipped" for case in data["testcases"]):
            return _result("command_error", data, {"code": "ALL_SKIPPED", "message": "No test executed"})
        return _result("test_failed" if has_failure else "passed", data)
    return _result("command_error", data, {"code": "PYTEST_EXIT", "message": f"pytest exited with {exit_code}"})

