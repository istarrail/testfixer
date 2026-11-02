from __future__ import annotations

import subprocess
from unittest.mock import patch

from testfixer.policy import PolicyError, resolve_repo_file, validate_repo_path
from testfixer.tools.repo import get_repo_status, read_file, search_code


def init_repo(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "sample.py").write_text("alpha = 1\nneedle = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    return tmp_path


def test_validate_repo_and_status(tmp_path):
    repo = init_repo(tmp_path)
    result = get_repo_status(repo)
    assert result["status"] == "success"
    assert result["data"]["clean"] is True
    assert validate_repo_path(repo) == repo.resolve()


def test_git_normal_status_mock(tmp_path):
    repo = init_repo(tmp_path)
    clean = subprocess.CompletedProcess(["git"], 0, "main\n", "")
    empty = subprocess.CompletedProcess(["git"], 0, "", "")
    with patch("testfixer.tools.repo._git", side_effect=[clean, empty, empty]):
        result = get_repo_status(repo)
    assert result["status"] == "success"
    assert result["data"]["branch"] == "main"
    assert result["data"]["clean"] is True


def test_reject_non_repo_and_traversal(tmp_path):
    result = get_repo_status(tmp_path)
    assert result["status"] == "error"
    assert result["error"]["code"] == "NOT_REPOSITORY"


def test_path_policy_rejects_escape(tmp_path):
    repo = init_repo(tmp_path)
    try:
        resolve_repo_file(repo, "../outside.txt")
    except PolicyError as exc:
        assert exc.code == "PATH_OUTSIDE_REPO"
    else:
        raise AssertionError("path traversal was accepted")


def test_path_policy_rejects_git_metadata(tmp_path):
    repo = init_repo(tmp_path)
    result = read_file(repo, ".git/config")
    assert result["status"] == "error"
    assert result["error"]["code"] == "PATH_FORBIDDEN"


def test_search_empty_and_matching(tmp_path):
    repo = init_repo(tmp_path)
    assert search_code(repo, "missing")["data"] == []
    result = search_code(repo, "needle", "src/*.py")
    assert result["status"] == "success"
    assert result["data"] == [{"path": "src/sample.py", "line": 2, "text": "needle = 2"}]


def test_read_file_line_range_and_errors(tmp_path):
    repo = init_repo(tmp_path)
    result = read_file(repo, "src/sample.py", 2, 2)
    assert result["data"]["lines"] == [{"line": 2, "text": "needle = 2"}]
    assert read_file(repo, "missing.py")["error"]["code"] == "NOT_FOUND"
    assert read_file(repo, "../outside.py")["error"]["code"] == "PATH_OUTSIDE_REPO"
    assert read_file(repo, "src/sample.py", 1, 201)["error"]["code"] == "LIMIT_EXCEEDED"


def test_git_error_preserves_diagnostics(tmp_path):
    repo = init_repo(tmp_path)
    failed = subprocess.CompletedProcess(["git"], 128, "", "fatal: repository is corrupt")
    with patch("testfixer.tools.repo._git", side_effect=[failed, failed, failed]):
        result = get_repo_status(repo)
    assert result["status"] == "error"
    assert result["error"]["code"] == "GIT_ERROR"
    assert result["data"] == {"returncode": 128, "stderr": "fatal: repository is corrupt", "stdout": ""}


def test_git_unsafe_ownership_has_distinct_code(tmp_path):
    repo = init_repo(tmp_path)
    failed = subprocess.CompletedProcess(
        ["git"], 128, "", "fatal: detected dubious ownership in repository at 'D:/repo'"
    )
    with patch("testfixer.tools.repo._git", side_effect=[failed, failed, failed]):
        result = get_repo_status(repo)
    assert result["status"] == "error"
    assert result["error"]["code"] == "GIT_UNSAFE_OWNERSHIP"

