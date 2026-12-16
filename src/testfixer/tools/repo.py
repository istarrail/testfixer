"""Safe Git, search, and file-reading tools."""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path
from typing import Any

from testfixer.policy import PolicyError, resolve_repo_file, validate_repo_path


def _success(data: Any) -> dict[str, Any]:
    return {"status": "success", "data": data, "error": None}


def _error(code: str, message: str) -> dict[str, Any]:
    return {"status": "error", "data": None, "error": {"code": code, "message": message}}


def _guard(repo_path: str | Path) -> Path | dict[str, Any]:
    try:
        return validate_repo_path(repo_path)
    except PolicyError as exc:
        return _error(exc.code, exc.message)


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        # Sandbox-created worktrees may have a different owner SID. Trust only
        # this validated repository for this individual Git invocation.
        ["git", "-c", f"safe.directory={repo_root.as_posix()}", *args],
        cwd=repo_root,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
        shell=False,
    )


def get_repo_status(repo_path: str | Path) -> dict[str, Any]:
    """Return branch, porcelain status, modified files, and raw working diff."""
    root = _guard(repo_path)
    if isinstance(root, dict):
        return root
    branch = _git(root, "branch", "--show-current")
    status = _git(root, "status", "--porcelain=v1")
    diff = _git(root, "diff", "--no-ext-diff", "--binary")
    if any(proc.returncode != 0 for proc in (branch, status, diff)):
        failed = next(proc for proc in (branch, status, diff) if proc.returncode != 0)
        detail = failed.stderr.strip() or "Git command failed"
        code = "GIT_UNSAFE_OWNERSHIP" if "detected dubious ownership" in detail.lower() else "GIT_ERROR"
        return {
            "status": "error",
            "data": {"returncode": failed.returncode, "stderr": failed.stderr, "stdout": failed.stdout},
            "error": {"code": code, "message": detail},
        }
    entries = [line for line in status.stdout.splitlines() if line]
    modified = [line[3:] if len(line) >= 3 else line for line in entries]
    return _success(
        {
            "root": str(root),
            "branch": branch.stdout.strip(),
            "clean": not entries,
            "status_porcelain": entries,
            "modified_files": modified,
            "diff": diff.stdout,
        }
    )


def search_code(
    repo_path: str | Path,
    query: str,
    file_pattern: str | None = None,
    max_results: int = 50,
) -> dict[str, Any]:
    """Search text files below the repository, returning 1-based line matches."""
    root = _guard(repo_path)
    if isinstance(root, dict):
        return root
    if max_results < 1:
        return _error("INVALID_ARGUMENT", "max_results must be positive")
    if not query:
        return _success([])
    matches: list[dict[str, Any]] = []
    ignored = {".git", ".venv", ".pytest_cache", "__pycache__", ".testfixer-runs"}
    for path in root.rglob("*"):
        if not path.is_file() or ignored.intersection(path.parts):
            continue
        relative = path.relative_to(root).as_posix()
        try:
            safe_path = resolve_repo_file(root, relative)
        except PolicyError:
            continue
        if file_pattern and not fnmatch.fnmatch(relative, file_pattern):
            continue
        try:
            text = safe_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for line_number, line in enumerate(text.splitlines(), 1):
            if query in line:
                matches.append({"path": relative, "line": line_number, "text": line})
                if len(matches) >= max_results:
                    return _success(matches)
    return _success(matches)


def read_file(
    repo_path: str | Path,
    relative_path: str | Path,
    start_line: int = 1,
    end_line: int | None = None,
) -> dict[str, Any]:
    """Read at most 200 repository lines and include their 1-based line numbers."""
    root = _guard(repo_path)
    if isinstance(root, dict):
        return root
    if start_line < 1 or (end_line is not None and end_line < start_line):
        return _error("INVALID_ARGUMENT", "Line range is invalid")
    if end_line is not None and end_line - start_line + 1 > 200:
        return _error("LIMIT_EXCEEDED", "A single read may contain at most 200 lines")
    try:
        path = resolve_repo_file(root, relative_path)
    except PolicyError as exc:
        return _error(exc.code, exc.message)
    if not path.exists() or not path.is_file():
        return _error("NOT_FOUND", f"File does not exist: {relative_path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return _error("UNSUPPORTED_FILE", "Only UTF-8 text files are supported")
    selected_end = end_line if end_line is not None else min(len(lines), start_line + 199)
    return _success(
        {
            "path": Path(relative_path).as_posix(),
            "start_line": start_line,
            "end_line": selected_end,
            "lines": [
                {"line": number, "text": lines[number - 1]}
                for number in range(start_line, min(selected_end, len(lines)) + 1)
            ],
        }
    )

