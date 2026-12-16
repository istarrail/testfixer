"""Validation, application, and reversible tracking for agent unified diffs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from testfixer.policy import PolicyError, resolve_repo_file, validate_repo_path

try:
    from unidiff import PatchSet
except ImportError:  # pragma: no cover - dependency is declared in pyproject
    PatchSet = None  # type: ignore[assignment,misc]


MAX_FILES = 3
MAX_CHANGED_LINES = 100


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"status": "error", "data": extra or None, "error": {"code": code, "message": message}}


def _success(data: dict[str, Any]) -> dict[str, Any]:
    return {"status": "success", "data": data, "error": None}


def _parse(diff: str):
    if PatchSet is None:
        raise RuntimeError("python-unidiff is not installed")
    try:
        return PatchSet(diff.splitlines(keepends=True))
    except Exception as exc:  # unidiff exposes several parser exception types
        raise ValueError(str(exc)) from exc


_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$")


def _recount_single_file(diff: str) -> str:
    """Recount hunk bodies for an unambiguous single-file text diff."""
    lines = diff.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if lines and lines[0].startswith("diff --git "):
        offset = 1
    else:
        offset = 0
    if offset < len(lines) and lines[offset].startswith("index "):
        offset += 1
    if len(lines) < offset + 4 or not lines[offset].startswith("--- a/") or not lines[offset + 1].startswith("+++ b/"):
        return diff
    output = lines[:offset + 2]
    cursor = offset + 2
    while cursor < len(lines):
        match = _HUNK_HEADER.fullmatch(lines[cursor])
        if not match:
            return diff
        end = cursor + 1
        while end < len(lines) and not lines[end].startswith("@@ "):
            end += 1
        body = lines[cursor + 1:end]
        if not body or any(
            not line.startswith((" ", "+", "-")) or line.startswith(("--- ", "+++ "))
            for line in body
        ):
            return diff
        old_count = sum(line[0] != "+" for line in body)
        new_count = sum(line[0] != "-" for line in body)
        if not old_count or old_count == new_count == len(body):
            return diff
        old_start, new_start, label = match.groups()
        output.extend([f"@@ -{old_start},{old_count} +{new_start},{new_count} @@{label}", *body])
        cursor = end
    return "\n".join(output) + "\n"


def _patch_failure_context(root: Path, diff: str, message: str) -> dict[str, Any]:
    match = re.search(r"^error: patch failed: (.+):(\d+)\s*$", message, re.MULTILINE)
    if not match:
        return {}
    relative, line = match[1], int(match[2])
    try:
        for patched in _parse(diff):
            if _strip_diff_prefix(patched.source_file) != relative:
                continue
            hunk = min(patched, key=lambda item: abs(item.source_start - line))
            source = resolve_repo_file(root, relative).read_text(encoding="utf-8").split("\n")
            start = max(1, line - 3)
            end = min(len(source), line + min(hunk.source_length, 15) + 3)
            return {"path": relative, "line": line,
                    "expected": [str(item).rstrip("\r\n")[:240] for item in hunk if item.is_context or item.is_removed][:15],
                    "actual": [{"line": i, "text": source[i - 1][:240]} for i in range(start, end + 1)]}
    except (OSError, ValueError):
        pass
    return {}


def _path_for_file(path: str) -> str:
    if "\x00" in path:
        raise ValueError("NUL bytes are not allowed")
    normalized = path.replace("\\", "/")
    if normalized == "/dev/null":
        return normalized
    if normalized.startswith("/") or Path(normalized).drive:
        raise ValueError("absolute paths are not allowed")
    if any(part in {"..", ".git"} or part.lower() == ".git" for part in Path(normalized).parts):
        raise ValueError("repository metadata and traversal paths are forbidden")
    return normalized


def _strip_diff_prefix(path: str) -> str:
    return "/dev/null" if path == "/dev/null" else path[2:] if path[:2] in {"a/", "b/"} else path


def _changed_lines(patchset) -> int:
    return sum(hunk.added + hunk.removed for patched in patchset for hunk in patched)


def validate_patch(repo_path: str | Path, diff: str) -> dict[str, Any]:
    """Parse and policy-check an agent unified diff without changing the repository."""
    try:
        root = validate_repo_path(repo_path)
    except PolicyError as exc:
        return _error(exc.code, exc.message)
    if not isinstance(diff, str) or not diff.strip():
        return _error("INVALID_PATCH", "Patch must be a non-empty unified diff")
    try:
        patchset = _parse(diff)
    except RuntimeError as exc:
        return _error("DEPENDENCY_ERROR", str(exc))
    except ValueError as exc:
        return _error("INVALID_PATCH", f"Unable to parse unified diff: {exc}")
    if not patchset:
        return _error("INVALID_PATCH", "Patch contains no file changes")
    if len(patchset) > MAX_FILES:
        return _error("LIMIT_EXCEEDED", f"A patch may modify at most {MAX_FILES} files")
    changed = _changed_lines(patchset)
    if changed > MAX_CHANGED_LINES:
        return _error("LIMIT_EXCEEDED", f"A patch may change at most {MAX_CHANGED_LINES} lines")
    files: list[dict[str, Any]] = []
    for patched in patchset:
        if getattr(patched, "is_binary_file", False):
            return _error("BINARY_FORBIDDEN", "Binary file patches are forbidden")
        try:
            old = _path_for_file(_strip_diff_prefix(patched.source_file))
            new = _path_for_file(_strip_diff_prefix(patched.target_file))
        except ValueError as exc:
            return _error("INVALID_PATH", str(exc))
        if old != new and old != "/dev/null" and new != "/dev/null":
            return _error("RENAME_FORBIDDEN", "Renames are not supported")
        relative = new if new != "/dev/null" else old
        if relative == "/dev/null":
            return _error("INVALID_PATH", "Patch must target a repository file")
        if Path(relative).suffix.lower() in {".bin", ".exe", ".dll", ".png", ".jpg", ".jpeg", ".gif", ".zip"}:
            return _error("BINARY_FORBIDDEN", f"Binary file patch is forbidden: {relative}")
        try:
            target = resolve_repo_file(root, relative)
        except PolicyError as exc:
            return _error(exc.code, exc.message)
        files.append({"path": relative, "added": sum(h.added for h in patched), "removed": sum(h.removed for h in patched), "exists": target.exists()})
    return _success({"files": files, "file_count": len(files), "changed_lines": changed})


def _apply_to_tree(root: Path, diff: str) -> None:
    """Use git's mature hunk application after unidiff policy validation."""
    # A dry tree has no .git attributes. Match LF patch context consistently,
    # then restore the original newline convention for each CRLF worktree file.
    originals: dict[Path, bytes] = {}
    crlf: set[Path] = set()
    for patched in _parse(diff):
        relative = _strip_diff_prefix(patched.source_file)
        if relative != "/dev/null":
            path = resolve_repo_file(root, relative)
            if path.is_file():
                content = path.read_bytes()
                originals[path] = content
                if b"\r\n" in content:
                    if b"\n" in content.replace(b"\r\n", b""):
                        raise RuntimeError(f"Mixed line endings require manual review: {relative}")
                    crlf.add(path)
    for path in crlf:
        path.write_bytes(originals[path].replace(b"\r\n", b"\n"))
    try:
        normalized = diff.replace("\r\n", "\n")
        _apply_lf_patch(root, normalized if normalized.endswith("\n") else normalized + "\n")
    except Exception:
        for path, content in originals.items():
            path.write_bytes(content)
        raise
    for path in crlf:
        if path.exists():
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))


def _apply_lf_patch(root: Path, diff: str) -> None:
    result = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn", "--recount", "--unidiff-zero", "-"],
        cwd=root,
        # Keep LF bytes intact on Windows. text=True normalizes stdin to CRLF
        # and makes patches against LF worktrees fail their context match.
        input=diff.encode("utf-8"),
        text=False,
        capture_output=True,
        shell=False,
        check=False,
    )
    if result.returncode:
        stderr = result.stderr.decode("utf-8", errors="replace") if isinstance(result.stderr, bytes) else str(result.stderr or "")
        raise RuntimeError(stderr.strip() or "git apply rejected the patch")


def apply_patch(repo_path: str | Path, diff: str, run_id: str | None = None) -> dict[str, Any]:
    """Validate, dry-apply, then apply a patch while recording reversible snapshots."""
    validation = validate_patch(repo_path, diff)
    recounted = False
    if (validation.get("error") or {}).get("message", "").startswith("Unable to parse unified diff:"):
        normalized = _recount_single_file(diff)
        if normalized != diff:
            corrected = validate_patch(repo_path, normalized)
            if corrected["status"] == "success":
                diff, validation = normalized, corrected
                recounted = True
    if validation["status"] != "success":
        return validation
    root = validate_repo_path(repo_path)
    run_id = run_id or uuid.uuid4().hex
    record_dir = root / ".testfixer-runs" / "patches" / run_id
    record_dir.mkdir(parents=True, exist_ok=False)
    git_prefix = ["git", "-c", f"safe.directory={root.as_posix()}"]
    before = subprocess.run([*git_prefix, "diff", "--binary", "--", *[f["path"] for f in validation["data"]["files"]]], cwd=root, text=True, encoding="utf-8", errors="replace", capture_output=True, shell=False, check=False)
    (record_dir / "user.diff").write_text(before.stdout, encoding="utf-8")
    snapshot_dir = record_dir / "before"
    snapshot_dir.mkdir()
    for item in validation["data"]["files"]:
        path = resolve_repo_file(root, item["path"])
        if path.exists():
            destination = snapshot_dir / item["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    temp_root = Path(tempfile.mkdtemp(prefix="testfixer-patch-", dir=root / ".testfixer-runs"))
    try:
        # Git only needs the original contents of the validated patch targets.
        # Unrelated files can be large or exceed Windows' path limits here.
        shutil.copytree(snapshot_dir, temp_root, dirs_exist_ok=True)
        # Prevent discovery of a parent repository when the scratch copy is on
        # D: inside a managed workspace. This empty repo has no user history.
        subprocess.run(["git", "init", str(temp_root)], capture_output=True, check=True)
        _apply_to_tree(temp_root, diff)
    except Exception as exc:
        shutil.rmtree(temp_root, ignore_errors=True)
        shutil.rmtree(record_dir, ignore_errors=True)
        return _error("PATCH_APPLY_FAILED", str(exc), run_id=run_id, hunk=_patch_failure_context(root, diff, str(exc)))
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
    try:
        _apply_to_tree(root, diff)
    except Exception as exc:
        return _error("PATCH_APPLY_FAILED", str(exc), run_id=run_id, hunk=_patch_failure_context(root, diff, str(exc)))
    agent_diff = subprocess.run([*git_prefix, "diff", "--binary", "--", *[f["path"] for f in validation["data"]["files"]]], cwd=root, text=True, encoding="utf-8", errors="replace", capture_output=True, shell=False, check=False).stdout
    (record_dir / "agent.diff").write_text(agent_diff, encoding="utf-8")
    after_dir = record_dir / "after"
    after_dir.mkdir()
    for item in validation["data"]["files"]:
        path = resolve_repo_file(root, item["path"])
        if path.exists():
            destination = after_dir / item["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    (record_dir / "metadata.json").write_text(json.dumps({"run_id": run_id, "files": validation["data"]["files"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    return _success({"run_id": run_id, "files": validation["data"]["files"], "agent_diff": agent_diff, "hunk_counts_recomputed": recounted})


def revert_agent_patch(repo_path: str | Path, run_id: str) -> dict[str, Any]:
    """Restore only files unchanged since this run's agent diff was recorded."""
    try:
        root = validate_repo_path(repo_path)
    except PolicyError as exc:
        return _error(exc.code, exc.message)
    record_dir = root / ".testfixer-runs" / "patches" / run_id
    try:
        metadata = json.loads((record_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _error("NOT_FOUND", f"Patch run was not found: {run_id}", detail=str(exc))
    conflicts: list[str] = []
    for item in metadata["files"]:
        path = resolve_repo_file(root, item["path"])
        saved = record_dir / "before" / item["path"]
        after = record_dir / "after" / item["path"]
        if path.exists() and after.exists():
            if path.read_bytes() != after.read_bytes():
                conflicts.append(item["path"])
        elif path.exists() != after.exists():
            conflicts.append(item["path"])
    if conflicts:
        return _error("REVERT_CONFLICT", "Files changed after the agent patch", conflicts=conflicts)
    restored: list[str] = []
    for item in metadata["files"]:
        path = resolve_repo_file(root, item["path"])
        saved = record_dir / "before" / item["path"]
        if saved.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(saved, path)
        elif path.exists():
            path.unlink()
        restored.append(item["path"])
    return _success({"run_id": run_id, "restored": restored, "user_diff": (record_dir / "user.diff").read_text(encoding="utf-8")})
