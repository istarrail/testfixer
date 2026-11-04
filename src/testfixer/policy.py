"""Path policy for repository-scoped tools."""

from __future__ import annotations

from pathlib import Path


class PolicyError(ValueError):
    """Raised when a requested repository or path violates the tool policy."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def validate_repo_path(repo_path: str | Path) -> Path:
    """Return a resolved Git repository directory or raise ``PolicyError``."""
    path = Path(repo_path).expanduser().resolve()
    if not path.exists() or not path.is_dir():
        raise PolicyError("NOT_FOUND", f"Repository directory does not exist: {repo_path}")
    marker = path / ".git"
    if not marker.exists():
        raise PolicyError("NOT_REPOSITORY", f"Directory is not a Git repository: {path}")
    if marker.is_symlink():
        raise PolicyError("PATH_FORBIDDEN", "Git metadata symlinks are not allowed")
    return path


def resolve_repo_file(repo_root: Path, relative_path: str | Path) -> Path:
    """Resolve a repository-relative file while rejecting traversal and ``.git``."""
    raw = Path(relative_path)
    if raw.is_absolute() or raw.drive:
        raise PolicyError("PATH_OUTSIDE_REPO", "Absolute paths are not allowed")
    parts = raw.parts
    if any(part == ".." for part in parts):
        raise PolicyError("PATH_OUTSIDE_REPO", "Path traversal is not allowed")
    if any(part.lower() == ".git" for part in parts):
        raise PolicyError("PATH_FORBIDDEN", "Access to .git is not allowed")
    resolved = (repo_root / raw).resolve()
    try:
        resolved.relative_to(repo_root)
    except ValueError as exc:
        raise PolicyError("PATH_OUTSIDE_REPO", "Path resolves outside the repository") from exc
    if resolved == repo_root / ".git" or (repo_root / ".git") in resolved.parents:
        raise PolicyError("PATH_FORBIDDEN", "Access to .git is not allowed")
    return resolved

