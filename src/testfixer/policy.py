"""仓库工具的路径限制。"""

from __future__ import annotations

from pathlib import Path


class PolicyError(ValueError):
    """请求的仓库或路径违反工具策略时抛出。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def validate_repo_path(repo_path: str | Path) -> Path:
    """返回解析后的 Git 仓库目录，校验失败时抛出 ``PolicyError``。"""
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
    """解析仓库相对路径，拒绝路径越界和访问 ``.git``。"""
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

