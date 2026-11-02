"""Deterministic source chunking and retrieval with an optional Milvus adapter.

The local index is deliberately dependency-light. It is suitable for offline
development and provides the same metadata contract as the Milvus backend.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from testfixer.policy import PolicyError, validate_repo_path

INDEX_VERSION = "ast-chunks-v1"
COLLECTION_NAME = "testfixer_code_chunks"
DEFAULT_CHUNK_TOKENS = 400
DEFAULT_OVERLAP_TOKENS = 50
_SOURCE_SUFFIXES = {".py"}
_CONFIG_NAMES = {"pyproject.toml", "setup.cfg", "setup.py"}
_EXCLUDED_PARTS = {".git", ".venv", "venv", "__pycache__", "dist", "build", ".pytest_cache", "node_modules"}
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")


@dataclass(frozen=True)
class Chunk:
    text: str
    path: str
    symbol: str
    start_line: int
    end_line: int
    chunk_type: str
    repo_id: str
    commit_sha: str
    content_hash: str
    index_version: str = INDEX_VERSION
    fallback_reason: str | None = None


@dataclass(frozen=True)
class IndexConfig:
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS
    tokenizer: str = "identifier-regex-v1"
    chunker_version: str = INDEX_VERSION
    embedding_model: str = "deterministic-token-overlap-v1"
    embedding_dimension: int = 0
    normalized: bool = True
    metric: str = "token-overlap"


class Retriever(Protocol):
    def query(self, text: str, *, repo_id: str, commit_sha: str, top_k: int = 8) -> dict[str, Any]: ...


def _git_sha(root: Path) -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, shell=False, check=False)
    return result.stdout.strip() if result.returncode == 0 else "working-tree"


def _repo_id(root: Path) -> str:
    return hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _make_chunk(text: str, path: str, symbol: str, start: int, end: int, kind: str, repo_id: str, commit: str, reason: str | None = None) -> Chunk:
    return Chunk(text, path, symbol, start, end, kind, repo_id, commit, hashlib.sha256(text.encode("utf-8")).hexdigest(), fallback_reason=reason)


def _line_chunks(text: str, path: str, repo_id: str, commit: str, config: IndexConfig, reason: str) -> list[Chunk]:
    lines = text.splitlines()
    chunks: list[Chunk] = []
    width = max(1, config.chunk_tokens)
    overlap = min(config.overlap_tokens, width - 1)
    start = 0
    while start < len(lines):
        end = min(len(lines), start + width)
        chunks.append(_make_chunk("\n".join(lines[start:end]), path, "<module>", start + 1, end, "lines", repo_id, commit, reason))
        if end == len(lines):
            break
        start = end - overlap
    return chunks


def _ast_chunks(text: str, path: str, repo_id: str, commit: str, config: IndexConfig) -> list[Chunk]:
    tree = ast.parse(text, filename=path)
    lines = text.splitlines()
    nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and hasattr(node, "lineno")]
    chunks: list[Chunk] = []
    if not nodes:
        return [_make_chunk(text, path, "<module>", 1, len(lines), "module", repo_id, commit)]
    for node in sorted(nodes, key=lambda item: (item.lineno, getattr(item, "end_lineno", item.lineno))):
        start = node.lineno
        end = getattr(node, "end_lineno", start)
        symbol = getattr(node, "name", "<anonymous>")
        parent = getattr(node, "parent_symbol", None)
        if parent:
            symbol = f"{parent}.{symbol}"
        body = "\n".join(lines[start - 1 : end])
        if len(_tokens(body)) <= config.chunk_tokens:
            chunks.append(_make_chunk(body, path, symbol, start, end, type(node).__name__.lower(), repo_id, commit))
        else:
            chunks.extend(_line_chunks(body, path, repo_id, commit, config, "long_symbol"))
    return chunks


def discover_source_files(repo_path: str | Path) -> list[Path]:
    root = validate_repo_path(repo_path)
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or any(part in _EXCLUDED_PARTS for part in path.relative_to(root).parts):
            continue
        if path.name in _CONFIG_NAMES or path.suffix.lower() in _SOURCE_SUFFIXES:
            try:
                if path.stat().st_size <= 1024 * 1024:
                    files.append(path)
            except OSError:
                continue
    return sorted(files)


def build_chunks(repo_path: str | Path, commit_sha: str | None = None, config: IndexConfig | None = None) -> tuple[list[Chunk], dict[str, Any]]:
    root = validate_repo_path(repo_path)
    config = config or IndexConfig()
    commit = commit_sha or _git_sha(root)
    repo_id = _repo_id(root)
    chunks: list[Chunk] = []
    excluded: dict[str, str] = {}
    for path in discover_source_files(root):
        relative = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            excluded[relative] = f"unreadable: {exc}"
            continue
        if path.name in _CONFIG_NAMES:
            chunks.append(_make_chunk(text, relative, "<config>", 1, len(text.splitlines()), "config", repo_id, commit))
            continue
        try:
            chunks.extend(_ast_chunks(text, relative, repo_id, commit, config))
        except (SyntaxError, ValueError) as exc:
            chunks.extend(_line_chunks(text, relative, repo_id, commit, config, f"ast_error:{type(exc).__name__}"))
    manifest = {"repo_id": repo_id, "commit_sha": commit, "index_version": INDEX_VERSION, "config": asdict(config), "file_count": len({chunk.path for chunk in chunks}), "chunk_count": len(chunks), "excluded": excluded}
    return chunks, manifest


class DeterministicRetriever:
    """Offline lexical retriever used when embeddings/Milvus are unavailable."""

    def __init__(self, chunks: list[Chunk] | None = None, manifest: dict[str, Any] | None = None):
        self.chunks = chunks or []
        self.manifest = manifest or {}

    @classmethod
    def build(cls, repo_path: str | Path, commit_sha: str | None = None, config: IndexConfig | None = None) -> "DeterministicRetriever":
        chunks, manifest = build_chunks(repo_path, commit_sha, config)
        return cls(chunks, manifest)

    def save(self, directory: str | Path) -> Path:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "manifest.json").write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (target / "chunks.jsonl").write_text("\n".join(json.dumps(asdict(chunk), ensure_ascii=False) for chunk in self.chunks) + "\n", encoding="utf-8")
        return target / "manifest.json"

    @classmethod
    def load(cls, directory: str | Path) -> "DeterministicRetriever":
        target = Path(directory)
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**json.loads(line)) for line in (target / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        return cls(chunks, manifest)

    def query(self, text: str, *, repo_id: str, commit_sha: str, top_k: int = 8) -> dict[str, Any]:
        if not self.chunks:
            return {"status": "success", "data": {"results": [], "retrieval": "deterministic", "filters": {"repo_id": repo_id, "commit_sha": commit_sha}, "reason": "empty_index"}, "error": None}
        wanted = set(_tokens(text))
        ranked: list[tuple[float, Chunk]] = []
        for chunk in self.chunks:
            if chunk.repo_id != repo_id or chunk.commit_sha != commit_sha:
                continue
            available = set(_tokens(chunk.text + " " + chunk.path + " " + chunk.symbol))
            score = len(wanted & available) / max(1, len(wanted))
            if score > 0:
                ranked.append((score, chunk))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].path, pair[1].start_line, pair[1].symbol))
        results = [{"score": round(score, 6), "retrieval": "deterministic", "chunk": asdict(chunk)} for score, chunk in ranked[: max(0, top_k)]]
        return {"status": "success", "data": {"results": results, "retrieval": "deterministic", "filters": {"repo_id": repo_id, "commit_sha": commit_sha}, "sort": "token_overlap_desc_then_source_order"}, "error": None}


class MilvusRetriever:
    """Optional read-only adapter; absence or outage is explicit, never silent."""

    def __init__(self, **_: Any):
        self.available = False
        try:
            import pymilvus  # noqa: F401
            self.available = True
        except ImportError:
            self.reason = "pymilvus is not installed"
        else:
            self.reason = "Milvus connection is not configured"

    def query(self, text: str, *, repo_id: str, commit_sha: str, top_k: int = 8) -> dict[str, Any]:
        if not self.available:
            return {"status": "error", "data": {"rag_unavailable": True, "retrieval": "milvus", "filters": {"repo_id": repo_id, "commit_sha": commit_sha}}, "error": {"code": "RAG_UNAVAILABLE", "message": self.reason}}
        return {"status": "error", "data": {"rag_unavailable": True, "retrieval": "milvus"}, "error": {"code": "RAG_UNAVAILABLE", "message": self.reason}}
