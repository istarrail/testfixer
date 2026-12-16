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
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    normalized: bool = True
    metric: str = "token-overlap"


class Retriever(Protocol):
    def query(self, text: str, *, repo_id: str, commit_sha: str, top_k: int = 8) -> dict[str, Any]: ...


class SentenceTransformerEmbedding:
    """Local-only embedding provider; it never downloads a model at runtime."""

    def __init__(self, model_path: str, dimension: int):
        self.model_path = model_path
        self.dimension = dimension
        self.model = None
        self.error: str | None = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_path, local_files_only=True)
        except Exception as exc:  # dependency/model cache may be absent
            self.error = str(exc)

    @property
    def available(self) -> bool:
        return self.model is not None

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self.model is None:
            raise RuntimeError(self.error or "embedding model unavailable")
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [list(map(float, vector)) for vector in vectors]


def _git_sha(root: Path) -> str:
    result = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], cwd=root, text=True, encoding="utf-8", errors="replace", capture_output=True, shell=False, check=False)
    return result.stdout.strip() if result.returncode == 0 else "working-tree"


def _repo_id(root: Path) -> str:
    return hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _make_chunk(text: str, path: str, symbol: str, start: int, end: int, kind: str, repo_id: str, commit: str, reason: str | None = None) -> Chunk:
    return Chunk(text, path, symbol, start, end, kind, repo_id, commit, hashlib.sha256(text.encode("utf-8")).hexdigest(), fallback_reason=reason)


def _line_chunks(text: str, path: str, repo_id: str, commit: str, config: IndexConfig, reason: str, symbol: str = "<module>", start_line: int = 1) -> list[Chunk]:
    lines = text.splitlines()
    chunks: list[Chunk] = []
    width = max(1, config.chunk_tokens)
    start = 0
    while start < len(lines):
        end = start
        tokens = 0
        while end < len(lines) and (end == start or tokens + len(_tokens(lines[end])) <= width):
            tokens += len(_tokens(lines[end]))
            end += 1
        chunks.append(_make_chunk("\n".join(lines[start:end]), path, symbol, start_line + start, start_line + end - 1, "lines", repo_id, commit, reason))
        if end == len(lines):
            break
        overlap_tokens = 0
        overlap_start = end
        while overlap_start > start and overlap_tokens < config.overlap_tokens:
            overlap_start -= 1
            overlap_tokens += len(_tokens(lines[overlap_start]))
        start = max(start + 1, overlap_start)
    return chunks


def _ast_chunks(text: str, path: str, repo_id: str, commit: str, config: IndexConfig) -> list[Chunk]:
    tree = ast.parse(text, filename=path)
    lines = text.splitlines()
    nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and hasattr(node, "lineno")]
    chunks: list[Chunk] = []
    if not nodes:
        return [_make_chunk(text, path, "<module>", 1, len(lines), "module", repo_id, commit)]
    covered: list[tuple[int, int]] = []
    for node in sorted(nodes, key=lambda item: (item.lineno, getattr(item, "end_lineno", item.lineno))):
        start = node.lineno
        end = getattr(node, "end_lineno", start)
        symbol = getattr(node, "name", "<anonymous>")
        parent = getattr(node, "parent_symbol", None)
        if parent:
            symbol = f"{parent}.{symbol}"
        body = "\n".join(lines[start - 1 : end])
        covered.append((start, end))
        if len(_tokens(body)) <= config.chunk_tokens:
            chunks.append(_make_chunk(body, path, symbol, start, end, type(node).__name__.lower(), repo_id, commit))
        else:
            chunks.extend(_line_chunks(body, path, repo_id, commit, config, "long_symbol", symbol, start))
    module_ranges: list[tuple[int, int]] = []
    cursor = 1
    for start, end in sorted(covered):
        if cursor < start:
            module_ranges.append((cursor, start - 1))
        cursor = max(cursor, end + 1)
    if cursor <= len(lines):
        module_ranges.append((cursor, len(lines)))
    for start, end in module_ranges:
        body = "\n".join(lines[start - 1 : end])
        if body.strip():
            chunks.append(_make_chunk(body, path, "<module>", start, end, "module", repo_id, commit))
    chunks.sort(key=lambda chunk: (chunk.start_line, chunk.end_line, chunk.symbol))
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


def _allowed_source(relative: str) -> bool:
    path = Path(relative)
    return not any(part in _EXCLUDED_PARTS for part in path.parts) and (path.name in _CONFIG_NAMES or path.suffix.lower() in _SOURCE_SUFFIXES)


def _snapshot_files(root: Path, commit: str) -> list[tuple[str, str | None, str | None]]:
    """Return (relative path, text, exclusion reason) from a commit or worktree."""
    if commit == "working-tree":
        entries = [(path.relative_to(root).as_posix(), path) for path in discover_source_files(root)]
        result = []
        for relative, path in entries:
            try:
                if path.stat().st_size > 1024 * 1024:
                    result.append((relative, None, "over_1MiB"))
                else:
                    result.append((relative, path.read_text(encoding="utf-8"), None))
            except (OSError, UnicodeDecodeError) as exc:
                result.append((relative, None, f"unreadable: {exc}"))
        return result
    git = ["git", "-c", f"safe.directory={root.as_posix()}"]
    listing = subprocess.run([*git, "ls-tree", "-rlz", commit], cwd=root, capture_output=True, shell=False, check=False)
    if listing.returncode:
        raise ValueError(f"commit snapshot is unavailable: {listing.stderr.decode('utf-8', errors='replace').strip()}")
    result = []
    selected = []
    for entry in listing.stdout.split(b"\0"):
        if not entry:
            continue
        metadata, filename = entry.split(b"\t", 1)
        mode, kind, oid, size = metadata.split()
        relative = filename.decode("utf-8", errors="replace")
        if not _allowed_source(relative):
            continue
        if kind != b"blob" or mode == b"120000":
            result.append((relative, None, "not_regular_file"))
            continue
        if int(size) > 1024 * 1024:
            result.append((relative, None, "over_1MiB"))
            continue
        selected.append((relative, oid))
    if not selected:
        return result
    # One Git process reads every immutable blob; no per-file process launches.
    batch = subprocess.run([*git, "cat-file", "--batch"], cwd=root,
                           input=b"".join(oid + b"\n" for _, oid in selected), capture_output=True, check=False)
    if batch.returncode:
        raise ValueError(batch.stderr.decode("utf-8", errors="replace"))
    offset = 0
    for relative, _ in selected:
        newline = batch.stdout.index(b"\n", offset)
        size = int(batch.stdout[offset:newline].split()[-1])
        content = batch.stdout[newline + 1:newline + 1 + size]
        offset = newline + size + 2
        try:
            result.append((relative, content.decode("utf-8"), None))
        except UnicodeDecodeError:
            result.append((relative, None, "non_utf8"))
    return result


def build_chunks(repo_path: str | Path, commit_sha: str | None = None, config: IndexConfig | None = None) -> tuple[list[Chunk], dict[str, Any]]:
    root = validate_repo_path(repo_path)
    config = config or IndexConfig()
    commit = commit_sha or _git_sha(root)
    repo_id = _repo_id(root)
    chunks: list[Chunk] = []
    excluded: dict[str, str] = {}
    try:
        snapshot = _snapshot_files(root, commit)
    except ValueError as exc:
        return [], {"repo_id": repo_id, "commit_sha": commit, "index_version": INDEX_VERSION, "config": asdict(config), "file_count": 0, "chunk_count": 0, "excluded": {"<commit>": str(exc)}}
    for relative, text, exclusion in snapshot:
        if exclusion:
            excluded[relative] = exclusion
            continue
        assert text is not None
        if Path(relative).name in _CONFIG_NAMES:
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

    def __init__(self, uri: str | None = None, collection_name: str = COLLECTION_NAME, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2", embedding_dimension: int = 384):
        self.available = False
        self.reason = "Milvus URI, collection, or local embedding model is not configured"
        self.collection_name = collection_name
        self.embedding = SentenceTransformerEmbedding(embedding_model, embedding_dimension)
        try:
            from pymilvus import Collection, connections
            if uri:
                connections.connect(alias="default", uri=uri)
                self.collection = Collection(collection_name)
                self.collection.load()
                self.available = self.embedding.available
        except ImportError:
            self.reason = "pymilvus is not installed"
        except Exception as exc:
            self.reason = f"Milvus unavailable: {exc}"

    @staticmethod
    def schema(dimension: int = 384) -> dict[str, Any]:
        return {"collection": COLLECTION_NAME, "primary_key": "chunk_id", "vector_field": "embedding", "dimension": dimension, "metric_type": "COSINE", "metadata_fields": ["repo_id", "commit_sha", "path", "symbol", "start_line", "end_line", "content_hash", "text", "index_version"]}

    def query(self, text: str, *, repo_id: str, commit_sha: str, top_k: int = 8) -> dict[str, Any]:
        if not self.available:
            return {"status": "error", "data": {"rag_unavailable": True, "retrieval": "milvus", "filters": {"repo_id": repo_id, "commit_sha": commit_sha}}, "error": {"code": "RAG_UNAVAILABLE", "message": self.reason}}
        try:
            vector = self.embedding.encode([text])[0]
            expr = f'repo_id == "{repo_id}" and commit_sha == "{commit_sha}"'
            hits = self.collection.search([vector], "embedding", limit=top_k, expr=expr, output_fields=["text", "path", "symbol", "start_line", "end_line", "repo_id", "commit_sha", "content_hash", "index_version"])[0]
            results = [{"score": float(hit.distance), "retrieval": "milvus", "chunk": dict(hit.entity)} for hit in hits]
            return {"status": "success", "data": {"results": results, "retrieval": "milvus", "filters": {"repo_id": repo_id, "commit_sha": commit_sha}}, "error": None}
        except Exception as exc:
            return {"status": "error", "data": {"rag_unavailable": True, "retrieval": "milvus"}, "error": {"code": "RAG_UNAVAILABLE", "message": str(exc)}}
