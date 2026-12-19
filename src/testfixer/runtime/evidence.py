"""根据异常栈和测试导入构建证据，决定是否补充检索。"""

from __future__ import annotations

import ast
import re
import time
from pathlib import Path
from typing import Any

from testfixer.policy import PolicyError, resolve_repo_file
from testfixer.tools.repo import read_file, search_code

from .state import RAG_MODES, RunMode


def _has_local_source(source: list[dict[str, Any]], frames: list[dict[str, Any]]) -> bool:
    """判断失败位置是否集中在一个实现文件，且附近有足够的可读源码。"""
    locations = {
        frame["path"]: frame["line"]
        for frame in frames
        if frame["path"].endswith(".py")
        and not any(part in {"test", "tests"} for part in Path(frame["path"]).parts)
        and not Path(frame["path"]).name.startswith("test_")
    }
    if len(locations) != 1:
        return False
    path, line = next(iter(locations.items()))
    return any(
        item.get("path") == path
        and any(row["line"] == line and row["text"].strip() for row in item.get("lines", []))
        and sum(bool(row["text"].strip()) for row in item.get("lines", [])) >= 4
        for item in source
    )


def build_fixed_queries(
    repo_path: str | Path | None, test_result: dict[str, Any], target_test: str | None
) -> list[str]:
    terms: list[str] = []
    data = test_result.get("data") or test_result
    terms.extend(term for term in data.get("evidence_symbols", []) if isinstance(term, str))
    for frame in data.get("traceback_frames", []) or []:
        stem = Path(str(frame.get("path", ""))).stem
        if stem:
            terms.append(stem)
    if repo_path and target_test:
        try:
            target_test = target_test.split("::", 1)[0]
            path = resolve_repo_file(Path(repo_path).resolve(), target_test)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=target_test)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    terms.extend(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    terms.extend(alias.name for alias in node.names if alias.name != "*")
        except (OSError, UnicodeDecodeError, SyntaxError, PolicyError):
            pass
        terms.append(Path(target_test).stem)
    return list(dict.fromkeys(term for term in terms if term and term not in {"pytest", "typing"}))


def collect_source(
    repo_path: str | Path | None, test_result: dict[str, Any], target_test: str | None, queries: list[str]
) -> list[dict[str, Any]]:
    source: list[dict[str, Any]] = []
    if repo_path:
        data = test_result.get("data") or test_result
        frames = data.get("traceback_frames", [])
        symbols = [
            name for name in data.get("evidence_symbols", []) if isinstance(name, str) and name.isidentifier()
        ]
        test_path = Path(target_test.split("::", 1)[0]).as_posix() if target_test else None
        for frame in frames[:8]:
            line = int(frame.get("line", 1))
            read = read_file(
                repo_path, frame.get("path", ""), start_line=max(1, line - 12), end_line=line + 18
            )
            if read.get("status") == "success":
                snippet = read["data"]
                source.append(snippet)
                if snippet["path"] == test_path:
                    text = next((row["text"] for row in snippet["lines"] if row["line"] == line), "")
                    symbols.extend(
                        name for name in re.findall(r"\b([A-Za-z_]\w*)\s*\(", text) if name in queries
                    )
        definitions = []
        for name in list(dict.fromkeys(symbols))[:4]:
            found = search_code(repo_path, f"def {name}(", file_pattern="*.py", max_results=2)
            for hit in found.get("data") or []:
                if not hit["text"].lstrip().startswith((f"def {name}(", f"async def {name}(")):
                    continue
                line = hit["line"]
                read = read_file(repo_path, hit["path"], start_line=max(1, line - 3), end_line=line + 10)
                if read.get("status") == "success":
                    definitions.append(read["data"])
        source = definitions + source
        for query in queries:
            found = search_code(repo_path, query, file_pattern="*.py", max_results=8)
            if found.get("status") == "success":
                source.extend(found.get("data", []))
    return source


def collect_evidence(
    *,
    repo_path: str | Path | None,
    test_result: dict[str, Any],
    target_test: str | None,
    mode: RunMode,
    task: str,
    retry: bool,
    adaptive: bool,
    retriever: Any,
    repo_id: str | None,
    commit_sha: str | None,
    traces: list[dict[str, Any]],
    source_evidence: list[dict[str, Any]] | None = None,
    rag_evidence: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if mode == "L0":
        return [], []
    queries = build_fixed_queries(repo_path, test_result, target_test)
    source = (
        source_evidence
        if source_evidence is not None
        else collect_source(repo_path, test_result, target_test, queries)
    )
    if mode not in RAG_MODES:
        return source, []
    if rag_evidence is not None:
        return source, rag_evidence
    rag: list[dict[str, Any]] = []
    data = test_result.get("data") or test_result
    needs_retry_evidence = retry or bool(
        test_result.get("observation") or test_result.get("model_observation")
    )
    skip = (
        adaptive and not needs_retry_evidence and _has_local_source(source, data.get("traceback_frames", []))
    )
    if skip:
        traces.append(
            {
                "retrieval": "skipped",
                "reason": "single_source_frame_with_code",
                "candidate_count": 0,
                "deduplicated": 0,
                "duration_seconds": 0,
            }
        )
    elif retriever and repo_id and commit_sha:
        started = time.monotonic()
        query = " ".join([*queries, task[:500]])
        result = retriever.query(query, repo_id=repo_id, commit_sha=commit_sha, top_k=10)
        data = result.get("data") or {}
        candidates = data.get("results", [])
        seen: set[tuple[Any, ...]] = set()
        for item in candidates:
            chunk = item.get("chunk") or {}
            key = (chunk.get("path"), chunk.get("start_line"), chunk.get("end_line"))
            if key in seen:
                continue
            seen.add(key)
            rag.append(
                {
                    "retrieval": data.get("retrieval") or "unavailable",
                    "score": item.get("score"),
                    "filters": data.get("filters"),
                    "chunk": chunk,
                }
            )
        traces.append(
            {
                "query": query,
                "filters": data.get("filters"),
                "candidate_count": len(candidates),
                "results": candidates,
                "top_k": 10,
                "scores": [item.get("score") for item in candidates],
                "retrieval": data.get("retrieval") or "unavailable",
                "deduplicated": len(rag),
                "merged": 0,
                "injected_tokens": 0,
                "trimmed_items": 0,
                "duration_seconds": round(time.monotonic() - started, 3),
                "reason": data.get("reason") or (result.get("error") or {}).get("message"),
            }
        )
        if result.get("error"):
            rag.append({"retrieval": "unavailable", "rag_unavailable": True, "error": result["error"]})
    else:
        traces.append(
            {
                "query": " ".join(queries),
                "filters": {"repo_id": repo_id, "commit_sha": commit_sha},
                "candidate_count": 0,
                "top_k": 10,
                "scores": [],
                "retrieval": "unavailable",
                "deduplicated": 0,
                "merged": 0,
                "injected_tokens": 0,
                "trimmed_items": 0,
                "duration_seconds": 0,
                "reason": "retriever or repository snapshot configuration unavailable",
            }
        )
    return source, rag
