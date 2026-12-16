"""Deterministic context shaping and redaction for agent model calls."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ContextPolicy:
    history_rounds: int = 6
    max_tokens: int = 120_000
    max_evidence_items: int = 32
    max_string_chars: int = 20_000
    profile: str = "standard"

    @classmethod
    def from_env(cls) -> ContextPolicy:
        profile = os.getenv("TESTFIXER_CONTEXT_PROFILE", "standard")
        if profile not in {"standard", "compact"}:
            raise ValueError("TESTFIXER_CONTEXT_PROFILE must be standard or compact")
        return cls(profile=profile)


_SECRET_KEYS = {"api_key", "apikey", "authorization", "access_token", "secret", "password"}


def redact(value: Any, *, max_string_chars: int = 20_000) -> Any:
    """Return JSON-safe data with secret-looking fields and huge strings removed."""
    if isinstance(value, dict):
        return {str(key): "[REDACTED]" if str(key).lower() in _SECRET_KEYS or "key" in str(key).lower() and "monkey" not in str(key).lower() else redact(item, max_string_chars=max_string_chars) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, max_string_chars=max_string_chars) for item in value]
    if isinstance(value, str) and len(value) > max_string_chars:
        return value[:max_string_chars] + f"\n... [truncated {len(value) - max_string_chars} chars] ..."
    return value


def estimate_tokens(value: Any) -> int:
    return max(1, len(json.dumps(value, ensure_ascii=False, default=str)) // 4)


def compact_history(history: list[dict[str, Any]], policy: ContextPolicy) -> list[dict[str, Any]]:
    """Keep system context and the most recent configurable number of turns."""
    if policy.history_rounds < 1:
        return [item for item in history if item.get("role") == "system"]
    systems = [redact(item, max_string_chars=policy.max_string_chars) for item in history if item.get("role") == "system"]
    system = systems[-1:]  # Keep the current system policy, not stale copies.
    rest = [redact(item, max_string_chars=policy.max_string_chars) for item in history if item.get("role") != "system"]
    rest = rest[-policy.history_rounds * 4 :]
    while rest and estimate_tokens(system + rest) > policy.max_tokens:
        rest.pop(0)
    return system + rest


def trim_evidence(items: list[Any], policy: ContextPolicy) -> list[Any]:
    return [redact(item, max_string_chars=policy.max_string_chars) for item in items[: policy.max_evidence_items]]


def fit_context(user: dict[str, Any], policy: ContextPolicy) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trim lowest-priority evidence first, then cap log text while retaining test IDs."""
    result = redact(user, max_string_chars=policy.max_string_chars)
    removed = 0
    truncated_logs: set[str] = set()
    while estimate_tokens(result) > policy.max_tokens:
        for key in ("rag_evidence", "source_evidence"):
            items = result.get(key)
            if items:
                items.pop()
                removed += 1
                break
        else:
            test_result = result.get("test_result", {})
            data = test_result.get("data", {}) if isinstance(test_result, dict) else {}
            text_keys = [key for key in ("stdout", "stderr") if isinstance(data.get(key), str) and data[key] and key not in truncated_logs]
            if not text_keys:
                break
            key = max(text_keys, key=lambda item: len(data[item]))
            data[key] = data[key][: max(64, policy.max_tokens)] + "\n...[context truncated]..."
            truncated_logs.add(key)
            removed += 1
    return result, {"estimated_tokens": estimate_tokens(result), "removed_items": removed, "within_budget": estimate_tokens(result) <= policy.max_tokens}


def _excerpt(value: str, limit: int, *, tail: bool = False) -> str:
    if len(value) <= limit:
        return value
    if tail:
        return "[earlier text omitted]\n" + value[-limit:]
    head = value[:limit].rsplit("\n", 1)[0] if "\n" in value[:limit] else value[:limit]
    return head + "\n[remaining text omitted]"


def _source_lines(data: dict[str, Any]) -> dict[str, Any]:
    rows = data.get("lines", [])
    return {
        "path": data["path"],
        "start_line": data["start_line"],
        "end_line": data["end_line"],
        "lines": "\n".join(f"{row['line']}: {row['text']}" for row in rows),
    }


def _ranked_chunks(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    selected = []
    counts: dict[str, int] = {}
    for row in rows:
        chunk = row.get("chunk")
        if not chunk:
            selected.append(row)
            continue
        path = chunk.get("path", "")
        if counts.get(path, 0) >= 2:
            continue
        counts[path] = counts.get(path, 0) + 1
        selected.append({
            "retrieval": row.get("retrieval"),
            "score": row.get("score"),
            "chunk": {
                **{key: chunk.get(key) for key in ("path", "symbol", "start_line", "end_line")},
                "text": _excerpt(chunk.get("text", ""), 1300),
            },
        })
        if len(selected) >= limit:
            break
    return selected


def compact_evidence(user: dict[str, Any]) -> dict[str, Any]:
    """Keep actionable failure evidence and bounded, ranked source snippets."""
    user = dict(user)
    result = dict(user["test_result"])
    data = result.get("data") or {}
    if data:
        result["data"] = {
            key: data[key] for key in (
                "exit_code", "failed_tests", "error_tests", "traceback_frames",
                "semantic_task_id", "evidence_symbols",
            ) if key in data
        }
        for key in ("stdout", "stderr"):
            if data.get(key):
                result["data"][key] = _excerpt(data[key], 2400, tail=True)
        trace = next((row.get("traceback") for row in data.get("testcases", []) if row.get("traceback")), None)
        if trace and not any(data.get(key) for key in ("stdout", "stderr")):
            result["data"]["failure_traceback"] = _excerpt(trace, 2400, tail=True)
    user["test_result"] = result
    user["current_diff"] = _excerpt(user["current_diff"], 2400)
    if "source_evidence" in user:
        source = {}
        for item in user["source_evidence"]:
            key = (item.get("path"), item.get("line", item.get("start_line")), item.get("end_line"))
            if key not in source:
                source[key] = _source_lines(item) if "lines" in item else item
        rows = list(source.values())[:16]
        user["source_evidence"] = [
            {key: _excerpt(value, 900) if key in {"lines", "text"} else value for key, value in row.items()}
            for row in rows
        ]
    if "rag_evidence" in user:
        user["rag_evidence"] = _ranked_chunks(user["rag_evidence"], 5)
    return user


def compact_tool_result(name: str, result: dict[str, Any]) -> dict[str, Any]:
    data = result.get("data")
    if result.get("status") == "duplicate_suppressed":
        return {"status": "duplicate_suppressed", "message": "This tool request already ran. Use the earlier result or refine the query."}
    if result.get("status") != "success":
        return {"status": result.get("status"), "error": result.get("error")}
    if name == "read_file" and isinstance(data, dict) and {"path", "lines", "start_line", "end_line"} <= data.keys():
        data = _source_lines(data)
        data["lines"] = _excerpt(data["lines"], 6500)
    if name == "retrieve_code" and isinstance(data, dict):
        data = {**data, "results": _ranked_chunks(data.get("results", []), 5)}
    if name == "get_repo_status" and isinstance(data, dict):
        data = {**data, "diff": _excerpt(data.get("diff", ""), 2400)}
    return {"status": result["status"], "data": data}


def compact_tool_history(messages: list[dict[str, Any]], *, max_groups: int = 2) -> list[dict[str, Any]]:
    """Keep recent tool call/reply groups intact and summarize older lookups."""
    groups = [i for i, item in enumerate(messages) if item.get("role") == "assistant" and item.get("tool_calls")]
    if not groups:
        return messages
    first = groups[0]
    keep_from = groups[-max_groups] if len(groups) > max_groups else first
    output = list(messages[:first])
    older = [m["content"] for m in messages[first:keep_from] if m.get("role") == "observation"]
    if older:
        output.append({"role": "user", "content": {"earlier_tool_lookups": [
            {key: entry[key] for key in ("tool", "status", "arguments", "locations") if key in entry}
            for entry in older[-12:]
        ], "note": "Read a listed source location again if exact lines are needed."}})
    output.extend(m for m in messages[keep_from:] if m.get("role") != "observation")
    return output


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(redact(value), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
