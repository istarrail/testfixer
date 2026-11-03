"""Deterministic context shaping and redaction for agent model calls."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ContextPolicy:
    history_rounds: int = 6
    max_tokens: int = 120_000
    max_evidence_items: int = 32
    max_string_chars: int = 20_000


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


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(redact(value), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
