"""运行模式、预算与单次修复的状态。"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, get_args

RunMode = Literal["L0", "L1", "L1-RAG", "L2", "L2-RAG"]
OutputKind = Literal["patch", "diagnostic"]
MODEL_FORMAT_ERRORS = frozenset({"INVALID_JSON", "SCHEMA_VALIDATION_ERROR"})

RUN_MODES = get_args(RunMode)
RAG_MODES = {"L1-RAG", "L2-RAG"}
TOOL_MODES = {"L2", "L2-RAG"}


def _configured_cost_rate() -> float | None:
    raw = os.getenv("TESTFIXER_COST_PER_1K_TOKENS")
    if not raw:
        return None
    value = float(raw)
    if value < 0 or not math.isfinite(value):
        raise ValueError("TESTFIXER_COST_PER_1K_TOKENS must be finite and non-negative")
    return value


@dataclass
class AgentBudget:
    max_rounds: int = 3
    max_tool_calls: int = 30
    max_seconds: int = 300
    max_tokens: int = 120_000
    max_cost_usd: float = 2.0
    cost_per_1k_tokens: float | None = field(default_factory=_configured_cost_rate)


@dataclass
class AgentRunState:
    run_id: str
    repo_path: str
    task: str
    test_command: str
    mode: RunMode
    messages: list[dict[str, Any]] = field(default_factory=list)
    test_results: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    modified_files: list[str] = field(default_factory=list)
    attempts: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage_missing_calls: int = 0
    estimated_cost_usd: float = 0.0
    model_calls: int = 0
    root_cause: str | None = None
    evidence: list[dict[str, Any]] = field(default_factory=list)
    baseline_failures: list[str] = field(default_factory=list)
    current_failures: list[str] = field(default_factory=list)
    status: str = "running"
    report: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
