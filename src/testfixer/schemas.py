"""Validated contracts shared by the model adapter and diagnostic agent."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Evidence(BaseModel):
    path: str
    line: int = Field(ge=1)
    detail: str = Field(min_length=1, max_length=2000)


class Diagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root_cause: str = Field(min_length=1, max_length=4000)
    evidence: list[Evidence] = Field(default_factory=list, max_length=20)
    expected_behavior: str = Field(min_length=1, max_length=2000)
    suggested_change: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(ge=0, le=1)
    status: Literal["diagnosis", "need_more_context"] = "diagnosis"


class PatchProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diff: str = Field(min_length=1, description="A bounded unified diff with correct hunk counts and three unchanged context lines before and after each change (except at actual file boundaries). End the diff with a newline. Copy source text exactly; do not omit context or abbreviate with ellipses.")
    evidence: list[Evidence] = Field(default_factory=list, max_length=20)
    rationale: str = Field(min_length=1, max_length=4000)


class ToolCall(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1)
    arguments: dict[str, Any]


class ModelUsage(BaseModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class ModelResponse(BaseModel):
    status: Literal["success", "error"]
    diagnostic: Diagnostic | None = None
    patch: PatchProposal | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: ModelUsage | None = None
    duration_seconds: float = Field(ge=0)
    error: dict[str, str] | None = None

