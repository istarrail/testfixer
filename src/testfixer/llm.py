"""兼容 OpenAI 接口的模型适配器，校验响应并对诊断信息脱敏。"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from pydantic import ValidationError

from testfixer.schemas import Diagnostic, ModelResponse, ModelUsage, PatchProposal, ToolCall


class ModelConfigurationError(ValueError):
    pass


class ModelProtocolError(ValueError):
    pass


def _error_response(code: str, message: str, started: float, usage: ModelUsage | None = None) -> ModelResponse:
    return ModelResponse(status="error", duration_seconds=round(time.monotonic() - started, 3), usage=usage, error={"code": code, "message": message})


class OpenAICompatibleClient:
    """支持 OpenAI 兼容服务及第三方中转站的适配器。"""

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None, model: str | None = None, client: Any | None = None, load_env: bool = True):
        if load_env:
            load_dotenv()
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")
        self.model = model if model is not None else os.getenv("OPENAI_MODEL", "")
        self._client = client
        if not self.model:
            raise ModelConfigurationError("OPENAI_MODEL is required")
        if self._client is None:
            if not self.api_key:
                raise ModelConfigurationError("OPENAI_API_KEY is required")
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise ModelConfigurationError("openai package is not installed") from exc
            kwargs: dict[str, Any] = {"api_key": self.api_key, "timeout": 90.0, "max_retries": 0}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)

    def complete(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, response_kind: str = "diagnostic") -> ModelResponse:
        started = time.monotonic()
        try:
            kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            return _error_response("MODEL_CALL_ERROR", str(exc), started)
        try:
            usage = self._usage(getattr(response, "usage", None))
        except ValidationError:
            # 非法用量不能计为零，也不能丢掉有效的补丁。
            usage = None
        try:
            message = response.choices[0].message
        except (AttributeError, IndexError, TypeError) as exc:
            return _error_response("MODEL_PROTOCOL_ERROR", f"Missing response message: {exc}", started, usage)
        try:
            calls = self._tool_calls(getattr(message, "tool_calls", None))
        except ModelProtocolError as exc:
            return _error_response("INVALID_TOOL_ARGUMENTS", str(exc), started, usage)
        if calls:
            return ModelResponse(status="success", tool_calls=calls, usage=usage, duration_seconds=round(time.monotonic() - started, 3))
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            return _error_response("NO_TOOL_CALL", "Model returned neither a tool call nor content", started, usage)
        content = content.strip()
        lines = content.splitlines()
        if len(lines) >= 3 and lines[0].lower() in {"```json", "```"} and lines[-1] == "```":
            content = "\n".join(lines[1:-1])
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            return _error_response("INVALID_JSON", f"Model content is not valid JSON: {exc.msg}", started, usage)
        try:
            if response_kind == "patch":
                return ModelResponse(status="success", patch=PatchProposal.model_validate(payload), usage=usage, duration_seconds=round(time.monotonic() - started, 3))
            return ModelResponse(status="success", diagnostic=Diagnostic.model_validate(payload), usage=usage, duration_seconds=round(time.monotonic() - started, 3))
        except ValidationError as exc:
            return _error_response("SCHEMA_VALIDATION_ERROR", str(exc), started, usage)

    @staticmethod
    def _usage(usage: Any) -> ModelUsage | None:
        if usage is None:
            return None
        return ModelUsage(prompt_tokens=getattr(usage, "prompt_tokens", None), completion_tokens=getattr(usage, "completion_tokens", None), total_tokens=getattr(usage, "total_tokens", None))

    @staticmethod
    def _tool_calls(raw: object) -> list[ToolCall]:
        calls: list[ToolCall] = []
        if raw is None:
            return calls
        if not isinstance(raw, (list, tuple)):
            raise ModelProtocolError("tool_calls must be a list")
        seen_ids: set[str] = set()
        for item in raw:
            function = getattr(item, "function", None)
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", "{}")
            if not isinstance(name, str) or not name.strip():
                raise ModelProtocolError("Missing tool name")
            call_id = getattr(item, "id", None)
            if call_id is not None:
                if not isinstance(call_id, str) or not call_id.strip() or call_id in seen_ids:
                    raise ModelProtocolError("Invalid or duplicate tool call ID")
                seen_ids.add(call_id)
            try:
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            except json.JSONDecodeError as exc:
                raise ModelProtocolError(f"Tool {name} arguments are not valid JSON: {exc.msg}") from exc
            if not isinstance(parsed, dict):
                raise ModelProtocolError(f"Tool {name} arguments must be an object")
            calls.append(ToolCall(id=call_id, name=name, arguments=parsed))
        return calls

