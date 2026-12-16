"""Local FastAPI workbench API backed by the immutable run artifacts."""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from testfixer.agent import AgentBudget, RepairAgent, create_diagnostic_agent
from testfixer.llm import OpenAICompatibleClient, ModelConfigurationError
from testfixer.policy import PolicyError, validate_repo_path
from testfixer.tools.testing import TestCommandError, validate_test_command, validate_full_test_command


class RunCreate(BaseModel):
    repo_path: str
    test_command: str = "pytest tests -q"
    full_test_command: str | None = None
    task: str = "Repair failing tests"
    mode: str = Field("L0", pattern="^(L0|L1|L1-RAG|L2|L2-RAG)$")
    dry_run: bool = True
    target_test: str | None = None
    max_rounds: int = Field(3, ge=1, le=3)
    max_tool_calls: int = Field(30, ge=0, le=30)
    max_tokens: int = Field(120000, ge=1, le=120000)
    max_seconds: int = Field(300, ge=1, le=300)
    confirm_apply: bool = False


RUN_ROOT = Path(os.getenv("TESTFIXER_RUN_ROOT", Path(__file__).resolve().parents[2])).resolve()
app = FastAPI(title="TestFixer Workbench", version="0.11.0")


def _benchmark_root() -> Path:
    configured = os.getenv("TESTFIXER_BENCHMARK_ROOT")
    return Path(configured).expanduser().resolve() if configured else (RUN_ROOT / "benchmarks" / "results")


def _run_roots() -> list[Path]:
    """Read both the Stage 8 hidden store and the Stage 11 shared store."""
    roots = [RUN_ROOT / "runs", RUN_ROOT / ".testfixer-runs" / "runs"]
    return list(dict.fromkeys(roots))


def _run_dir(run_id: str) -> Path:
    if not run_id or Path(run_id).name != run_id or not all(c.isalnum() or c in "-_" for c in run_id):
        raise HTTPException(400, "invalid run id")
    for root in _run_roots():
        path = root / run_id
        if path.is_dir():
            return path
    raise HTTPException(404, "run not found")


def _read_json(path: Path, fallback: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


def _events(path: Path, after: int = 0) -> list[dict[str, Any]]:
    output = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return output
    for index, line in enumerate(lines):
        if index < after:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        item["event_id"] = index
        output.append(item)
    return output


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    result = []
    seen: set[str] = set()
    for root in _run_roots():
        if not root.is_dir():
            continue
        for directory in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
            if directory.name in seen:
                continue
            seen.add(directory.name)
            report = _read_json(directory / "final_report.json", {}) or {}
            data = _read_json(directory / "input.json", {}) or {}
            result.append({"run_id": directory.name, "status": report.get("status", "running"), "task": data.get("task"), "mode": data.get("mode"), "repo_path": data.get("repo_path"), "updated_at": directory.stat().st_mtime})
    return sorted(result, key=lambda item: item["updated_at"], reverse=True)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    directory = _run_dir(run_id)
    return {"run_id": run_id, "input": _read_json(directory / "input.json", {}), "report": _read_json(directory / "final_report.json", {}), "last_event": (_events(directory / "events.jsonl") or [{}])[-1]}


@app.get("/api/runs/{run_id}/events")
def get_events(run_id: str, after: int = Query(0, ge=0)) -> list[dict[str, Any]]:
    return _events(_run_dir(run_id) / "events.jsonl", after)


@app.get("/api/runs/{run_id}/diff")
def get_diff(run_id: str) -> dict[str, str]:
    directory = _run_dir(run_id)
    return {"before": (directory / "before.patch").read_text(encoding="utf-8") if (directory / "before.patch").exists() else "", "after": (directory / "after.patch").read_text(encoding="utf-8") if (directory / "after.patch").exists() else ""}


@app.get("/api/runs/{run_id}/tests")
def get_tests(run_id: str) -> dict[str, Any]:
    report = _read_json(_run_dir(run_id) / "final_report.json", {}) or {}
    results = report.get("test_results", [])
    return {"baseline_failures": report.get("baseline_failures", []), "current_failures": report.get("current_failures", []), "new_regressions": report.get("new_regressions", []), "results": results}


@app.get("/api/runs/{run_id}/stream")
async def stream_events(run_id: str, last_event_id: int = Query(-1, ge=-1), last_event_header: str | None = Header(None, alias="Last-Event-ID")) -> StreamingResponse:
    directory = _run_dir(run_id)
    if last_event_header is not None:
        try:
            last_event_id = max(last_event_id, int(last_event_header))
        except ValueError:
            raise HTTPException(400, "Last-Event-ID must be an integer")
    async def iterator():
        cursor = last_event_id + 1
        idle = 0
        while idle < 20:
            items = _events(directory / "events.jsonl", cursor)
            if items:
                for item in items:
                    cursor = item["event_id"] + 1
                    yield f"id: {item['event_id']}\nevent: {item.get('event', 'message')}\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
                idle = 0
            else:
                idle += 1
                yield ": keep-alive\n\n"
                await asyncio.sleep(0.25)
            report = _read_json(directory / "final_report.json")
            if report and not items:
                break
    return StreamingResponse(iterator(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _validate_request(request: RunCreate) -> Path:
    try:
        repo = validate_repo_path(request.repo_path)
        validate_test_command(request.test_command)
        if request.full_test_command:
            validate_full_test_command(request.full_test_command)
    except (PolicyError, TestCommandError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if request.dry_run is False and not request.confirm_apply:
        raise HTTPException(400, "confirm_apply=true is required for apply mode")
    return repo


async def _execute(request: RunCreate, repo: Path, run_id: str) -> None:
    try:
        client = OpenAICompatibleClient()
        agent = await asyncio.to_thread(create_diagnostic_agent, client, repo, request.mode)
        runner = RepairAgent(agent, budget=AgentBudget(max_rounds=request.max_rounds, max_tool_calls=request.max_tool_calls, max_tokens=request.max_tokens, max_seconds=request.max_seconds))
        await asyncio.to_thread(runner.run, task=request.task, test_command=request.test_command, full_test_command=request.full_test_command, target_test=request.target_test, mode=request.mode, dry_run=request.dry_run, run_id=run_id, run_artifact_root=RUN_ROOT)
    except Exception as exc:
        # Preserve a visible error artifact even when model configuration is absent.
        directory = RUN_ROOT / "runs" / run_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "final_report.json").write_text(json.dumps({"status": "run_error", "run_id": run_id, "error": str(exc)}), encoding="utf-8")


@app.post("/api/runs", status_code=202)
async def create_run(request: RunCreate) -> dict[str, Any]:
    repo = _validate_request(request)
    # The agent creates the durable id; expose an admission id immediately for the UI.
    admission_id = uuid.uuid4().hex
    asyncio.create_task(_execute(request, repo, admission_id))
    return {"run_id": admission_id, "status": "queued", "dry_run": request.dry_run}


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/benchmark")
def benchmark_summary() -> dict[str, Any]:
    """Expose the latest offline benchmark aggregate without inventing results."""
    root = _benchmark_root()
    summary = _read_json(root / "summary.json")
    if not isinstance(summary, dict):
        return {"available": False, "root": str(root), "reason": "no benchmark results"}
    return {"available": True, "root": str(root), "summary": summary}
