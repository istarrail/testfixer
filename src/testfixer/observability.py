"""以本地 JSONL 记录运行过程，便于复盘和审计。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from testfixer.context import redact


def run_roots(root: Path) -> tuple[Path, ...]:
    """优先读取标准目录，兼容旧 CLI 的双层 runs 和历史隐藏目录。"""
    return (root / "runs", root / "runs" / "runs", root / ".testfixer-runs" / "runs")


class RunRecorder:
    def __init__(self, root: str | Path, run_id: str):
        self.directory = Path(root) / "runs" / run_id
        self.prompts = self.directory / "prompts"
        self.responses = self.directory / "responses"
        self.prompts.mkdir(parents=True, exist_ok=True)
        self.responses.mkdir(parents=True, exist_ok=True)
        self._events = self.directory / "events.jsonl"

    def write_input(self, value: dict[str, Any]) -> None:
        self._write(self.directory / "input.json", value)

    def emit(
        self,
        event: str,
        *,
        status: str = "running",
        round: int = 0,
        duration_seconds: float | None = None,
        files: list[str] | None = None,
        **data: Any,
    ) -> None:
        record = {
            "timestamp": time.time(),
            "event": event,
            "status": status,
            "round": round,
            "duration_seconds": duration_seconds,
            "files": files or [],
            **redact(data),
        }
        with self._events.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def save_patch(self, name: str, diff: str) -> None:
        (self.directory / name).write_text(diff or "", encoding="utf-8", newline="\n")

    def finish(self, report: dict[str, Any]) -> None:
        self._write(self.directory / "final_report.json", report)
        self.emit(
            "task_finished",
            status=report.get("status", "unknown"),
            duration_seconds=report.get("duration_seconds"),
            report=report,
        )

    @staticmethod
    def _write(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(redact(value), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
