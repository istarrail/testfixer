"""Offline benchmark metadata, gold-label, and result aggregation utilities.

The harness deliberately separates infrastructure failures from Agent outcomes.
It does not install dependencies, mutate benchmark repositories, or call a model.
"""
from __future__ import annotations

import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

MODES = ("L0", "L1", "L1-RAG", "L2", "L2-RAG")
SOURCES = {"synthetic", "real"}
REQUIRED = {"task_id", "source", "test_command", "expected_behavior", "license", "timeout_seconds"}


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    source: str
    repo: str | None = None
    repo_url: str | None = None
    baseline_commit: str | None = None
    reference_fix_commit: str | None = None
    test_command: str = ""
    expected_behavior: str = ""
    license: str = ""
    python: str = ""
    dependency_manifest: str | None = None
    dependency_lock: str | None = None
    frozen_environment: str | None = None
    timeout_seconds: int = 60
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def from_dict(cls, item: Mapping[str, Any], *, line: int = 0) -> "BenchmarkTask":
        missing = sorted(REQUIRED - set(item))
        if missing:
            raise ValueError(f"line {line}: missing required fields: {', '.join(missing)}")
        source = str(item["source"])
        if source not in SOURCES:
            raise ValueError(f"line {line}: source must be synthetic or real")
        timeout = item["timeout_seconds"]
        if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError(f"line {line}: timeout_seconds must be a positive integer")
        if source == "real" and (not item.get("repo_url") or not item.get("baseline_commit") or not item.get("reference_fix_commit")):
            raise ValueError(f"line {line}: real tasks require repo_url, baseline_commit, and reference_fix_commit")
        return cls(
            task_id=str(item["task_id"]), source=source, repo=item.get("repo"), repo_url=item.get("repo_url"),
            baseline_commit=item.get("baseline_commit", item.get("baseline")),
            reference_fix_commit=item.get("reference_fix_commit"), test_command=str(item["test_command"]),
            expected_behavior=str(item["expected_behavior"]), license=str(item["license"]), python=str(item.get("python", "")),
            dependency_manifest=item.get("dependency_manifest"), dependency_lock=item.get("dependency_lock"),
            frozen_environment=item.get("frozen_environment", item.get("environment")), timeout_seconds=timeout,
            metadata=dict(item),
        )


def load_tasks(path: str | Path) -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        item = json.loads(raw)
        task = BenchmarkTask.from_dict(item, line=line_no)
        if task.task_id in seen:
            raise ValueError(f"line {line_no}: duplicate task_id {task.task_id}")
        seen.add(task.task_id)
        tasks.append(task)
    return tasks


def _git_diff(repo: str | Path, base: str, fix: str) -> str:
    result = subprocess.run(["git", "-c", f"safe.directory={Path(repo).as_posix()}", "diff", "--unified=0", base, fix, "--"], cwd=repo, text=True, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "unable to read reference diff")
    return result.stdout


def derive_gold_labels(repo: str | Path, baseline_commit: str, reference_fix_commit: str) -> dict[str, Any]:
    """Derive touched files, changed lines, and best-effort Python symbols from a fix diff."""
    diff = _git_diff(repo, baseline_commit, reference_fix_commit)
    files: set[str] = set()
    changed_lines: dict[str, list[int]] = defaultdict(list)
    current: str | None = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
            files.add(current)
        elif line.startswith("@@") and current:
            match = re.search(r"\+(\d+)(?:,(\d+))?", line)
            if match:
                start, count = int(match.group(1)), int(match.group(2) or 1)
                changed_lines[current].extend(range(start, start + count))
    symbols: dict[str, list[str]] = {}
    for relative in files:
        if not relative.endswith(".py"):
            continue
        text = subprocess.run(["git", "-c", f"safe.directory={Path(repo).as_posix()}", "show", f"{reference_fix_commit}:{relative}"], cwd=repo, text=True, capture_output=True, check=False).stdout
        names: list[str] = []
        for line_no, line in enumerate(text.splitlines(), 1):
            if any(line_no >= changed for changed in changed_lines[relative]):
                match = re.match(r"\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", line)
                if match:
                    names.append(match.group(1))
        symbols[relative] = sorted(set(names))
    return {"files": sorted(files), "changed_lines": {key: value for key, value in sorted(changed_lines.items())}, "symbols": symbols, "diff": diff}


def retrieval_metrics(results: Iterable[Mapping[str, Any]], gold: Mapping[str, Any], *, k: int = 5) -> dict[str, float | int]:
    rows = list(results)[:k]
    gold_files = set(gold.get("files", []))
    gold_symbols = {symbol for values in gold.get("symbols", {}).values() for symbol in values}
    hits = [row.get("chunk", row) for row in rows]
    file_hit = next((index for index, row in enumerate(hits, 1) if row.get("path") in gold_files), None)
    symbol_hit = next((index for index, row in enumerate(hits, 1) if row.get("symbol") in gold_symbols), None)
    return {"recall_at_k": float(any(row.get("path") in gold_files for row in hits)), "mrr": 1.0 / file_hit if file_hit else 0.0, "root_cause_file_recall": float(any(row.get("path") in gold_files for row in hits)), "symbol_recall": float(any(row.get("symbol") in gold_symbols for row in hits)), "result_count": len(rows)}


def aggregate_results(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("mode", "unknown"))].append(row)
    output: dict[str, Any] = {"runs": len(rows), "by_mode": {}}
    for mode, items in sorted(groups.items()):
        successes = [bool(item.get("success", item.get("status") == "verified")) for item in items]
        output["by_mode"][mode] = {"runs": len(items), "success_rate": sum(successes) / len(items) if items else 0.0, "cost": sum(float(item.get("cost_usd") or 0) for item in items), "tokens": sum(int(item.get("tokens") or 0) for item in items), "infrastructure_failures": sum(item.get("status") == "infrastructure_failure" for item in items)}
    task_modes: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for row in rows:
        task_modes[(str(row.get("task_id")), str(row.get("mode")))].append(bool(row.get("success", row.get("status") == "verified")))
    output["at_least_two_of_three"] = sum(sum(values) >= 2 for values in task_modes.values() if len(values) >= 3)
    output["synthetic_real"] = {source: sum(row.get("source") == source for row in rows) for source in sorted(SOURCES)}
    return output
