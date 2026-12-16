"""Offline benchmark metadata, gold-label, and result aggregation utilities.

The harness deliberately separates infrastructure failures from Agent outcomes.
It does not install dependencies, mutate benchmark repositories, or call a model.
"""
from __future__ import annotations

import json
import ast
import re
import subprocess
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

MODES = ("L0", "L1", "L1-RAG", "L2", "L2-RAG")
ADAPTIVE_MODES = ("L1-RAG-adaptive", "L2-RAG-adaptive")
ABLATION_MODES = {
    "single": (False, 1),
    "tools": (True, 1),
    "feedback": (False, 3),
    "tools-feedback": (True, 3),
}
RETRY_MODES = {"retry-blind": "blind", "retry-feedback": "feedback"}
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
    result = subprocess.run(["git", "-c", f"safe.directory={Path(repo).as_posix()}", "diff", "--unified=0", base, fix, "--"], cwd=repo, text=True, encoding="utf-8", errors="replace", capture_output=True, check=False)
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
        shown = subprocess.run(["git", "-c", f"safe.directory={Path(repo).as_posix()}", "show", f"{reference_fix_commit}:{relative}"], cwd=repo, text=True, encoding="utf-8", errors="replace", capture_output=True, check=False)
        if shown.returncode:
            raise ValueError(shown.stderr.strip() or f"unable to read reference file: {relative}")
        text = shown.stdout
        names: list[str] = []
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and any(node.lineno <= changed <= node.end_lineno for changed in changed_lines[relative]):
                    names.append(node.name)
        except SyntaxError:
            pass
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


def retrieval_metrics_report(results: Iterable[Mapping[str, Any]], gold: Mapping[str, Any], *, index_files: int | None = None, indexed_files: int | None = None, query_duration_seconds: float | None = None) -> dict[str, Any]:
    """Return the complete retrieval scorecard without changing the legacy helper."""
    rows = list(results)
    at = {f"recall_at_{k}": retrieval_metrics(rows, gold, k=k)["recall_at_k"] for k in (5, 10)}
    at["mrr"] = retrieval_metrics(rows, gold, k=10)["mrr"]
    at["root_cause_file_recall_at_5"] = retrieval_metrics(rows, gold, k=5)["root_cause_file_recall"]
    at["root_cause_file_recall_at_10"] = retrieval_metrics(rows, gold, k=10)["root_cause_file_recall"]
    at["symbol_recall_at_10"] = retrieval_metrics(rows, gold, k=10)["symbol_recall"]
    at["empty_recall"] = int(not rows)
    at["index_coverage"] = (indexed_files / index_files) if index_files else None
    at["query_duration_seconds"] = query_duration_seconds
    return at


class BenchmarkRunner:
    """Run a manifest through isolated copies using a caller-provided Agent harness."""

    def __init__(self, tasks: Iterable[BenchmarkTask], *, output_dir: str | Path, repetitions: int = 3, modes: Iterable[str] = MODES, timeout_seconds: int | None = None, jobs: int = 1):
        self.tasks, self.output_dir = list(tasks), Path(output_dir)
        self.repetitions, self.modes = repetitions, tuple(modes)
        valid_modes = set(MODES + ADAPTIVE_MODES) | ABLATION_MODES.keys() | RETRY_MODES.keys()
        if repetitions < 1 or jobs < 1 or not self.modes or len(set(self.modes)) != len(self.modes) or any(mode not in valid_modes for mode in self.modes):
            raise ValueError("invalid benchmark repetitions or mode")
        self.timeout_seconds = timeout_seconds
        self.jobs = jobs

    def run(self, executor: Callable[[BenchmarkTask, str, Path], Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Execute each task/mode/repetition; executor receives a disposable repo copy."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        results: dict[int, dict[str, Any]] = {}

        def execute(task: BenchmarkTask, mode: str, repetition: int) -> dict[str, Any]:
            source = Path(task.repo) if task.repo else None
            if source is None or not source.is_dir():
                return self._record(task, mode, repetition, {"status": "infrastructure_failure", "error": "repository fixture is unavailable"})
            started = time.monotonic()
            try:
                with tempfile.TemporaryDirectory(prefix="checkout-", dir=self.output_dir) as temporary:
                    checkout = (Path(temporary) / "repo").resolve()
                    if task.baseline_commit:
                        subprocess.run(
                            ["git", "-c", f"safe.directory={source.resolve().as_posix()}", "clone", "--shared", "--no-checkout",
                             str(source.resolve()), str(checkout)],
                            capture_output=True, encoding="utf-8", errors="replace", check=True,
                        )
                        subprocess.run(
                            ["git", "-c", "core.autocrlf=false", "-c", "core.hooksPath=", "checkout", "--detach", task.baseline_commit],
                            cwd=checkout, capture_output=True, encoding="utf-8", errors="replace", check=True,
                        )
                    else:
                        shutil.copytree(source, checkout)
                    result = dict(executor(task, mode, checkout))
            except subprocess.CalledProcessError as exc:
                result = {"status": "infrastructure_failure", "error": (exc.stderr or "").strip() or str(exc)}
            except Exception as exc:
                result = {"status": "infrastructure_failure", "error": str(exc)}
            result.setdefault("duration_seconds", round(time.monotonic() - started, 3))
            return self._record(task, mode, repetition, result)

        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            futures = {}
            for task in self.tasks:
                for repetition in range(self.repetitions):
                    for mode in self.modes:
                        futures[pool.submit(execute, task, mode, repetition)] = len(futures)
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                self._save([results[index] for index in sorted(results)], checkpoint=True)
        records = [results[index] for index in sorted(results)]
        self._save(records)
        return records

    def _save(self, records: list[dict[str, Any]], *, checkpoint: bool = False) -> None:
        for filename, value in (("results.json", records), ("summary.json", aggregate_results(records))):
            target = self.output_dir / filename
            temporary = self.output_dir / f".{filename}.tmp"
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            for delay in (0.05, 0.1, 0.2, 0.4, None):
                try:
                    temporary.replace(target)
                    break
                except PermissionError:
                    # Windows readers can briefly deny replacement of an open file.
                    if delay is not None:
                        time.sleep(delay)
                        continue
                    if checkpoint:
                        # Keep collecting runs and retry publication at the next checkpoint.
                        return
                    raise PermissionError(f"Could not replace {target}. Complete data saved to {temporary}.") from None

    @staticmethod
    def _record(task: BenchmarkTask, mode: str, repetition: int, result: Mapping[str, Any]) -> dict[str, Any]:
        return {"task_id": task.task_id, "source": task.source, "mode": mode, "repetition": repetition + 1, **dict(result), "success": bool(result.get("success", result.get("status") == "verified"))}


def run_benchmark(manifest: str | Path, *, output_dir: str | Path, executor: Callable[[BenchmarkTask, str, Path], Mapping[str, Any]], repetitions: int = 3, modes: Iterable[str] = MODES, task_ids: Iterable[str] | None = None, jobs: int = 1) -> dict[str, Any]:
    """Convenience entry point for an offline, repeatable benchmark run."""
    tasks = load_tasks(manifest)
    if task_ids:
        selected = set(task_ids)
        missing = selected - {task.task_id for task in tasks}
        if missing:
            raise ValueError(f"Unknown task IDs: {sorted(missing)}")
        tasks = [task for task in tasks if task.task_id in selected]
    records = BenchmarkRunner(tasks, output_dir=output_dir, repetitions=repetitions, modes=modes, jobs=jobs).run(executor)
    return {"records": records, "summary": aggregate_results(records)}


def aggregate_results(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("mode", "unknown"))].append(row)
    output: dict[str, Any] = {"runs": len(rows), "by_mode": {}}
    for mode, items in sorted(groups.items()):
        successes = [bool(item.get("success", item.get("status") == "verified")) for item in items]
        output["by_mode"][mode] = {"runs": len(items), "success_rate": sum(successes) / len(items) if items else 0.0, "regression_rate": sum(item.get("status") == "regression" for item in items) / len(items) if items else 0.0, "cost": sum(float(item.get("cost_usd") or item.get("estimated_cost_usd") or 0) for item in items), "tokens": sum(int(item.get("tokens") or item.get("total_tokens") or 0) for item in items), "infrastructure_failures": sum(item.get("status") == "infrastructure_failure" for item in items), "median_duration_seconds": _median([float(item.get("duration_seconds") or 0) for item in items]), "average_attempts": _average(items, "attempts"), "average_tool_calls": _average(items, "tool_calls"), "policy_violations": sum(item.get("policy_violation", False) for item in items), "alternative_repairs": sum(item.get("alternative_repair", False) for item in items)}
    for mode, items in groups.items():
        metrics = output["by_mode"][mode]
        metrics["average_tokens"] = metrics["tokens"] / len(items)
        metrics["average_duration_seconds"] = _average(items, "duration_seconds")
        metrics["target_check_pass_rate"] = sum(bool(item.get("target_check_passed") or (item.get("validation") or {}).get("target_passed")) for item in items) / len(items)
        metrics["average_model_calls"] = _average(items, "model_calls")
        missing_costs = sum(item.get("cost_usd") is None and item.get("estimated_cost_usd") is None for item in items)
        metrics["cost_missing_runs"] = missing_costs
        if missing_costs:
            metrics["cost"] = None
    task_modes: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for row in rows:
        task_modes[(str(row.get("task_id")), str(row.get("mode")))].append(bool(row.get("success", row.get("status") == "verified")))
    output["at_least_two_of_three"] = sum(sum(values) >= 2 for values in task_modes.values() if len(values) >= 3)
    output["synthetic_real"] = {source: sum(row.get("source") == source for row in rows) for source in sorted(SOURCES)}
    output["coverage"] = {"task_count": len({row.get("task_id") for row in rows}), "real_fraction": (sum(row.get("source") == "real" for row in rows) / len(rows)) if rows else 0.0}
    rates = {mode: values["success_rate"] for mode, values in output["by_mode"].items()}
    output["rag_gains"] = {f"{high}_minus_{low}": rates[high] - rates[low] if high in rates and low in rates else None for high, low in (("L1-RAG", "L1"), ("L2-RAG", "L2"), ("L2-RAG", "L1-RAG"))}
    retrieval_rows = [row.get("retrieval") for row in rows if isinstance(row.get("retrieval"), Mapping)]
    if retrieval_rows:
        output["retrieval"] = {
            key: sum(float(item[key]) for item in retrieval_rows if item.get(key) is not None) / sum(item.get(key) is not None for item in retrieval_rows)
            for key in ("recall_at_5", "recall_at_10", "mrr", "root_cause_file_recall_at_5", "root_cause_file_recall_at_10", "symbol_recall_at_10", "empty_recall", "index_coverage", "query_duration_seconds")
            if any(item.get(key) is not None for item in retrieval_rows)
        }
    return output


def _average(rows: Iterable[Mapping[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def _median(values: list[float]) -> float:
    values = sorted(values)
    if not values:
        return 0.0
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
