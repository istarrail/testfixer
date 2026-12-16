"""Validate and summarize a benchmark manifest without installing or networking."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from testfixer.benchmark import MODES, aggregate_results, derive_gold_labels, load_tasks


def _git_ok(repo: Path, commit: str | None) -> tuple[bool, str]:
    if not repo.is_dir() or not (repo / ".git").exists():
        return False, "NOT_REPOSITORY"
    if not commit:
        return True, "working-tree"
    result = subprocess.run(["git", "-c", f"safe.directory={repo.as_posix()}", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo, encoding="utf-8", errors="replace", capture_output=True, check=False)
    return (True, "ok") if result.returncode == 0 else (False, "BASELINE_COMMIT_UNAVAILABLE")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate TestFixer benchmark metadata")
    parser.add_argument("--file", default="benchmarks/tasks.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        tasks = load_tasks(root / args.file)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "infrastructure_failure", "error": str(exc)}, ensure_ascii=False))
        return 2
    records: list[dict[str, object]] = []
    for task in tasks:
        repo = root / task.repo if task.repo else None
        ok, reason = _git_ok(repo, task.baseline_commit) if repo else (False, "REPO_URL_REQUIRES_HARNESS_CHECKOUT")
        record: dict[str, object] = {"task_id": task.task_id, "source": task.source, "status": "ready" if ok else "infrastructure_failure", "reason": reason, "modes": list(MODES), "runs_required": 3}
        if ok and task.source == "real" and task.reference_fix_commit:
            try:
                record["gold"] = derive_gold_labels(repo, task.baseline_commit or "", task.reference_fix_commit)
            except (OSError, ValueError) as exc:
                record["status"], record["reason"] = "infrastructure_failure", str(exc)
        records.append(record)
    output = {"status": "ready" if all(row["status"] == "ready" for row in records) else "infrastructure_failure", "task_count": len(tasks), "synthetic_count": sum(task.source == "synthetic" for task in tasks), "real_count": sum(task.source == "real" for task in tasks), "real_share": (sum(task.source == "real" for task in tasks) / len(tasks)) if tasks else 0.0, "records": records, "aggregate": aggregate_results(records)}
    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
