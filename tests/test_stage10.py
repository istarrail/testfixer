import json
import subprocess

import pytest

from testfixer.benchmark import aggregate_results, derive_gold_labels, load_tasks, retrieval_metrics


def test_task_manifest_is_valid_and_reports_current_real_gap():
    tasks = load_tasks("benchmarks/tasks.jsonl")
    assert len(tasks) == 5
    assert {task.source for task in tasks} == {"synthetic"}
    assert all(task.timeout_seconds > 0 for task in tasks)


def test_real_task_requires_commit_pair(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"task_id": "real-x", "source": "real", "test_command": "pytest tests/test_x.py", "expected_behavior": "x", "license": "MIT", "timeout_seconds": 60}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="baseline_commit"):
        load_tasks(path)


def test_gold_labels_come_from_reference_diff(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    source = tmp_path / "module.py"
    source.write_text("def target():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "base"], cwd=tmp_path, check=True, capture_output=True)
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True, capture_output=True, check=True).stdout.strip()
    source.write_text("def target():\n    return 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fix"], cwd=tmp_path, check=True, capture_output=True)
    fix = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True, capture_output=True, check=True).stdout.strip()
    labels = derive_gold_labels(tmp_path, base, fix)
    assert labels["files"] == ["module.py"]
    assert labels["changed_lines"]["module.py"] == [2]
    assert labels["symbols"]["module.py"] == []


def test_retrieval_and_aggregate_metrics_are_deterministic():
    gold = {"files": ["src/parser.py"], "symbols": {"src/parser.py": ["parse_integer"]}}
    assert retrieval_metrics([{"chunk": {"path": "src/parser.py", "symbol": "parse_integer"}}], gold) == {"recall_at_k": 1.0, "mrr": 1.0, "root_cause_file_recall": 1.0, "symbol_recall": 1.0, "result_count": 1}
    result = aggregate_results([{"task_id": "x", "source": "synthetic", "mode": "L0", "status": "verified"}] * 3)
    assert result["by_mode"]["L0"]["success_rate"] == 1.0
    assert result["at_least_two_of_three"] == 1
