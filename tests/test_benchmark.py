import json
import subprocess
from pathlib import Path

import pytest

from testfixer.benchmark import BenchmarkRunner, aggregate_results, derive_gold_labels, load_tasks, retrieval_metrics, retrieval_metrics_report


@pytest.mark.parametrize("lock_persists", [False, True])
def test_benchmark_retains_completed_runs_when_results_file_is_locked(tmp_path, monkeypatch, lock_persists):
    from testfixer.benchmark import BenchmarkTask

    source = tmp_path / "repo"
    source.mkdir()
    output = tmp_path / "results"
    runner = BenchmarkRunner(
        [BenchmarkTask(task_id="demo", source="synthetic", repo=str(source))],
        output_dir=output, modes=("L0",), repetitions=3,
    )
    replace = Path.replace
    attempts = 0

    def replace_with_lock(path, target):
        nonlocal attempts
        if target.name == "results.json":
            attempts += 1
            if lock_persists or attempts <= 5:
                raise PermissionError("file temporarily locked")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", replace_with_lock)
    monkeypatch.setattr("testfixer.benchmark.time.sleep", lambda _: None)
    executor = lambda *_: {"status": "verified"}
    if lock_persists:
        with pytest.raises(PermissionError, match=r"\.results\.json\.tmp"):
            runner.run(executor)
        artifact = output / ".results.json.tmp"
    else:
        runner.run(executor)
        artifact = output / "results.json"
        assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["runs"] == 3
    records = json.loads(artifact.read_text(encoding="utf-8"))
    assert [r["repetition"] for r in records] == [1, 2, 3]
    assert all(r["success"] for r in records)
from testfixer.benchmark_cli import controlled_real_check
from benchmarks.real_checks import validate_task_id


def test_task_manifest_has_reproducible_real_coverage():
    tasks = load_tasks("benchmarks/tasks.jsonl")
    assert 10 <= len(tasks) <= 20
    assert sum(task.source == "real" for task in tasks) / len(tasks) >= 0.5
    assert sum(task.source == "synthetic" for task in tasks) >= 1
    assert all(task.timeout_seconds > 0 for task in tasks)


def test_real_task_verification_evidence_is_complete():
    tasks = load_tasks("benchmarks/tasks.jsonl")
    evidence = json.loads(open("benchmarks/real_task_verification.json", encoding="utf-8").read())
    rows = {row["task_id"]: row for row in evidence["tasks"]}
    real_tasks = [task for task in tasks if task.source == "real"]
    assert len(rows) == len(real_tasks)
    for task in real_tasks:
        row = rows[task.task_id]
        assert row["baseline_commit"] == task.baseline_commit
        assert row["reference_fix_commit"] == task.reference_fix_commit
        assert row["parent_exit_code"] != 0
        assert row["fix_exit_code"] == 0
        assert row["ancestor_verified"] is True
        assert row["license_verified"] is True


def test_real_task_requires_commit_pair(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"task_id": "real-x", "source": "real", "test_command": "pytest tests/test_x.py", "expected_behavior": "x", "license": "MIT", "timeout_seconds": 60}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="baseline_commit"):
        load_tasks(path)


@pytest.mark.parametrize(("base", "updated", "verification"), [
    ("tasks.jsonl", "tasks-expanded.jsonl", "expanded_task_verification.json"),
    ("tasks-expanded.jsonl", "tasks-expanded-v2.jsonl", "black_task_verification.json"),
    ("tasks-expanded-v2.jsonl", "tasks-expanded-v3.jsonl", "full_task_verification.json"),
])
def test_expanded_manifest_preserves_the_frozen_cohort_and_verified_additions(base, updated, verification):
    benchmarks = Path("benchmarks")
    frozen = load_tasks(benchmarks / base)
    expanded = load_tasks(benchmarks / updated)
    evidence = json.loads((benchmarks / verification).read_text(encoding="utf-8"))
    assert expanded[:len(frozen)] == frozen
    new_tasks = {task.task_id: task for task in expanded[len(frozen):]}
    assert len(new_tasks) >= 5
    assert set(new_tasks) == {row["task_id"] for row in evidence["tasks"]}
    for row in evidence["tasks"]:
        task = new_tasks[row["task_id"]]
        assert task.source == "real" and task.python == "3.7.9"
        assert (row["baseline_commit"], row["reference_fix_commit"]) == (task.baseline_commit, task.reference_fix_commit)
        assert row["direct_parent_verified"] and row["license_verified"]
        assert (row["parent_exit_code"], row["fix_exit_code"]) == (1, 0)
        baseline, reference = row["baseline_regression"], row["reference_regression"]
        assert baseline["status"] == reference["status"] == "passed"
        assert baseline["data"]["passed_tests"] == reference["data"]["passed_tests"]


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
    assert labels["symbols"]["module.py"] == ["target"]


def test_retrieval_and_aggregate_metrics_are_deterministic():
    gold = {"files": ["src/parser.py"], "symbols": {"src/parser.py": ["parse_integer"]}}
    assert retrieval_metrics([{"chunk": {"path": "src/parser.py", "symbol": "parse_integer"}}], gold) == {"recall_at_k": 1.0, "mrr": 1.0, "root_cause_file_recall": 1.0, "symbol_recall": 1.0, "result_count": 1}
    result = aggregate_results([{"task_id": "x", "source": "synthetic", "mode": "L0", "status": "verified"}] * 3)
    assert result["by_mode"]["L0"]["success_rate"] == 1.0
    assert result["at_least_two_of_three"] == 1
    assert result["coverage"]["real_fraction"] == 0.0


def test_retrieval_report_separates_k_and_empty_recall():
    gold = {"files": ["src/parser.py"], "symbols": {}}
    report = retrieval_metrics_report([{"chunk": {"path": "other.py"}}, {"chunk": {"path": "src/parser.py"}}], gold)
    assert report["recall_at_5"] == 1.0 and report["recall_at_10"] == 1.0
    assert report["empty_recall"] == 0


def test_aggregate_reports_regressions_and_rag_gains():
    rows = []
    for mode, status in [("L1", "verified"), ("L1-RAG", "regression"), ("L2", "verified"), ("L2-RAG", "verified")]:
        rows.extend({"task_id": mode, "source": "synthetic", "mode": mode, "status": status} for _ in range(3))
    result = aggregate_results(rows)
    assert result["by_mode"]["L1-RAG"]["regression_rate"] == 1.0
    assert result["rag_gains"]["L2-RAG_minus_L2"] == 0.0


def test_real_semantic_checks_are_allow_listed(tmp_path):
    with pytest.raises(ValueError):
        validate_task_id("real-unknown")
    result = controlled_real_check(type("Task", (), {"task_id": "real-unknown", "python": "3.11", "timeout_seconds": 1})(), tmp_path)
    assert result["status"] == "test_failed"


def test_benchmark_runner_repeats_modes_in_isolated_copies(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir(); (repo / "value.txt").write_text("base", encoding="utf-8")
    task = {"task_id": "s", "source": "synthetic", "repo": str(repo), "test_command": "pytest tests -q", "expected_behavior": "x", "license": "MIT", "timeout_seconds": 5}
    manifest = tmp_path / "tasks.jsonl"; manifest.write_text(json.dumps(task) + "\n", encoding="utf-8")
    seen = []
    def executor(item, mode, checkout):
        seen.append((mode, checkout)); assert (checkout / "value.txt").read_text(encoding="utf-8") == "base"; return {"status": "verified", "attempts": 1}
    result = BenchmarkRunner(load_tasks(manifest), output_dir=tmp_path / "out", repetitions=3, jobs=3).run(executor)
    assert len(result) == 15 and len(seen) == 15 and len({str(path) for _, path in seen}) == 15


def test_real_benchmark_runs_from_declared_baseline_commit(tmp_path):
    repo = tmp_path / "real-repo"
    repo.mkdir()
    source = repo / "value.txt"
    source.write_text("broken", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "add", "value.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
    baseline = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True, check=True).stdout.strip()
    source.write_text("fixed", encoding="utf-8")
    subprocess.run(["git", "add", "value.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "fix"], cwd=repo, check=True, capture_output=True)
    (repo / "local-only.txt").write_text("must stay out of the experiment", encoding="utf-8")
    task = {
        "task_id": "real-checkout", "source": "real", "repo": str(repo), "repo_url": "https://example.invalid/repo.git",
        "baseline_commit": baseline, "reference_fix_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True, check=True).stdout.strip(),
        "test_command": "true", "expected_behavior": "fixed", "license": "MIT", "timeout_seconds": 5,
    }
    manifest = tmp_path / "real.jsonl"
    manifest.write_text(json.dumps(task) + "\n", encoding="utf-8")
    seen = []
    def executor(item, mode, checkout):
        seen.append(subprocess.run(["git", "rev-parse", "HEAD"], cwd=checkout, text=True, capture_output=True, check=True).stdout.strip())
        assert (checkout / "value.txt").read_text(encoding="utf-8") == "broken"
        assert not (checkout / "local-only.txt").exists()
        return {"status": "verified"}
    BenchmarkRunner(load_tasks(manifest), output_dir=tmp_path / "out", repetitions=1, modes=("L0",)).run(executor)
    assert seen == [baseline]
    assert source.read_text(encoding="utf-8") == "fixed"
