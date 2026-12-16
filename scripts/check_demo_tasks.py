"""Check synthetic pytest and real semantic failures twice in isolated baselines."""
from dataclasses import replace
from pathlib import Path
from testfixer.benchmark import BenchmarkRunner, load_tasks
from testfixer.benchmark_cli import controlled_real_check
from testfixer.tools.testing import run_tests

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    tasks = load_tasks(ROOT / "benchmarks/tasks.jsonl")
    tasks = [replace(task, repo=str(ROOT / task.repo)) if task.repo and not Path(task.repo).is_absolute() else task for task in tasks]

    def execute(task, mode, checkout):
        checked = controlled_real_check(task, checkout) if task.source == "real" else run_tests(checkout, task.test_command, timeout=task.timeout_seconds)
        code = checked.get("exit_code", (checked.get("data") or {}).get("exit_code"))
        expected = checked["status"] == "test_failed" and code == 1
        return {"status": "expected_failure" if expected else "infrastructure_failure", "exit_code": code, "check_status": checked["status"]}

    records = BenchmarkRunner(tasks, output_dir=ROOT / "benchmarks/.cache/baseline-check", modes=("L0",), repetitions=2).run(execute)
    for row in records:
        print(f"{row['status']} {row['task_id']} attempt={row['repetition']} exit={row.get('exit_code')}")
    failed = [row for row in records if row["status"] != "expected_failure"]
    print(f"Checked {len(tasks)} tasks twice in isolated baselines; {len(failed)} unexpected outcomes.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
