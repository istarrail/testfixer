"""Run every synthetic task twice and assert stable pytest exit codes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks" / "tasks.jsonl"


def main() -> int:
    tasks = [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT / "benchmarks" / "fixtures" / "demo_repo" / "src")))
    errors: list[str] = []

    for task in tasks:
        fixture_root = ROOT / task.get("repo", "benchmarks/fixtures/demo_repo")
        command = [sys.executable, "-m", "pytest", *task["test_command"].split()[1:]]
        outcomes = []
        for attempt in range(1, 3):
            result = subprocess.run(command, cwd=fixture_root, env=env, text=True, capture_output=True, timeout=60)
            outcomes.append(result.returncode)
            if result.returncode == 0:
                errors.append(f"{task['task_id']}: unexpectedly passed on attempt {attempt}")
            elif result.returncode != 1:
                diagnostic = (result.stdout + result.stderr)[-1200:]
                errors.append(f"{task['task_id']}: infrastructure/collection error ({result.returncode})\n{diagnostic}")
        if outcomes != [1, 1]:
            errors.append(f"{task['task_id']}: unstable outcomes {outcomes}")
        else:
            print(f"STABLE_EXPECTED_FAILURE {task['task_id']}")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Verified {len(tasks)} tasks; each returned expected pytest exit code 1 twice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
