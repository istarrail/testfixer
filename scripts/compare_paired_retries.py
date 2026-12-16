"""Replay frozen failed patches and compare two continuations from each failure."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from testfixer.agent import create_diagnostic_agent
from testfixer.benchmark import load_tasks
from testfixer.benchmark_cli import _real_test_runner, controlled_regression_check
from testfixer.context import write_json
from testfixer.llm import OpenAICompatibleClient
from testfixer.observability import RunRecorder
from testfixer.tools.patching import apply_patch


ARMS = ("blind", "feedback")
CASE_FIELDS = ("passed_tests", "failed_tests", "error_tests", "skipped_tests")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checkout(task, root):
    source = Path(task.repo).resolve()
    subprocess.run(["git", "-c", f"safe.directory={source.as_posix()}", "clone",
                    "--shared", "--no-checkout", str(source), str(root)], check=True, capture_output=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.hooksPath=", "checkout",
                    "--detach", task.baseline_commit], cwd=root, check=True, capture_output=True)


def extract_seeds(prior, tasks):
    records = read_json(prior / "results.json")
    if len(records) != 90 or len({r["run_id"] for r in records}) != 90:
        raise ValueError("Expected the 90 completed runs from the retry study")
    seeds, excluded = [], []
    for row in records:
        if row["attempts"] == 1 and row["success"]:
            continue
        run = prior / "runs" / row["run_id"]
        events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        first = next((e for e in events if e["event"] == "patch_applied" and e["round"] == 1), None)
        if first is None:
            excluded.append({"seed_id": row["run_id"], "task_id": row["task_id"], "reason": "no first candidate"})
            continue
        observed = "patch_application_failure" if first["status"] == "error" else "candidate_test_failure"
        if observed == "candidate_test_failure":
            if not any(e["event"] == "target_test" and e["round"] == 1 and e["status"] == "test_failed" for e in events):
                raise ValueError(f"No recorded first target failure in {run}")
        task = tasks[row["task_id"]]
        assert task.source == "real"
        assert read_json(run / "input.json")["baseline_commit"] == task.baseline_commit
        responses = (read_json(p)["response"] for p in sorted((run / "responses").glob("response-*.json")))
        patch = next(r["patch"]["diff"] for r in responses if r.get("patch"))
        seeds.append({"seed_id": row["run_id"], "task_id": task.task_id, "baseline_commit": task.baseline_commit,
                      "patch_sha256": sha256(patch), "patch": patch, "kind": observed,
                      "error_code": (first["result"].get("error") or {}).get("code")})
    return seeds, excluded


def replay(seed, task, output):
    with tempfile.TemporaryDirectory(prefix="replay-", dir=output) as directory:
        root = Path(directory) / "repo"
        checkout(task, root)
        regression = controlled_regression_check(task, root)
        runner = _real_test_runner(task)
        initial = runner(str(root), task.test_command, task.timeout_seconds)
        if regression["status"] != "passed" or initial["status"] != "test_failed":
            raise ValueError(f"Unreproducible baseline for {seed['seed_id']}")
        diff = seed["patch"]
        applied = apply_patch(root, diff)
        if seed["kind"] == "patch_application_failure":
            assert applied["status"] == "error" and applied["error"]["code"] == seed["error_code"], seed["seed_id"]
            observation = {"kind": seed["kind"], "details": applied["error"],
                           "hunk": (applied.get("data") or {}).get("hunk"), "rejected_diff": diff[:6000],
                           "next_step": "Return a complete patch against the original source."}
        else:
            assert applied["status"] == "success", seed["seed_id"]
            failure = runner(str(root), task.test_command, task.timeout_seconds)
            assert failure["status"] == "test_failed", seed["seed_id"]
            outcome = failure["data"]
            observation = {"kind": seed["kind"], "status": failure["status"], "error": failure["error"],
                           "failed_tests": outcome["failed_tests"], "stdout": outcome["stdout"][-2400:],
                           "stderr": outcome["stderr"][-1200:], "candidate_diff": diff[:6000],
                           "next_step": "Return a complete patch against the original source."}
    return {"seed": seed, "baseline_target": initial, "baseline_regression": regression, "observation": observation}


def continuation(client, task, case, arm, repeat, output):
    started = time.monotonic()
    seed = case["seed"]
    run_id = f"{seed['seed_id']}-{repeat}-{arm}"
    record = RunRecorder(output, run_id)
    with tempfile.TemporaryDirectory(prefix="branch-", dir=output) as directory:
        root = Path(directory) / "repo"
        checkout(task, root)
        test_result = dict(case["baseline_target"])
        if arm == "feedback":
            test_result["observation"] = case["observation"]
        agent = create_diagnostic_agent(client, root, "L1")
        agent.prompt_dir = record.prompts
        agent.run_recorder = record
        record.write_input({"seed_id": seed["seed_id"], "patch_sha256": seed["patch_sha256"],
                            "baseline_commit": task.baseline_commit, "task_id": task.task_id,
                            "model": client.model, "arm": arm, "repetition": repeat})
        result = agent.diagnose_once(task=task.expected_behavior, test_command=task.test_command,
                                     test_result=test_result, mode="L1", dry_run=False, enable_tools=False)
        status = "model_error"
        error = result.error
        validation = {}
        if result.patch is not None:
            patch = apply_patch(root, result.patch.diff)
            status, error = "patch_rejected", patch["error"]
            validation["patch"] = patch
            if patch["status"] == "success":
                runner = _real_test_runner(task)
                target = runner(str(root), task.test_command, task.timeout_seconds)
                validation["target"] = target
                status, error = "target_failed", target["error"]
                if target["status"] == "passed":
                    regression = controlled_regression_check(task, root)
                    validation["regression"] = regression
                    baseline = case["baseline_regression"]["data"]
                    current = regression["data"]
                    expected = {n for field in CASE_FIELDS for n in baseline[field]}
                    actual = {n for field in CASE_FIELDS for n in current.get(field, [])}
                    passed = regression["status"] == "passed" and actual == expected and not (
                        set(current.get("skipped_tests", [])) - set(baseline["skipped_tests"])
                    )
                    status = "verified" if passed else "regression" if regression["status"] == "test_failed" else "verification_incomplete"
                    error = regression["error"]
    report = {"run_id": run_id, "seed_id": seed["seed_id"], "patch_sha256": seed["patch_sha256"],
              "task_id": task.task_id, "failure_kind": seed["kind"], "model": client.model,
              "arm": arm, "repetition": repeat, "status": status, "success": status == "verified",
              "model_calls": agent.model_calls, "total_tokens": agent.total_tokens,
              "usage_missing_calls": agent.usage_missing_calls, "error_code": (error or {}).get("code"),
              "duration_seconds": round(time.monotonic() - started, 3)}
    write_json(output / "runs" / run_id / "validation.json", validation)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/tasks.jsonl"))
    parser.add_argument("--prior", type=Path, default=Path("benchmarks/results/round15-sol-retry-study"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if min(args.repetitions, args.jobs) < 1:
        parser.error("repetitions and jobs must be positive")
    output = args.output.resolve()
    client = OpenAICompatibleClient()
    prior_exp = read_json(args.prior / "experiment.json")
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if client.model != "gpt-6-sol" or manifest_hash != prior_exp["manifest_sha256"]:
        raise ValueError("Expected gpt-6-sol and the original manifest")
    tasks = {task.task_id: task for task in load_tasks(args.manifest)}
    seeds, excluded = extract_seeds(args.prior, tasks)
    assert seeds and len({(s["task_id"], s["patch_sha256"]) for s in seeds}) == len(seeds)
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        cases = list(pool.map(lambda seed: replay(seed, tasks[seed["task_id"]], output), seeds))
        write_json(output / "seeds.json", cases)
        write_json(output / "experiment.json", {"manifest_sha256": manifest_hash, "model": client.model,
                   "temperature": 0, "repetitions": args.repetitions, "jobs": args.jobs, "seed_count": len(cases),
                   "planned_runs": len(cases) * args.repetitions * len(ARMS), "excluded": excluded})
        print(f"Reproduced {len(cases)} failed first candidates; starting paired continuations", flush=True)
        results = []
        # Interleave arms and reverse which starts first by seed and repetition.
        fs = []
        for index, case in enumerate(cases):
            task = tasks[case["seed"]["task_id"]]
            for repeat in range(1, args.repetitions + 1):
                order = ARMS if (index + repeat) % 2 else ARMS[::-1]
                fs.extend(pool.submit(continuation, client, task, case, arm, repeat, output) for arm in order)
        for future in as_completed(fs):
            results.append(future.result())
            print(f"Completed {len(results)}/{len(fs)}", flush=True)
    results.sort(key=lambda r: (r["seed_id"], r["repetition"], r["arm"]))
    write_json(output / "results.json", results)
    lookup = {(r["seed_id"], r["repetition"], r["arm"]): r["success"] for r in results}
    pairs = [(lookup[s["seed_id"], i, "blind"], lookup[s["seed_id"], i, "feedback"])
             for s in seeds for i in range(1, args.repetitions + 1)]
    summary = {"runs": len(results), "pairs": len(pairs), "blind_only": pairs.count((True, False)),
               "feedback_only": pairs.count((False, True)), "both_pass": pairs.count((True, True)),
               "both_fail": pairs.count((False, False))}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
