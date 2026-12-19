"""可重复评测的命令行入口和执行器适配层。"""
from __future__ import annotations
import hashlib
import json, os, subprocess, sys
from pathlib import Path
from typing import Any
import typer
from testfixer.benchmark import ADAPTIVE_MODES, ABLATION_MODES, RETRY_MODES, BenchmarkTask, run_benchmark, derive_gold_labels, retrieval_metrics_report, MODES
from testfixer.llm import ModelConfigurationError, OpenAICompatibleClient
from testfixer.agent import RepairAgent, create_diagnostic_agent
from testfixer.tools.testing import _traceback_frames
from testfixer.tools.docker_testing import GENERALIZATION_IMAGE, HOLDOUT_IMAGE, PYTEST_IMAGE, REAL_IMAGE, run_container

app = typer.Typer(add_completion=False)

def _python_for(task: BenchmarkTask) -> str:
    if task.python.startswith("3.7"):
        for candidate in (os.getenv("TESTFIXER_PYTHON37", ""), r"C:\Users\86157\AppData\Local\Programs\Python\Python37\python.exe"):
            if candidate and Path(candidate).exists(): return candidate
        raise ValueError("Set TESTFIXER_PYTHON37 to the Python 3.7.9 executable")
    return sys.executable

def _real_test_image(task: BenchmarkTask) -> str:
    if task.task_id.startswith(("holdout-fastapi-", "holdout-luigi-")):
        return GENERALIZATION_IMAGE
    return HOLDOUT_IMAGE if task.task_id.startswith("holdout-") else REAL_IMAGE


def _run_real_script(task, checkout, filename, arguments, timeout):
    if os.getenv("TESTFIXER_TEST_BACKEND") == "docker":
        try:
            image = _real_test_image(task)
            result = run_container(checkout, image, ["python", f"/harness/{filename}", *arguments],
                                   min(timeout or task.timeout_seconds, task.timeout_seconds))
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "exit_code": None, "stdout": "", "stderr": "Container test timed out"}
        except OSError as exc:
            return {"status": "environment_error", "exit_code": None, "stdout": "", "stderr": str(exc)}
        return {"status": {0: "passed", 1: "test_failed"}.get(result.returncode, "environment_error"),
                "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr[-4000:]}
    benchmarks = Path(__file__).resolve().parents[2] / "benchmarks"
    script = benchmarks / filename
    env = os.environ.copy()
    paths = [str(checkout)]
    if task.task_id.startswith("real-pysnooper-"):
        dependencies = benchmarks / ".cache" / "pysnooper-deps"
        for dist in ("decorator-4.4.2", "future-0.18.3", "six-1.15.0"):
            if not (dependencies / f"{dist}.dist-info").is_dir():
                return {"status": "environment_error", "exit_code": None, "stdout": "", "stderr": "Install benchmarks/pysnooper-requirements.txt into benchmarks/.cache/pysnooper-deps"}
        paths.append(str(dependencies))
    elif task.task_id.startswith("real-black-"):
        dependencies = benchmarks / ".cache" / "black-deps"
        installed = {path.name.lower().replace("_", "-") for path in dependencies.glob("*.dist-info")}
        requirements = (benchmarks / "black-requirements.txt").read_text(encoding="utf-8").splitlines()
        required = {line.lower().replace("==", "-") + ".dist-info" for line in requirements if line}
        if not required <= installed:
            return {"status": "environment_error", "exit_code": None, "stdout": "", "stderr": "Install benchmarks/black-requirements.txt into benchmarks/.cache/black-deps"}
        paths.append(str(dependencies))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("OPENAI_API_KEY", None)
    env.pop("PYTHONOPTIMIZE", None)
    try:
        completed = subprocess.run([_python_for(task), str(script), *arguments], cwd=checkout, env=env, text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=min(timeout or task.timeout_seconds, task.timeout_seconds), check=False)
    except subprocess.TimeoutExpired as exc:
        return {"status": "timeout", "exit_code": None, "stdout": str(exc.stdout or "")[-4000:], "stderr": str(exc.stderr or "")[-4000:]}
    except (OSError, ValueError) as exc:
        return {"status": "environment_error", "exit_code": None, "stdout": "", "stderr": str(exc)}
    status = {0: "passed", 1: "test_failed"}.get(completed.returncode, "environment_error")
    return {"status": status, "exit_code": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr[-4000:]}


def controlled_real_check(task: BenchmarkTask, checkout: Path, timeout: int | None = None) -> dict[str, Any]:
    result = _run_real_script(task, checkout, "real_checks.py", [task.task_id], timeout)
    result["stdout"] = result["stdout"][-4000:]
    return result


def controlled_regression_check(task: BenchmarkTask, checkout: Path, timeout: int | None = None) -> dict[str, Any]:
    result = _run_real_script(task, checkout, "real_regression.py", [task.task_id], timeout)
    if result["status"] in {"passed", "test_failed"}:
        try:
            data = json.loads(result["stdout"].splitlines()[-1])
            ids = [name for field in ("passed_tests", "failed_tests", "error_tests", "skipped_tests") for name in data[field]]
            if not ids or data["executed"] != len(set(ids)) or len(ids) != len(set(ids)):
                raise ValueError("incomplete test results")
            if bool(data["failed_tests"] or data["error_tests"]) != (result["exit_code"] == 1):
                raise ValueError("test results disagree with exit status")
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            return {"status": "environment_error", "data": {}, "error": {"code": "INVALID_REGRESSION_RESULT", "message": str(exc)}}
        project = "youtube-dl"
        if task.task_id.startswith("real-tqdm-"):
            project = "tqdm"
        elif task.task_id.startswith("real-pysnooper-"):
            project = "pysnooper"
        elif task.task_id.startswith("real-black-"):
            project = "black"
        elif task.task_id.startswith("holdout-"):
            project = task.task_id.split("-")[1]
        data.update(exit_code=result["exit_code"], suite=f"{project}-offline-v1")
        return {"status": result["status"], "data": data, "error": None}
    return {"status": result["status"], "data": {}, "error": {"code": "REGRESSION_SUITE_UNAVAILABLE", "message": result["stderr"]}}

def _real_test_runner(task: BenchmarkTask, *, blind: bool = False):
    def run(root: str, _command: str, timeout: int) -> dict[str, Any]:
        checked = controlled_real_check(task, Path(root), timeout)
        if blind:
            data = {"failed_tests": [], "error_tests": []}
            if checked["status"] == "test_failed":
                data["failed_tests"] = ["behavior_check"]
                data["traceback_frames"] = _traceback_frames(checked["stderr"], Path(root))
                return {"status": "test_failed", "data": data,
                        "error": {"code": "SEMANTIC_CHECK_FAILED", "message": "The behavior check failed"}}
            return {"status": checked["status"], "data": data, "error": None}
        if checked["status"] == "passed":
            return {"status": "passed", "data": {"failed_tests": [], "error_tests": [], "semantic_task_id": task.task_id}, "error": None}
        if checked["status"] != "test_failed":
            return {"status": checked["status"], "data": checked, "error": {"code": "SEMANTIC_CHECK_UNAVAILABLE", "message": checked["stderr"]}}
        symbols = {"real-youtube-dl-1-match-str-bool": "match_str", "real-youtube-dl-10-js-to-json": "js_to_json", "real-youtube-dl-11-str-to-int": "str_to_int", "real-youtube-dl-12-format-negation": "_build_format_filter", "real-youtube-dl-13-urljoin-scheme": "urljoin"}
        symbol = task.metadata.get("evidence_symbol") or symbols.get(task.task_id)
        frames = _traceback_frames(checked["stdout"] + "\n" + checked["stderr"], Path(root))
        return {"status": "test_failed", "data": {"failed_tests": [task.task_id], "error_tests": [], "semantic_task_id": task.task_id, "stdout": checked["stdout"], "stderr": checked["stderr"], "traceback_frames": frames, "evidence_symbols": [symbol] if symbol else []}, "error": {"code": "SEMANTIC_CHECK_FAILED", "message": "Allow-listed benchmark semantic assertion failed"}}
    return run

def make_executor(artifact_root: Path | None = None) -> Any:
    try: client = OpenAICompatibleClient()
    except Exception: client = None
    return _make_executor(client, artifact_root)


def _make_executor(client, artifact_root, *, blind=False):
    def execute(task: BenchmarkTask, mode: str, checkout: Path) -> dict[str, Any]:
        if client is None:
            return {"status": "infrastructure_failure", "error": "model configuration unavailable"}
        runner = _real_test_runner(task, blind=blind) if task.source == "real" else None
        regression = None
        baseline = None
        if task.source == "real":
            def regression(root, timeout):
                return controlled_regression_check(task, Path(root), timeout)
            baseline = regression(str(checkout), task.timeout_seconds)
            if baseline["status"] != "passed":
                return {"status": "infrastructure_failure", "error": "declared baseline did not pass the offline regression suite", "baseline": baseline}
        command = "semantic check" if blind else task.test_command
        full_command = (task.metadata.get("full_test_command") or "pytest -q") if task.source == "synthetic" else None
        settings = ABLATION_MODES.get(mode)
        retry_policy = RETRY_MODES.get(mode)
        if retry_policy is not None:
            settings = (False, 3)
        runtime_mode = "L1" if settings else mode.removesuffix("-adaptive")
        options = {"enable_tools": settings[0], "max_repair_attempts": settings[1]} if settings else {}
        if retry_policy is not None:
            options["retry_policy"] = retry_policy
        agent = create_diagnostic_agent(client, checkout, runtime_mode)
        agent.adaptive_retrieval = mode in ADAPTIVE_MODES
        state = RepairAgent(agent, test_runner=runner, **options).run(
            task=task.metadata["blind_description"] if blind else task.expected_behavior,
            test_command=command, full_test_command=full_command,
            mode=runtime_mode, dry_run=False, run_artifact_root=artifact_root, regression_suite=regression, baseline_result=baseline)
        report = dict(state.report)
        if settings:
            report["ablation"] = {"tools_enabled": settings[0], "max_attempts": settings[1], "runtime_mode": runtime_mode}
        if retry_policy is not None:
            report["retry_policy"] = retry_policy
        traces = report.pop("retrieval", [])
        report["retrieval_trace"] = traces
        if (traces or blind) and (task.reference_fix_commit or task.metadata.get("expected_files")):
            gold = derive_gold_labels(checkout, task.baseline_commit, task.reference_fix_commit) if task.reference_fix_commit else {"files": task.metadata["expected_files"], "symbols": {}}
            expected = task.metadata.get("expected_files")
            if expected:
                gold["files"] = expected
                gold["symbols"] = {path: names for path, names in gold["symbols"].items() if path in expected}
            if traces and traces[0]["retrieval"] != "skipped":
                manifest = report.get("index_manifest", {})
                trace = traces[0]
                report["retrieval"] = retrieval_metrics_report(trace.get("results", []), gold, index_files=manifest.get("file_count", 0) + len(manifest.get("excluded", {})), indexed_files=manifest.get("file_count"), query_duration_seconds=trace.get("duration_seconds"))
            if blind:
                files = set(gold["files"])
                located = {item["path"] for item in state.evidence if item.get("path")}
                report["localization"] = {"evidence_file_hit": bool(files & located),
                                          "patch_file_hit": bool(files & set(state.modified_files)),
                                          "evidence_paths": sorted(located)}
        if task.source == "real":
            report["target_check_passed"] = any(
                item["kind"] == "target" and item.get("attempt") and item["result"]["status"] == "passed"
                for item in state.test_results
            )
            report["success"] = state.status == "benchmark_verified"
        return report
    return execute

@app.command()
def benchmark(file: Path = typer.Option(..., "--file"), output: Path = typer.Option(..., "--output"), repetitions: int = typer.Option(3, min=1), task_id: list[str] = typer.Option(None, "--task-id"), mode: list[str] = typer.Option(None, "--mode"), jobs: int = typer.Option(1, "--jobs", min=1), ablation: bool = False, retry_study: bool = False, blind: bool = False) -> None:
    from testfixer.benchmark import load_tasks

    if repetitions < 1 or jobs < 1:
        raise ValueError("repetitions and jobs must be positive")
    if sum(map(bool, (ablation, retry_study, mode))) > 1:
        raise ValueError("Choose only one of --ablation, --retry-study, or --mode")
    modes = mode or MODES
    if ablation:
        modes = tuple(ABLATION_MODES)
    if retry_study:
        modes = tuple(RETRY_MODES)
    tasks = load_tasks(file)
    selected = [task for task in tasks if not task_id or task.task_id in task_id]
    missing = set(task_id or ()) - {task.task_id for task in selected}
    if missing or not selected:
        raise ValueError(f"Empty selection or unknown task IDs: {sorted(missing)}")
    if len(modes) != len(set(modes)) or any(m not in (*MODES, *ADAPTIVE_MODES, *ABLATION_MODES, *RETRY_MODES) for m in modes):
        raise ValueError("Duplicate or invalid benchmark mode")
    if blind and any(task.source != "real" or not task.metadata.get("blind_description") for task in selected):
        raise ValueError("--blind requires real tasks with a reviewed blind_description")
    client = OpenAICompatibleClient()
    root = Path(__file__).resolve().parents[2]
    files = [*sorted((root / "src/testfixer").rglob("*.py")),
             *sorted((root / "benchmarks").glob("*.py")),
             *sorted((root / "benchmarks").glob("*-requirements.txt")),
             root / "benchmarks/Dockerfile", root / "pyproject.toml"]
    real_python = {}
    docker = os.getenv("TESTFIXER_TEST_BACKEND") == "docker"
    holdout = any(task.task_id.startswith("holdout-") for task in selected)
    if holdout and not docker:
        raise ValueError("Holdout tasks require TESTFIXER_TEST_BACKEND=docker")
    images = {}
    if docker:
        required = {PYTEST_IMAGE for task in selected if task.source == "synthetic"}
        required.update(_real_test_image(task) for task in selected if task.source == "real")
        for image in sorted(required):
            images[image] = subprocess.check_output(["docker", "image", "inspect", "--format={{.Id}}", image], text=True).strip()
    checked_environments = set()
    for task in selected:
        image = _real_test_image(task) if docker else None
        environment = (image, task.python)
        if task.source == "real" and environment not in checked_environments:
            command = ["docker", "run", "--rm", "--pull=never", "--network=none", image, "python", "--version"] if docker else [_python_for(task), "--version"]
            version = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
            if task.python and version != f"Python {task.python}":
                raise ValueError(f"{task.task_id} requires Python {task.python}, found {version}")
            real_python[task.python] = version
            checked_environments.add(environment)
    metadata = {
        "manifest_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "harness_files_sha256": {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "baseline_commits": {task.task_id: task.baseline_commit for task in selected},
        "model": client.model,
        "temperature": 0,
        "context_profile": os.getenv("TESTFIXER_CONTEXT_PROFILE", "standard"),
        "rag_backend": os.getenv("TESTFIXER_RAG_BACKEND", "milvus" if os.getenv("TESTFIXER_MILVUS_URI") and os.getenv("TESTFIXER_EMBEDDING_MODEL") else "deterministic"),
        "python": sys.version.split()[0],
        "test_backend": "docker" if docker else "host",
        "test_images": images,
        "real_python": real_python,
        "repetitions": repetitions,
        "modes": list(modes),
        "jobs": jobs,
        "planned_runs": len(selected) * len(modes) * repetitions,
        "blind": blind,
    }
    if ablation:
        metadata["ablation"] = {name: {"tools_enabled": tools, "max_attempts": attempts, "runtime_mode": "L1"} for name, (tools, attempts) in ABLATION_MODES.items()}
    if retry_study:
        metadata["retry_study"] = {"runtime_mode": "L1", "tools_enabled": False, "max_attempts": 3, "policies": RETRY_MODES}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "experiment.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
    result = run_benchmark(file, output_dir=output, executor=_make_executor(client, output.resolve(), blind=blind), repetitions=repetitions, modes=modes, task_ids=task_id, jobs=jobs)
    typer.echo(json.dumps({"runs": len(result["records"]), "summary": result["summary"]}, ensure_ascii=False, indent=2, default=str))

def main() -> None:
    app()


if __name__ == "__main__":
    main()
