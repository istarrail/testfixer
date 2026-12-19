"""TestFixer 的统一命令行入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from testfixer.observability import run_roots
from testfixer.runtime.state import RUN_MODES


def _json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _run(args: argparse.Namespace) -> int:
    from testfixer.agent import RepairAgent, create_diagnostic_agent
    from testfixer.llm import ModelConfigurationError, OpenAICompatibleClient
    from testfixer.policy import validate_repo_path
    from testfixer.tools.testing import validate_full_test_command

    try:
        root = validate_repo_path(args.repo)
        if args.full_test:
            validate_full_test_command(args.full_test)
        client = OpenAICompatibleClient()
        agent = create_diagnostic_agent(client, root, args.mode)
        state = RepairAgent(agent).run(
            task=args.task or f"Repair failing test: {args.test}",
            test_command=args.test,
            full_test_command=args.full_test,
            target_test=args.target_test,
            mode=args.mode,
            dry_run=not args.apply,
            run_artifact_root=args.artifacts,
        )
        _json(state.report)
        return 0 if state.status in {"verified", "dry_run", "target_already_passed"} else 1
    except (ModelConfigurationError, ValueError, OSError) as exc:
        _json({"status": "command_error", "error": {"code": type(exc).__name__, "message": str(exc)}})
        return 2


def _inspect(args: argparse.Namespace) -> int:
    root = Path(args.root)
    candidates = [base / args.run_id for base in (root, *run_roots(root), root / ".testfixer-runs")]
    for directory in candidates:
        report = directory / "final_report.json"
        if report.is_file():
            _json(json.loads(report.read_text(encoding="utf-8")))
            return 0
    _json({"status": "not_found", "run_id": args.run_id})
    return 1


def _benchmark(args: argparse.Namespace) -> int:
    from testfixer.benchmark_cli import benchmark

    try:
        benchmark(
            file=Path(args.file),
            output=Path(args.output),
            repetitions=args.repetitions,
            task_id=args.task_id,
            mode=args.mode,
            jobs=args.jobs,
            ablation=args.ablation,
            retry_study=args.retry_study,
            blind=args.blind,
        )
        return 0
    except (ValueError, OSError) as exc:
        _json({"status": "command_error", "error": str(exc)})
        return 2


def _index(args: argparse.Namespace) -> int:
    from testfixer.index_cli import main as index_main

    argv = [args.index_command]
    if args.index_command == "build":
        argv += ["--repo", args.repo, "--output", args.output]
        if args.commit:
            argv += ["--commit", args.commit]
    else:
        argv += ["--index", args.index]
    return index_main(argv)


def _web(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("testfixer.api:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    from testfixer.benchmark import ADAPTIVE_MODES

    parser = argparse.ArgumentParser(prog="testfixer")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="diagnose and optionally apply a repair")
    run.add_argument("--repo", required=True)
    run.add_argument("--test", required=True)
    run.add_argument("--task")
    run.add_argument("--target-test")
    run.add_argument(
        "--full-test", help="unfiltered pytest suite used for baseline and regression validation"
    )
    run.add_argument("--mode", choices=RUN_MODES, default="L2")
    run_mode = run.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--dry-run", action="store_true", help="preview the repair without applying it (default)"
    )
    run_mode.add_argument("--apply", action="store_true", help="allow patch application")
    run.add_argument("--artifacts", default=".", help="parent of runs/<run_id> (default: current directory)")
    run.set_defaults(handler=_run)

    inspect = sub.add_parser("inspect", help="show a saved run report")
    inspect.add_argument("--run-id", required=True)
    inspect.add_argument("--root", default=".")
    inspect.set_defaults(handler=_inspect)

    benchmark = sub.add_parser("benchmark", help="run the offline benchmark")
    benchmark.add_argument("--file", required=True)
    benchmark.add_argument("--output", default="benchmarks/results")
    benchmark.add_argument("--repetitions", type=int, default=3)
    benchmark.add_argument(
        "--jobs", type=int, default=1, help="number of isolated runs to execute concurrently"
    )
    benchmark.add_argument("--task-id", action="append", help="select a task; repeat for a pilot run")
    benchmark.add_argument(
        "--mode",
        action="append",
        choices=RUN_MODES + ADAPTIVE_MODES,
        help="select a mode; default is the original five",
    )
    benchmark.add_argument(
        "--blind", action="store_true", help="use behavior-only descriptions and omit curated location hints"
    )
    benchmark.add_argument(
        "--ablation", action="store_true", help="compare tools and repair feedback in four L1 settings"
    )
    benchmark.add_argument(
        "--retry-study",
        action="store_true",
        help="compare blind and informed retries from the same source baseline",
    )
    benchmark.set_defaults(handler=_benchmark)

    index = sub.add_parser("index", help="build, inspect, or delete a source index")
    index_sub = index.add_subparsers(dest="index_command", required=True)
    build = index_sub.add_parser("build")
    build.add_argument("--repo", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--commit")
    build.set_defaults(handler=_index)
    view = index_sub.add_parser("inspect")
    view.add_argument("--index", required=True)
    view.set_defaults(handler=_index)
    delete = index_sub.add_parser("delete")
    delete.add_argument("--index", required=True)
    delete.set_defaults(handler=_index)

    web = sub.add_parser("web", help="start the local web API")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.set_defaults(handler=_web)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
