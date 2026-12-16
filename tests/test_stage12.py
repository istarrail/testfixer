import json

from testfixer.cli import build_parser, main


def test_unified_cli_exposes_stage12_commands():
    parser = build_parser()
    assert parser.parse_args(["run", "--repo", ".", "--test", "pytest tests -q"]).command == "run"
    assert parser.parse_args(["run", "--repo", ".", "--test", "pytest tests -q", "--dry-run"]).dry_run is True
    assert parser.parse_args(["index", "inspect", "--index", "x"]).index_command == "inspect"
    assert parser.parse_args(["benchmark", "--file", "tasks.jsonl"]).output == "benchmarks/results"


def test_inspect_reports_missing_run(tmp_path, capsys):
    assert main(["inspect", "--run-id", "missing", "--root", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "not_found"
