import json
import subprocess

from fastapi.testclient import TestClient

import testfixer.api as api


def _run(root):
    path = root / "runs" / "run-1"
    path.mkdir(parents=True)
    (path / "input.json").write_text(json.dumps({"task": "demo", "mode": "L1", "repo_path": "x"}), encoding="utf-8")
    (path / "events.jsonl").write_text("\n".join([json.dumps({"event": "run_started", "status": "running"}), json.dumps({"event": "run_finished", "status": "verified"})]) + "\n", encoding="utf-8")
    (path / "before.patch").write_text("before", encoding="utf-8")
    (path / "after.patch").write_text("after", encoding="utf-8")
    (path / "final_report.json").write_text(json.dumps({"status": "verified", "attempts": 1, "baseline_failures": ["x"], "current_failures": [], "new_regressions": [], "test_results": []}), encoding="utf-8")


def test_run_artifact_api_and_event_replay(tmp_path, monkeypatch):
    _run(tmp_path)
    monkeypatch.setattr(api, "RUN_ROOT", tmp_path)
    client = TestClient(api.app)
    assert client.get("/api/runs").json()[0]["run_id"] == "run-1"
    assert client.get("/api/runs/run-1").json()["report"]["status"] == "verified"
    assert [event["event_id"] for event in client.get("/api/runs/run-1/events?after=1").json()] == [1]
    assert client.get("/api/runs/run-1/diff").json() == {"before": "before", "after": "after"}
    assert client.get("/api/runs/run-1/tests").json()["baseline_failures"] == ["x"]


def test_apply_requires_explicit_confirmation(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "RUN_ROOT", tmp_path)
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    client = TestClient(api.app)
    response = client.post("/api/runs", json={"repo_path": str(tmp_path), "test_command": "pytest tests -q", "dry_run": False})
    assert response.status_code == 400
    assert "confirm_apply" in response.text


def test_benchmark_endpoint_has_explicit_empty_state(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "RUN_ROOT", tmp_path)
    client = TestClient(api.app)
    response = client.get("/api/benchmark")
    assert response.status_code == 200
    assert response.json()["available"] is False


def test_benchmark_endpoint_reads_summary(monkeypatch, tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    (root / "summary.json").write_text(json.dumps({"runs": 15, "by_mode": {"L0": {"success_rate": 0.5}}}), encoding="utf-8")
    monkeypatch.setenv("TESTFIXER_BENCHMARK_ROOT", str(root))
    client = TestClient(api.app)
    payload = client.get("/api/benchmark").json()
    assert payload["available"] is True
    assert payload["summary"]["runs"] == 15


def test_cli_and_workbench_share_new_and_legacy_reports(tmp_path, monkeypatch, capsys):
    from testfixer.cli import build_parser, main
    from testfixer.observability import RunRecorder

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api, "RUN_ROOT", tmp_path)
    args = build_parser().parse_args(["run", "--repo", ".", "--test", "pytest"])
    RunRecorder(args.artifacts, "current").finish({"status": "dry_run"})
    assert (tmp_path / "runs/current/final_report.json").is_file()
    RunRecorder(tmp_path / "runs", "legacy").finish({"status": "verified"})
    RunRecorder(tmp_path / ".testfixer-runs", "hidden").finish({"status": "model_error"})
    client = TestClient(api.app)
    assert {row["run_id"] for row in client.get("/api/runs").json()} == {"current", "legacy", "hidden"}
    for run_id in ("current", "legacy", "hidden"):
        assert main(["inspect", "--run-id", run_id]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report == client.get(f"/api/runs/{run_id}").json()["report"]
