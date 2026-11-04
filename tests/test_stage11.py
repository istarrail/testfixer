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
