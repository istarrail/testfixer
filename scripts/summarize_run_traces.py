"""Index benchmark event logs for failure review without exporting raw evidence."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from uuid import UUID


STAGES = {
    "baseline_test", "target_test", "model_request", "model_response",
    "model_result", "tool_result", "patch_applied", "patch_reverted",
    "full_test", "regression_test", "security_rejected", "task_finished",
}


def error_code(event):
    error = event.get("error") or (event.get("result") or {}).get("error")
    return error.get("code") if isinstance(error, dict) else None


def collect(root):
    records = json.loads((root / "results.json").read_text(encoding="utf-8"))
    output = []
    for row in records:
        entry = {key: row[key] for key in ("task_id", "mode", "repetition", "status", "success")}
        entry["total_tokens"] = row.get("total_tokens")
        run_id = row.get("run_id")
        if run_id is None:
            if row["status"] != "infrastructure_failure":
                raise ValueError(f"Missing run ID for {row['task_id']}")
            entry.update(run_id=None, events=[])
        else:
            if UUID(hex=run_id).hex != run_id:
                raise ValueError(f"Invalid run ID for {row['task_id']}")
            path = root / "runs" / run_id / "events.jsonl"
            events = []
            with path.open(encoding="utf-8") as stream:
                for index, line in enumerate(stream, start=1):
                    event = json.loads(line)
                    if event["event"] not in STAGES:
                        continue
                    step = {key: event[key] for key in ("event", "round", "status", "duration_seconds")}
                    step["line"] = index
                    if code := error_code(event):
                        step["error_code"] = code
                    events.append(step)
            if not events or events[-1]["event"] != "task_finished" or events[-1]["status"] != row["status"]:
                raise ValueError(f"Incomplete or inconsistent trace for {run_id}")
            entry.update(run_id=run_id, trace_path=path.relative_to(root).as_posix(), events=events)
        output.append(entry)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="A completed benchmark output directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = collect(args.benchmark)
    statuses = Counter(row["status"] for row in rows)
    failure_events = Counter(
        f"{event['event']}:{event['error_code']}"
        for row in rows if not row["success"]
        for event in row["events"] if "error_code" in event
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"runs": len(rows), "statuses": statuses, "failure_events": failure_events}, indent=2))


if __name__ == "__main__":
    main()
