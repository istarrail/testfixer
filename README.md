# TestFixer Stage 0 benchmark fixture

This directory is a deliberately failing development fixture, not the Agent implementation. It contains five independent pytest tasks covering empty input, conversion, sort direction, exception type, and a missing-field default. Each task names its expected behavior, target file, command, Python/dependency assumptions, and timeout in `benchmarks/tasks.jsonl`.

## Verify the fixture

Use an existing Python 3.11+ interpreter with pytest available. No dependencies are installed by this project or by the checker.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q
python .\scripts\check_demo_tasks.py
```

The full test suite is expected to fail. The checker runs each task twice and accepts only pytest exit code 1, which is the expected failing-test result for this fixture. Import, collection, timeout, and other command failures are reported separately as infrastructure errors. Individual bugs may fail through an assertion or through the exception under test; the traceback is intentional evidence for later Agent stages.

## Task data and real benchmarks

`benchmarks/tasks.jsonl` contains synthetic tasks only; it is not a measured repair benchmark and has no real-project score. `benchmarks/real-tasks.template.jsonl` defines the metadata needed to add a real task. A real task must cite a repository URL, parent and fixing commit, license, pinned environment, and regression test, then be verified to fail on the parent and pass on the fixing commit. Do not count an unverified candidate as a benchmark task. The final benchmark must contain at least as many verified real tasks as synthetic tasks.

For reproducibility, the benchmark harness should prepare each frozen environment before the Agent runs. The Agent itself must not install dependencies or access the network.
