# Reproduce the evaluation

The [expanded manifest](../benchmarks/tasks-expanded-v3.jsonl) includes 45 real and 5 synthetic tasks. Each real task records its upstream URL, license, buggy revision, and reference fix. Clone each upstream repository with its full history and point the manifest's `repo` fields to those local checkouts. Run the commands below from the TestFixer root with a configured API in `.env`. Use a fresh output directory each time.

```powershell
docker build --target pytest -t testfixer-pytest:1 -f benchmarks/Dockerfile benchmarks
docker build --target real -t testfixer-real:1 -f benchmarks/Dockerfile benchmarks
$env:OPENAI_MODEL='gpt-6-sol'
$env:TESTFIXER_TEST_BACKEND='docker'
$env:TESTFIXER_CONTEXT_PROFILE='compact'
$env:TESTFIXER_RAG_BACKEND='bm25'
testfixer benchmark --file benchmarks/tasks-expanded-v3.jsonl --output benchmarks/results/full-replay --repetitions 3 --jobs 8
```

The five modes add different evidence and tools. The synthetic gate runs full pytest. The real-task gate runs a task-specific behavior check and a fixed set of offline regression tests. The Docker runner uses a disposable workspace, disabled networking, and an unprivileged user. The model client and patch orchestration run on the host.

For the [Luigi and FastAPI holdout](../benchmarks/tasks-holdout-v3.jsonl), clone those repositories and update their local paths in the same way. A blind run supplies a task's behavior description and repository traceback while reserving reference labels for scoring.

```powershell
docker build --target generalization -t testfixer-generalization:1 -f benchmarks/Dockerfile benchmarks
testfixer benchmark --file benchmarks/tasks-holdout-v3.jsonl --output benchmarks/results/holdout-replay --blind --mode L2-RAG --mode L2-RAG-adaptive --repetitions 3 --jobs 8
```

Each run records its status, API-reported tokens, model and tool calls, and validation scope. The experiment records the manifest and harness hashes and the test image IDs. Benchmark outputs checkpoint under the supplied directory. Replay produces new model responses, so scores may vary.

## Workbench

Start the API from the project root with `testfixer web --host 127.0.0.1 --port 8000`. In a second terminal run:

```powershell
cd frontend
npm ci
npm run dev
```

Open the URL printed by Vite. The workbench shows run history, SSE events, retrieval evidence, before/after diffs in Monaco, and the baseline/current failure sets. Set `TESTFIXER_BENCHMARK_ROOT` to an experiment directory before starting the API to show its summary.

## Development checks

```powershell
python -m pytest -q
python scripts/check_demo_tasks.py
npm --prefix frontend run build
```
