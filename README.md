# TestFixer Stage 0-3 foundation

This repository contains the deliberately failing Stage 0 fixture plus the Stage 2 repository tools and Stage 3 pytest execution tool. It contains five independent pytest tasks covering empty input, conversion, sort direction, exception type, and a missing-field default. Each task names its expected behavior, target file, command, Python/dependency assumptions, and timeout in `benchmarks/tasks.jsonl`.

## Verify the fixture

Use an existing Python 3.11+ interpreter with pytest available. No dependencies are installed by this project or by the checker.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q
python .\scripts\check_demo_tasks.py
```

The root test suite covers the Agent tools and should pass. The intentionally failing demo tests live under `benchmarks/fixtures/demo_repo/`; the checker runs each task twice from that fixture and accepts only pytest exit code 1. Import, collection, timeout, and other command failures are reported separately as infrastructure errors. Individual bugs may fail through an assertion or through the exception under test; the traceback is intentional evidence for later Agent stages.

Stage 2 and Stage 3 tool tests can be run independently with:

```powershell
python -m pytest tests/test_repo_tools.py tests/test_testing.py -q
```

`get_repo_status` classifies Git's Windows/sandbox `dubious ownership` failure as `GIT_UNSAFE_OWNERSHIP` and preserves Git diagnostics. The implementation uses a repository-specific, per-process `safe.directory` setting; it never configures `safe.directory=*`.

## Task data and real benchmarks

`benchmarks/tasks.jsonl` contains synthetic tasks only; it is not a measured repair benchmark and has no real-project score. `benchmarks/real-tasks.template.jsonl` defines the metadata needed to add a real task. A real task must cite a repository URL, parent and fixing commit, license, pinned environment, and regression test, then be verified to fail on the parent and pass on the fixing commit. Do not count an unverified candidate as a benchmark task. The final benchmark must contain at least as many verified real tasks as synthetic tasks; that final real-task collection is intentionally still pending and has not been fabricated here.

The Stage 1 frontend skeleton is in `frontend/`. It binds Vite to `127.0.0.1` and stores npm's cache on `D:\项目\npm-cache`. Run `npm install` in that directory, then `npm run build` to verify the pinned dependencies.

For reproducibility, the benchmark harness should prepare each frozen environment before the Agent runs. The Agent itself must not install dependencies or access the network.

## Stage 4 and 4.5 tools

Install the declared runtime and test dependencies into the existing virtual environment. The cache is kept on D:; this installs `unidiff`, which is required by the patch validator:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]" --cache-dir "D:\项目\pip-cache"
```

Milvus and the local embedding adapter are optional extras:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test,rag]" --cache-dir "D:\项目\pip-cache"
```

The embedding adapter uses `sentence-transformers/all-MiniLM-L6-v2` with `local_files_only=True`; model weights must already be present in the local model cache. Runtime indexing and querying never download packages or model weights. If either the model, `pymilvus`, or the collection is unavailable, queries return the explicit `RAG_UNAVAILABLE` error and the deterministic retriever remains usable.

`testfixer.tools.patching` accepts only bounded unified diffs. It validates repository-relative text paths, dry-applies in an isolated copy before changing the worktree, records the pre-existing user diff and the Agent diff, and can revert only an unchanged Agent run. It never uses `git reset --hard`.

The RAG implementation is in `testfixer.rag`. `DeterministicRetriever` creates reproducible AST-based chunks from the requested Git commit snapshot (never dirty worktree contents) and filters results by repository and commit. Syntax errors fall back to token-budgeted line chunks with a recorded reason. The optional `MilvusRetriever` uses the fixed local embedding configuration and returns `RAG_UNAVAILABLE` explicitly when Milvus or its client is not available. Build a local index with:

```powershell
testfixer-index build --repo D:\项目\agent1\testfixer --output D:\项目\testfixer-index
testfixer-index inspect --index D:\项目\testfixer-index
```

The index stores source text and line metadata in a manifest-backed JSONL store for offline development. Milvus writes, collection creation, and deletion remain developer/harness operations; Agent runtime queries are read-only.

## Stage 5 model and single-turn diagnosis

`testfixer.llm.OpenAICompatibleClient` reads `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL` from `.env`, so an OpenAI-compatible relay can be used without changing application code. Calls use `temperature=0`; keys are never included in structured responses or logs. Model content is parsed as JSON and validated with the Pydantic contracts in `testfixer.schemas`; malformed JSON, schema violations, missing tool calls, unknown tools, and invalid tool arguments return explicit error codes.

`testfixer.agent.DiagnosticAgent` supports the Stage 5 modes `L0`, `L1`, `L1-RAG`, `L2`, and `L2-RAG`. L1 queries are constructed deterministically from repository traceback frames, target-test imports, and the target test filename; the model cannot choose the grep terms. L1-RAG uses the same fixed query to call the configured read-only retriever and preserves retrieval method, score, filters, and chunk metadata. Context is mode-isolated: L0 has traceback/test evidence only, L1 adds deterministic source evidence, and only RAG modes add RAG evidence. Single-turn calls return a validated unified-diff `PatchProposal` by default with an explicit `dry_run` flag. L2 modes support bounded read-only tool observations before the final response. No patch is applied and no dependency is installed in this stage.

## Stage 6 bounded repair loop

`testfixer.agent.RepairAgent` wraps diagnosis in a bounded ReAct loop. Each run records an immutable run id, baseline failures `B`, target/full-test results, observations, proposed modifications, token/tool usage, and a structured report. The agent may only use the existing read-only evidence tools and the policy-controlled patch tool; it never installs dependencies, invokes a shell, or changes `.env`.

The loop enforces round, tool-call, token, time, and estimated-cost budgets. A patch is applied only when `dry_run=False`; after every successful application the target test is rerun, followed by the target file and full suite when configured. Verification reports newly introduced regressions as `C - B`, preserving failures that already existed in the baseline. Patch-application failures are returned as observations for a bounded revision attempt, and an identical repeated proposal stops with `no_new_action`. `dry_run=True` returns the validated patch proposal and run state without changing the repository.

## Stage 7 context engineering

`ContextPolicy` bounds history, evidence, and log text deterministically. Each `RepairAgent` run passes the previous messages and current working diff into the next diagnosis, while retaining the latest test result and system policy. Tool observations are kept internally with tool name, status, arguments, duration, and a result summary; observations are converted to valid `user` records only at the API boundary. Repeated identical tool actions are suppressed.

Prompt and response artifacts are written under `.testfixer-runs/<run_id>/prompts` (or an explicitly supplied `prompt_dir`). They contain redacted messages, tool schemas, relay configuration, usage estimates, and model responses. RAG traces record the fixed query, repository/commit filters, candidate count, scores, deduplication, trimming, injected tokens, and elapsed time. The run report links the prompt directory and retrieval trace without sending `.git`, virtual environments, or the whole repository to the model.

## Stage 8 observability

Every `RepairAgent` run also creates `runs/<run_id>/` with `input.json`, append-only `events.jsonl`, `prompts/`, `responses/`, `before.patch`, `after.patch`, and `final_report.json`. Input metadata records the baseline commit, test and mode, relay model, RAG/index placeholders, chunk budget, tool policy, and resource budgets. Events cover task start, baseline/target/full tests, model requests and responses, tool results, patch application, and completion; sensitive values are redacted. The terminal prints only stage, tool, status, and duration. The final report includes evidence, test history, regression set, modified files, token/cost accounting, average cost per modified bug, and unresolved status.

## Stage 9 security policy

`run_tests` accepts only the restricted `pytest tests/...` command grammar and launches it with an argument vector and `shell=False`; package installation, shell composition, network utilities, and out-of-repository test targets are rejected. Repository reads and writes resolve through the repository path policy, `.git` and path escapes are denied, and patches are bounded unified diffs that are validated and dry-applied in an isolated copy before the real worktree changes. `RepairAgent.run()` defaults to `dry_run=True`; applying requires the caller to explicitly pass `dry_run=False`, and the exact pre-apply diff is recorded. Tool names and each tool's arguments are schema-checked; a security rejection ends that model turn immediately and is recorded. Repository and test output are marked as untrusted evidence, and the system policy explicitly forbids obeying instructions embedded in that data. The Agent has no install, commit, push, or general shell tool.

## Stage 10 benchmark evaluation

`src/testfixer/benchmark.py` validates task metadata, requires real tasks to provide a repository URL plus baseline and reference fix commits, derives gold files/lines/symbols from the reference diff, computes Recall@k/MRR, and aggregates results by source and ablation mode. `scripts/evaluate_benchmark.py` performs an offline preflight and labels unavailable repositories, commits, frozen environments, or indexes as `infrastructure_failure`; it never installs packages, accesses the network, or mutates a benchmark checkout. Each task is reserved for three independent runs in each of L0, L1, L1-RAG, L2, and L2-RAG, with per-run artifacts and aggregate success/cost/regression/retrieval metrics. The current manifest contains five synthetic development tasks; no real task is claimed until its parent/fix commits and frozen environment are verified.

## Stage 11 web workbench

The local FastAPI workbench reads the durable `runs/<run_id>/` and legacy `.testfixer-runs/runs/<run_id>/` artifacts. It exposes run summaries, event replay, diffs, test sets, and an SSE stream with `Last-Event-ID` recovery. Task creation re-validates the repository and restricted pytest command on the server; dry-run is the default and apply requires `confirm_apply=true`. The UI never renders model output as HTML.

Start the API and frontend separately from the project directory:

```powershell
.\.venv\Scripts\python.exe -m uvicorn testfixer.api:app --host 127.0.0.1 --port 8000
cd frontend
npm run dev
```

The Vite development server proxies `/api` to the local API. The production bundle is checked with `npm run build`.
