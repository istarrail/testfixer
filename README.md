# TestFixer

TestFixer is a Python repair agent that reproduces a failing test, locates the relevant code, proposes a unified diff, and verifies the patch. It supports OpenAI-compatible model APIs, a CLI, and a FastAPI + React workbench for reviewing traces, tests, and diffs.

## Architecture

```mermaid
flowchart LR
    A["CLI · Web · Benchmark"] --> B["Reproduce target and record baseline B"]
    B --> C["Traceback, source, optional RAG"]
    C --> D["Model · bounded tool loop"]
    D --> E["Validate patch in a disposable copy"]
    E --> F["Run target and regression checks"]
    F -->|"failure feedback within budget"| D
    F --> G["Record result, diff, usage, and C − B"]
```

The agent defaults to dry-run. It validates patch paths and size before applying changes. With a full test command, it detects regressions by comparing the post-patch failures `C` with the original failures `B`.

## Experiments

50 tasks, including 45 verified real bugs and 5 synthetic bugs. Each mode ran three times per task with `gpt-6-sol`, compact context, and Docker-isolated tests.

| Mode | Added capability | Verified | Avg. tokens |
| --- | --- | ---: | ---: |
| L0 | Failure information | 18/150 (12.0%) | 1,331 |
| L1 | Deterministic source evidence | 119/150 (79.3%) | 2,006 |
| L1-RAG | Source evidence + BM25 | 110/150 (73.3%) | 3,434 |
| L2 | Read-only tool calls | **134/150 (89.3%)** | 11,048 |
| L2-RAG | Tools + BM25 | 119/150 (79.3%) | 18,479 |

In a separate blind test on **Luigi and FastAPI**, fixed and adaptive RAG each verified **12/12** runs. Adaptive retrieval reduced first-request input from **2,806 to 1,531 tokens** on tasks with a readable traceback. Total usage decreased on FastAPI and increased on Luigi.

[50-task report](docs/optimization-round21-sol-docker.md) · [Blind study](docs/optimization-round25-sol-generalization.md) · [Benchmark setup](docs/benchmark.md)

## Repair case · Mixed numeric input

The L2 agent reproduced a `TypeError` when sorting a list containing both integers and numeric strings, then proposed this change in `normalize_numbers`.

```diff
-    return sorted(values)  # BUG: mixed str/int input raises TypeError.
+    return sorted(int(value) for value in values)
```

The target passed on the first patch. The full fixture suite went from **6 to 5 failures**, with **0 new failures**. [Recorded patch and results](docs/repair-case.md)

## Run locally

Requires Python 3.11+ and Git. From the project root, with a virtual environment active:

```powershell
python -m pip install -e ".[test]"
Copy-Item .env.example .env
# Fill in OPENAI_API_KEY, OPENAI_BASE_URL, and OPENAI_MODEL in .env.
git -C benchmarks/fixtures/demo_repo init
$target = 'pytest tests/test_parser.py::test_numeric_strings_are_converted_before_sorting -q'
testfixer run --repo benchmarks/fixtures/demo_repo --test $target --full-test "pytest -q" --mode L2 --dry-run
```

To apply a newly generated patch and run verification, pass `--apply` in place of `--dry-run`. See the [workbench and verification guide](docs/benchmark.md#workbench) for the web UI and test commands.
