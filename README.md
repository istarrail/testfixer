# TestFixer

给定一个失败的 pytest 用例，TestFixer 会复现失败、收集源码证据、生成统一格式的补丁，并在允许写入时复测目标和约定的回归范围。模型负责提出修改，Python 执行器负责应用和判定。命令行、FastAPI 工作台和批量评测共用同一套修复流程。

[快速体验](#快速体验) · [源码导航](#源码导航) · [实验结果](#实验结果) · [工作台](#工作台) · [评测复跑](docs/benchmark.md)

## 修复案例 · 混合数值排序

列表同时包含整数和数字字符串时，直接排序会触发 `TypeError`。L2 模式复现了该错误，并在 `normalize_numbers` 中生成以下改动。

```diff
-    return sorted(values)
+    return sorted(int(value) for value in values)
```

首次应用补丁后，目标测试通过。全量测试的失败数从 **6 个降到 5 个**，新增失败 **0 个**。其余失败来自演示仓库的其他已知缺陷。[原始补丁与验证结果](docs/repair-case.md)

## 快速体验

需要 Python 3.11 或更高版本和 Git。以下命令在 TestFixer 根目录用 PowerShell 执行。已有虚拟环境时直接激活即可。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m testfixer.cli --help
```

### 先跑一遍离线修复

```powershell
python -m pytest -q tests/test_runtime_wiring.py -k factory_runs_real_tools_and_verifies_whole_suite
```

[这组集成测试](tests/test_runtime_wiring.py)在临时 Git 仓库中创建一个把加法写成减法的函数。模拟客户端返回工具请求或补丁，文件读取、补丁应用和 pytest 复测均真实执行。预期所有选中的参数组合通过。这个步骤无需密钥。

### 用模型生成候选补丁

复制配置模板并填写 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`。选择支持 OpenAI 兼容聊天接口的服务。L2 还要求模型支持工具调用。以下示例在临时目录复制演示项目，方便反复试验。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# 填写 .env 后继续
$demo = Join-Path ([System.IO.Path]::GetTempPath()) ("testfixer-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $demo | Out-Null
Copy-Item -Path benchmarks/fixtures/demo_repo/src,benchmarks/fixtures/demo_repo/tests,benchmarks/fixtures/demo_repo/pyproject.toml -Destination $demo -Recurse
git -C $demo init
$target = 'pytest tests/test_parser.py::test_numeric_strings_are_converted_before_sorting -q'
testfixer run --repo $demo --test $target --full-test "pytest -q" --mode L2 --dry-run
```

默认预演会执行测试并调用模型，报告中的 `patch.diff` 是候选补丁。它不修改被修复的源码。测试会执行目标仓库的代码，模型服务会收到选中的源码、错误输出和相关 diff，请使用适合该环境的仓库和服务。

### 应用并核对结果

```powershell
testfixer run --repo $demo --test $target --full-test "pytest -q" --mode L2 --apply
# 使用上一步报告中的 run_id
$runId = Read-Host 'run_id'
testfixer inspect --run-id $runId
```

`--apply` 开始一次新的推理，生成的补丁可能与预演不同。它先检查路径、大小和补丁能否应用，然后写入指定工作区。普通修复流程可能保留未验收的修改，建议在临时副本或独立工作区运行。演示仓库故意保留多个缺陷，验证目标修复时仍可能看到其他已知失败。

| 报告状态 | 如何理解 |
| --- | --- |
| `dry_run` | 只生成候选补丁，尚未验证修改后的行为 |
| `target_already_passed` | 目标最初就通过，未发生修复 |
| `verified` | 目标通过，约定的全量 pytest 已完成且无新增失败 |
| `benchmark_verified` | 目标和指定离线回归检查通过，验证范围限于这套用例 |
| `regression` | 出现新增失败，查看 `new_regressions` |
| `verification_incomplete` | 缺少可比较的基线、验证未完成或离线覆盖发生变化 |
| `budget_exhausted` / `max_rounds` | 已到预算或尝试上限，查看事件和最后一次测试 |

只指定 `--test` 时，目标复测通过仍会得到 `verification_incomplete`。用 `--full-test "pytest -q"` 记录修改前后的完整结果。比较时按用例标识做集合差，避免“修好两个旧问题，又引入一个新问题”被失败总数掩盖。

## 源码导航

```mermaid
flowchart TD
    A["CLI / API / Benchmark"] --> B["记录基线 B，复现目标失败"]
    B --> C["异常栈、源码与可选检索"]
    C --> D["模型诊断"]
    D -->|"需要证据"| E["只读工具"]
    E -->|"配对回传工具结果"| D
    D --> F["补丁提案"]
    F -->|"预演"| G["保存报告"]
    F -->|"允许写入"| H["检查并应用补丁，复测目标"]
    H -->|"失败且可继续"| C
    H -->|"目标通过"| I["检查验证范围和新增失败 C − B"]
    I --> G
```

| 想了解的行为 | 代码入口 | 对应测试 |
| --- | --- | --- |
| 各入口如何组装相同的运行环境 | [CLI](src/testfixer/cli.py) · [API](src/testfixer/api.py) · [工厂](src/testfixer/runtime/factory.py) | [入口联调](tests/test_runtime_wiring.py) |
| 失败怎样进入下一次尝试 | [RepairAgent.run](src/testfixer/agent.py) · [预算与状态](src/testfixer/runtime/state.py) | [修复循环](tests/test_repair.py) |
| 模型如何请求工具、提交补丁 | [诊断循环](src/testfixer/runtime/diagnostic.py) · [模型适配器](src/testfixer/llm.py) · [响应协议](src/testfixer/schemas.py) | [诊断与协议](tests/test_diagnostic.py) |
| 从哪里取证，何时跳过自动检索 | [证据收集](src/testfixer/runtime/evidence.py) · [上下文](src/testfixer/context.py) · [索引](src/testfixer/rag.py) · [排序](src/testfixer/ranking.py) | [上下文](tests/test_context.py) · [检索](tests/test_rag.py) |
| 如何判断修复是否成立 | [补丁](src/testfixer/tools/patching.py) · [测试执行](src/testfixer/tools/testing.py) · [回归判定](src/testfixer/runtime/validation.py) | [补丁与回退](tests/test_patching.py) · [测试解析](tests/test_testing.py) |
| 如何观察一次运行 | [事件与报告](src/testfixer/observability.py) · [前端](frontend/src) | [事件归档](tests/test_observability.py) · [工作台接口](tests/test_api.py) |
| 如何复现实验 | [评测入口](src/testfixer/benchmark_cli.py) · [任务与统计](src/testfixer/benchmark.py) · [清单](benchmarks/tasks-expanded-v3.jsonl) | [评测](tests/test_benchmark.py) |

开发时可从 `from testfixer.agent import RepairAgent, create_diagnostic_agent` 开始。外层的一次修复尝试可以包含多次模型请求。默认 L2 最多尝试 3 轮，整次运行限制 30 次工具调用、120,000 Token 和 300 秒。时间和用量在执行节点间检查，单次模型请求仍可能超过剩余预算。

## 实验结果

[2026-12-18 复测对照与逐次结果](docs/recheck-1218.md)

以下为仓库保存的历史实验。主集使用 `gpt-6-sol`、compact 上下文与 Docker 测试。45 个真实缺陷和 5 个合成任务，每种模式重复 3 次，共 750 次运行。真实任务提供定位线索并以目标行为和指定离线回归验收，合成任务使用完整 pytest。每组 150 次包含同一任务的重复尝试。

| 模式 | 上下文与工具 | 验证通过 | 平均 Token |
| --- | --- | ---: | ---: |
| L0 | 失败信息 | 18/150（12.0%） | 1,331 |
| L1 | 加入按固定规则提取的源码证据 | 119/150（79.3%） | 2,006 |
| L1-RAG | 固定源码证据与 BM25 检索 | 110/150（73.3%） | 3,434 |
| L2 | 固定源码证据与自主只读工具调用 | **134/150（89.3%）** | 11,048 |
| L2-RAG | L2 加入 BM25 检索 | 119/150（79.3%） | 18,479 |

在 **Luigi 和 FastAPI** 的独立盲测中，固定与动态 RAG 均通过 **12/12** 次。对于异常栈已提供足够源码线索的任务，动态策略把首个请求的平均输入从 **2,806 降到 1,531 Token**。整次修复的用量在 FastAPI 上下降，在 Luigi 上上升。

[50 个任务的报告](docs/optimization-round21-sol-docker.md) · [跨仓库盲测报告](docs/optimization-round25-sol-generalization.md) · [评测复跑指南](docs/benchmark.md)

L2 相比 L1 多通过 15 次，提升 10 个百分点。固定加入 BM25 后，L2-RAG 的通过数回到 119，平均 Token 增加约 67%。这些数据适用于该任务集和配置。可核对[逐次记录](docs/evidence/five-mode-runs.json)和[盲测汇总](docs/evidence/blind-holdout-summary.json)。

## 工作台

在仓库根目录启动服务。前端需要 Node.js 和 npm，在另一个终端运行后两条命令。

```powershell
testfixer web --host 127.0.0.1 --port 8000
# 另一个终端
npm --prefix frontend ci
npm --prefix frontend run dev
```

打开 Vite 输出的地址，查看运行历史、SSE 事件、补丁对比和测试结果。API 文档在 [localhost:8000/docs](http://127.0.0.1:8000/docs)。通过 API 写入需要同时设置 `dry_run=false` 和 `confirm_apply=true`。

默认从仓库根目录运行时，报告保存在 `runs/<run_id>/`。其中 `input.json` 记录输入，`events.jsonl` 记录执行顺序，`prompts/` 和 `responses/` 保存模型交互，`final_report.json` 给出终态。指定 `--artifacts <目录>` 后，读取时用 `inspect --root <目录>`，或在启动 API 前将环境变量 `TESTFIXER_RUN_ROOT` 指向同一目录。历史双层 `runs/runs/` 报告仍可读取。

## 开发与配置

- [配置模板](.env.example)列出了模型和检索选项。要复现实验中的 BM25 策略，设置 `TESTFIXER_RAG_BACKEND=bm25`。使用 RAG 模式时先确保目标 Git 仓库存在可读的基线提交。
- 设置 `TESTFIXER_RAG_POLICY=adaptive` 可在常规运行中启用自适应预检索。批量评测用 `--mode L2-RAG-adaptive` 单独选择。
- 本地向量、RRF 和 Milvus 所需的可选依赖可用 `python -m pip install -e ".[rag]"` 安装。默认的确定性检索和 BM25 无需这些依赖。
- 执行 `python -m pytest -q` 运行后端测试。前端依赖已安装后可执行 `npm --prefix frontend run build`。真实缺陷评测还需要上游仓库与对应测试环境，详见[复跑指南](docs/benchmark.md)。
