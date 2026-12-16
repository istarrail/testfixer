# TestFixer

TestFixer 是一个 Python 测试修复 Agent。它复现失败用例、定位相关源码、生成补丁，并运行测试验证修复结果。项目支持兼容 OpenAI 接口的模型服务，提供 CLI 和基于 FastAPI、React 的 Web 工作台，可查看执行轨迹、测试结果和补丁。

## 架构

```mermaid
flowchart LR
    A["命令行 · 工作台 · 评测"] --> B["复现目标失败并记录基线 B"]
    B --> C["异常栈、源码与可选 RAG"]
    C --> D["模型推理与工具调用"]
    D --> E["在临时副本中试应用补丁"]
    E --> F["执行目标测试与回归检查"]
    F -->|"预算内回传失败信息"| D
    F --> G["记录补丁、用量与新增失败 C − B"]
```

Agent 默认预演。应用补丁前会校验路径和补丁大小。提供全量测试命令后，系统用修复后的失败集 `C` 减去基线失败集 `B`，识别新增回归。

## 实验结果

使用 `gpt-6-sol`、compact 上下文配置和 Docker 隔离测试。评测包含 45 个已核验的真实缺陷和 5 个合成缺陷，每个任务在每种模式下重复 3 次。

| 模式 | 上下文与工具 | 验证通过 | 平均 Token |
| --- | --- | ---: | ---: |
| L0 | 失败信息 | 18/150（12.0%） | 1,331 |
| L1 | 加入按固定规则提取的源码证据 | 119/150（79.3%） | 2,006 |
| L1-RAG | 固定源码证据与 BM25 检索 | 110/150（73.3%） | 3,434 |
| L2 | 固定源码证据与自主只读工具调用 | **134/150（89.3%）** | 11,048 |
| L2-RAG | L2 加入 BM25 检索 | 119/150（79.3%） | 18,479 |

在 **Luigi 和 FastAPI** 的独立盲测中，固定与动态 RAG 均通过 **12/12** 次。对于异常栈已提供足够源码线索的任务，动态策略把首个请求的平均输入从 **2,806 降到 1,531 Token**。整次修复的用量在 FastAPI 上下降，在 Luigi 上上升。

[50 个任务的报告](docs/optimization-round21-sol-docker.md) · [跨仓库盲测报告](docs/optimization-round25-sol-generalization.md) · [评测复跑指南](docs/benchmark.md)

## 修复案例 · 混合数值排序

列表同时包含整数和数字字符串时，直接排序会触发 `TypeError`。L2 模式复现了该错误，并在 `normalize_numbers` 中生成以下改动。

```diff
-    return sorted(values)
+    return sorted(int(value) for value in values)
```

首次应用补丁后，目标测试通过。全量测试的失败数从 **6 个降到 5 个**，新增失败 **0 个**。其余失败来自演示仓库的其他已知缺陷。[原始补丁与验证结果](docs/repair-case.md)

## 本地运行

需要 Python 3.11+ 和 Git。在项目根目录激活虚拟环境后执行以下命令，首次配置时复制 `.env.example`。

```powershell
python -m pip install -e ".[test]"
Copy-Item .env.example .env
# 在 .env 中填写 OPENAI_API_KEY、OPENAI_BASE_URL 和 OPENAI_MODEL。
git -C benchmarks/fixtures/demo_repo init
$target = 'pytest tests/test_parser.py::test_numeric_strings_are_converted_before_sorting -q'
testfixer run --repo benchmarks/fixtures/demo_repo --test $target --full-test "pytest -q" --mode L2 --dry-run
```

将 `--dry-run` 改为 `--apply` 可生成并应用补丁，再执行测试验证结果。[工作台与开发验证](docs/benchmark.md#工作台)
