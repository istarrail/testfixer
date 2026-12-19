# 第一轮：打通运行链与真实模型预实验

本轮优先解决 P0 运行链、验证范围和 P1 用量统计；未把两任务预实验当作完整的 150 次对照实验。

## 已完成

- CLI、API、Benchmark 共用 `create_diagnostic_agent`，接入受控的 search_code、read_file、get_repo_status；L2-RAG 可调用 retrieve_code。
- RAG 模式默认检索确定性的 commit 快照，显式记录 deterministic 来源、仓库/commit 过滤、候选和分数。配置 Milvus 时使用对应只读适配；本轮没有运行向量检索实验。
- 修复嵌套 data.traceback_frames 未读取、pytest node ID 未拆出测试文件的问题，固定证据包含报错行附近源码和测试 import 符号。
- 通过批量读取 Git blobs 减少索引进程启动；修复长块 overlap 不前进导致的循环。
- 新增 CLI --full-test、API full_test_command 和工作台全量命令输入。只有独立全量基线、目标通过、全量验证完成且 C-B 为空才标记 verified。缺少全量命令时报告 verification_incomplete。
- 失败集合使用模块/类加测试名，避免不同模块的同名测试掩盖新增回归。pytest collection 错误按环境问题处理。
- 修复 Windows LF/CRLF 补丁、隔离副本的父 Git 仓库发现和缺失末尾换行；快照回滚保留原始字节。
- 补齐 synthetic fixture 的 pythonpath，冻结为 59409360177073069a43b115eb8ba5ce03eb6204；原有五个注入 bug 保留。
- 按每次 API 响应累计 prompt/completion/total tokens，包括工具中间轮和失败响应。重复使用 Agent 时按本次运行差值统计。
- 费用缺失时返回 null；可用 TESTFIXER_COST_PER_1K_TOKENS 配置中转站混合单价估计费用。未配置时美元预算不启用，不能宣称零费用。
- Benchmark 增加任务/模式筛选和逐运行落盘。缺少对照组时 RAG gain 返回 null。
- L2 的 JSON/schema 错误可以作为反馈在剩余修复轮次内重试；这项恢复改进发生在下述 v2 预实验后。

## 已完成的真实模型预实验

命令：

```powershell
.\.venv\Scripts\python.exe -m testfixer.cli benchmark --file benchmarks/tasks.jsonl --output benchmarks/results/runtime-five-modes-v2-20261215 --repetitions 1 --task-id synthetic-empty-input --task-id real-youtube-dl-11-str-to-int
```

该实验使用已配置的中转站：2 个任务 × 5 种模式 × 1 次，共 10 次执行，均实际调用模型。每次从基线的独立副本开始，参考修复 diff 不进入模型上下文。

| 模式 | 合成任务状态 | 真实任务状态 | 平均 Token | 平均 Agent 耗时（秒） |
| --- | --- | --- | ---: | ---: |
| L0 | verified | max_rounds | 1704.5 | 16.908 |
| L1 | max_rounds | verification_incomplete | 3446.5 | 12.308 |
| L1-RAG | verified | verification_incomplete | 7410.5 | 13.689 |
| L2 | verified | verification_incomplete | 3871.5 | 14.509 |
| L2-RAG | model_error | verification_incomplete | 8001.0 | 13.732 |

合成任务有 3/5 次完成全量验证；真实任务有 4/5 次修复后通过冻结的语义目标检查。后者没有独立全仓库回归套件，因此全部保留 full_validation=false，不能计为 verified。总共 7/10 个目标检查通过，严格 verified 为 3/10；这两个数字含义不同，且样本不足以说明模式优劣。

预实验里的模型没有主动请求工具（每次 1 次模型调用、0 次工具请求）；它直接使用固定证据生成补丁。更早的 `runtime-pilot-20261215` 运行实际触发过 read_file、search_code、retrieve_code，保留了合成任务成功和真实任务补丁失败的轨迹。不能用该探索性运行或此表推断自主工具的因果收益。

L1 与 L0 的失败包含补丁格式/上下文问题，L2-RAG 合成任务为 schema 校验失败。失败记录保留在原始文件中，不把修复 harness 后的重跑覆盖到旧结果。

产物：

- `benchmarks/results/runtime-five-modes-v2-20261215/results.json`：逐次状态、测试、Token、检索和验证范围。
- 同目录 `summary.json`：聚合指标；费用 null，不是免费。
- 同目录 `runs/<run_id>/`：输入、prompt/response、事件、补丁、测试及 final_report。
- `runtime-five-modes-20261215` 是中途修复 harness 后停止的探索实验，不能当完整五组结果使用。

## 下一轮顺序

本轮验证：87 个自动化测试通过；前端生产构建、CLI 帮助、10 个任务元数据检查及环境自检通过。新增测试实际覆盖 CLI/API/Benchmark 执行入口、工具 Observation、RAG 注入、跨轮用量、格式错误恢复、费用上限、验证范围与换行回滚。

1. 为真实任务建立独立、可离线运行的回归集合，并在 baseline/fix 上再次核验；报告其实际覆盖范围。不能把同一语义目标检查重复执行当作全量回归。
2. 冻结 harness 版本、环境、检索 backend、任务 manifest 和模型标识；运行 10 任务 × 5 模式 × 3 次，共 150 次。目标通过与独立回归通过分别汇报。
3. 校准检索指标的候选数与 Recall@5/10 范围，补足向量索引/权重准备，再以 BM25、向量和 RRF 为独立变量比较。
4. 在前述基线稳定后推进动态上下文压缩、50–100 个独立任务、Docker 和轨迹数据。预实验数据不会作为独立测试集或 SFT 效果结论。
