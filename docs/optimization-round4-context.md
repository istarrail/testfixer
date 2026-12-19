# 第四批 · 上下文压缩

同一批 10 个冻结任务分别使用标准和压缩上下文运行一次。两组均使用 gpt-6-sol 中转站、L2-RAG、确定性词重叠检索和 4 路并行。两份实验配置除上下文模式外一致，评测代码哈希核验无变化。

| 指标 | 标准 | 压缩 |
| --- | ---: | ---: |
| 通过对应验证 | 9/10 | 10/10 |
| 合成任务全量 pytest 通过 | 5/5 | 5/5 |
| 真实任务离线验证通过 | 4/5 | 5/5 |
| 预算耗尽 | 1 | 0 |
| 总 Token | 372,240 | 97,848 |
| 平均 Token | 37,224 | 9,784.8 |
| 平均输入 Token | 36,644.7 | 9,295.9 |
| 模型调用 | 26 | 23 |
| 平均 Agent 耗时 | 25.82 秒 | 22.44 秒 |

压缩组总 Token 减少 73.7%，两组的模型响应均提供了用量。真实任务通过要求语义目标与 11–16 项离线回归测试均满足要求。js-to-json 的标准运行累计用量超过 120,000 Token 后结束，压缩运行用 19,639 Token 通过。运行预算在 API 返回用量后更新，单次 API 请求可能使累计用量越过阈值。每个任务每组只有一次执行，通过数差异需在更多重复和独立任务上复核。耗时受并行负载和中转站响应影响。

压缩配置保留测试失败标识、近期日志、带行号的源码以及最近两组完整工具调用与响应。更早的工具结果保留查询和位置摘要，必要时可再次读取。RAG 发送片段按原排名限量，每个文件最多两片。默认使用 standard，可通过 TESTFIXER_CONTEXT_PROFILE=compact 启用压缩。

复现时使用新的输出目录。两组各运行一次以下命令，并分别设置上下文配置和输出路径。

```powershell
$env:TESTFIXER_CONTEXT_PROFILE='compact' # 对照组使用 standard
$env:TESTFIXER_RAG_BACKEND='deterministic'
.\.venv\Scripts\python.exe -m testfixer.cli benchmark --file benchmarks/tasks.jsonl --output benchmarks/results/context-replay-compact --mode L2-RAG --repetitions 1 --jobs 4
```

[标准组逐次结果](../benchmarks/results/context-round4-standard/results.json) · [压缩组逐次结果](../benchmarks/results/context-round4-compact/results.json)
