# 第十六批 · 从同一首轮失败补丁分叉

第十五批留下 10 份不同的首轮失败补丁，来自 3 个真实任务。6 份在应用时被拒绝，4 份应用后未通过目标测试。另有 1 次首轮模型输出错误，未生成可回放补丁。已在对应基线提交重放全部 10 份补丁并复现原失败。

每份失败补丁做了 3 对后续尝试。两组都使用 `gpt-6-sol`、temperature 0、compact 上下文和 L1 固定源码证据，关闭工具和 RAG。每个分支从独立的原始提交副本生成一份完整续修补丁。反馈组额外收到同一份首轮补丁和复现的失败信息。两组沿用相同的格式校验、补丁校验、语义目标和离线回归验收。已核对 30 对主请求，除反馈内容及据此重算的上下文预算统计外，提示一致。

| 首轮失败类型 | 无反馈通过 | 有反馈通过 |
| --- | ---: | ---: |
| 补丁应用被拒绝 | 6/18 | 2/18 |
| 应用后目标测试失败 | 2/12 | 7/12 |
| 合计 | 8/30（26.7%） | 9/30（30.0%） |

30 对中，4 对两组均通过，17 对均失败，4 对仅无反馈组通过，5 对仅有反馈组通过。反馈组净多通过 1 次（3.3 个百分点）。无反馈组和有反馈组的平均用量分别为 2,356 和 2,814 Token。61 次模型请求均有用量回执，其中 1 次为格式重试。所有通过的分支都通过了目标测试及对应离线回归。

| 任务 | 无反馈通过 | 有反馈通过 |
| --- | ---: | ---: |
| youtube-dl · 否定格式过滤 | 3/3 | 2/3 |
| tqdm · 禁用进度条长度 | 3/18 | 0/18 |
| tqdm · 自定义进度条宽度 | 2/9 | 7/9 |

首轮应用后目标失败的样本主要来自自定义进度条宽度任务，应用被拒的样本主要来自禁用进度条长度任务。失败类型与具体任务在这批样本中重叠，且每份补丁重复三次。该实验可以比较相同失败候选下两种提示的结果，样本量不足以确认反馈的普遍收益或按失败类型得出稳定结论。

```powershell
$env:OPENAI_MODEL='gpt-6-sol'
$env:TESTFIXER_CONTEXT_PROFILE='compact'
.\.venv\Scripts\python.exe -m py_compile scripts/compare_paired_retries.py
.\.venv\Scripts\python.exe scripts/compare_paired_retries.py --output benchmarks/results/paired-retries-replay --repetitions 3 --jobs 12
```

- [回放记录](../benchmarks/results/round16-sol-paired-retries/seeds.json)
- [逐次结果](../benchmarks/results/round16-sol-paired-retries/results.json)
- [配对汇总](../benchmarks/results/round16-sol-paired-retries/summary.json)
