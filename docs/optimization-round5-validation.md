# 第五批：上下文压缩与 BM25 端到端对照

使用中转站模型 gpt-6.2-sol。同一批 10 个冻结任务在 L2-RAG 下各执行三次，三组共 90 次。每组最多同时执行 3 次。已核对评测代码、任务清单和基线提交。第四批使用不同模型，本报告比较本批三组。

| 配置 | 通过 | 真实任务通过 | 至少通过 2/3 的任务 | 平均 Token | 预算耗尽 | Recall@10 | 平均固定检索耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 标准 + 词重叠 | 27/30 | 12/15 | 9/10 | 29,859.6 | 2 | 66.7% | 128.0 ms |
| 压缩 + 词重叠 | 29/30 | 14/15 | 10/10 | 9,617.5 | 0 | 66.7% | 133.3 ms |
| 压缩 + BM25 | 27/30 | 12/15 | 9/10 | 11,326.8 | 0 | 90.0% | 1.7 ms |

在词重叠配置下，压缩组平均 Token 下降 67.8%。固定查询召回率衡量目标文件是否进入候选，修复通过还取决于模型生成的补丁和测试结果。检索耗时不含索引构建。

| 真实任务 | 标准 + 词重叠 | 压缩 + 词重叠 | 压缩 + BM25 |
| --- | ---: | ---: | ---: |
| real-youtube-dl-1-match-str-bool | 2/3 | 3/3 | 3/3 |
| real-youtube-dl-10-js-to-json | 1/3 | 3/3 | 0/3 |
| real-youtube-dl-11-str-to-int | 3/3 | 2/3 | 3/3 |
| real-youtube-dl-12-format-negation | 3/3 | 3/3 | 3/3 |
| real-youtube-dl-13-urljoin-scheme | 3/3 | 3/3 | 3/3 |

合成任务使用全量 pytest 验证。五个真实任务均来自 youtube-dl，使用语义目标与 11–16 项离线回归验证。本轮重复执行用于观察这十个任务的稳定性。

复现时按第四批命令设置 TESTFIXER_CONTEXT_PROFILE 和 TESTFIXER_RAG_BACKEND，使用 --repetitions 3 --jobs 3，为每组指定新的输出目录。

- [标准 + 词重叠原始记录](../benchmarks/results/round5-standard-overlap/results.json)
- [压缩 + 词重叠原始记录](../benchmarks/results/round5-compact-overlap/results.json)
- [压缩 + BM25原始记录](../benchmarks/results/round5-compact-bm25/results.json)
