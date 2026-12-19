# 第六批 · gpt-6-sol 统一复评

使用 gpt-6-sol、L2-RAG、同一版运行代码和相同的 10 个冻结任务。每组每任务执行三次，共 90 次。全部运行都有模型用量回执。合成任务跑全量 pytest，真实任务跑语义目标和 11–16 项离线回归。

| 配置 | 修复通过 | 真实任务通过 | 至少通过 2/3 的任务 | 平均 Token | 预算耗尽 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 标准＋词重叠 | 21/30 | 6/15 | 7/10 | 45,688.1 | 9 | 70.0% |
| 压缩＋词重叠 | 21/30 | 6/15 | 7/10 | 21,281.4 | 0 | 70.0% |
| 压缩＋BM25 | 22/30 | 7/15 | 7/10 | 20,590.8 | 0 | 90.0% |

固定词重叠检索时，压缩使平均 Token 下降 53.4%。

| 真实任务 | 标准＋词重叠 | 压缩＋词重叠 | 压缩＋BM25 |
| --- | ---: | ---: | ---: |
| real-youtube-dl-1-match-str-bool | 0/3 | 0/3 | 0/3 |
| real-youtube-dl-10-js-to-json | 0/3 | 0/3 | 0/3 |
| real-youtube-dl-11-str-to-int | 3/3 | 3/3 | 3/3 |
| real-youtube-dl-12-format-negation | 3/3 | 3/3 | 3/3 |
| real-youtube-dl-13-urljoin-scheme | 0/3 | 0/3 | 1/3 |

BM25 组遇到 Windows 结果文件替换失败。使用已落盘的临时文件恢复第 23 条记录，并从 7 份最终报告恢复其余记录。最终报告缺少重复序号的项目，在同一任务内按运行 ID 补齐空位。指标按任务与配置聚合，重复序号的顺序不用于比较。原始单次运行产物和临时文件均有保留。

复现时在项目目录设置 OPENAI_MODEL=gpt-6-sol，分别选用三组上下文与检索配置，运行 testfixer benchmark，参数为 --file benchmarks/tasks.jsonl --mode L2-RAG --repetitions 3 --jobs 3，每组使用新的输出目录。

- [标准＋词重叠逐次结果](../benchmarks/results/round6-sol-standard-overlap/results.json)
- [压缩＋词重叠逐次结果](../benchmarks/results/round6-sol-compact-overlap/results.json)
- [压缩＋BM25逐次结果](../benchmarks/results/round6-sol-compact-bm25/results.json)
