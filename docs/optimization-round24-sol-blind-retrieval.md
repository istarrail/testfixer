# 第二十四批 · 同仓库新任务的固定与动态 RAG 盲测

本轮用 `gpt-6-sol` 对 Tornado 和 Cookiecutter 的 3 个未参与此前模型评测的任务做盲测。固定 RAG 和动态 RAG 各重复 3 次，共 18 次。两组都使用 compact 上下文、BM25 和同一 Docker 镜像（Python 3.7.9）。两个仓库在第二十二批已出现，本轮评估的是已评测仓库中的未见任务。

三个任务均核验了修复提交与直接父提交的关系、两侧许可证和依赖环境。父提交的目标检查失败，参考修复提交通过，两侧均通过同一组离线回归检查。Tornado 每项有 3 条离线回归检查，Cookiecutter 有 2 条。另一个 Cookiecutter 候选在父提交已通过目标检查，因此未进入清单。

| 模式 | 通过目标及离线回归 | 平均 Token | 平均模型调用 | 平均耗时 | 根因文件命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定 RAG（L2-RAG） | 8/9 | 54,255 | 11.89 | 83.96 秒 | 9/9 |
| 动态 RAG（L2-RAG-adaptive） | 8/9 | 50,860 | 11.00 | 77.93 秒 | 9/9 |

| 任务 | 固定通过 | 动态通过 | 固定平均 Token | 动态平均 Token |
| --- | ---: | ---: | ---: | ---: |
| Tornado · 关闭事件循环后的清理 | 3/3 | 3/3 | 39,388 | 27,712 |
| Tornado · 等待线程池计算结果 | 3/3 | 3/3 | 39,007 | 39,195 |
| Cookiecutter · 钩子脚本失败时报告退出码 | 2/3 | 2/3 | 84,369 | 85,672 |

两组均有 3/3 个任务至少通过 2 次。两条失败都发生在 Cookiecutter，达到修复轮次上限。16 条通过记录均完成约定的离线回归范围，日志未记录新增回归。根因文件命中按参考修复文件核对，两组的证据和补丁文件各命中 9/9 次。

动态组记录了 15 次 BM25 预检索和 **0 次跳过**。进入首轮时，两项任务没有仓库内 traceback 帧，另一项有 5 帧，均未满足当前的跳过条件。模型主动调用 `retrieve_code` 从 18 次降到 12 次，`read_file` 从 67 次到 66 次，`search_code` 均为 6 次。两组平均 Token 相差 6.3%，降幅集中于第一项 Tornado 任务。由于两组实际都进行了预检索，本轮无法估计跳过预检索对 Token 或修复成功率的影响。

审计核对了 18 个唯一的任务、模式与重复编号组合，逐次运行的模型与基线提交，以及试验记录中的清单、源码哈希和 Docker 镜像 ID。206 次模型调用全部对齐请求、提示词、响应事件和 Token 用量回执。逐条扫描提示词未发现任务 ID、参考修复 SHA、人工定位字段或内部检查脚本路径。两项任务的根因符号出现在首轮提示词的 BM25 证据中。项目测试 113 项通过。

第二十二批动态组曾跳过 6 次，但平均 Token 从 24,158 升到 26,658。第二十三批 Cookiecutter 复跑跳过 3 次，平均 Token 下降约 0.8%。若要估计跳过预检索本身的收益，待在全新仓库上选择或分层纳入具备合格首轮 traceback 的未见任务，并单独报告跳过比例和分层结果。

- [任务清单](../benchmarks/tasks-holdout-v2.jsonl)
- [双提交核验记录](../benchmarks/holdout_v2_verification.json)
- [实验配置与哈希](../benchmarks/results/round24-sol-blind-retrieval/experiment.json)
- [逐次结果](../benchmarks/results/round24-sol-blind-retrieval/results.json)
- [指标汇总](../benchmarks/results/round24-sol-blind-retrieval/summary.json)
- [运行轨迹索引](../benchmarks/results/round24-sol-blind-retrieval/trace-index.jsonl)
