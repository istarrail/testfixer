# 第七批 · 跨仓库真实任务

主清单扩至 15 个任务，其中 10 个真实任务，覆盖 youtube-dl、tqdm 和 PySnooper。新增用例对应 BugsInPy 的 tqdm 1、4、5、8 与 PySnooper 3。逐项核验了基线为修复提交的直接父提交、两侧许可证文件、基线目标失败和参考修复目标通过。

新增任务均在 Python 3.7.9 的独立检出中运行固定语义检查。tqdm 使用标准库即可运行，PySnooper 使用项目内单独安装的锁定依赖。独立离线回归套件在两个提交上都通过且用例集合一致。tqdm 每项 5–6 个回归用例，PySnooper 3 个。

| 新增任务 | 基线失败 | 参考修复 | 两侧回归用例 | gpt-6-sol 试跑 |
| --- | --- | --- | ---: | --- |
| tqdm 1 · 枚举起点 | TypeError | 通过 | 6 | benchmark_verified |
| tqdm 4 · 未知总量下的进度缩放 | TypeError | 通过 | 5 | model_error |
| tqdm 5 · 禁用进度条的长度 | AttributeError | 通过 | 5 | benchmark_verified |
| tqdm 8 · 自定义进度条宽度 | AssertionError | 通过 | 5 | benchmark_verified |
| PySnooper 3 · 文件输出 | NameError | 通过 | 3 | benchmark_verified |

每个新增任务使用 gpt-6-sol、L2-RAG、压缩上下文与 BM25 执行一次。4/5 通过语义目标与独立离线回归。tqdm 4 在工具轮次用完后仍请求 read_file，运行按现有协议返回 UNKNOWN_TOOL。试跑结果反映新增任务的一次验证，完整 15 任务五模式对照仍待运行。

- [真实任务核验证据](../benchmarks/real_task_verification.json)
- [基线与参考修复的离线回归记录](../benchmarks/real_regression_verification.json)
- [真实模型试跑记录](../benchmarks/results/round7-cross-repo/results.json)
