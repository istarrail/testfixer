# 复跑评测

[扩展清单](../benchmarks/tasks-expanded-v3.jsonl)包含 45 个真实任务和 5 个合成任务。每个真实任务记录了上游地址、许可证、缺陷提交和参考修复提交。克隆上游仓库并保留 Git 历史，再把清单的 `repo` 字段指向本地检出目录。在 TestFixer 根目录配置 `.env` 后执行以下命令。每次评测使用新的输出目录。

```powershell
docker build --target pytest -t testfixer-pytest:1 -f benchmarks/Dockerfile benchmarks
docker build --target real -t testfixer-real:1 -f benchmarks/Dockerfile benchmarks
$env:OPENAI_MODEL='gpt-6-sol'
$env:TESTFIXER_TEST_BACKEND='docker'
$env:TESTFIXER_CONTEXT_PROFILE='compact'
$env:TESTFIXER_RAG_BACKEND='bm25'
testfixer benchmark --file benchmarks/tasks-expanded-v3.jsonl --output benchmarks/results/full-replay --repetitions 3 --jobs 8
```

五种模式使用不同的证据和工具。合成任务运行完整的 pytest 测试集，真实任务运行预定的目标行为检查和离线回归用例。Docker 在禁用网络的一次性工作区内，以非特权用户执行测试。模型请求和补丁编排由宿主机负责。

复跑 [Luigi 和 FastAPI 留出任务](../benchmarks/tasks-holdout-v3.jsonl)时，同样要克隆这两个仓库并更新清单路径。盲测向模型提供行为描述及仓库内的异常栈，参考标签用于事后评分。

```powershell
docker build --target generalization -t testfixer-generalization:1 -f benchmarks/Dockerfile benchmarks
testfixer benchmark --file benchmarks/tasks-holdout-v3.jsonl --output benchmarks/results/holdout-replay --blind --mode L2-RAG --mode L2-RAG-adaptive --repetitions 3 --jobs 8
```

每次运行记录状态、模型和工具调用次数、接口返回的 Token 用量及验证范围。实验文件记录任务清单与执行代码的哈希，以及测试镜像 ID。评测过程中持续写入逐次结果和汇总文件。复跑会产生新的模型响应，分数可能波动。

## 工作台

在项目根目录运行 `testfixer web --host 127.0.0.1 --port 8000` 启动 API。在另一个终端启动前端。

```powershell
cd frontend
npm ci
npm run dev
```

打开 Vite 输出的地址。工作台提供运行历史、SSE 事件、检索证据、Monaco 补丁对比，以及基线和当前失败集合。启动 API 前将 `TESTFIXER_BENCHMARK_ROOT` 指向实验目录，即可在工作台查看该轮评测汇总。

## 开发验证

第二条命令只运行离线修复演示。另有 `python scripts/check_demo_tasks.py`，它会校验原始清单中的真实任务，运行前需要准备对应上游仓库和依赖。

```powershell
python -m pytest -q
python -m pytest -q tests/test_runtime_wiring.py -k factory_runs_real_tools_and_verifies_whole_suite
npm --prefix frontend run build
```
