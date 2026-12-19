"""为命令行、Web 和评测装配相同的仓库快照和只读工具。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from testfixer.context import ContextPolicy
from testfixer.llm import OpenAICompatibleClient
from testfixer.rag import DeterministicRetriever, MilvusRetriever
from testfixer.ranking import BACKENDS, RankedRetriever
from testfixer.tools.repo import get_repo_status, read_file, search_code

from .diagnostic import DiagnosticAgent
from .state import RAG_MODES, RunMode


def create_diagnostic_agent(client: OpenAICompatibleClient, root: Path, mode: RunMode) -> DiagnosticAgent:
    root = root.resolve()
    allowed = {"get_repo_status", "search_code", "read_file"}
    retriever = None
    repo_id = commit_sha = None
    if mode in RAG_MODES:
        snapshot = DeterministicRetriever.build(root)
        repo_id = snapshot.manifest["repo_id"]
        commit_sha = snapshot.manifest["commit_sha"]
        uri = os.getenv("TESTFIXER_MILVUS_URI")
        model = os.getenv("TESTFIXER_EMBEDDING_MODEL")
        backend = os.getenv("TESTFIXER_RAG_BACKEND", "milvus" if uri and model else "deterministic")
        if backend in BACKENDS:
            retriever = RankedRetriever(snapshot, backend, model)
        elif backend == "milvus" and uri and model:
            retriever = MilvusRetriever(uri=uri, embedding_model=model)
        elif backend == "deterministic":
            retriever = snapshot
        else:
            raise ValueError(f"Invalid or unconfigured retrieval backend: {backend}")
        if mode == "L2-RAG":
            allowed.add("retrieve_code")

    def execute(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "search_code":
            return search_code(root, arguments["query"], file_pattern="*.py", max_results=8)
        if name == "read_file":
            return read_file(
                root,
                arguments["path"],
                start_line=arguments.get("start_line", 1),
                end_line=arguments.get("end_line"),
            )
        if name == "get_repo_status":
            return get_repo_status(root)
        if name == "retrieve_code" and retriever and repo_id and commit_sha:
            return retriever.query(arguments["query"], repo_id=repo_id, commit_sha=commit_sha, top_k=8)
        return {"status": "error", "error": {"code": "UNKNOWN_TOOL", "message": name}}

    return DiagnosticAgent(
        client,
        repo_path=root,
        retriever=retriever,
        repo_id=repo_id,
        commit_sha=commit_sha,
        tool_executor=execute,
        allowed_tools=allowed,
        context_policy=ContextPolicy.from_env(),
    )
