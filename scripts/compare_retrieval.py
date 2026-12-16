"""Replay the first fixed query of each RAG task against the frozen commit."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from testfixer.benchmark import load_tasks, retrieval_metrics_report
from testfixer.context import estimate_tokens
from testfixer.rag import DeterministicRetriever, SentenceTransformerEmbedding
from testfixer.ranking import RankedRetriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/tasks.jsonl"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from torch import set_num_threads
    set_num_threads(4)
    tasks = load_tasks(args.manifest)
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    queries = {}
    for row in baseline:
        if row["mode"] == "L1-RAG" and row.get("retrieval_trace"):
            queries.setdefault(row["task_id"], row["retrieval_trace"][0]["query"])
    if any(not queries.get(task.task_id) for task in tasks):
        raise ValueError("Missing fixed query for a manifest task")
    embedding = SentenceTransformerEmbedding(str(args.model.resolve()), 384)
    if not embedding.available:
        raise ValueError(embedding.error)
    rows = []
    builds = []
    indexes = {}
    # Warm up the same local model used by both dense methods.
    embedding.encode(["code search"])
    for task in tasks:
        key = (task.repo, task.baseline_commit)
        if key not in indexes:
            started = perf_counter()
            snapshot = DeterministicRetriever.build(task.repo, task.baseline_commit)
            if not snapshot.chunks:
                raise ValueError(f"No chunks for {key}")
            indexes[key] = {"deterministic": snapshot}
            builds.append({"commit": key[1], "backend": "deterministic", "seconds": perf_counter() - started})
            for backend in ("bm25", "rrf"):
                started = perf_counter()
                indexes[key][backend] = RankedRetriever(snapshot, backend, embedding=embedding)
                builds.append({"commit": key[1], "backend": backend, "seconds": perf_counter() - started})
            print(f"Indexed {task.baseline_commit}: {len(snapshot.chunks)} chunks", flush=True)
        scope = {k: indexes[key]["deterministic"].manifest[k] for k in ("repo_id", "commit_sha")}
        for name in ("deterministic", "bm25", "vector", "rrf"):
            # The vector and RRF rankings share exactly the same dense matrix.
            index = indexes[key]["rrf"] if name == "vector" else indexes[key][name]
            query = queries[task.task_id]
            started = perf_counter()
            if name == "vector":
                hits = [{"chunk": {"path": index.chunks[i].path, "symbol": index.chunks[i].symbol,
                                   "text": index.chunks[i].text}}
                        for i, _ in index._dense(query, 10)]
            else:
                hits = index.query(query, **scope, top_k=10)["data"]["results"]
            elapsed = perf_counter() - started
            metrics = retrieval_metrics_report(hits, {"files": task.metadata["expected_files"]})
            rows.append({"task_id": task.task_id, "source": task.source, "backend": name,
                         "query": query, "commit": task.baseline_commit,
                         "files": [hit["chunk"]["path"] for hit in hits],
                         "query_ms": elapsed * 1000,
                         "snippet_tokens_estimate": estimate_tokens([hit["chunk"]["text"] for hit in hits]) if hits else 0,
                         **{k: metrics[k] for k in ("recall_at_5", "recall_at_10", "mrr")}})
    summary = {}
    for name in ("deterministic", "bm25", "vector", "rrf"):
        summary[name] = {}
        for source in ("all", "real", "synthetic"):
            group = [r for r in rows if r["backend"] == name and (source == "all" or r["source"] == source)]
            if group:
                summary[name][source] = {k: mean(r[k] for r in group) for k in
                                         ("recall_at_5", "recall_at_10", "mrr", "query_ms", "snippet_tokens_estimate")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "model_files_sha256": {p.relative_to(args.model).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(args.model.rglob("*")) if p.is_file()},
        "builds": builds, "summary": summary, "results": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
