from __future__ import annotations

from testfixer.rag import DeterministicRetriever, build_chunks


def test_ast_chunks_are_stable_and_queryable(tmp_path):
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "example.py").write_text("def add_numbers(left, right):\n    return left + right\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    chunks_a, manifest_a = build_chunks(tmp_path, commit_sha="abc")
    chunks_b, manifest_b = build_chunks(tmp_path, commit_sha="abc")
    assert [chunk.content_hash for chunk in chunks_a] == [chunk.content_hash for chunk in chunks_b]
    assert manifest_a == manifest_b
    result = DeterministicRetriever(chunks_a, manifest_a).query("add_numbers", repo_id=manifest_a["repo_id"], commit_sha="abc")
    assert result["data"]["results"][0]["chunk"]["path"] == "src/example.py"


def test_wrong_commit_does_not_recall_chunks(tmp_path):
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "module.py").write_text("def target():\n    return 1\n", encoding="utf-8")
    chunks, manifest = build_chunks(tmp_path, commit_sha="commit-a")
    result = DeterministicRetriever(chunks, manifest).query("target", repo_id=manifest["repo_id"], commit_sha="commit-b")
    assert result["data"]["results"] == []
