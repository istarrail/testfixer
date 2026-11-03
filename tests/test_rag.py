from __future__ import annotations

from testfixer.rag import DeterministicRetriever, build_chunks


def test_ast_chunks_are_stable_and_queryable(tmp_path):
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "example.py").write_text("def add_numbers(left, right):\n    return left + right\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "base"], cwd=tmp_path, check=True, capture_output=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True, capture_output=True, check=True).stdout.strip()
    chunks_a, manifest_a = build_chunks(tmp_path, commit_sha=commit)
    chunks_b, manifest_b = build_chunks(tmp_path, commit_sha=commit)
    assert [chunk.content_hash for chunk in chunks_a] == [chunk.content_hash for chunk in chunks_b]
    assert manifest_a == manifest_b
    result = DeterministicRetriever(chunks_a, manifest_a).query("add_numbers", repo_id=manifest_a["repo_id"], commit_sha=commit)
    assert result["data"]["results"][0]["chunk"]["path"] == "src/example.py"


def test_wrong_commit_does_not_recall_chunks(tmp_path):
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "module.py").write_text("def target():\n    return 1\n", encoding="utf-8")
    chunks, manifest = build_chunks(tmp_path, commit_sha="commit-a")
    result = DeterministicRetriever(chunks, manifest).query("target", repo_id=manifest["repo_id"], commit_sha="commit-b")
    assert result["data"]["results"] == []


def test_commit_snapshot_does_not_read_dirty_worktree(tmp_path):
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    source = tmp_path / "module.py"
    source.write_text("def original_symbol():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "base"], cwd=tmp_path, check=True, capture_output=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True, capture_output=True, check=True).stdout.strip()
    source.write_text("def dirty_symbol():\n    return 2\n", encoding="utf-8")
    chunks, _ = build_chunks(tmp_path, commit_sha=commit)
    assert any(chunk.symbol == "original_symbol" for chunk in chunks)
    assert not any(chunk.symbol == "dirty_symbol" for chunk in chunks)
