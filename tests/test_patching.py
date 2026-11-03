from __future__ import annotations

import subprocess

from testfixer.tools.patching import apply_patch, revert_agent_patch, validate_patch


def init_repo(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "sample.py").write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture"], cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


PATCH = """diff --git a/src/sample.py b/src/sample.py
--- a/src/sample.py
+++ b/src/sample.py
@@ -1 +1 @@
-value = 1
+value = 2
"""


def test_validate_patch_limits_and_paths(tmp_path):
    repo = init_repo(tmp_path)
    assert validate_patch(repo, PATCH)["status"] == "success"
    bad = PATCH.replace("src/sample.py", "../outside.py")
    assert validate_patch(repo, bad)["status"] == "error"


def test_apply_and_revert_preserves_recorded_user_change(tmp_path):
    repo = init_repo(tmp_path)
    result = apply_patch(repo, PATCH)
    assert result["status"] == "success"
    assert (repo / "src" / "sample.py").read_text() == "value = 2\n"
    reverted = revert_agent_patch(repo, result["data"]["run_id"])
    assert reverted["status"] == "success"
    assert (repo / "src" / "sample.py").read_text() == "value = 1\n"


def test_revert_refuses_post_apply_user_edit(tmp_path):
    repo = init_repo(tmp_path)
    result = apply_patch(repo, PATCH)
    (repo / "src" / "sample.py").write_text("value = 3\n", encoding="utf-8")
    reverted = revert_agent_patch(repo, result["data"]["run_id"])
    assert reverted["error"]["code"] == "REVERT_CONFLICT"


def test_patch_limits_and_crlf(tmp_path):
    repo = init_repo(tmp_path)
    (repo / "src" / "sample.py").write_bytes(b"value = 1\r\n")
    crlf_result = apply_patch(repo, PATCH)
    assert crlf_result["status"] == "success"
    assert (repo / "src" / "sample.py").read_bytes() == b"value = 2\r\n"
    large = "diff --git a/src/sample.py b/src/sample.py\n--- a/src/sample.py\n+++ b/src/sample.py\n@@ -1,1 +1,101 @@\n-value = 1\n" + "".join(f"+value = {i}\n" for i in range(101))
    assert validate_patch(repo, large)["error"]["code"] == "LIMIT_EXCEEDED"


def test_drifted_hunk_is_rejected_without_modification(tmp_path):
    repo = init_repo(tmp_path)
    (repo / "src" / "sample.py").write_text("value = 9\n", encoding="utf-8")
    result = apply_patch(repo, PATCH)
    assert result["status"] == "error"
    assert (repo / "src" / "sample.py").read_text() == "value = 9\n"


def test_lf_patch_applies_without_windows_newline_conversion(tmp_path):
    repo = init_repo(tmp_path)
    (repo / "src" / "sample.py").write_bytes(b"value = 1\n")
    result = apply_patch(repo, PATCH)
    assert result["status"] == "success"
    assert (repo / "src" / "sample.py").read_bytes().replace(b"\r\n", b"\n") == b"value = 2\n"
