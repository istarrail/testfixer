"""Run fixed test entry points in a disposable, network-isolated container."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

PYTEST_IMAGE = "testfixer-pytest:1"
REAL_IMAGE = "testfixer-real:1"
HOLDOUT_IMAGE = "testfixer-holdout:1"
GENERALIZATION_IMAGE = "testfixer-generalization:1"


def run_container(root: Path, image: str, arguments: list[str], timeout: int, *, junit: Path | None = None):
    """Mount only a throwaway source copy and return subprocess-compatible output."""
    name = f"testfixer-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix="docker-test-", dir=root.parent) as directory:
        workspace = Path(directory)
        source = workspace / "repo"
        shutil.copytree(root, source, symlinks=True, ignore=shutil.ignore_patterns(
            ".git", ".env", ".env.*", ".venv", ".pytest_cache", ".testfixer-runs", "__pycache__",
        ))
        command = [
            "docker", "run", "--rm", "--pull=never", "--name", name,
            "--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user=65534:65534", "--read-only", "--pids-limit=128", "--memory=768m",
            "--cpus=1", "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m,mode=1777",
            "--mount", f"type=bind,source={source},target=/input,readonly",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTHONIOENCODING=utf-8",
            "--env", "PYTHONNOUSERSITE=1", "--env", "HOME=/tmp",
            "--env", "PYTHONPATH=/tmp/repo", "--workdir", "/tmp",
        ]
        report = workspace / "report"
        if junit is not None:
            report.mkdir(mode=0o777)
            command.extend(["--mount", f"type=bind,source={report},target=/report"])
        command.extend([image, "sh", "-ec", 'cp -R /input /tmp/repo; cd /tmp/repo; exec "$@"', "testfixer", *arguments])
        try:
            completed = subprocess.run(command, timeout=timeout, encoding="utf-8", errors="replace", capture_output=True)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], timeout=15, capture_output=True, check=False)
            raise
        if junit is not None:
            result = report / "junit.xml"
            if result.is_file() and not result.is_symlink():
                shutil.copyfile(result, junit)
    completed.stdout = completed.stdout.replace("/tmp/repo/", "")
    completed.stderr = completed.stderr.replace("/tmp/repo/", "")
    return completed
