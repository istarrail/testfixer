"""Phase 1 dependency and configuration smoke check; never prints secret values."""

from __future__ import annotations

import importlib
import os
import sys
import shutil
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def main() -> int:
    required = ("pydantic", "dotenv", "typer", "pytest", "openai")
    missing = []
    for name in required:
        try:
            module = importlib.import_module(name)
            print(f"OK {name} {getattr(module, '__version__', 'installed')}")
        except Exception as exc:  # pragma: no cover - diagnostic path
            missing.append(f"{name}: {exc}")
    if sys.version_info < (3, 11):
        missing.append(f"Python >=3.11 required, found {sys.version.split()[0]}")
    for executable in ("node", "npm"):
        path = shutil.which(executable)
        if path:
            print(f"OK {executable} {path}")
        else:
            missing.append(f"{executable} is not available on PATH")
    for key in ("OPENAI_API_KEY", "OPENAI_MODEL"):
        print(f"CONFIG {key}={'set' if os.getenv(key) else 'missing'}")
    if missing:
        print("\n".join(missing), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
