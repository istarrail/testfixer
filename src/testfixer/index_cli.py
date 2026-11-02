"""Offline source-index CLI for Stage 4.5."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from testfixer.rag import COLLECTION_NAME, DeterministicRetriever, IndexConfig
from testfixer.policy import validate_repo_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="testfixer-index")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--repo", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--commit")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--index", required=True)
    delete = sub.add_parser("delete")
    delete.add_argument("--index", required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        root = validate_repo_path(args.repo)
        retriever = DeterministicRetriever.build(root, args.commit, IndexConfig())
        retriever.save(args.output)
        print(json.dumps(retriever.manifest, ensure_ascii=False, indent=2))
        return 0
    if args.command == "inspect":
        manifest = json.loads((Path(args.index) / "manifest.json").read_text(encoding="utf-8"))
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    if args.command == "delete":
        target = Path(args.index).resolve()
        if target.name in {"", ".", ".."}:
            parser.error("refusing to delete an unspecified index")
        shutil.rmtree(target)
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
