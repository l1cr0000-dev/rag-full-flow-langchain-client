from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.services.pipeline import ServiceContainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Index local documents into Weaviate.")
    parser.add_argument("paths", nargs="+", help="Document files or directories.")
    args = parser.parse_args()

    settings = get_settings()
    services = ServiceContainer(settings)
    files = _expand_paths([Path(path) for path in args.paths])
    try:
        result = services.indexer.index_paths(files)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        services.vector_store.close()


def _expand_paths(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(item for item in path.iterdir() if item.is_file()))
        else:
            files.append(path)
    return files


if __name__ == "__main__":
    main()
