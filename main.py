"""CLI wrapper to run the FL pipeline without module invocation."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_package_path() -> None:
    # Allow running via: python3 tools/fl_pipeline/main.py --config ...
    repo_root = Path(__file__).resolve().parents[2]
    pipeline_root = repo_root / "tools" / "fl_pipeline"
    sys.path.insert(0, str(pipeline_root))


def main() -> int:
    _ensure_package_path()
    from pipeline.main import main as pipeline_main

    return pipeline_main()


if __name__ == "__main__":
    raise SystemExit(main())
