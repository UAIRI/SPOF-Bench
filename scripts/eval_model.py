#!/usr/bin/env python3
"""Thin compatibility wrapper for `spof-bench` (`spof_bench.cli:main`).

Delegates directly to the packaged `spof_bench.cli` CLI entrypoint so installed
commands (`spof-bench`, `forkbench-eval`) and `scripts/eval_model.py` share
identical flags, defaults, and preflight checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _load_main():
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)
    from spof_bench.cli import main as _main

    return _main


main = _load_main()

__all__ = ["main"]

if __name__ == "__main__":
    main()
