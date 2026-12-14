#!/usr/bin/env python3
"""Thin compatibility wrapper for `spof-bench` (`forkbench.cli:main`).

Delegates directly to the packaged `forkbench.cli` CLI entrypoint so installed
commands (`spof-bench`, `forkbench-eval`) and `scripts/eval_model.py` share
identical flags, defaults, and preflight checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from forkbench.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
