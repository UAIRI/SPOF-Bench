#!/usr/bin/env python3
"""One-command CLI wrapper to evaluate an LLM on a frozen SPOF-Bench v0.7.0 pack.

Delegates directly to the packaged `forkbench.cli` entry point (`spof-bench` / `forkbench-eval`).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from forkbench.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
