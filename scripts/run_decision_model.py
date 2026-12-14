#!/usr/bin/env python3
"""SPOF-Bench v0.7.0 — Decision Model CLI wrapper.

Delegates directly to the packaged `forkbench.decision_model` entry point (`spof-bench-dm`).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from forkbench.decision_model import cli_main as main

__all__ = ["main"]

if __name__ == "__main__":
    main()
