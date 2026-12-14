#!/usr/bin/env python3
"""Thin compatibility wrapper for `spof-bench-dm` (`forkbench.decision_model:cli_main`).

Delegates directly to the packaged `forkbench.decision_model:cli_main` entrypoint
so `spof-bench-dm` and `scripts/run_decision_model.py` share identical pack-alias
resolution, defaults, and preflight checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from forkbench.decision_model import cli_main as main

__all__ = ["main"]

if __name__ == "__main__":
    main()
