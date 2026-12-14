#!/usr/bin/env python3
"""Deterministic offline replay verifier wrapper for SPOF-Bench v0.7.0 submissions.

Delegates directly to the packaged `forkbench.verify_replay` CLI (`spof-bench-verify`).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forkbench.verify_replay import extract_actions, load_eval_payload, main, verify_eval

__all__ = ["extract_actions", "load_eval_payload", "verify_eval", "main"]

if __name__ == "__main__":
    main()
