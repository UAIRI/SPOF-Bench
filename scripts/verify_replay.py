#!/usr/bin/env python3
"""Deterministic offline replay verifier wrapper for SPOF-Bench v0.7.0 submissions.

Delegates directly to the packaged `spof_bench.verify_replay` CLI (`spof-bench-verify`).
"""

from spof_bench.verify_replay import (
    extract_actions,
    load_eval_payload,
    main,
    verify_eval,
)

__all__ = ["extract_actions", "load_eval_payload", "verify_eval", "main"]

if __name__ == "__main__":
    main()
