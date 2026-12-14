#!/usr/bin/env python3
"""Deterministic offline replay verifier wrapper for SPOF-Bench v0.7.0 submissions.

Delegates directly to the packaged `forkbench.verify_replay` CLI (`spof-bench-verify`).
"""

from forkbench.verify_replay import bundle_main, extract_actions, extract_probe_calls, load_eval_payload, main, verify_eval

__all__ = ["extract_actions", "extract_probe_calls", "load_eval_payload", "verify_eval", "main", "bundle_main"]

if __name__ == "__main__":
    main()
