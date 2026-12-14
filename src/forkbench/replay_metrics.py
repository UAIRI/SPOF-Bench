"""Deprecated compatibility shim for `spof_bench.replay_metrics`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.replay_metrics as _impl

warnings.warn(
    "`forkbench.replay_metrics` is deprecated; import from `spof_bench.replay_metrics` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
