"""Deprecated compatibility shim for `spof_bench.harness`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.harness as _impl

warnings.warn(
    "`forkbench.harness` is deprecated; import from `spof_bench.harness` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
