"""Deprecated compatibility shim for `spof_bench.benchmark_pack`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.benchmark_pack as _impl

warnings.warn(
    "`forkbench.benchmark_pack` is deprecated; import from `spof_bench.benchmark_pack` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
