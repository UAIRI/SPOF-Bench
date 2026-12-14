"""Deprecated compatibility shim for `spof_bench.prng`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.prng as _impl

warnings.warn(
    "`forkbench.prng` is deprecated; import from `spof_bench.prng` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
