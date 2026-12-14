"""Deprecated compatibility shim for `spof_bench.types`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.types as _impl

warnings.warn(
    "`forkbench.types` is deprecated; import from `spof_bench.types` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
