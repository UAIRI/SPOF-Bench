"""Deprecated compatibility shim for `spof_bench.engine`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.engine as _impl

warnings.warn(
    "`forkbench.engine` is deprecated; import from `spof_bench.engine` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
