"""Deprecated compatibility shim for `spof_bench.runner`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.runner as _impl

warnings.warn(
    "`forkbench.runner` is deprecated; import from `spof_bench.runner` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
