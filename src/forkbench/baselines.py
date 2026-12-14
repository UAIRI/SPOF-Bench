"""Deprecated compatibility shim for `spof_bench.baselines`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.baselines as _impl

warnings.warn(
    "`forkbench.baselines` is deprecated; import from `spof_bench.baselines` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
