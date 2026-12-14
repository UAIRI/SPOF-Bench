"""Deprecated compatibility shim for `spof_bench.text_baselines`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.text_baselines as _impl

warnings.warn(
    "`forkbench.text_baselines` is deprecated; import from `spof_bench.text_baselines` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
