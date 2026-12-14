"""Deprecated compatibility shim for `spof_bench.renderer`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.renderer as _impl

warnings.warn(
    "`forkbench.renderer` is deprecated; import from `spof_bench.renderer` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
