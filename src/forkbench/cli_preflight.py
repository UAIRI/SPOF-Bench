"""Deprecated compatibility shim for `spof_bench.cli_preflight`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.cli_preflight as _impl

warnings.warn(
    "`forkbench.cli_preflight` is deprecated; import from `spof_bench.cli_preflight` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
