"""Deprecated compatibility shim for `spof_bench.http_security`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.http_security as _impl

warnings.warn(
    "`forkbench.http_security` is deprecated; import from `spof_bench.http_security` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _impl
