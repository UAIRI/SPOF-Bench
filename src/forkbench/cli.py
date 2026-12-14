"""Deprecated compatibility shim for `spof_bench.cli`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.cli as _impl

warnings.warn(
    "`forkbench.cli` is deprecated; import from `spof_bench.cli` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
