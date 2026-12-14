"""Deprecated compatibility shim for `spof_bench.privacy`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.privacy as _impl

warnings.warn(
    "`forkbench.privacy` is deprecated; import from `spof_bench.privacy` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
