"""Deprecated compatibility shim for `spof_bench.verify_replay`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.verify_replay as _impl

warnings.warn(
    "`forkbench.verify_replay` is deprecated; import from `spof_bench.verify_replay` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
