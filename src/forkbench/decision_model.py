"""Deprecated compatibility shim for `spof_bench.decision_model`."""

from __future__ import annotations

import sys
import warnings

import spof_bench.decision_model as _impl

warnings.warn(
    "`forkbench.decision_model` is deprecated; import from `spof_bench.decision_model` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    _impl.cli_main()
else:
    sys.modules[__name__] = _impl
