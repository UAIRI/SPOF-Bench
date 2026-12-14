"""Public `spof_bench` namespace alias for SPOF-Bench v0.7.0 (re-exports `forkbench`)."""

from forkbench import __version__
from forkbench.benchmark_pack import BenchmarkPack, resolve_pack_path
from forkbench.verify_replay import verify_eval

__all__ = ["__version__", "BenchmarkPack", "resolve_pack_path", "verify_eval"]
