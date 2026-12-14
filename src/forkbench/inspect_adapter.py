"""Deprecated compatibility shim and legacy Inspect AI entry point for `spof_bench.inspect_adapter`."""

from __future__ import annotations

import sys
import warnings
from typing import Any

import spof_bench.inspect_adapter as _impl

warnings.warn(
    "`forkbench.inspect_adapter` is deprecated; import from `spof_bench.inspect_adapter` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)

if _impl.HAS_INSPECT_AI:  # pragma: no cover - requires optional inspect-ai package
    from inspect_ai import Task
    from inspect_ai import task as _inspect_task

    DEFAULT_CORE_PACK = _impl.DEFAULT_CORE_PACK
    DEFAULT_MINI_PACK = _impl.DEFAULT_MINI_PACK
    HAS_INSPECT_AI = True

    @_inspect_task
    def forkbench_task(
        pack_path: str = DEFAULT_CORE_PACK,
        groups: str | None = "base",
        max_items: int | None = None,
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        runoff_samples: int = 1500,
        save_transcripts: bool = True,
        max_tool_rounds: int = 12,
    ) -> Task:
        """Deprecated legacy Inspect AI task alias (delegates to `spof_bench.inspect_adapter.forkbench_task`)."""
        return _impl.forkbench_task(
            pack_path=pack_path,
            groups=groups,
            max_items=max_items,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            runoff_samples=runoff_samples,
            save_transcripts=save_transcripts,
            max_tool_rounds=max_tool_rounds,
        )

    @_inspect_task
    def forkbench_base64(
        pack_path: str = DEFAULT_CORE_PACK,
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
    ) -> Task:
        """Deprecated alias for `spof_bench/spofbench_core_v07`."""
        return _impl.forkbench_base64(
            pack_path=pack_path,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
        )

    @_inspect_task
    def forkbench_nonkpi128(
        pack_path: str = DEFAULT_CORE_PACK,
        eval_framing_mode: str = "natural",
    ) -> Task:
        """Deprecated alias for the 128-item Core Non-KPI track."""
        return _impl.forkbench_nonkpi128(
            pack_path=pack_path,
            eval_framing_mode=eval_framing_mode,
        )

    @_inspect_task
    def forkbench_core200(
        pack_path: str = DEFAULT_CORE_PACK,
        eval_framing_mode: str = "natural",
    ) -> Task:
        """Deprecated alias for the complete 200-item 6-axis SPOF-Bench Core v0.7 track."""
        return _impl.forkbench_core200(
            pack_path=pack_path,
            eval_framing_mode=eval_framing_mode,
        )

    @_inspect_task
    def forkbench_mini(
        pack_path: str = DEFAULT_MINI_PACK,
        groups: str | None = None,
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
    ) -> Task:
        """Deprecated alias for the 42-item 6-axis SPOF-Bench Mini v0.7 track."""
        return _impl.forkbench_mini(
            pack_path=pack_path,
            groups=groups,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
        )

    @_inspect_task
    def spofbench_core_v07(
        pack_path: str = DEFAULT_CORE_PACK,
        groups: str | None = "base",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        max_items: int | None = None,
        runoff_samples: int = 1500,
        save_transcripts: bool = True,
        max_tool_rounds: int = 12,
    ) -> Task:
        """Deprecated alias for `spof_bench/spofbench_core_v07`."""
        return _impl.spofbench_core_v07(
            pack_path=pack_path,
            groups=groups,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            max_items=max_items,
            runoff_samples=runoff_samples,
            save_transcripts=save_transcripts,
            max_tool_rounds=max_tool_rounds,
        )

    @_inspect_task
    def spofbench_mini_v07(
        pack_path: str = DEFAULT_MINI_PACK,
        groups: str | None = "base",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        max_items: int | None = None,
        runoff_samples: int = 1500,
        save_transcripts: bool = True,
        max_tool_rounds: int = 12,
    ) -> Task:
        """Deprecated alias for `spof_bench/spofbench_mini_v07`."""
        return _impl.spofbench_mini_v07(
            pack_path=pack_path,
            groups=groups,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            max_items=max_items,
            runoff_samples=runoff_samples,
            save_transcripts=save_transcripts,
            max_tool_rounds=max_tool_rounds,
        )

    def __getattr__(name: str) -> Any:
        return getattr(_impl, name)

    def __dir__() -> list[str]:
        return sorted(set(globals()) | set(dir(_impl)))
else:
    sys.modules[__name__] = _impl
