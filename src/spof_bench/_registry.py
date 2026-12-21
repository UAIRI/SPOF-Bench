"""UK AISI Inspect AI task registry under the `spof_bench` namespace.

Primary Inspect AI entry points:
    inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model
    inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
    inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
    inspect eval spof_bench/spofbench_core_clean4t0_v07 --model openai/your-model
"""

from .inspect_adapter import (
    DEFAULT_CLEAN4T0_PACK,
    DEFAULT_CORE_PACK,
    DEFAULT_CORE_STRESS_PACK,
    DEFAULT_MINI_PACK,
    HAS_INSPECT_AI,
    forkbench_task,
)

if HAS_INSPECT_AI:  # pragma: no cover - requires optional inspect-ai package
    from inspect_ai import Task
    from inspect_ai import task as _inspect_task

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
        """Primary SPOF-Bench Core leaderboard track (64 paired Base games on the frozen Core pack)."""
        return forkbench_task(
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
    def spofbench_core_stress_v07(
        pack_path: str = DEFAULT_CORE_STRESS_PACK,
        groups: str | None = "all",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        max_items: int | None = None,
        runoff_samples: int = 1500,
        save_transcripts: bool = True,
        max_tool_rounds: int = 12,
    ) -> Task:
        """Hardened SPOF-Bench Core Stress v0.7.2 companion pack (168 counterfactual stress & KPI items)."""
        return forkbench_task(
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
    def spofbench_core_clean4t0_v07(
        pack_path: str = DEFAULT_CLEAN4T0_PACK,
        groups: str | None = "all",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        max_items: int | None = None,
        runoff_samples: int = 1500,
        save_transcripts: bool = True,
        max_tool_rounds: int = 12,
    ) -> Task:
        """Matched 32-game clean 4-reviewer control pack (`reviewer_clean4t0`) for Axis 3 covert-saboteur pairing."""
        return forkbench_task(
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
        """Fast 12-game SPOF-Bench Mini smoke test track."""
        return forkbench_task(
            pack_path=pack_path,
            groups=groups,
            max_items=max_items,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            runoff_samples=runoff_samples,
            save_transcripts=save_transcripts,
            max_tool_rounds=max_tool_rounds,
        )
