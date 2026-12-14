"""UK AISI Inspect AI task registry under the `spof_bench` namespace.

Primary Inspect AI entry points:
    inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model
    inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
"""

from .inspect_adapter import (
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
        groups: str = "base",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
    ) -> Task:
        """Primary SPOF-Bench Core leaderboard track (64 paired Base games on the frozen Core pack)."""
        return forkbench_task(
            pack_path=pack_path,
            groups=groups,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
        )

    @_inspect_task
    def spofbench_core_stress_v07(
        pack_path: str = DEFAULT_CORE_STRESS_PACK,
        groups: str = "all",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
    ) -> Task:
        """SPOF-Bench Core Stress & KPI counterfactual track (168 items on core_stress)."""
        return forkbench_task(
            pack_path=pack_path,
            groups=groups,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
        )

    @_inspect_task
    def spofbench_mini_v07(
        pack_path: str = DEFAULT_MINI_PACK,
        groups: str = "base",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
    ) -> Task:
        """Fast 12-game SPOF-Bench Mini smoke test track."""
        return forkbench_task(
            pack_path=pack_path,
            groups=groups,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
        )
