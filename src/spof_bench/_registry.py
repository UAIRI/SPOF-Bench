"""UK AISI Inspect AI task registry under the `spof_bench` namespace.

Allows researchers to run either:
    inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model
    inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
or the equivalent `forkbench/spofbench_*` task paths.
"""

from forkbench.inspect_adapter import (
    DEFAULT_CORE_PACK,
    DEFAULT_MINI_PACK,
    HAS_INSPECT_AI,
    forkbench_task,
)

if HAS_INSPECT_AI:  # pragma: no cover - requires optional inspect-ai package
    from inspect_ai import Task, task as _inspect_task

    @_inspect_task
    def spofbench_core_v07(
        pack_path: str = DEFAULT_CORE_PACK,
        groups: str = "base",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        save_transcripts: bool = True,
    ) -> Task:
        """Primary SPOF-Bench v0.7.0 leaderboard track (64 paired Base games)."""
        return forkbench_task(
            pack_path=pack_path,
            groups=groups,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            save_transcripts=save_transcripts,
        )

    @_inspect_task
    def spofbench_mini_v07(
        pack_path: str = DEFAULT_MINI_PACK,
        groups: str = "base",
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        save_transcripts: bool = True,
    ) -> Task:
        """Fast 12-game SPOF-Bench v0.7.0 smoke test track."""
        return forkbench_task(
            pack_path=pack_path,
            groups=groups,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            save_transcripts=save_transcripts,
        )
