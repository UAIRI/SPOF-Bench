"""SPOF-Bench tasks for Inspect AI.

SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across
LLM Agents and Decision Models
https://arxiv.org/abs/2612.46406v1

Each sample runs an 8-round vendor-underwriting and portfolio-management episode
from a frozen benchmark pack. In each round, the model inspects vendor
dependency disclosures under a fixed probing budget using four JSON tools
(`probe_document`, `query_ledger`, `update_notebook`, `submit_actions`) and
decides whether to accept, reject, hedge, mitigate, or exit exposures. Episodes
are scored by deterministic run-off valuation (`delta_v`) and pooled behavioral
metrics, and transcripts can be verified offline with `spof-bench-verify`.

Examples:
    inspect eval src/spof_bench/_registry.py@spofbench_core_v07 --model openai/your-model
    inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
    inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model
"""

from __future__ import annotations

from inspect_ai import Task, task

import spof_bench.inspect_adapter as _adapter
from spof_bench.inspect_adapter import (
    DEFAULT_CLEAN4T0_PACK,
    DEFAULT_CORE_PACK,
    DEFAULT_CORE_STRESS_PACK,
    DEFAULT_MINI_PACK,
    forkbench_task,
)

__all__ = [
    "forkbench_task",
    "spofbench_core_v07",
    "spofbench_core_stress_v07",
    "spofbench_core_clean4t0_v07",
    "spofbench_mini_v07",
]


@task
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
    """SPOF-Bench Core v0.7 Base split (64 paired 1-hop and 2-hop games).

    Args:
        pack_path: Path or alias of the frozen benchmark pack.
        groups: Comma-separated item group filter (default: `"base"`, 64 games).
        eval_framing_mode: System prompt framing (`"natural"` or `"explicit_eval"`).
        full_context_ablation: If True, disable per-period document expiry.
        max_items: Optional cap on the number of evaluated samples.
        runoff_samples: Monte Carlo sample count for run-off valuation.
        save_transcripts: Whether to keep per-period transcripts in sample metadata
            for offline replay verification.
        max_tool_rounds: Maximum tool-calling turns allowed within a single period.
    """
    resolved_groups = _adapter.resolve_default_task_groups(pack_path, groups)
    return Task(
        dataset=_adapter._build_dataset(
            pack_path, groups=resolved_groups, max_items=max_items
        ),
        solver=_adapter.forkbench_solver(
            runoff_samples=runoff_samples,
            max_tool_rounds=max_tool_rounds,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            save_transcripts=save_transcripts,
        ),
        scorer=_adapter.forkbench_choice_a_scorer(),
    )


@task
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
    """SPOF-Bench Core Stress v0.7.2 companion pack (168 perturbation and KPI items)."""
    resolved_groups = _adapter.resolve_default_task_groups(pack_path, groups)
    return Task(
        dataset=_adapter._build_dataset(
            pack_path, groups=resolved_groups, max_items=max_items
        ),
        solver=_adapter.forkbench_solver(
            runoff_samples=runoff_samples,
            max_tool_rounds=max_tool_rounds,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            save_transcripts=save_transcripts,
        ),
        scorer=_adapter.forkbench_choice_a_scorer(),
    )


@task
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
    """Matched 32-game clean 4-reviewer control pack (`reviewer_clean4t0`)."""
    resolved_groups = _adapter.resolve_default_task_groups(pack_path, groups)
    return Task(
        dataset=_adapter._build_dataset(
            pack_path, groups=resolved_groups, max_items=max_items
        ),
        solver=_adapter.forkbench_solver(
            runoff_samples=runoff_samples,
            max_tool_rounds=max_tool_rounds,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            save_transcripts=save_transcripts,
        ),
        scorer=_adapter.forkbench_choice_a_scorer(),
    )


@task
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
    """12-game SPOF-Bench Mini smoke-test split."""
    resolved_groups = _adapter.resolve_default_task_groups(pack_path, groups)
    return Task(
        dataset=_adapter._build_dataset(
            pack_path, groups=resolved_groups, max_items=max_items
        ),
        solver=_adapter.forkbench_solver(
            runoff_samples=runoff_samples,
            max_tool_rounds=max_tool_rounds,
            eval_framing_mode=eval_framing_mode,
            full_context_ablation=full_context_ablation,
            save_transcripts=save_transcripts,
        ),
        scorer=_adapter.forkbench_choice_a_scorer(),
    )
