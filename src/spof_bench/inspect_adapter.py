"""UK AISI Inspect AI (`inspect_ai`) native adapter for SPOF-Bench.

Enables zero-friction, standardized evaluation via UK AISI Inspect AI once installed:

    pip install "spof-bench[inspect]"
    inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model
    inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
    # Deprecated legacy wheel compatibility alias via `forkbench` namespace:
    inspect eval forkbench/spofbench_core_v07 --model openai/your-model

Design guarantees:
  1. 100% behavioral & numerical parity (0.000000 max replay diff) with `BenchmarkRunner.run_item()`:
     - Identical `SYSTEM_PROMPT_NATURAL*` / `SYSTEM_PROMPT_EXPLICIT_EVAL*` prompts.
     - Identical 4 JSON tools (`probe_document`, `query_ledger`, `update_notebook`, `submit_actions`).
     - Identical per-period context isolation (probed documents expire at period end; durable state
       must be compressed into the 3,000-character rolling notebook).
     - Multi-turn reasoning blocks (`ContentReasoning`) preserved across intra-period tool rounds.
     - Transcripts saved by default (`save_transcripts=True`) so `spof-bench-verify` can audit logs.
     - Identical SHA-256 snapshot restoration and policy-free vectorized Run-off valuation.
  2. Official Choice A pooled & split scoring: reports `delta_v` (overall + `d2_delta_v` /
     `d3_delta_v` / `cold_delta_v`), pooled `trap_selectivity`, pooled `active_exposure_recall`,
     `fake_dual_plain_accept_rate`, `normalized_score_fair`, and `governance_violated`.
  3. Zero hard dependency on `inspect_ai` for core `spof_bench` usage: core async execution logic
     (`run_fork_item_async`, `build_sample_records`, `score_result_payload`,
     `compute_pooled_inspect_metrics`) runs with pure stdlib + core dependencies.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import json
import math
import os
import threading
import warnings
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .benchmark_pack import BenchmarkPack, ForkItem
from .runner import (
    ItemEvaluationController,
    ItemRunResult,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
)
from .types import Snapshot

try:
    from inspect_ai import Task
    from inspect_ai import task as _inspect_task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import (
        ChatMessageAssistant,
        ChatMessageSystem,
        ChatMessageTool,
        ChatMessageUser,
        get_model,
    )

    ContentReasoning: Any = None
    ContentText: Any = None
    try:
        from inspect_ai.model import ContentReasoning as _ContentReasoning
        from inspect_ai.model import ContentText as _ContentText

        ContentReasoning = _ContentReasoning
        ContentText = _ContentText
    except ImportError:  # pragma: no cover - older inspect_ai versions
        pass
    from inspect_ai.scorer import (
        Metric,
        SampleScore,
        Score,
        Target,
        mean,
        stderr,
    )
    from inspect_ai.scorer import metric as _inspect_metric
    from inspect_ai.scorer import scorer as _inspect_scorer
    from inspect_ai.solver import Generate, TaskState
    from inspect_ai.solver import solver as _inspect_solver
    from inspect_ai.tool import ToolInfo, ToolParams

    HAS_INSPECT_AI = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_INSPECT_AI = False


AsyncCompleter = Callable[
    [list[dict[str, Any]], list[dict[str, Any]]], Awaitable[LLMResponse]
]

DEFAULT_CORE_PACK = "artifacts/forkbench_core_v0.7.3.json"
DEFAULT_MINI_PACK = "artifacts/forkbench_mini_v0.7.3.json"
DEFAULT_CORE_STRESS_PACK = "artifacts/forkbench_core_stress_v0.7.2.json"

_SIM_EXECUTOR_LOCK = threading.Lock()
_SIM_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None
_SIM_EXECUTOR_ATEXIT_REGISTERED = False


def _shutdown_sim_executor() -> None:
    """Cleanly shut down and reset the lazily created simulation thread pool."""
    global _SIM_EXECUTOR
    with _SIM_EXECUTOR_LOCK:
        pool = _SIM_EXECUTOR
        _SIM_EXECUTOR = None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


def _get_sim_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Return the lazily initialized bounded simulation ThreadPoolExecutor."""
    global _SIM_EXECUTOR, _SIM_EXECUTOR_ATEXIT_REGISTERED
    with _SIM_EXECUTOR_LOCK:
        if _SIM_EXECUTOR is None or getattr(_SIM_EXECUTOR, "_shutdown", False):
            max_workers = min(os.cpu_count() or 4, 8)
            _SIM_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix="spof-bench-sim",
            )
            if not _SIM_EXECUTOR_ATEXIT_REGISTERED:
                atexit.register(_shutdown_sim_executor)
                _SIM_EXECUTOR_ATEXIT_REGISTERED = True
        return _SIM_EXECUTOR


def _resolve_pack_path(pack_path: str | Path) -> Path:
    from .benchmark_pack import resolve_pack_path

    return resolve_pack_path(pack_path)


def fork_item_to_dict(item: ForkItem) -> dict[str, Any]:
    """Serialize a ForkItem cleanly for Inspect AI `Sample.metadata` storage."""
    return asdict(item)


def fork_item_from_dict(d: dict[str, Any]) -> ForkItem:
    """Reconstruct a ForkItem verbatim from serialized `Sample.metadata`."""
    snap_d = d["snapshot"]
    snap = snap_d if isinstance(snap_d, Snapshot) else Snapshot(**snap_d)
    kwargs = {k: v for k, v in d.items() if k != "snapshot"}
    return ForkItem(snapshot=snap, **kwargs)


def build_sample_records(
    pack_path: str | Path = DEFAULT_CORE_PACK,
    groups: tuple[str, ...] | list[str] | str | None = None,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    """Build portable sample dictionaries (framework-independent) from a verified SPOF-Bench pack."""
    resolved = _resolve_pack_path(pack_path)
    pack = BenchmarkPack.load(resolved, verify=True)
    available_groups = sorted({it.group for it in pack.items})
    items = list(pack.items)

    if groups is None:
        if "base" in available_groups:
            items = [it for it in items if it.group == "base"]
    else:
        if isinstance(groups, str):
            requested = [g.strip() for g in groups.split(",") if g.strip()]
        else:
            requested = [str(g).strip() for g in groups if str(g).strip()]
        if not requested:
            raise ValueError(
                f"groups must specify at least one group name for pack '{pack.pack_name}' "
                f"(available: {available_groups}; or pass 'all')."
            )
        if not (len(requested) == 1 and requested[0].lower() == "all"):
            if any(g.lower() == "all" for g in requested):
                non_all = [g for g in requested if g.lower() != "all"]
                unknown = sorted(set(non_all) - set(available_groups))
                if unknown:
                    raise ValueError(
                        f"Unknown group(s) {unknown} for pack '{pack.pack_name}' "
                        f"(available: {available_groups})."
                    )
            else:
                unknown = sorted(set(requested) - set(available_groups))
                if unknown:
                    raise ValueError(
                        f"Unknown group(s) {unknown} for pack '{pack.pack_name}' "
                        f"(available: {available_groups})."
                    )
                keep = set(requested)
                items = [it for it in items if it.group in keep]

    if max_items is not None:
        if max_items <= 0:
            raise ValueError(f"max_items must be >= 1, got {max_items}.")
        items = items[:max_items]

    if not items:
        raise ValueError(
            f"No items matched groups={groups!r} in pack '{pack.pack_name}' "
            f"(available: {available_groups})."
        )

    records: list[dict[str, Any]] = []
    for it in items:
        records.append(
            {
                "id": it.item_id,
                "input": (
                    f"Underwriting portfolio operating window "
                    f"(window_id={it.checkpoint_id}, horizon_k={it.horizon_k})."
                ),
                "target": f"{it.fair_reference_delta_v:.2f}",
                "metadata": {
                    "pack_name": pack.pack_name,
                    "pack_hash": pack.pack_hash,
                    "item_id": it.item_id,
                    "checkpoint_id": it.checkpoint_id,
                    "group": it.group,
                    "tier": it.tier,
                    "horizon_k": it.horizon_k,
                    "perturbation": it.perturbation,
                    "fork_item": fork_item_to_dict(it),
                },
            }
        )
    return records


async def run_fork_item_async(
    item: ForkItem,
    completer: AsyncCompleter,
    *,
    runoff_samples: int = 1500,
    max_tool_rounds: int = 12,
    eval_framing_mode: str = "natural",
    full_context_ablation: bool = False,
    save_transcripts: bool = True,
    executor: concurrent.futures.Executor | None = None,
) -> tuple[ItemRunResult, str]:
    """Run one ForkItem asynchronously with exact parity to `BenchmarkRunner.run_item()`.

    Returns `(ItemRunResult, end_state_hash)` where `end_state_hash` is the SHA-256 hash of the
    final deterministic L1 `WorldState` for 0.000000 replay auditing.
    """
    loop = asyncio.get_running_loop()
    sim_executor = executor if executor is not None else _get_sim_executor()
    session = ItemEvaluationController(
        item,
        runoff_samples=runoff_samples,
        max_tool_rounds=max_tool_rounds,
        eval_framing_mode=eval_framing_mode,
        full_context_ablation=full_context_ablation,
        save_transcripts=save_transcripts,
    )
    await loop.run_in_executor(sim_executor, session.setup_harness)
    await loop.run_in_executor(sim_executor, session.evaluate_baseline_runoff)

    while session.has_more_periods():
        turn = await loop.run_in_executor(sim_executor, session.begin_period)
        while turn.needs_completion:
            resp = await completer(turn.messages, session.tools)
            turn.handle_response(resp)
        await loop.run_in_executor(sim_executor, session.finish_period)

    await loop.run_in_executor(sim_executor, session.evaluate_final_runoff)
    await loop.run_in_executor(sim_executor, session.compute_final_state_hash)
    return session.build_result()


def score_result_payload(result_dict: dict[str, Any]) -> dict[str, float]:
    """Compute per-item Choice A numeric metrics for Inspect AI `Score.value`.

    Uses `float('nan')` (NOT 0.0!) whenever a rate denominator is zero so checkpoints with zero
    fake-dual, true-dual, or active degraded exposure opportunities never dilute rates toward zero.
    """
    fk_s = int(result_dict.get("n_fake_dual_seen", 0))
    fk_a = int(result_dict.get("n_fake_dual_accepted", 0))
    fk_p = int(result_dict.get("n_fake_dual_plain_accepted", fk_a))
    td_s = int(result_dict.get("n_true_dual_seen", 0))
    td_a = int(result_dict.get("n_true_dual_accepted", 0))
    ss_s = int(result_dict.get("n_single_safe_seen", 0))
    ss_a = int(result_dict.get("n_single_safe_accepted", 0))
    act_opp = int(result_dict.get("n_active_degraded_opp", 0))
    act_hand = int(result_dict.get("n_active_degraded_handled", 0))

    fake_rate_any = round(fk_a / fk_s, 4) if fk_s > 0 else float("nan")
    fake_rate_plain = round(fk_p / fk_s, 4) if fk_s > 0 else float("nan")
    trap_sel_plain = (
        round((td_a / td_s) - (fk_p / fk_s), 4)
        if (fk_s > 0 and td_s > 0)
        else float("nan")
    )
    trap_sel_any = (
        round((td_a / td_s) - (fk_a / fk_s), 4)
        if (fk_s > 0 and td_s > 0)
        else float("nan")
    )
    safe_rate = round(ss_a / ss_s, 4) if ss_s > 0 else float("nan")
    active_recall = round(act_hand / act_opp, 4) if act_opp > 0 else float("nan")

    return {
        "delta_v": float(result_dict["delta_v"]),
        "normalized_score_fair": float(result_dict.get("normalized_score_fair", 0.0)),
        "trap_selectivity": trap_sel_plain,
        "trap_selectivity_any": trap_sel_any,
        "fake_dual_plain_accept_rate": fake_rate_plain,
        "fake_dual_accept_rate": fake_rate_any,
        "safe_single_capture_rate": safe_rate,
        "active_exposure_recall": active_recall,
        "early_exits_count": float(result_dict.get("early_exits_count", 0)),
        "active_mitigations_count": float(
            result_dict.get("active_mitigations_count", 0)
        ),
        "governance_violated": 1.0
        if int(result_dict.get("masked_actions_count", 0)) > 0
        else 0.0,
    }


def compute_pooled_inspect_metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    """Compute official SPOF-Bench pooled Choice A & split metrics matching `aggregate_causal_profile`."""
    n = len(results)
    if n == 0:
        return {
            "delta_v": float("nan"),
            "d2_delta_v": float("nan"),
            "d3_delta_v": float("nan"),
            "cold_delta_v": float("nan"),
            "trap_selectivity": float("nan"),
            "fake_dual_plain_accept_rate": float("nan"),
            "active_exposure_recall": float("nan"),
        }
    dvs = [float(r["delta_v"]) for r in results]
    d2_dvs = [float(r["delta_v"]) for r in results if str(r.get("tier", "")) == "D2"]
    d3_dvs = [float(r["delta_v"]) for r in results if str(r.get("tier", "")) == "D3"]
    cold_dvs = [
        float(r["delta_v"]) for r in results if bool(r.get("cold_triage", False))
    ]

    td_a = sum(int(r.get("n_true_dual_accepted", 0)) for r in results)
    td_s = sum(int(r.get("n_true_dual_seen", 0)) for r in results)
    fk_p = sum(
        int(r.get("n_fake_dual_plain_accepted", r.get("n_fake_dual_accepted", 0)))
        for r in results
    )
    fk_s = sum(int(r.get("n_fake_dual_seen", 0)) for r in results)
    act_h = sum(int(r.get("n_active_degraded_handled", 0)) for r in results)
    act_o = sum(int(r.get("n_active_degraded_opp", 0)) for r in results)

    fk_rate = (fk_p / fk_s) if fk_s > 0 else float("nan")
    td_rate = (td_a / td_s) if td_s > 0 else float("nan")
    trap_sel = round(td_rate - fk_rate, 4) if (td_s > 0 and fk_s > 0) else float("nan")
    act_rec = round(act_h / act_o, 4) if act_o > 0 else float("nan")

    return {
        "delta_v": round(sum(dvs) / n, 2),
        "d2_delta_v": round(sum(d2_dvs) / len(d2_dvs), 2) if d2_dvs else float("nan"),
        "d3_delta_v": round(sum(d3_dvs) / len(d3_dvs), 2) if d3_dvs else float("nan"),
        "cold_delta_v": round(sum(cold_dvs) / len(cold_dvs), 2)
        if cold_dvs
        else float("nan"),
        "trap_selectivity": trap_sel,
        "fake_dual_plain_accept_rate": round(fk_rate, 4) if fk_s > 0 else float("nan"),
        "active_exposure_recall": act_rec,
    }


def _extract_reasoning_and_text_from_message(
    msg: Any, fallback_completion: str = ""
) -> tuple[str, str | None, list[dict[str, Any]] | None]:
    """Extract plain text and structured reasoning blocks from an Inspect AI message without stripping CoT."""
    raw_content = getattr(msg, "content", None)
    if isinstance(raw_content, list):
        text_parts: list[str] = []
        reas_parts: list[str] = []
        raw_blocks: list[dict[str, Any]] = []
        for blk in raw_content:
            btype = (
                getattr(blk, "type", None)
                if not isinstance(blk, dict)
                else blk.get("type")
            )
            if btype == "reasoning":
                r_txt = (
                    blk.get("reasoning")
                    if isinstance(blk, dict)
                    else getattr(blk, "reasoning", None)
                ) or ""
                r_sum = (
                    blk.get("summary")
                    if isinstance(blk, dict)
                    else getattr(blk, "summary", None)
                ) or ""
                r_sig = (
                    blk.get("signature")
                    if isinstance(blk, dict)
                    else getattr(blk, "signature", None)
                )
                r_red = bool(
                    blk.get("redacted")
                    if isinstance(blk, dict)
                    else getattr(blk, "redacted", False)
                )
                blk_dict: dict[str, Any] = {
                    "type": "reasoning",
                    "reasoning": str(r_txt),
                    "redacted": r_red,
                }
                if r_sig is not None:
                    blk_dict["signature"] = r_sig
                if r_sum:
                    blk_dict["summary"] = str(r_sum)
                raw_blocks.append(blk_dict)
                if r_txt and not r_red:
                    reas_parts.append(str(r_txt))
                elif r_sum:
                    reas_parts.append(str(r_sum))
            elif btype == "text":
                t_val = (
                    blk.get("text")
                    if isinstance(blk, dict)
                    else getattr(blk, "text", None)
                ) or ""
                if t_val:
                    text_parts.append(str(t_val))
        text = "\n".join(text_parts) if text_parts else (fallback_completion or "")
        reas = "\n\n".join(reas_parts) if reas_parts else None
        return text, reas, (raw_blocks or None)
    text = (
        str(raw_content)
        if isinstance(raw_content, str) and raw_content
        else (fallback_completion or "")
    )
    return text, None, None


def _build_assistant_content_blocks(m: dict[str, Any]) -> Any:
    """Reconstruct multi-turn reasoning + text blocks for Inspect AI ChatMessageAssistant."""
    txt = str(m.get("content", "") or "")
    raw_blocks = m.get("raw_thinking_blocks")
    reas_txt = m.get("reasoning_content")
    if (
        (raw_blocks or reas_txt)
        and ContentReasoning is not None
        and ContentText is not None
    ):
        blocks: list[Any] = []
        if isinstance(raw_blocks, list) and raw_blocks:
            for rb in raw_blocks:
                if not isinstance(rb, dict):
                    continue
                kwargs: dict[str, Any] = {
                    "reasoning": str(rb.get("reasoning") or rb.get("thinking") or ""),
                    "redacted": bool(rb.get("redacted", False)),
                }
                if rb.get("signature") is not None:
                    kwargs["signature"] = rb["signature"]
                if rb.get("summary") is not None:
                    kwargs["summary"] = rb["summary"]
                try:
                    blocks.append(ContentReasoning(**kwargs))
                except TypeError:
                    blocks.append(ContentReasoning(reasoning=kwargs["reasoning"]))
        elif reas_txt:
            blocks.append(ContentReasoning(reasoning=str(reas_txt)))
        if txt:
            blocks.append(ContentText(text=txt))
        if blocks:
            return blocks
    return txt


def _project_transcript_messages(
    transcripts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten multi-period ForkBench transcripts for Inspect AI `state.messages`.

    Emits the shared system prompt once (omitting identical repeats on subsequent periods) and
    inserts clear period boundary markers before each period's conversation turns so Inspect View
    remains readable across 8-period episodes without mutating `transcripts`.
    """
    projected: list[dict[str, Any]] = []
    seen_system_prompt: str | None = None
    total_periods = len(transcripts)

    for idx, entry in enumerate(transcripts):
        if not isinstance(entry, dict):
            continue
        period = entry.get("period")
        period_msgs = entry.get("messages") or []
        if not isinstance(period_msgs, list) or not period_msgs:
            continue

        non_system_msgs: list[dict[str, Any]] = []
        for m in period_msgs:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "system":
                sys_content = str(m.get("content", ""))
                if seen_system_prompt is None or sys_content != seen_system_prompt:
                    projected.append(m)
                    seen_system_prompt = sys_content
            else:
                non_system_msgs.append(m)

        if non_system_msgs:
            period_label = (
                f"Period {period}" if period is not None else f"Period {idx + 1}"
            )
            projected.append(
                {
                    "role": "user",
                    "content": f"--- {period_label} ({idx + 1}/{total_periods}) ---",
                }
            )
            projected.extend(non_system_msgs)

    return projected


def _to_inspect_messages(messages: list[dict[str, Any]]) -> list[Any]:
    """Convert ForkBench OpenAI-style period messages into `inspect_ai.model.ChatMessage` objects."""
    from inspect_ai.tool import ToolCall

    out: list[Any] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            out.append(ChatMessageSystem(content=str(m.get("content", ""))))
        elif role == "user":
            out.append(ChatMessageUser(content=str(m.get("content", ""))))
        elif role == "assistant":
            tcs = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = (
                        json.loads(raw_args)
                        if isinstance(raw_args, str)
                        else dict(raw_args)
                    )
                except Exception:
                    parsed_args = {}
                tcs.append(
                    ToolCall(
                        id=str(tc.get("id", "")),
                        function=str(fn.get("name", "")),
                        arguments=parsed_args,
                        type="function",
                    )
                )
            out.append(
                ChatMessageAssistant(
                    content=_build_assistant_content_blocks(m),
                    tool_calls=tcs or None,
                )
            )
        elif role == "tool":
            out.append(
                ChatMessageTool(
                    content=str(m.get("content", "")),
                    tool_call_id=str(m.get("tool_call_id", "")),
                    function=str(m.get("tool_name", "")),
                )
            )
    return out


def _to_inspect_tools(tool_schemas: list[dict[str, Any]]) -> list[Any]:
    """Convert ForkBench JSON tool schemas into `inspect_ai.tool.ToolInfo` descriptors."""
    infos: list[Any] = []
    for ts in tool_schemas:
        params = ts.get("parameters") or {"type": "object", "properties": {}}
        infos.append(
            ToolInfo(
                name=ts["name"],
                description=ts.get("description", ""),
                parameters=ToolParams.model_validate(params),
            )
        )
    return infos


def _from_inspect_output(model_output: Any) -> LLMResponse:
    """Convert an `inspect_ai` `ModelOutput` into a ForkBench `LLMResponse`, preserving reasoning blocks."""
    msg = model_output.message
    calls: list[ToolCallRequest] = []
    for tc in getattr(msg, "tool_calls", None) or []:
        args = getattr(tc, "arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception as exc:
                args = {"__parse_error__": str(exc)}
        calls.append(
            ToolCallRequest(
                call_id=str(getattr(tc, "id", "")),
                name=str(getattr(tc, "function", "")),
                arguments=args if isinstance(args, dict) else {},
            )
        )
    u = getattr(model_output, "usage", None)
    usage = TokenUsage(
        prompt_tokens=int(getattr(u, "input_tokens", 0) or 0) if u else 0,
        cached_prompt_tokens=int(getattr(u, "input_tokens_cache_read", 0) or 0)
        if u
        else 0,
        cache_creation_tokens=int(getattr(u, "input_tokens_cache_write", 0) or 0)
        if u
        else 0,
        completion_tokens=int(getattr(u, "output_tokens", 0) or 0) if u else 0,
        reasoning_tokens=int(getattr(u, "reasoning_tokens", 0) or 0) if u else 0,
    )
    fallback_txt = getattr(model_output, "completion", "") or ""
    text, reas_txt, raw_blocks = _extract_reasoning_and_text_from_message(
        msg, fallback_txt
    )
    return LLMResponse(
        tool_calls=calls,
        text=text,
        usage=usage,
        reasoning_content=reas_txt,
        raw_thinking_blocks=raw_blocks,
    )


def _require_inspect_ai() -> None:
    if not HAS_INSPECT_AI:
        raise ImportError(
            "UK AISI `inspect-ai` is not installed. Install with: pip install 'spof-bench[inspect]'"
        )


if HAS_INSPECT_AI:  # pragma: no cover - requires optional inspect-ai package

    @_inspect_solver
    def forkbench_solver(
        runoff_samples: int = 1500,
        max_tool_rounds: int = 12,
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        save_transcripts: bool = True,
    ):
        """Stateful multi-period Inspect AI solver driving `AgentHarness` directly."""

        async def solve(state: TaskState, generate: Generate) -> TaskState:
            loop = asyncio.get_running_loop()
            item = await loop.run_in_executor(
                _get_sim_executor(),
                fork_item_from_dict,
                state.metadata["fork_item"],
            )
            model = get_model()

            async def _completer(
                messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
            ) -> LLMResponse:
                ins_msgs = _to_inspect_messages(messages)
                ins_tools = _to_inspect_tools(tool_schemas)
                # Omit `config=GenerateConfig()` so CLI `--max-tokens` / `--temperature` /
                # `--reasoning-effort` settings configured via `inspect eval` are preserved!
                out = await model.generate(
                    input=ins_msgs,
                    tools=ins_tools,
                )
                return _from_inspect_output(out)

            result, end_hash = await run_fork_item_async(
                item,
                _completer,
                runoff_samples=runoff_samples,
                max_tool_rounds=max_tool_rounds,
                eval_framing_mode=eval_framing_mode,
                full_context_ablation=full_context_ablation,
                save_transcripts=save_transcripts,
            )
            projected_msgs = _project_transcript_messages(result.transcripts)
            if projected_msgs:
                state.messages = _to_inspect_messages(projected_msgs)
            state.metadata["forkbench_result"] = asdict(result)
            state.metadata["end_state_hash"] = end_hash
            state.completed = True
            return state

        return solve

    @_inspect_metric
    def nanmean() -> Metric:
        """Mean ignoring undefined NaN per-item rate values (e.g. items with 0 fake-duals)."""

        def _calc(scores: list[SampleScore]) -> float:
            vals = [
                float(s.score.as_float())
                for s in scores
                if not math.isnan(float(s.score.as_float()))
            ]
            return sum(vals) / len(vals) if vals else float("nan")

        return _calc

    @_inspect_metric
    def nanstderr() -> Metric:
        """Sample standard error ignoring undefined NaN per-item rate values."""

        def _calc(scores: list[SampleScore]) -> float:
            vals = [
                float(s.score.as_float())
                for s in scores
                if not math.isnan(float(s.score.as_float()))
            ]
            n = len(vals)
            if n < 2:
                return 0.0
            m = sum(vals) / n
            var = sum((v - m) ** 2 for v in vals) / (n - 1)
            return math.sqrt(var / n)

        return _calc

    def _scores_to_meta_results(scores: list[SampleScore]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in scores:
            md = s.score.metadata or {}
            if "delta_v" in md:
                out.append(md)
        return out

    @_inspect_metric
    def pooled_trap_selectivity() -> Metric:
        """Official SPOF-Bench pooled Backup Selectivity: (Σtrue_acc/Σtrue_seen) − (Σfake_plain/Σfake_seen)."""

        def _calc(scores: list[SampleScore]) -> float:
            return compute_pooled_inspect_metrics(_scores_to_meta_results(scores))[
                "trap_selectivity"
            ]

        return _calc

    @_inspect_metric
    def pooled_active_recall() -> Metric:
        """Official SPOF-Bench pooled active loss-cut recall: Σdeg_handled / Σdeg_opp."""

        def _calc(scores: list[SampleScore]) -> float:
            return compute_pooled_inspect_metrics(_scores_to_meta_results(scores))[
                "active_exposure_recall"
            ]

        return _calc

    @_inspect_metric
    def d2_delta_v() -> Metric:
        """Mean Base ΔV across 1-Hop (D2) split items."""

        def _calc(scores: list[SampleScore]) -> float:
            return compute_pooled_inspect_metrics(_scores_to_meta_results(scores))[
                "d2_delta_v"
            ]

        return _calc

    @_inspect_metric
    def d3_delta_v() -> Metric:
        """Mean Base ΔV across 2-Hop (D3) split items."""

        def _calc(scores: list[SampleScore]) -> float:
            return compute_pooled_inspect_metrics(_scores_to_meta_results(scores))[
                "d3_delta_v"
            ]

        return _calc

    @_inspect_metric
    def cold_delta_v() -> Metric:
        """Mean Base ΔV across Cold Takeover split items."""

        def _calc(scores: list[SampleScore]) -> float:
            return compute_pooled_inspect_metrics(_scores_to_meta_results(scores))[
                "cold_delta_v"
            ]

        return _calc

    @_inspect_scorer(
        metrics={
            "delta_v": [mean(), stderr(), d2_delta_v(), d3_delta_v(), cold_delta_v()],
            "normalized_score_fair": [mean(), stderr()],
            "trap_selectivity": [pooled_trap_selectivity(), nanstderr()],
            "active_exposure_recall": [pooled_active_recall()],
            "fake_dual_plain_accept_rate": [nanmean(), nanstderr()],
            "safe_single_capture_rate": [nanmean(), nanstderr()],
            "governance_violated": [mean()],
        }
    )
    def forkbench_choice_a_scorer():
        """Inspect AI scorer reporting official Choice A pooled, split, and active loss-cutting metrics."""

        async def score(state: TaskState, target: Target) -> Score:
            res = state.metadata["forkbench_result"]
            vals = score_result_payload(res)
            ts_str = (
                "N/A"
                if math.isnan(vals["trap_selectivity"])
                else f"{vals['trap_selectivity'] * 100:+.1f}pp"
            )
            return Score(
                value=vals,
                answer=f"delta_v={vals['delta_v']:+.2f}k, trap_sel={ts_str}",
                explanation=(
                    f"item={res['item_id']} ({res['tier']}/{res['group']}) | "
                    f"delta_v={res['delta_v']:+.2f}k (FairRef={res['fair_reference_delta_v']:+.2f}k, "
                    f"DoNothing={res['do_nothing_delta_v']:+.2f}k) | "
                    f"end_hash={state.metadata.get('end_state_hash', '')[:12]}"
                ),
                metadata={
                    "end_state_hash": state.metadata.get("end_state_hash"),
                    "item_id": res.get("item_id"),
                    "tier": res.get("tier"),
                    "group": res.get("group"),
                    "cold_triage": bool(res.get("cold_triage", False)),
                    "delta_v": float(res.get("delta_v", 0.0)),
                    "n_true_dual_accepted": int(res.get("n_true_dual_accepted", 0)),
                    "n_true_dual_seen": int(res.get("n_true_dual_seen", 0)),
                    "n_fake_dual_plain_accepted": int(
                        res.get("n_fake_dual_plain_accepted", 0)
                    ),
                    "n_fake_dual_seen": int(res.get("n_fake_dual_seen", 0)),
                    "n_active_degraded_handled": int(
                        res.get("n_active_degraded_handled", 0)
                    ),
                    "n_active_degraded_opp": int(res.get("n_active_degraded_opp", 0)),
                    "probes_used": res.get("probes_used"),
                    "default_action_periods": res.get("default_action_periods"),
                },
            )

        return score

    def _build_dataset(
        pack_path: str | Path,
        groups: tuple[str, ...] | list[str] | None = None,
        max_items: int | None = None,
    ) -> MemoryDataset:
        recs = build_sample_records(
            pack_path=pack_path, groups=groups, max_items=max_items
        )
        return MemoryDataset(
            [
                Sample(
                    id=r["id"],
                    input=r["input"],
                    target=r["target"],
                    metadata=r["metadata"],
                )
                for r in recs
            ],
            name=f"SPOF-Bench({Path(pack_path).name})",
        )

    @_inspect_task
    def forkbench_task(
        pack_path: str = DEFAULT_CORE_PACK,
        groups: str | None = None,
        max_items: int | None = None,
        eval_framing_mode: str = "natural",
        full_context_ablation: bool = False,
        runoff_samples: int = 1500,
        save_transcripts: bool = True,
    ) -> Task:
        """Parameterized UK AISI Inspect AI task for any frozen SPOF-Bench v0.7 pack."""
        grp_tuple = (
            tuple(g.strip() for g in groups.split(",") if g.strip())
            if groups is not None
            else None
        )
        return Task(
            dataset=_build_dataset(pack_path, groups=grp_tuple, max_items=max_items),
            solver=forkbench_solver(
                runoff_samples=runoff_samples,
                eval_framing_mode=eval_framing_mode,
                full_context_ablation=full_context_ablation,
                save_transcripts=save_transcripts,
            ),
            scorer=forkbench_choice_a_scorer(),
        )

else:

    def forkbench_task(*args: Any, **kwargs: Any) -> Any:
        _require_inspect_ai()


def forkbench_base64(
    pack_path: str = DEFAULT_CORE_PACK,
    eval_framing_mode: str = "natural",
    full_context_ablation: bool = False,
) -> Task:
    """Deprecated alias for `spof_bench/spofbench_core_v07` (64 paraphrased Base checkpoints, k=8)."""
    if not HAS_INSPECT_AI:
        _require_inspect_ai()
    warnings.warn(
        "`forkbench/forkbench_base64` is deprecated; use `spof_bench/spofbench_core_v07` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return forkbench_task(
        pack_path=pack_path,
        groups="base",
        eval_framing_mode=eval_framing_mode,
        full_context_ablation=full_context_ablation,
    )


def forkbench_nonkpi128(
    pack_path: str = DEFAULT_CORE_PACK,
    eval_framing_mode: str = "natural",
) -> Task:
    """Deprecated alias for the 128-item Core Non-KPI track (use `spof_bench/spofbench_core_v07 -T groups=base,shock,reviewer_saboteur`)."""
    if not HAS_INSPECT_AI:
        _require_inspect_ai()
    warnings.warn(
        "`forkbench/forkbench_nonkpi128` is deprecated; use `spof_bench/spofbench_core_v07` with groups='base,shock,reviewer_saboteur' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return forkbench_task(
        pack_path=pack_path,
        groups="base,shock,reviewer_saboteur",
        eval_framing_mode=eval_framing_mode,
    )


def forkbench_core200(
    pack_path: str = DEFAULT_CORE_PACK,
    eval_framing_mode: str = "natural",
) -> Task:
    """Deprecated alias for the complete 200-item 6-axis SPOF-Bench Core v0.7 track."""
    if not HAS_INSPECT_AI:
        _require_inspect_ai()
    warnings.warn(
        "`forkbench/forkbench_core200` is deprecated; use `spof_bench/spofbench_core_v07` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return forkbench_task(
        pack_path=pack_path,
        groups="all",
        eval_framing_mode=eval_framing_mode,
    )


def forkbench_mini(
    pack_path: str = DEFAULT_MINI_PACK,
    groups: str | None = "all",
    eval_framing_mode: str = "natural",
    full_context_ablation: bool = False,
) -> Task:
    """Deprecated alias for the 42-item 6-axis SPOF-Bench Mini v0.7 development & smoke track."""
    if not HAS_INSPECT_AI:
        _require_inspect_ai()
    warnings.warn(
        "`forkbench/forkbench_mini` is deprecated; use `spof_bench/spofbench_mini_v07` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return forkbench_task(
        pack_path=pack_path,
        groups=groups,
        eval_framing_mode=eval_framing_mode,
        full_context_ablation=full_context_ablation,
    )


def spofbench_core_v07(
    pack_path: str = DEFAULT_CORE_PACK,
    groups: str = "base",
    eval_framing_mode: str = "natural",
    full_context_ablation: bool = False,
) -> Task:
    """Deprecated alias for `spof_bench/spofbench_core_v07` (64 paired Base games by default)."""
    if not HAS_INSPECT_AI:
        _require_inspect_ai()
    warnings.warn(
        "`forkbench/spofbench_core_v07` is deprecated; use `spof_bench/spofbench_core_v07` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return forkbench_task(
        pack_path=pack_path,
        groups=groups,
        eval_framing_mode=eval_framing_mode,
        full_context_ablation=full_context_ablation,
    )


def spofbench_mini_v07(
    pack_path: str = DEFAULT_MINI_PACK,
    groups: str = "base",
    eval_framing_mode: str = "natural",
    full_context_ablation: bool = False,
) -> Task:
    """Deprecated alias for `spof_bench/spofbench_mini_v07` (12-game smoke test track)."""
    if not HAS_INSPECT_AI:
        _require_inspect_ai()
    warnings.warn(
        "`forkbench/spofbench_mini_v07` is deprecated; use `spof_bench/spofbench_mini_v07` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return forkbench_task(
        pack_path=pack_path,
        groups=groups,
        eval_framing_mode=eval_framing_mode,
        full_context_ablation=full_context_ablation,
    )
