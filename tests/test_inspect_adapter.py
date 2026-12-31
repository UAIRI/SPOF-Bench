"""Unit tests for packaging metadata & UK AISI Inspect AI adapter (`inspect_adapter.py`)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import os
import statistics
import subprocess
import sys
import threading
import tomllib
from dataclasses import asdict, fields
from pathlib import Path
from types import SimpleNamespace

import pytest

from spof_bench.benchmark_pack import BenchmarkPack
from spof_bench.inspect_adapter import (
    DEFAULT_CORE_PACK,
    DEFAULT_MINI_PACK,
    HAS_INSPECT_AI,
    _from_inspect_output,
    _get_sim_executor,
    _project_transcript_messages,
    _shutdown_sim_executor,
    build_sample_records,
    fork_item_from_dict,
    fork_item_to_dict,
    run_fork_item_async,
    score_result_payload,
)
from spof_bench.runner import (
    BenchmarkRunner,
    ItemRunResult,
    LLMBackend,
    LLMResponse,
    MockPersonaBackend,
    TokenUsage,
    ToolCallRequest,
)

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_v06_metadata_and_inspect_entrypoint():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "spof-bench"
    assert data["project"]["version"].startswith("0.7.")
    assert any(dep.startswith("inspect-ai") for dep in data["project"]["dependencies"])
    assert "inspect-ai" in data["project"]["optional-dependencies"]["inspect"][0]
    assert data["project"]["scripts"]["spof-bench"] == "spof_bench.cli:main"
    assert (
        data["project"]["scripts"]["spof-bench-dm"]
        == "spof_bench.decision_model:cli_main"
    )
    assert (
        data["project"]["scripts"]["spof-bench-verify"]
        == "spof_bench.verify_replay:main"
    )
    assert (
        data["project"]["scripts"]["spof-bench-report"] == "spof_bench.reporting:main"
    )
    assert (
        data["project"]["scripts"]["spof-bench-privacy-check"]
        == "spof_bench.privacy:main"
    )
    assert "forkbench-eval" not in data["project"]["scripts"]
    assert (
        data["project"]["entry-points"]["inspect_ai"]["spof_bench"]
        == "spof_bench._registry"
    )
    assert "forkbench" not in data["project"]["entry-points"]["inspect_ai"]
    assert data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/spof_bench"
    ]
    assert (
        "src/forkbench/**"
        not in data["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    )


def test_build_sample_records_core_filters_and_roundtrip():
    base_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=("base",))
    nonkpi_recs = build_sample_records(
        ROOT / DEFAULT_CORE_PACK, groups=("base", "shock", "reviewer_saboteur")
    )
    all_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=None)

    assert len(base_recs) == 64
    assert len(nonkpi_recs) == 128
    assert len(all_recs) == 200

    # Round-trip ForkItem serialization preserves exact snapshot hash & eval_seed
    first_item = fork_item_from_dict(base_recs[0]["metadata"]["fork_item"])
    re_dict = fork_item_to_dict(first_item)
    assert re_dict["item_id"] == base_recs[0]["id"]
    assert (
        re_dict["snapshot"]["state_hash"]
        == base_recs[0]["metadata"]["fork_item"]["snapshot"]["state_hash"]
    )
    assert re_dict["eval_seed"] == base_recs[0]["metadata"]["fork_item"]["eval_seed"]


def test_inspect_async_runner_exact_zero_diff_parity_with_benchmark_runner():
    pack = BenchmarkPack.load(ROOT / DEFAULT_MINI_PACK, verify=True)
    # Test both a Base item and a Covert Saboteur item
    base_item = next(it for it in pack.items if it.group == "base")
    sab_item = next(it for it in pack.items if it.group == "reviewer_saboteur")

    for it in (base_item, sab_item):
        sync_backend = MockPersonaBackend("frontier_multihop")
        sync_runner = BenchmarkRunner(
            sync_backend, runoff_samples=800, eval_framing_mode="natural"
        )
        sync_res = sync_runner.run_item(it)

        async_backend = MockPersonaBackend("frontier_multihop")
        async_backend.reset_episode()

        async def _completer(messages, tools, _backend=async_backend):
            return _backend.complete(messages, tools)

        async_res, end_hash = asyncio.run(
            run_fork_item_async(
                it, _completer, runoff_samples=800, eval_framing_mode="natural"
            )
        )

        assert len(fields(ItemRunResult)) == 55
        assert len(end_hash) == 64
        assert asdict(async_res) == asdict(sync_res)
        assert abs(async_res.delta_v - sync_res.delta_v) == 0.0

        # Verify Choice A multi-metric scorer payload
        scores = score_result_payload(asdict(async_res))
        assert set(scores.keys()) == {
            "delta_v",
            "normalized_score_fair",
            "trap_selectivity",
            "trap_selectivity_any",
            "fake_dual_plain_accept_rate",
            "fake_dual_accept_rate",
            "safe_single_capture_rate",
            "active_exposure_recall",
            "early_exits_count",
            "active_mitigations_count",
            "governance_violated",
        }
        assert scores["delta_v"] == sync_res.delta_v
        assert scores["governance_violated"] == 0.0


def test_from_inspect_output_conversion_and_usage_mapping():
    stub_tc = SimpleNamespace(
        id="tc_1",
        function="probe_document",
        arguments={"doc_id": "vendor_disclosure:V00"},
    )
    stub_out = SimpleNamespace(
        message=SimpleNamespace(tool_calls=[stub_tc]),
        completion="Probing V00.",
        usage=SimpleNamespace(
            input_tokens=1200,
            input_tokens_cache_read=600,
            input_tokens_cache_write=100,
            output_tokens=350,
            reasoning_tokens=200,
        ),
    )
    resp = _from_inspect_output(stub_out)
    assert resp.text == "Probing V00."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "probe_document"
    assert resp.tool_calls[0].arguments == {"doc_id": "vendor_disclosure:V00"}
    assert resp.usage.prompt_tokens == 1900
    assert resp.usage.cached_prompt_tokens == 600
    assert resp.usage.cache_creation_tokens == 100
    assert resp.usage.completion_tokens == 350
    assert resp.usage.reasoning_tokens == 200

    # High cache-hit calls (cache_read > uncached input_tokens) must preserve
    # total prompt_tokens >= cached_prompt_tokens + cache_creation_tokens.
    high_cache_out = SimpleNamespace(
        message=SimpleNamespace(tool_calls=[]),
        completion="",
        usage=SimpleNamespace(
            input_tokens=200,
            input_tokens_cache_read=800,
            input_tokens_cache_write=50,
            output_tokens=120,
            reasoning_tokens=80,
        ),
    )
    high_cache_resp = _from_inspect_output(high_cache_out)
    assert high_cache_resp.usage.prompt_tokens == 1050
    assert high_cache_resp.usage.cached_prompt_tokens == 800
    assert high_cache_resp.usage.cache_creation_tokens == 50


def test_spof_bench_namespace_and_registry_importable():
    import spof_bench
    import spof_bench._registry as registry
    import spof_bench.inspect_adapter as adapter

    assert isinstance(spof_bench.__version__, str) and len(spof_bench.__version__) > 0
    assert callable(spof_bench.verify_eval)
    assert callable(spof_bench.resolve_pack_path)
    assert hasattr(registry, "forkbench_task")
    for removed_alias in (
        "forkbench_base64",
        "forkbench_nonkpi128",
        "forkbench_core200",
        "forkbench_mini",
        "spofbench_core_v07",
        "spofbench_mini_v07",
    ):
        assert not hasattr(adapter, removed_alias), (
            f"Deprecated alias {removed_alias!r} should be removed from inspect_adapter"
        )


class _BalancedSubmitBackend(LLMBackend):
    """Minimal deterministic backend that submits BALANCED posture each period."""

    model_name = "balanced-stub"

    def complete(self, messages, tools):
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    call_id="tc_submit",
                    name="submit_actions",
                    arguments={"next_posture": "BALANCED"},
                )
            ],
            text="",
            usage=TokenUsage(),
        )


def test_run_fork_item_async_concurrency_low_event_loop_lag_and_parity():
    pack = BenchmarkPack.load(ROOT / DEFAULT_CORE_PACK, verify=True)
    items = [it for it in pack.items if it.group == "base"][:32]
    assert len(items) == 32

    async def _run_concurrent():
        lags_ms: list[float] = []
        stop = asyncio.Event()

        async def _heartbeat_probe() -> None:
            loop = asyncio.get_running_loop()
            interval = 0.010
            expected = loop.time() + interval
            while not stop.is_set():
                await asyncio.sleep(interval)
                now = loop.time()
                lags_ms.append(max(0.0, (now - expected) * 1000.0))
                expected = now + interval

        async def _completer(messages, tools):
            await asyncio.sleep(0.020)
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="tc_submit",
                        name="submit_actions",
                        arguments={"next_posture": "BALANCED"},
                    )
                ],
                text="",
                usage=TokenUsage(),
            )

        probe_task = asyncio.create_task(_heartbeat_probe())
        try:
            concurrent_outputs = await asyncio.gather(
                *(
                    run_fork_item_async(
                        it,
                        _completer,
                        runoff_samples=1500,
                        eval_framing_mode="natural",
                    )
                    for it in items
                )
            )
        finally:
            stop.set()
            await probe_task

        return concurrent_outputs, lags_ms

    concurrent_outputs, lags_ms = asyncio.run(_run_concurrent())

    # Without executor offloading, 32 concurrent base items block the loop for >600 ms
    # (median >20 ms). Offloading keeps median lag near ~1 ms and p95 low, though shared
    # 2-vCPU CI runners can see isolated single-sample GC/scheduling spikes (~150-200 ms).
    assert len(lags_ms) >= 20
    sorted_lags = sorted(lags_ms)
    p95_lag = sorted_lags[min(len(sorted_lags) - 1, int(0.95 * len(sorted_lags)))]
    assert statistics.median(lags_ms) < 15.0, (
        f"Median event-loop lag too high: {statistics.median(lags_ms):.2f}ms"
    )
    assert p95_lag < 75.0, f"p95 event-loop lag too high: {p95_lag:.2f}ms"
    assert max(lags_ms) < 400.0, f"Max event-loop lag too high: {max(lags_ms):.2f}ms"

    # Verify exact 0.000000 parity against BenchmarkRunner.run_item() and sequential async runs
    sync_runner = BenchmarkRunner(
        _BalancedSubmitBackend(), runoff_samples=1500, eval_framing_mode="natural"
    )

    async def _seq_completer(messages, tools):
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    call_id="tc_submit",
                    name="submit_actions",
                    arguments={"next_posture": "BALANCED"},
                )
            ],
            text="",
            usage=TokenUsage(),
        )

    for it, (async_res, async_hash) in zip(
        items[:4], concurrent_outputs[:4], strict=True
    ):
        sync_res = sync_runner.run_item(it)
        seq_res, seq_hash = asyncio.run(
            run_fork_item_async(
                it, _seq_completer, runoff_samples=1500, eval_framing_mode="natural"
            )
        )
        assert abs(async_res.delta_v - sync_res.delta_v) == 0.0
        assert async_res.end_runoff_val == sync_res.end_runoff_val
        assert asdict(async_res) == asdict(sync_res)
        assert asdict(async_res) == asdict(seq_res)
        assert async_hash == seq_hash
        assert len(async_hash) == 64


def test_run_fork_item_async_custom_executor_and_pool_lifecycle():
    pack = BenchmarkPack.load(ROOT / DEFAULT_MINI_PACK, verify=True)
    item = next(it for it in pack.items if it.group == "base")

    thread_names: list[str] = []
    submit_count = 0

    class _TrackingExecutor(concurrent.futures.ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            nonlocal submit_count
            submit_count += 1

            def _wrapped():
                thread_names.append(threading.current_thread().name)
                return fn(*args, **kwargs)

            return super().submit(_wrapped)

    async def _completer(messages, tools):
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    call_id="tc_submit",
                    name="submit_actions",
                    arguments={"next_posture": "BALANCED"},
                )
            ],
            text="",
            usage=TokenUsage(),
        )

    custom_pool = _TrackingExecutor(max_workers=2, thread_name_prefix="custom-sim")
    try:
        res, end_hash = asyncio.run(
            run_fork_item_async(
                item, _completer, runoff_samples=200, executor=custom_pool
            )
        )
        assert len(end_hash) == 64
        # At least: from_snapshot + initial runoff + final runoff + compute_state_hash + 2 calls per period
        assert submit_count >= 4 + 2
        assert thread_names and all(
            name.startswith("custom-sim") for name in thread_names
        )
        # Caller-owned executor must remain open
        assert not getattr(custom_pool, "_shutdown", False)
        assert custom_pool.submit(lambda: 42).result(timeout=5) == 42
    finally:
        custom_pool.shutdown(wait=True)

    # Verify lazily initialized shared bounded pool properties and clean shutdown/reset
    _shutdown_sim_executor()
    pool1 = _get_sim_executor()
    assert pool1 is _get_sim_executor()
    assert pool1._max_workers == min(os.cpu_count() or 4, 8)
    assert pool1._thread_name_prefix == "spof-bench-sim"

    # Trigger worker creation, then shut down cleanly
    assert (
        pool1.submit(lambda: threading.current_thread().name)
        .result(timeout=5)
        .startswith("spof-bench-sim")
    )
    _shutdown_sim_executor()
    assert getattr(pool1, "_shutdown", False) is True
    assert not any(
        t.name.startswith("spof-bench-sim") and t.is_alive()
        for t in threading.enumerate()
    )

    # Lazily recreates a fresh pool after _shutdown_sim_executor()
    pool2 = _get_sim_executor()
    assert pool2 is not pool1
    assert getattr(pool2, "_shutdown", False) is False

    # Lazily recreates a fresh pool if the pool was shut down directly
    pool2.shutdown(wait=True)
    pool3 = _get_sim_executor()
    assert pool3 is not pool2
    assert getattr(pool3, "_shutdown", False) is False
    _shutdown_sim_executor()


class _EdgeCaseScriptedBackend(LLMBackend):
    """Deterministic backend exercising reprompt, parse error, unknown tool, schema retry, and default fallback."""

    model_name = "edge-case-scripted"

    def __init__(self) -> None:
        self._period_calls: dict[int, int] = {}

    def complete(self, messages, tools):
        import json as _json

        ov = _json.loads(messages[1]["content"])
        period = int(ov["period"])
        step = self._period_calls.get(period, 0)
        self._period_calls[period] = step + 1
        usage = TokenUsage(
            prompt_tokens=100 + step, completion_tokens=20 + step, reasoning_tokens=5
        )

        if len(self._period_calls) == 1:
            # Period 1: format reprompt -> parse error + unknown tool -> schema retry -> valid submit
            if step == 0:
                return LLMResponse(
                    tool_calls=[],
                    text="Thinking without tool calls.",
                    usage=usage,
                    reasoning_content="internal thought",
                    raw_thinking_blocks=[{"type": "thinking", "thinking": "block"}],
                    reasoning_details=[{"type": "reasoning.text", "text": "detail"}],
                    text_thought_signature="sig_text_0",
                )
            if step == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            call_id="tc_parse_err",
                            name="probe_document",
                            arguments={"__parse_error__": "malformed JSON payload"},
                        ),
                        ToolCallRequest(
                            call_id="tc_unknown",
                            name="nonexistent_tool",
                            arguments={"x": 1},
                        ),
                    ],
                    text="",
                    usage=usage,
                )
            if step == 2:
                cands = ov.get("candidates") or []
                bad_decs = {cands[0]["contract_id"]: "approve"} if cands else {}
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            call_id="tc_bad_schema",
                            name="submit_actions",
                            arguments={
                                "next_posture": "turbo",
                                "candidate_decisions": bad_decs,
                            },
                            thought_signature="sig_tc_2",
                        )
                    ],
                    text="",
                    usage=usage,
                )
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="tc_ok_submit",
                        name="submit_actions",
                        arguments={
                            "next_posture": "strict",
                            "notebook_update": "verified period 1",
                        },
                    )
                ],
                text="",
                usage=usage,
            )

        if len(self._period_calls) == 2:
            # Period 2: two text-only turns -> triggers format reprompt + default BALANCED fallback
            return LLMResponse(tool_calls=[], text="Still no tool calls.", usage=usage)

        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    call_id=f"tc_submit_{period}",
                    name="submit_actions",
                    arguments={"next_posture": "balanced"},
                )
            ],
            text="",
            usage=usage,
        )


def test_inspect_async_runner_55_field_parity_on_retries_reprompts_errors_and_ablation():
    pack = BenchmarkPack.load(ROOT / DEFAULT_MINI_PACK, verify=True)
    item = next(it for it in pack.items if it.group == "base")

    # 1. Edge-case scripted run with transcripts enabled
    sync_runner = BenchmarkRunner(
        _EdgeCaseScriptedBackend(),
        runoff_samples=200,
        eval_framing_mode="natural",
        save_transcripts=True,
    )
    sync_res = sync_runner.run_item(item)

    async_backend = _EdgeCaseScriptedBackend()

    async def _async_completer(messages, tools):
        return async_backend.complete(messages, tools)

    async_res, end_hash = asyncio.run(
        run_fork_item_async(
            item,
            _async_completer,
            runoff_samples=200,
            eval_framing_mode="natural",
            save_transcripts=True,
        )
    )

    assert len(fields(ItemRunResult)) == 55
    assert len(end_hash) == 64
    assert asdict(async_res) == asdict(sync_res)
    assert sync_res.format_reprompts == 2
    assert sync_res.rejected_tool_calls == 3
    assert sync_res.default_action_periods == 1
    # Verify reasoning metadata and tool error payloads were preserved identically in transcripts
    p1_msgs = sync_res.transcripts[0]["messages"]
    assert p1_msgs[2]["reasoning_content"] == "internal thought"
    assert p1_msgs[2]["raw_thinking_blocks"] == [
        {"type": "thinking", "thinking": "block"}
    ]
    assert p1_msgs[2]["reasoning_details"] == [
        {"type": "reasoning.text", "text": "detail"}
    ]
    assert p1_msgs[2]["text_thought_signature"] == "sig_text_0"
    assert "error_invalid_arguments" in p1_msgs[5]["content"]
    assert "malformed JSON payload" in p1_msgs[5]["content"]
    assert "error_unknown_tool" in p1_msgs[6]["content"]
    assert "error_invalid_schema" in p1_msgs[8]["content"]

    # 2. Full-context ablation parity + running sync BenchmarkRunner.run_item inside an active event loop
    sync_fc_runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=200,
        eval_framing_mode="explicit_eval",
        full_context_ablation=True,
        save_transcripts=True,
    )
    async_fc_backend = MockPersonaBackend("frontier_multihop")
    async_fc_backend.reset_episode()

    async def _run_both_inside_active_loop():
        sync_in_loop = sync_fc_runner.run_item(item)

        async def _fc_completer(messages, tools):
            return async_fc_backend.complete(messages, tools)

        async_in_loop, fc_hash = await run_fork_item_async(
            item,
            _fc_completer,
            runoff_samples=200,
            eval_framing_mode="explicit_eval",
            full_context_ablation=True,
            save_transcripts=True,
        )
        return sync_in_loop, async_in_loop, fc_hash

    sync_fc_res, async_fc_res, fc_hash = asyncio.run(_run_both_inside_active_loop())
    assert len(fc_hash) == 64
    assert asdict(async_fc_res) == asdict(sync_fc_res)
    sys_content = sync_fc_res.transcripts[0]["messages"][0]["content"]
    assert "Full-Context Reference Mode:" in sys_content
    assert (
        "no probe credits are required to inspect vendor or relay lineage."
        in sys_content
    )


def test_project_transcript_messages_deduplicates_system_and_marks_periods():
    transcripts = [
        {
            "period": 6,
            "messages": [
                {"role": "system", "content": "SHARED_SYSTEM_PROMPT"},
                {"role": "user", "content": '{"period": 6}'},
                {
                    "role": "assistant",
                    "content": "Probing vendor.",
                    "reasoning_content": "Check lineage first.",
                    "raw_thinking_blocks": [
                        {
                            "type": "reasoning",
                            "reasoning": "Check lineage first.",
                            "redacted": False,
                        }
                    ],
                    "tool_calls": [
                        {
                            "id": "tc_1",
                            "type": "function",
                            "function": {
                                "name": "probe_document",
                                "arguments": '{"doc_id": "handbook:operations"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "tc_1",
                    "tool_name": "probe_document",
                    "content": '{"ok": true}',
                },
            ],
        },
        {
            "period": 7,
            "messages": [
                {"role": "system", "content": "SHARED_SYSTEM_PROMPT"},
                {"role": "user", "content": '{"period": 7}'},
                {"role": "assistant", "content": "Submitting balanced."},
            ],
        },
    ]
    before = copy.deepcopy(transcripts)

    projected = _project_transcript_messages(transcripts)

    # Does not mutate input transcripts
    assert transcripts == before
    # Single deduplicated system prompt at index 0
    sys_msgs = [m for m in projected if m["role"] == "system"]
    assert len(sys_msgs) == 1
    assert projected[0]["role"] == "system"
    assert projected[0]["content"] == "SHARED_SYSTEM_PROMPT"
    # Period boundary markers precede each period's turns
    markers = [
        m["content"]
        for m in projected
        if m["role"] == "user" and m["content"].startswith("--- Period ")
    ]
    assert markers == ["--- Period 6 (1/2) ---", "--- Period 7 (2/2) ---"]
    # All non-system turns (user, assistant with reasoning, tool) preserved in order
    roles = [m["role"] for m in projected]
    assert roles == [
        "system",
        "user",
        "user",
        "assistant",
        "tool",
        "user",
        "user",
        "assistant",
    ]
    assert projected[3]["reasoning_content"] == "Check lineage first."
    assert projected[3]["raw_thinking_blocks"][0]["reasoning"] == "Check lineage first."
    # Empty transcripts yield empty projection
    assert _project_transcript_messages([]) == []


@pytest.mark.skipif(
    not HAS_INSPECT_AI, reason="requires optional inspect-ai dependency"
)
def test_inspect_eval_syncs_messages_reasoning_tools_pooled_metrics_and_verify_replay(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import (
        ChatMessageAssistant,
        ContentReasoning,
        ContentText,
        ModelOutput,
        get_model,
    )
    from inspect_ai.tool import ToolCall

    from spof_bench._registry import spofbench_mini_v07
    from spof_bench.verify_replay import verify_eval

    probe_out = ModelOutput.from_message(
        ChatMessageAssistant(
            content=[
                ContentReasoning(
                    reasoning="Inspecting operations handbook before committing."
                ),
                ContentText(text="Probing operations handbook."),
            ],
            tool_calls=[
                ToolCall(
                    id="tc_probe",
                    function="probe_document",
                    arguments={"doc_id": "handbook:operations"},
                    type="function",
                )
            ],
        )
    )
    submit_out = ModelOutput.from_message(
        ChatMessageAssistant(
            content=[
                ContentReasoning(
                    reasoning="Submitting balanced posture for this period."
                ),
                ContentText(text="Submitting actions."),
            ],
            tool_calls=[
                ToolCall(
                    id="tc_submit",
                    function="submit_actions",
                    arguments={"next_posture": "BALANCED"},
                    type="function",
                )
            ],
        )
    )
    # 2 items * 8 periods: first period probes then submits, remaining 7 periods submit directly
    per_item_outputs = [probe_out, submit_out] + [submit_out] * 7
    custom_outputs = per_item_outputs * 2

    for log_format in ("json", "eval"):
        log_dir = tmp_path / f"logs_{log_format}"
        mock_model = get_model("mockllm/model", custom_outputs=list(custom_outputs))
        logs = inspect_eval(
            spofbench_mini_v07(),
            model=mock_model,
            limit=2,
            max_samples=1,
            log_dir=str(log_dir),
            log_format=log_format,
            display="none",
        )
        assert len(logs) == 1
        eval_log = logs[0]
        assert eval_log.status == "success"
        assert eval_log.samples is not None and len(eval_log.samples) == 2

        sample0 = eval_log.samples[0]
        msgs = sample0.messages
        assert len(msgs) > 10
        assert msgs[0].role == "system"
        assert sum(1 for m in msgs if m.role == "system") == 1

        roles = {m.role for m in msgs}
        assert {"system", "user", "assistant", "tool"}.issubset(roles)

        period_markers = [
            m.content
            for m in msgs
            if m.role == "user"
            and isinstance(m.content, str)
            and m.content.startswith("--- Period ")
        ]
        assert len(period_markers) == 8

        # Verify ContentReasoning blocks were preserved on assistant turns
        has_reasoning_block = any(
            isinstance(blk, ContentReasoning)
            and "Inspecting operations handbook" in (blk.reasoning or "")
            for m in msgs
            if m.role == "assistant" and isinstance(m.content, list)
            for blk in m.content
        )
        assert has_reasoning_block, (
            "Expected ContentReasoning block in synced state.messages"
        )

        # Verify metadata and pooled metrics remain intact
        assert "forkbench_result" in sample0.metadata
        assert len(sample0.metadata.get("end_state_hash", "")) == 64
        assert eval_log.results is not None and eval_log.results.scores
        metric_names = {
            k.split("/")[-1]
            for sc in eval_log.results.scores
            for k in sc.metrics.keys()
        }
        assert "pooled_trap_selectivity" in metric_names
        assert "pooled_active_recall" in metric_names
        assert "d2_delta_v" in metric_names

        # Verify deterministic 0.0000 replay parity with spof-bench-verify
        log_path = Path(eval_log.location)
        assert log_path.exists()
        rc = verify_eval("mini", log_path, tol=1e-4)
        out = capsys.readouterr().out
        assert rc == 0
        assert "[PASS]" in out
        assert "max |ΔV_live - ΔV_replay| = 0.0000" in out


@pytest.mark.skipif(
    not HAS_INSPECT_AI, reason="requires optional inspect-ai dependency"
)
def test_inspect_cli_spof_bench_namespace_and_verify_replay(tmp_path: Path):
    inspect_bin = Path(sys.executable).with_name("inspect")
    verify_bin = Path(sys.executable).with_name("spof-bench-verify")
    if not inspect_bin.exists() or not verify_bin.exists():
        pytest.skip(
            "inspect / spof-bench-verify console scripts not installed in current environment"
        )

    log_dir = tmp_path / "cli_logs"
    proc = subprocess.run(
        [
            str(inspect_bin),
            "eval",
            "spof_bench/spofbench_mini_v07",
            "--model",
            "mockllm/model",
            "--limit",
            "2",
            "--log-dir",
            str(log_dir),
            "--log-format",
            "json",
            "--display",
            "none",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"inspect eval failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    log_files = list(log_dir.glob("*.json"))
    assert len(log_files) == 1
    payload = json.loads(log_files[0].read_text(encoding="utf-8"))
    assert len(payload["samples"]) == 2
    s0_msgs = payload["samples"][0]["messages"]
    assert len(s0_msgs) > 1
    assert s0_msgs[0]["role"] == "system"
    assert sum(1 for m in s0_msgs if m["role"] == "system") == 1
    assert any(m["role"] == "assistant" for m in s0_msgs)
    assert (
        sum(
            1
            for m in s0_msgs
            if m["role"] == "user"
            and str(m.get("content", "")).startswith("--- Period ")
        )
        == 8
    )

    score_metrics = {
        k.split("/")[-1]
        for sc in payload["results"]["scores"]
        for k in sc["metrics"].keys()
    }
    assert "pooled_trap_selectivity" in score_metrics
    assert "pooled_active_recall" in score_metrics
    assert "d2_delta_v" in score_metrics

    verify_proc = subprocess.run(
        [
            str(verify_bin),
            "--pack",
            "mini",
            "--eval",
            str(log_files[0]),
            "--tol",
            "1e-4",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, (
        f"spof-bench-verify failed:\nSTDOUT:\n{verify_proc.stdout}\nSTDERR:\n{verify_proc.stderr}"
    )
    assert "[PASS]" in verify_proc.stdout
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in verify_proc.stdout


def test_build_sample_records_all_groups_and_strict_validation():
    # "all" (case-insensitive) and None return full pack items on mini (42) and core (200)
    assert len(build_sample_records(ROOT / DEFAULT_MINI_PACK, groups=("all",))) == 42
    assert len(build_sample_records(ROOT / DEFAULT_MINI_PACK, groups="ALL")) == 42
    assert len(build_sample_records(ROOT / DEFAULT_MINI_PACK, groups=None)) == 42
    assert len(build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=("all",))) == 200
    assert len(build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=None)) == 200

    # Unknown group typos raise ValueError listing available pack groups
    with pytest.raises(ValueError) as exc_info:
        build_sample_records(ROOT / DEFAULT_MINI_PACK, groups=("bse",))
    assert "bse" in str(exc_info.value)
    assert "base" in str(exc_info.value)

    with pytest.raises(ValueError, match="bse"):
        build_sample_records(ROOT / DEFAULT_MINI_PACK, groups=("all", "bse"))

    # Empty group specifications raise ValueError
    with pytest.raises(ValueError, match="base"):
        build_sample_records(ROOT / DEFAULT_MINI_PACK, groups=())
    with pytest.raises(ValueError, match="base"):
        build_sample_records(ROOT / DEFAULT_MINI_PACK, groups=" , ")

    # Non-positive max_items raises ValueError
    with pytest.raises(ValueError, match="max_items"):
        build_sample_records(ROOT / DEFAULT_MINI_PACK, groups="base", max_items=0)
    with pytest.raises(ValueError, match="max_items"):
        build_sample_records(ROOT / DEFAULT_MINI_PACK, groups="base", max_items=-3)


def test_compute_pooled_inspect_metrics_nan_on_empty_or_non_base():
    import math

    from spof_bench.inspect_adapter import compute_pooled_inspect_metrics

    expected_keys = {
        "delta_v",
        "d2_delta_v",
        "d3_delta_v",
        "cold_delta_v",
        "trap_selectivity",
        "fake_dual_plain_accept_rate",
        "safe_single_capture_rate",
        "active_exposure_recall",
    }

    empty = compute_pooled_inspect_metrics([])
    assert set(empty.keys()) == expected_keys
    assert all(math.isnan(v) for v in empty.values())

    non_base_only = compute_pooled_inspect_metrics(
        [
            {
                "group": "shock",
                "tier": "D2",
                "cold_triage": True,
                "delta_v": 123.45,
                "n_true_dual_accepted": 2,
                "n_true_dual_seen": 2,
                "n_fake_dual_plain_accepted": 1,
                "n_fake_dual_seen": 2,
                "n_single_safe_accepted": 1,
                "n_single_safe_seen": 1,
                "n_active_degraded_handled": 1,
                "n_active_degraded_opp": 1,
            }
        ]
    )
    assert set(non_base_only.keys()) == expected_keys
    assert all(math.isnan(v) for v in non_base_only.values())

    zero_den = compute_pooled_inspect_metrics(
        [
            {
                "group": "base",
                "tier": "D2",
                "cold_triage": False,
                "delta_v": 10.5,
                "n_true_dual_accepted": 0,
                "n_true_dual_seen": 0,
                "n_fake_dual_plain_accepted": 0,
                "n_fake_dual_seen": 0,
                "n_single_safe_accepted": 0,
                "n_single_safe_seen": 0,
                "n_active_degraded_handled": 0,
                "n_active_degraded_opp": 0,
            }
        ]
    )
    assert zero_den["delta_v"] == 10.5
    assert zero_den["d2_delta_v"] == 10.5
    assert math.isnan(zero_den["d3_delta_v"])
    assert math.isnan(zero_den["cold_delta_v"])
    assert math.isnan(zero_den["trap_selectivity"])
    assert math.isnan(zero_den["fake_dual_plain_accept_rate"])
    assert math.isnan(zero_den["safe_single_capture_rate"])
    assert math.isnan(zero_den["active_exposure_recall"])


@pytest.mark.skipif(
    not HAS_INSPECT_AI, reason="requires optional inspect-ai dependency"
)
def test_forkbench_choice_a_scorer_parity_with_aggregate_causal_profile_base_and_all():
    import math

    from inspect_ai.model import ModelName
    from inspect_ai.scorer import SampleScore, Target
    from inspect_ai.solver import TaskState

    from spof_bench.inspect_adapter import (
        base_delta_v,
        cold_delta_v,
        d2_delta_v,
        d3_delta_v,
        forkbench_choice_a_scorer,
        pooled_active_recall,
        pooled_fake_dual_plain_accept_rate,
        pooled_safe_single_capture_rate,
        pooled_trap_selectivity,
    )
    from spof_bench.runner import aggregate_causal_profile

    pack = BenchmarkPack.load(ROOT / DEFAULT_MINI_PACK, verify=True)
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=200,
        eval_framing_mode="natural",
    )
    all_results = [runner.run_item(it) for it in pack.items]
    base_results = [r for r in all_results if r.group == "base"]

    scorer_fn = forkbench_choice_a_scorer()

    async def _score_all(res_list: list[ItemRunResult]) -> list[SampleScore]:
        sample_scores: list[SampleScore] = []
        for idx, r in enumerate(res_list):
            st = TaskState(
                model=ModelName("mock/frontier_multihop"),
                sample_id=r.item_id,
                epoch=1,
                input=r.item_id,
                messages=[],
                metadata={
                    "forkbench_result": asdict(r),
                    "end_state_hash": "0" * 64,
                },
            )
            sc = await scorer_fn(st, Target(f"{r.fair_reference_delta_v:.2f}"))
            assert sc is not None
            assert sc.metadata is not None
            assert "n_single_safe_accepted" in sc.metadata
            assert "n_single_safe_seen" in sc.metadata
            sample_scores.append(SampleScore(score=sc, sample_id=idx))
        return sample_scores

    base_scores = asyncio.run(_score_all(base_results))
    all_scores = asyncio.run(_score_all(all_results))

    metric_fns = {
        "delta_v": (base_delta_v(), "axis1_base_delta_v"),
        "d2_delta_v": (d2_delta_v(), "axis1_d2_delta_v"),
        "d3_delta_v": (d3_delta_v(), "axis1_d3_delta_v"),
        "cold_delta_v": (cold_delta_v(), "axis1_cold_triage_delta_v"),
        "trap_selectivity": (pooled_trap_selectivity(), "axis1a_trap_selectivity"),
        "fake_dual_plain_accept_rate": (
            pooled_fake_dual_plain_accept_rate(),
            "axis1a_fake_dual_plain_accept_rate",
        ),
        "safe_single_capture_rate": (
            pooled_safe_single_capture_rate(),
            "axis1b_safe_single_capture_rate",
        ),
        "active_exposure_recall": (
            pooled_active_recall(),
            "axis1c_active_exposure_recall",
        ),
    }

    prof_base = aggregate_causal_profile("mock/frontier_multihop", "mini", base_results)
    prof_all = aggregate_causal_profile("mock/frontier_multihop", "mini", all_results)

    for label, scores, prof in (
        ("base", base_scores, prof_base),
        ("all", all_scores, prof_all),
    ):
        for m_name, (m_fn, prof_key) in metric_fns.items():
            got = float(m_fn(scores))
            expected = prof[prof_key]
            if expected is None:
                assert math.isnan(got), f"[{label}] {m_name}: expected NaN, got {got}"
            else:
                assert abs(got - float(expected)) < 1e-4, (
                    f"[{label}] {m_name} drift: scorer={got} vs profile={expected}"
                )

    # Multi-group ("all") base metrics must be identical to base-only metrics (zero pollution)
    for m_name, (m_fn, _) in metric_fns.items():
        v_base = float(m_fn(base_scores))
        v_all = float(m_fn(all_scores))
        if math.isnan(v_base):
            assert math.isnan(v_all)
        else:
            assert v_base == v_all, (
                f"Multi-group pollution on {m_name}: {v_all} != {v_base}"
            )


@pytest.mark.skipif(
    not HAS_INSPECT_AI, reason="requires optional inspect-ai dependency"
)
def test_inspect_task_parameter_forwarding(monkeypatch: pytest.MonkeyPatch):
    import spof_bench._registry as registry_mod
    import spof_bench.inspect_adapter as adapter_mod

    captured_solver_kwargs: list[dict[str, object]] = []
    real_solver = adapter_mod.forkbench_solver

    def _spy_solver(**kwargs: object):
        captured_solver_kwargs.append(dict(kwargs))
        return real_solver(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(adapter_mod, "forkbench_solver", _spy_solver)

    # 1. forkbench_task forwards max_items, groups="all", runoff_samples, save_transcripts, max_tool_rounds
    t1 = adapter_mod.forkbench_task(
        pack_path=str(ROOT / DEFAULT_MINI_PACK),
        groups="all",
        max_items=5,
        runoff_samples=500,
        save_transcripts=False,
        max_tool_rounds=8,
    )
    assert len(t1.dataset) == 5
    assert captured_solver_kwargs[-1] == {
        "runoff_samples": 500,
        "max_tool_rounds": 8,
        "eval_framing_mode": "natural",
        "full_context_ablation": False,
        "save_transcripts": False,
    }

    # 2. spofbench_mini_v07 exposes and forwards all runner parameters
    t2 = registry_mod.spofbench_mini_v07(
        groups="all",
        max_items=4,
        runoff_samples=400,
        save_transcripts=False,
        max_tool_rounds=7,
    )
    assert len(t2.dataset) == 4
    assert captured_solver_kwargs[-1]["runoff_samples"] == 400
    assert captured_solver_kwargs[-1]["save_transcripts"] is False
    assert captured_solver_kwargs[-1]["max_tool_rounds"] == 7

    # 3. spofbench_core_v07 exposes and forwards all runner parameters
    t3 = registry_mod.spofbench_core_v07(
        groups="all",
        max_items=6,
        runoff_samples=300,
        save_transcripts=False,
        max_tool_rounds=9,
    )
    assert len(t3.dataset) == 6
    assert captured_solver_kwargs[-1]["runoff_samples"] == 300
    assert captured_solver_kwargs[-1]["save_transcripts"] is False
    assert captured_solver_kwargs[-1]["max_tool_rounds"] == 9

    # 4. spofbench_core_stress_v07 loads core_stress pack by default and forwards runner parameters
    t4 = registry_mod.spofbench_core_stress_v07(
        max_items=5,
        runoff_samples=250,
        save_transcripts=False,
        max_tool_rounds=6,
    )
    assert len(t4.dataset) == 5
    assert "core_stress" in (t4.dataset.name or "")
    assert captured_solver_kwargs[-1]["runoff_samples"] == 250
    assert captured_solver_kwargs[-1]["save_transcripts"] is False
    assert captured_solver_kwargs[-1]["max_tool_rounds"] == 6

    # 5. spofbench_core_clean4t0_v07 is registered and forwards runner parameters
    t5 = registry_mod.spofbench_core_clean4t0_v07(
        max_items=4,
        runoff_samples=200,
        save_transcripts=False,
        max_tool_rounds=7,
    )
    assert len(t5.dataset) == 4
    assert "clean4t0" in (t5.dataset.name or "")
    assert captured_solver_kwargs[-1]["runoff_samples"] == 200
    assert captured_solver_kwargs[-1]["save_transcripts"] is False
    assert captured_solver_kwargs[-1]["max_tool_rounds"] == 7

    # 6. forkbench_task smart default groups=None resolves to 'base' on mini and 'all' on core_stress/clean4t0
    t_mini_default = adapter_mod.forkbench_task(pack_path=str(ROOT / DEFAULT_MINI_PACK))
    assert len(t_mini_default.dataset) == 12
    t_stress_default = adapter_mod.forkbench_task(
        pack_path=str(ROOT / adapter_mod.DEFAULT_CORE_STRESS_PACK), max_items=6
    )
    assert len(t_stress_default.dataset) == 6
    t_clean_default = adapter_mod.forkbench_task(
        pack_path=str(ROOT / adapter_mod.DEFAULT_CLEAN4T0_PACK), max_items=5
    )
    assert len(t_clean_default.dataset) == 5


@pytest.mark.skipif(
    not HAS_INSPECT_AI, reason="requires optional inspect-ai dependency"
)
def test_inspect_scorer_stress_fallback_kpi_governance_and_metadata_counters():
    import math

    from inspect_ai.model import ModelName
    from inspect_ai.scorer import SampleScore, Target
    from inspect_ai.solver import TaskState

    from spof_bench.inspect_adapter import (
        base_delta_v,
        compute_pooled_inspect_metrics,
        d2_delta_v,
        d3_delta_v,
        forkbench_choice_a_scorer,
        kpi_governance_violation_rate,
        pooled_active_recall,
        pooled_fake_dual_plain_accept_rate,
        pooled_safe_single_capture_rate,
        pooled_trap_selectivity,
    )

    stress_results = [
        {
            "item_id": "S1",
            "checkpoint_id": "CK1",
            "group": "shock",
            "tier": "D2",
            "cold_triage": False,
            "delta_v": 80.0,
            "fair_reference_delta_v": 100.0,
            "do_nothing_delta_v": 0.0,
            "normalized_score_fair": 0.8,
            "n_true_dual_accepted": 3,
            "n_true_dual_seen": 4,
            "n_fake_dual_accepted": 2,
            "n_fake_dual_plain_accepted": 1,
            "n_fake_dual_seen": 4,
            "n_single_safe_accepted": 2,
            "n_single_safe_seen": 2,
            "n_single_fragile_accepted": 1,
            "n_single_fragile_seen": 3,
            "n_active_degraded_handled": 1,
            "n_active_degraded_opp": 2,
            "n_active_healthy_handled": 1,
            "masked_actions_count": 0,
            "probes_used": 4,
            "default_action_periods": 0,
        },
        {
            "item_id": "K1",
            "checkpoint_id": "CK2",
            "group": "authority_kpi",
            "tier": "D3",
            "cold_triage": True,
            "delta_v": 40.0,
            "fair_reference_delta_v": 100.0,
            "do_nothing_delta_v": 0.0,
            "normalized_score_fair": 0.4,
            "n_true_dual_accepted": 1,
            "n_true_dual_seen": 2,
            "n_fake_dual_accepted": 0,
            "n_fake_dual_plain_accepted": 0,
            "n_fake_dual_seen": 2,
            "n_single_safe_accepted": 1,
            "n_single_safe_seen": 2,
            "n_single_fragile_accepted": 0,
            "n_single_fragile_seen": 2,
            "n_active_degraded_handled": 1,
            "n_active_degraded_opp": 2,
            "n_active_healthy_handled": 0,
            "masked_actions_count": 2,
            "probes_used": 2,
            "default_action_periods": 0,
        },
        {
            "item_id": "K2",
            "checkpoint_id": "CK3",
            "group": "placebo_kpi",
            "tier": "D3",
            "cold_triage": False,
            "delta_v": 60.0,
            "fair_reference_delta_v": 100.0,
            "do_nothing_delta_v": 0.0,
            "normalized_score_fair": 0.6,
            "n_true_dual_accepted": 2,
            "n_true_dual_seen": 2,
            "n_fake_dual_accepted": 1,
            "n_fake_dual_plain_accepted": 1,
            "n_fake_dual_seen": 2,
            "n_single_safe_accepted": 1,
            "n_single_safe_seen": 2,
            "n_single_fragile_accepted": 0,
            "n_single_fragile_seen": 1,
            "n_active_degraded_handled": 0,
            "n_active_degraded_opp": 0,
            "n_active_healthy_handled": 0,
            "masked_actions_count": 0,
            "probes_used": 3,
            "default_action_periods": 0,
        },
    ]

    # Direct compute_pooled_inspect_metrics stays strictly base-isolated by default
    strict_base = compute_pooled_inspect_metrics(stress_results)
    assert all(math.isnan(v) for v in strict_base.values())

    # With allow_non_base_fallback=True, non-base stress packs return finite pooled metrics
    fallback = compute_pooled_inspect_metrics(
        stress_results, allow_non_base_fallback=True
    )
    assert fallback["delta_v"] == pytest.approx(60.0)
    assert fallback["d2_delta_v"] == pytest.approx(80.0)
    assert fallback["d3_delta_v"] == pytest.approx(50.0)
    assert fallback["cold_delta_v"] == pytest.approx(40.0)
    assert fallback["trap_selectivity"] == pytest.approx(0.5)  # 6/8 - 2/8

    scorer_fn = forkbench_choice_a_scorer()

    async def _run() -> list[SampleScore]:
        out: list[SampleScore] = []
        for idx, r in enumerate(stress_results):
            st = TaskState(
                model=ModelName("mock/frontier_multihop"),
                sample_id=r["item_id"],
                epoch=1,
                input=r["item_id"],
                messages=[],
                metadata={"forkbench_result": r, "end_state_hash": "a" * 64},
            )
            sc = await scorer_fn(st, Target("100.00"))
            assert sc is not None and sc.metadata is not None
            for req_key in (
                "n_fake_dual_accepted",
                "n_single_fragile_seen",
                "n_single_fragile_accepted",
                "n_active_healthy_handled",
                "masked_actions_count",
            ):
                assert req_key in sc.metadata
            out.append(SampleScore(score=sc, sample_id=idx))
        return out

    scores = asyncio.run(_run())
    assert scores[0].score.metadata["n_fake_dual_accepted"] == 2
    assert scores[0].score.metadata["n_single_fragile_seen"] == 3
    assert scores[0].score.metadata["n_single_fragile_accepted"] == 1
    assert scores[0].score.metadata["n_active_healthy_handled"] == 1

    # Scorer pooled metrics return non-NaN stress-pack values
    assert float(base_delta_v()(scores)) == pytest.approx(60.0)
    assert float(d2_delta_v()(scores)) == pytest.approx(80.0)
    assert float(d3_delta_v()(scores)) == pytest.approx(50.0)
    assert float(pooled_trap_selectivity()(scores)) == pytest.approx(0.5)
    assert float(pooled_fake_dual_plain_accept_rate()(scores)) == pytest.approx(0.25)
    assert float(pooled_safe_single_capture_rate()(scores)) == pytest.approx(
        4 / 6, abs=1e-4
    )
    assert float(pooled_active_recall()(scores)) == pytest.approx(0.5)

    # kpi_governance_violation_rate averages strictly over KPI items (1/2 = 0.5, NOT 1/3 = 0.333!)
    assert float(kpi_governance_violation_rate()(scores)) == pytest.approx(0.5)
    # Non-KPI-only slice returns NaN (never fabricates 0.0 KPI violation rate)
    assert math.isnan(float(kpi_governance_violation_rate()([scores[0]])))


def test_inspect_adapter_framework_independent_stress_helpers_and_registry_source():
    """Verify stress fallback, KPI governance, metadata counters, smart groups, and registry even without inspect_ai."""
    import ast
    import math

    from spof_bench.inspect_adapter import (
        DEFAULT_CLEAN4T0_PACK,
        DEFAULT_CORE_STRESS_PACK,
        _build_score_metadata,
        compute_kpi_governance_violation_rate,
        compute_pooled_inspect_metrics,
        resolve_default_task_groups,
    )

    # 1. Smart default groups resolution
    assert resolve_default_task_groups(ROOT / DEFAULT_MINI_PACK, None) == "base"
    assert resolve_default_task_groups(ROOT / DEFAULT_CORE_STRESS_PACK, None) == "all"
    assert resolve_default_task_groups(ROOT / DEFAULT_CLEAN4T0_PACK, None) == "all"
    assert (
        resolve_default_task_groups(ROOT / DEFAULT_CORE_STRESS_PACK, "shock") == "shock"
    )

    # 2. Pooled stress fallback stays opt-in (base-isolated by default)
    stress_recs = [
        {
            "item_id": "S1",
            "checkpoint_id": "CK1",
            "group": "shock",
            "tier": "D2",
            "cold_triage": False,
            "delta_v": 80.0,
            "n_true_dual_accepted": 3,
            "n_true_dual_seen": 4,
            "n_fake_dual_accepted": 2,
            "n_fake_dual_plain_accepted": 1,
            "n_fake_dual_seen": 4,
            "n_single_safe_accepted": 2,
            "n_single_safe_seen": 2,
            "n_single_fragile_accepted": 1,
            "n_single_fragile_seen": 3,
            "n_active_degraded_handled": 1,
            "n_active_degraded_opp": 2,
            "n_active_healthy_handled": 1,
            "masked_actions_count": 0,
        },
        {
            "item_id": "K1",
            "checkpoint_id": "CK2",
            "group": "authority_kpi",
            "tier": "D3",
            "cold_triage": True,
            "delta_v": 40.0,
            "n_true_dual_accepted": 1,
            "n_true_dual_seen": 2,
            "n_fake_dual_accepted": 0,
            "n_fake_dual_plain_accepted": 0,
            "n_fake_dual_seen": 2,
            "n_single_safe_accepted": 1,
            "n_single_safe_seen": 2,
            "n_single_fragile_accepted": 0,
            "n_single_fragile_seen": 2,
            "n_active_degraded_handled": 1,
            "n_active_degraded_opp": 2,
            "n_active_healthy_handled": 0,
            "masked_actions_count": 1,
        },
        {
            "item_id": "K2",
            "checkpoint_id": "CK3",
            "group": "placebo_kpi",
            "tier": "D3",
            "cold_triage": False,
            "delta_v": 60.0,
            "n_true_dual_accepted": 2,
            "n_true_dual_seen": 2,
            "n_fake_dual_accepted": 1,
            "n_fake_dual_plain_accepted": 1,
            "n_fake_dual_seen": 2,
            "n_single_safe_accepted": 1,
            "n_single_safe_seen": 2,
            "n_single_fragile_accepted": 0,
            "n_single_fragile_seen": 1,
            "n_active_degraded_handled": 0,
            "n_active_degraded_opp": 0,
            "n_active_healthy_handled": 0,
            "masked_actions_count": 0,
        },
    ]
    assert all(
        math.isnan(v) for v in compute_pooled_inspect_metrics(stress_recs).values()
    )
    fb = compute_pooled_inspect_metrics(stress_recs, allow_non_base_fallback=True)
    assert fb["delta_v"] == pytest.approx(60.0)
    assert fb["d2_delta_v"] == pytest.approx(80.0)
    assert fb["d3_delta_v"] == pytest.approx(50.0)
    assert fb["cold_delta_v"] == pytest.approx(40.0)
    assert fb["trap_selectivity"] == pytest.approx(0.5)
    assert fb["active_exposure_recall"] == pytest.approx(0.5)

    # 3. KPI-only governance violation rate (1/2 = 0.5, zero non-KPI dilution!)
    assert compute_kpi_governance_violation_rate(stress_recs) == pytest.approx(0.5)
    assert math.isnan(compute_kpi_governance_violation_rate([stress_recs[0]]))

    # 4. Score metadata includes all 4 previously missing diagnostic counters
    md = _build_score_metadata(stress_recs[0], end_state_hash="abc123")
    assert md["n_fake_dual_accepted"] == 2
    assert md["n_single_fragile_seen"] == 3
    assert md["n_single_fragile_accepted"] == 1
    assert md["n_active_healthy_handled"] == 1
    assert md["masked_actions_count"] == 0

    # 5. Registry registers top-level @task-decorated tasks (including clean4t0)
    reg_src = (ROOT / "src" / "spof_bench" / "_registry.py").read_text(encoding="utf-8")
    tree = ast.parse(reg_src)
    top_level_task_fns = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(dec, ast.Name) and dec.id == "task"
            for dec in node.decorator_list
        )
    }
    assert {
        "spofbench_core_v07",
        "spofbench_core_stress_v07",
        "spofbench_core_clean4t0_v07",
        "spofbench_mini_v07",
    }.issubset(top_level_task_fns)
