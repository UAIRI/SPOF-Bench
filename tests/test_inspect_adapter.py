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
        data["project"]["scripts"]["spof-bench-privacy-check"]
        == "spof_bench.privacy:main"
    )
    assert data["project"]["scripts"]["forkbench-eval"] == "spof_bench.cli:main"
    assert (
        data["project"]["entry-points"]["inspect_ai"]["spof_bench"]
        == "spof_bench._registry"
    )
    assert (
        data["project"]["entry-points"]["inspect_ai"]["forkbench"]
        == "forkbench.inspect_adapter"
    )


def test_build_sample_records_core_filters_and_roundtrip():
    default_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=None)
    base_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=("base",))
    nonkpi_recs = build_sample_records(
        ROOT / DEFAULT_CORE_PACK, groups=("base", "shock", "reviewer_saboteur")
    )
    all_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=("all",))

    assert len(default_recs) == 64
    assert len(base_recs) == 64
    assert len(nonkpi_recs) == 128
    assert len(all_recs) == 232

    # Round-trip ForkItem serialization preserves exact snapshot hash & eval_seed
    first_item = fork_item_from_dict(base_recs[0]["metadata"]["fork_item"])
    re_dict = fork_item_to_dict(first_item)
    assert re_dict["item_id"] == base_recs[0]["id"]
    assert (
        re_dict["snapshot"]["state_hash"]
        == base_recs[0]["metadata"]["fork_item"]["snapshot"]["state_hash"]
    )
    assert re_dict["eval_seed"] == base_recs[0]["metadata"]["fork_item"]["eval_seed"]


def test_build_sample_records_core_stress_and_group_validation():
    all_stress = build_sample_records("core_stress", groups=("all",))
    default_stress = build_sample_records("core_stress", groups=None)
    assert len(all_stress) == 168
    assert len(default_stress) == 168

    with pytest.raises(ValueError, match="Unknown group"):
        build_sample_records("core_stress", groups=("base",))

    with pytest.raises(ValueError, match="Unknown group"):
        build_sample_records("core", groups=("nonexistent_group",))

    with pytest.raises(ValueError, match="at least one group"):
        build_sample_records("core", groups=())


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
    assert resp.usage.prompt_tokens == 1200
    assert resp.usage.cached_prompt_tokens == 600
    assert resp.usage.cache_creation_tokens == 100
    assert resp.usage.completion_tokens == 350
    assert resp.usage.reasoning_tokens == 200


def test_spof_bench_namespace_and_registry_importable():
    import spof_bench
    import spof_bench._registry as registry

    assert isinstance(spof_bench.__version__, str) and len(spof_bench.__version__) > 0
    assert callable(spof_bench.verify_eval)
    assert callable(spof_bench.resolve_pack_path)
    assert hasattr(registry, "forkbench_task")
    if HAS_INSPECT_AI:
        assert hasattr(registry, "spofbench_core_stress_v07")
        stress_task = registry.spofbench_core_stress_v07()
        assert len(stress_task.dataset) == 168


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
    # (median >20 ms). Offloading keeps median lag near ~1 ms and max lag well below 150 ms.
    assert len(lags_ms) >= 20
    assert statistics.median(lags_ms) < 15.0, (
        f"Median event-loop lag too high: {statistics.median(lags_ms):.2f}ms"
    )
    assert max(lags_ms) < 150.0, f"Max event-loop lag too high: {max(lags_ms):.2f}ms"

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
