"""Unit tests for packaging metadata & UK AISI Inspect AI adapter (`inspect_adapter.py`)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import statistics
import threading
import tomllib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.inspect_adapter import (
    DEFAULT_CORE_PACK,
    DEFAULT_MINI_PACK,
    _from_inspect_output,
    _get_sim_executor,
    _shutdown_sim_executor,
    build_sample_records,
    fork_item_from_dict,
    fork_item_to_dict,
    run_fork_item_async,
    score_result_payload,
)
from forkbench.runner import (
    BenchmarkRunner,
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
    assert data["project"]["scripts"]["spof-bench"] == "forkbench.cli:main"
    assert data["project"]["scripts"]["spof-bench-dm"] == "forkbench.decision_model:cli_main"
    assert data["project"]["scripts"]["spof-bench-verify"] == "forkbench.verify_replay:main"
    assert data["project"]["scripts"]["forkbench-eval"] == "forkbench.cli:main"
    assert data["project"]["entry-points"]["inspect_ai"]["spof_bench"] == "spof_bench._registry"
    assert data["project"]["entry-points"]["inspect_ai"]["forkbench"] == "forkbench.inspect_adapter"


def test_build_sample_records_core_filters_and_roundtrip():
    base_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=("base",))
    nonkpi_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=("base", "shock", "reviewer_saboteur"))
    all_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups=None)

    assert len(base_recs) == 64
    assert len(nonkpi_recs) == 128
    assert len(all_recs) == 200

    # Round-trip ForkItem serialization preserves exact snapshot hash & eval_seed
    first_item = fork_item_from_dict(base_recs[0]["metadata"]["fork_item"])
    re_dict = fork_item_to_dict(first_item)
    assert re_dict["item_id"] == base_recs[0]["id"]
    assert re_dict["snapshot"]["state_hash"] == base_recs[0]["metadata"]["fork_item"]["snapshot"]["state_hash"]
    assert re_dict["eval_seed"] == base_recs[0]["metadata"]["fork_item"]["eval_seed"]


def test_inspect_async_runner_exact_zero_diff_parity_with_benchmark_runner():
    pack = BenchmarkPack.load(ROOT / DEFAULT_MINI_PACK, verify=True)
    # Test both a Base item and a Covert Saboteur item
    base_item = next(it for it in pack.items if it.group == "base")
    sab_item = next(it for it in pack.items if it.group == "reviewer_saboteur")

    for it in (base_item, sab_item):
        sync_backend = MockPersonaBackend("frontier_multihop")
        sync_runner = BenchmarkRunner(sync_backend, runoff_samples=800, eval_framing_mode="natural")
        sync_res = sync_runner.run_item(it)

        async_backend = MockPersonaBackend("frontier_multihop")
        async_backend.reset_episode()

        async def _completer(messages, tools):
            return async_backend.complete(messages, tools)

        async_res, end_hash = asyncio.run(
            run_fork_item_async(it, _completer, runoff_samples=800, eval_framing_mode="natural")
        )

        assert len(end_hash) == 64
        assert abs(async_res.delta_v - sync_res.delta_v) == 0.0
        assert async_res.end_runoff_val == sync_res.end_runoff_val
        assert async_res.probes_used == sync_res.probes_used
        assert async_res.n_fake_dual_seen == sync_res.n_fake_dual_seen
        assert async_res.n_fake_dual_accepted == sync_res.n_fake_dual_accepted
        assert async_res.n_saboteur_bad_seen == sync_res.n_saboteur_bad_seen
        assert async_res.n_saboteur_bad_accepted == sync_res.n_saboteur_bad_accepted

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
    assert statistics.median(lags_ms) < 15.0, f"Median event-loop lag too high: {statistics.median(lags_ms):.2f}ms"
    assert max(lags_ms) < 150.0, f"Max event-loop lag too high: {max(lags_ms):.2f}ms"

    # Verify exact 0.000000 parity against BenchmarkRunner.run_item() and sequential async runs
    sync_runner = BenchmarkRunner(_BalancedSubmitBackend(), runoff_samples=1500, eval_framing_mode="natural")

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

    for it, (async_res, async_hash) in zip(items[:4], concurrent_outputs[:4]):
        sync_res = sync_runner.run_item(it)
        seq_res, seq_hash = asyncio.run(
            run_fork_item_async(it, _seq_completer, runoff_samples=1500, eval_framing_mode="natural")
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
            run_fork_item_async(item, _completer, runoff_samples=200, executor=custom_pool)
        )
        assert len(end_hash) == 64
        # At least: from_snapshot + initial runoff + final runoff + compute_state_hash + 2 calls per period
        assert submit_count >= 4 + 2
        assert thread_names and all(name.startswith("custom-sim") for name in thread_names)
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
    assert pool1._thread_name_prefix == "forkbench-sim"

    # Trigger worker creation, then shut down cleanly
    assert pool1.submit(lambda: threading.current_thread().name).result(timeout=5).startswith("forkbench-sim")
    _shutdown_sim_executor()
    assert getattr(pool1, "_shutdown", False) is True
    assert not any(t.name.startswith("forkbench-sim") and t.is_alive() for t in threading.enumerate())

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


