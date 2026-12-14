"""Unit tests for packaging metadata & UK AISI Inspect AI adapter (`inspect_adapter.py`)."""

from __future__ import annotations

import asyncio
import tomllib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.inspect_adapter import (
    DEFAULT_CORE_PACK,
    DEFAULT_MINI_PACK,
    _from_inspect_output,
    build_sample_records,
    fork_item_from_dict,
    fork_item_to_dict,
    run_fork_item_async,
    score_result_payload,
)
from forkbench.runner import BenchmarkRunner, MockPersonaBackend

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

