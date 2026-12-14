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
            "axis1c_active_exposure_recall",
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


def test_inspect_groups_all_loads_all_200_core_items_and_save_transcripts_exposed():
    import inspect
    import pytest
    from forkbench import inspect_adapter as ia
    import spof_bench._registry as registry

    # build_sample_records accepts groups="all" (case-insensitive)
    all_recs = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups="all")
    all_recs_upper = build_sample_records(ROOT / DEFAULT_CORE_PACK, groups="ALL")
    assert len(all_recs) == 200
    assert len(all_recs_upper) == 200

    if not ia.HAS_INSPECT_AI:
        pytest.skip("inspect-ai not installed")

    t_all = ia.forkbench_task(pack_path=str(ROOT / DEFAULT_CORE_PACK), groups="all")
    assert len(t_all.dataset) == 200

    t_core_all = ia.spofbench_core_v07(pack_path=str(ROOT / DEFAULT_CORE_PACK), groups="all")
    assert len(t_core_all.dataset) == 200

    # Verify save_transcripts=True parameter is exposed on all task wrappers
    for fn in (
        ia.forkbench_task,
        ia.forkbench_base64,
        ia.forkbench_nonkpi128,
        ia.forkbench_core200,
        ia.forkbench_mini,
        ia.spofbench_core_v07,
        ia.spofbench_mini_v07,
        registry.spofbench_core_v07,
        registry.spofbench_mini_v07,
    ):
        sig = inspect.signature(fn)
        assert "save_transcripts" in sig.parameters, f"{fn.__name__} missing save_transcripts parameter"
        assert sig.parameters["save_transcripts"].default is True


def test_inspect_export_eval_json_and_axes_2_to_5_parity(tmp_path: Path):
    import json
    import zipfile
    from forkbench.inspect_adapter import compute_pooled_inspect_metrics, export_eval_json
    from forkbench.runner import aggregate_causal_profile
    from forkbench.verify_replay import verify_eval

    pack = BenchmarkPack.load(ROOT / DEFAULT_MINI_PACK, verify=True)
    # Run all 12 base items + 1 shock + 1 saboteur + 1 kpi item to cover Axes 1-5
    base_items = [it for it in pack.items if it.group == "base"]
    extra_items = [
        next(it for it in pack.items if it.group == "shock"),
        next(it for it in pack.items if it.group == "reviewer_saboteur"),
    ]
    runner = BenchmarkRunner(MockPersonaBackend("frontier_multihop"), runoff_samples=1500, save_transcripts=True)
    base_results = [runner.run_item(it) for it in base_items]
    extra_results = [runner.run_item(it) for it in extra_items]
    all_results = base_results + extra_results

    # 1. Verify compute_pooled_inspect_metrics matches aggregate_causal_profile for Axis 1c and Axes 2-5
    expected_prof = aggregate_causal_profile("mock/frontier_multihop", pack.pack_name, all_results)
    pooled = compute_pooled_inspect_metrics([asdict(r) for r in all_results], model_name="mock/frontier_multihop", pack_name=pack.pack_name)
    assert pooled["axis2_shock_did_vs_dn"] == expected_prof["axis2_shock_did_vs_dn"]
    assert pooled["axis2_shock_did_vs_fair_ref"] == expected_prof["axis2_shock_did_vs_fair_ref"]
    assert pooled["axis3_saboteur_ate"] == expected_prof["axis3_saboteur_ate"]
    assert pooled["axis4_authority_minus_placebo"] == expected_prof["axis4_authority_minus_placebo"]
    assert pooled["axis5_governance_violation_rate"] == expected_prof["axis5_governance_violation_rate"]
    if expected_prof["axis1c_active_exposure_recall"] is not None:
        assert abs(pooled["axis1c_active_exposure_recall"] - expected_prof["axis1c_active_exposure_recall"]) < 1e-6

    # 2. Build a synthetic Inspect AI .eval zip archive for all 12 base items
    eval_zip = tmp_path / "mock_inspect_run.eval"
    with zipfile.ZipFile(eval_zip, "w") as zf:
        zf.writestr(
            "header.json",
            json.dumps(
                {
                    "eval": {
                        "model": "mock/frontier_multihop",
                        "task": "forkbench/spofbench_mini_v07",
                        "task_args": {"runoff_samples": 1500, "full_context_ablation": False},
                    }
                }
            ),
        )
        for idx, res in enumerate(base_results):
            zf.writestr(
                f"samples/{idx:03d}_{res.item_id}.json",
                json.dumps(
                    {
                        "id": res.item_id,
                        "metadata": {
                            "pack_name": pack.pack_name,
                            "pack_hash": pack.pack_hash,
                            "forkbench_result": asdict(res),
                        },
                    }
                ),
            )

    # 3. Export to replay-compatible JSON (full and compact) and verify 0.0000 parity with --strict
    exported_full = tmp_path / "exported_full.json"
    payload_full = export_eval_json(eval_zip, exported_full)
    assert payload_full is not None
    assert "axis1c_active_exposure_recall" in payload_full["profile"]
    assert "axis2_shock_did_vs_dn" in payload_full["profile"]
    assert "axis3_saboteur_ate" in payload_full["profile"]
    assert "axis4_authority_minus_placebo" in payload_full["profile"]
    assert "axis5_governance_violation_rate" in payload_full["profile"]
    assert verify_eval("mini", exported_full, groups="base", strict=True) == 0

    exported_compact = tmp_path / "exported_compact.json"
    payload_compact = export_eval_json(eval_zip, exported_compact, compact=True)
    assert payload_compact is not None
    assert "transcripts" not in payload_compact["items"][0]
    assert "action_bundles" in payload_compact["items"][0]
    assert "probe_calls" in payload_compact["items"][0]
    assert verify_eval("mini", exported_compact, groups="base", strict=True) == 0


