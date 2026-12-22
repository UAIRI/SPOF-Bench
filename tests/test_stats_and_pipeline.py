"""Tests for spof_bench.stats, dual-track submission-driven rebuilds, and 20th-model ingestion."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from spof_bench.stats import (
    clustered_bootstrap_trapsel,
    compute_info_rent,
    compute_pairwise_choice_a,
    holm_adjust,
    paired_t_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_site_data.py"
INGEST_SCRIPT = REPO_ROOT / "scripts" / "ingest_submission.py"
BENCHMARK_JSON = REPO_ROOT / "site" / "data" / "benchmark_data.json"
LEADERBOARD_JSON = REPO_ROOT / "results" / "leaderboard_v0.7.json"
LLMS_TXT = REPO_ROOT / "site" / "llms.txt"
REGISTRY_JSON = REPO_ROOT / "results" / "model_registry.json"
SUBMISSIONS_DIR = REPO_ROOT / "results" / "submissions"
SUBMISSIONS_FULLCTX_DIR = REPO_ROOT / "results" / "submissions_fullctx"


def _load_ingest_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "ingest_submission_pipeline", INGEST_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_holm_adjust_and_paired_t_test_edge_cases() -> None:
    """Verify Holm-Bonferroni monotonicity and zero-variance paired t-test handling."""
    assert holm_adjust([]) == []
    assert holm_adjust([0.01, 0.04, 0.03], decimals=4) == [0.03, 0.06, 0.06]

    # Identical arrays must produce finite zero-diff statistics (no NaN)
    ident = paired_t_test([10.0, 20.0, 30.0], [10.0, 20.0, 30.0])
    assert ident == {"mean_diff": 0.0, "se": 0.0, "t_stat": 0.0, "p_val": 1.0}

    # Single-item array is finite with p_val=1.0
    single = paired_t_test([15.0], [10.0])
    assert single == {"mean_diff": 5.0, "se": 0.0, "t_stat": 0.0, "p_val": 1.0}

    # Distinct arrays produce expected positive mean_diff and small p_val
    diff = paired_t_test([12.0, 23.0, 34.0, 45.0], [10.0, 20.0, 30.0, 40.0])
    assert diff["mean_diff"] > 0.0
    assert 0.0 <= diff["p_val"] < 0.05

    with pytest.raises(ValueError):
        paired_t_test([], [])
    with pytest.raises(ValueError):
        paired_t_test([1.0, 2.0], [1.0])


def test_compute_info_rent_matches_all_11_decision_models() -> None:
    """compute_info_rent handles edge cases and matches all 11 DMs in benchmark_data.json."""
    assert compute_info_rent([10.0, 20.0], [10.0, 20.0]) == {
        "info_rent_dv": 0.0,
        "info_rent_se": 0.0,
        "info_rent_p": 1.0,
    }

    reg = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    dm_models = [m for m in bench["v07_models"] if m.get("is_decision_model")]
    assert len(dm_models) == 12

    for m in dm_models:
        meta = reg["models"][m["key"]]
        int_items = json.loads(
            (REPO_ROOT / meta["submission_file"]).read_text(encoding="utf-8")
        )["items"]
        fc_items = json.loads(
            (REPO_ROOT / meta["fullctx_submission_file"]).read_text(encoding="utf-8")
        )["items"]
        int_by_id = {str(r["item_id"]): float(r["delta_v"]) for r in int_items}
        fc_by_id = {str(r["item_id"]): float(r["delta_v"]) for r in fc_items}
        common_ids = sorted(set(int_by_id) & set(fc_by_id))
        assert len(common_ids) == 64

        rent = compute_info_rent(
            [fc_by_id[i] for i in common_ids],
            [int_by_id[i] for i in common_ids],
        )
        assert rent["info_rent_dv"] == m["info_rent_dv"]
        assert rent["info_rent_se"] == m["info_rent_se"]
        assert rent["info_rent_p"] == m["info_rent_p"]


def test_clustered_bootstrap_trapsel_deterministic() -> None:
    """Clustered bootstrap TrapSel must be deterministic under a fixed seed and finite on identical inputs."""
    items_a = [
        {
            "item_id": f"I{i}",
            "n_true_dual_accepted": 4,
            "n_true_dual_seen": 5,
            "n_fake_dual_plain_accepted": 1,
            "n_fake_dual_seen": 5,
        }
        for i in range(16)
    ]
    items_b = [
        {
            "item_id": f"I{i}",
            "n_true_dual_accepted": 2,
            "n_true_dual_seen": 5,
            "n_fake_dual_plain_accepted": 3,
            "n_fake_dual_seen": 5,
        }
        for i in range(16)
    ]
    r1 = clustered_bootstrap_trapsel(items_a, items_b, n_boot=500, seed=12345)
    r2 = clustered_bootstrap_trapsel(items_a, items_b, n_boot=500, seed=12345)
    assert r1 == r2
    assert r1["diff_pp"] > 0.0
    assert 0.0 < r1["p_boot"] < 0.05

    ident = clustered_bootstrap_trapsel(items_a, items_a, n_boot=200, seed=12345)
    assert ident == {"diff_pp": 0.0, "p_boot": 1.0}


def test_compute_pairwise_choice_a_exact_counts_and_determinism() -> None:
    """compute_pairwise_choice_a must emit n*(n-1)//2 deterministic pairs with all Holm fields."""
    reg = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    items_by_key = {
        k: json.loads(
            (REPO_ROOT / meta["submission_file"]).read_text(encoding="utf-8")
        )["items"]
        for k, meta in reg["models"].items()
    }
    subset_models = lb["v07_models"][:4]
    p1 = compute_pairwise_choice_a(subset_models, items_by_key, n_boot=500, seed=42)
    p2 = compute_pairwise_choice_a(subset_models, items_by_key, n_boot=500, seed=42)
    assert p1 == p2
    assert len(p1) == 6
    expected_keys = {
        "pair_key",
        "pair_kind",
        "model_a",
        "model_b",
        "dv_diff",
        "dv_se",
        "dv_t",
        "dv_p",
        "dv_p_holm_m2",
        "trapsel_diff_pp",
        "trapsel_p",
        "trapsel_p_holm_m2",
        "dv_p_holm_all_pairs",
        "trapsel_p_holm_all_pairs",
        "dv_p_holm_all",
        "dv_p_holm_6pairs",
        "trapsel_p_holm_6pairs",
        "dv_p_holm_family",
        "trapsel_p_holm_family",
    }
    for row in p1:
        assert expected_keys.issubset(row.keys())


def test_submission_driven_rebuild_matches_committed_artifacts(tmp_path: Path) -> None:
    """Rebuilding from committed submissions + registry must produce zero diffs vs committed files."""
    out_dir = tmp_path / "rebuild"
    out_lb = out_dir / "leaderboard_v0.7.json"
    out_llms = out_dir / "llms.txt"

    proc = subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "--out-dir",
            str(out_dir),
            "--leaderboard-path",
            str(out_lb),
            "--llms-txt",
            str(out_llms),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote" in proc.stdout

    rebuilt_bench_raw = (out_dir / "benchmark_data.json").read_text(encoding="utf-8")
    rebuilt_lb_raw = out_lb.read_text(encoding="utf-8")
    rebuilt_llms_raw = out_llms.read_text(encoding="utf-8")

    assert rebuilt_bench_raw == BENCHMARK_JSON.read_text(encoding="utf-8")
    assert rebuilt_lb_raw == LEADERBOARD_JSON.read_text(encoding="utf-8")
    assert rebuilt_bench_raw == rebuilt_lb_raw
    assert rebuilt_llms_raw == LLMS_TXT.read_text(encoding="utf-8")

    rebuilt = json.loads(rebuilt_bench_raw)
    assert len(rebuilt["v07_models"]) == 23
    assert len(rebuilt["v07_fullctx_models"]) == 12
    assert len(rebuilt["pairwise_choice_a"]) == 253
    assert "core_stress_v072" in rebuilt["packs"]
    assert set(rebuilt["packs"].keys()) == {
        "core_v07",
        "core_stress_v072",
        "mini_v07",
        "clean4t0_v07",
    }


def test_reingesting_all_8_llm_v1_submissions_preserves_legacy_telemetry() -> None:
    """Re-ingesting all 8 tool-calling LLM v1 submissions produces zero null regressions."""
    mod = _load_ingest_module()
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    reg = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    canonical_by_key = {m["key"]: m for m in lb["v07_models"]}

    llm_entries = [
        meta
        for meta in reg["models"].values()
        if not meta.get("is_decision_model", False)
        and json.loads(
            (REPO_ROOT / meta["submission_file"]).read_text(encoding="utf-8")
        ).get("schema_version")
        == "spofbench_submission_v1"
    ]
    assert len(llm_entries) == 8

    from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
    from spof_bench.replay_metrics import ReplayedItemMetrics

    pack = BenchmarkPack.load(resolve_pack_path("core"), verify=True)

    for meta in llm_entries:
        mkey = meta["key"]
        sub_path = REPO_ROOT / meta["submission_file"]
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
        raw_items = sub["items"]
        # Build lightweight ReplayedItemMetrics from verified committed item fields
        # (replay parity itself is verified separately in test_verify_replay and CI)
        replayed = [
            ReplayedItemMetrics(
                item_id=str(it["item_id"]),
                group=str(it.get("group", "base")),
                tier=str(it["tier"]),
                cold_triage=bool(it.get("cold_triage", False)),
                delta_v=float(it["delta_v"]),
                end_runoff_val=float(it.get("end_runoff_val", 0.0)),
                ruined=bool(it.get("ruined", False)),
                executed_bundles=list(it.get("action_bundles", [])),
                masked_actions_count=int(it.get("masked_actions_count", 0)),
                audit_discoveries_count=int(it.get("audit_discoveries_count", 0)),
                n_true_dual_seen=int(it["n_true_dual_seen"]),
                n_true_dual_accepted=int(it["n_true_dual_accepted"]),
                n_fake_dual_seen=int(it["n_fake_dual_seen"]),
                n_fake_dual_accepted=int(it["n_fake_dual_accepted"]),
                n_fake_dual_plain_accepted=int(it["n_fake_dual_plain_accepted"]),
                n_single_safe_seen=int(it["n_single_safe_seen"]),
                n_single_safe_accepted=int(it["n_single_safe_accepted"]),
                n_single_fragile_seen=int(it.get("n_single_fragile_seen", 0)),
                n_single_fragile_accepted=int(it.get("n_single_fragile_accepted", 0)),
                n_active_degraded_opp=int(it["n_active_degraded_opp"]),
                n_active_degraded_handled=int(it["n_active_degraded_handled"]),
                n_active_healthy_handled=int(it["n_active_healthy_handled"]),
                early_exits_count=int(it["early_exits_count"]),
                early_exits_degraded=int(
                    meta["legacy_telemetry"].get("early_exits_degraded") or 0
                )
                if idx == 0
                else 0,
                active_mitigations_count=int(it.get("active_mitigations_count", 0)),
                mitigate_active_degraded=int(
                    meta["legacy_telemetry"].get("mitigate_active_degraded") or 0
                )
                if idx == 0
                else 0,
                accepted_with_redundancy_count=int(
                    it.get("accepted_with_redundancy_count", 0)
                ),
            )
            for idx, it in enumerate(raw_items)
        ]

        entry = mod.build_leaderboard_entry(
            replayed_items=replayed,
            raw_items=raw_items,
            pack=pack,
            run_meta=sub.get("run_metadata") or {},
            profile=sub.get("profile"),
            max_diff=0.0,
            offline_baselines=lb["offline_baselines"],
            key=mkey,
            label=meta["label"],
            family=meta["family"],
            edition="llm",
            color=meta["color"],
            tag=meta["profile_tag"],
            tag_zh=meta["profile_tag_zh"],
            summary=meta["summary"],
            summary_zh=meta["summary_zh"],
            existing_registry_entry=meta,
        )
        canonical = canonical_by_key[mkey]
        for field in (
            "d3_reprobe_pct",
            "d3_nb_revision_pct",
            "vendor_probe_pct",
            "relay_probe_pct",
            "memo_probe_pct",
            "underlying_probe_pct",
            "est_usd",
            "est_rmb",
        ):
            assert entry[field] == canonical[field], (
                f"Null/value regression for {mkey}.{field}: {entry[field]} != {canonical[field]}"
            )
            if canonical[field] is not None:
                assert entry[field] is not None
        for sp_name in ("all", "d2", "d3", "cold"):
            for pf in (
                "vendor_probe_pct",
                "relay_probe_pct",
                "memo_probe_pct",
                "underlying_probe_pct",
            ):
                assert entry["splits"][sp_name][pf] == canonical["splits"][sp_name][pf]


def test_reingest_interactive_dm_preserves_info_rent_and_registry_fullctx_meta(
    tmp_path: Path,
) -> None:
    """Re-ingesting an interactive DM with a paired full-ctx submission computes info_rent_* and keeps registry metadata."""
    mod = _load_ingest_module()
    base_lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    canonical = next(m for m in base_lb["v07_models"] if m["key"] == "clef-2-dm")

    tmp_lb = tmp_path / "leaderboard_v0.7.json"
    tmp_site = tmp_path / "benchmark_data.json"
    tmp_reg = tmp_path / "model_registry.json"
    tmp_llms = tmp_path / "llms.txt"
    shutil.copy2(LEADERBOARD_JSON, tmp_lb)
    shutil.copy2(REGISTRY_JSON, tmp_reg)

    mod.main(
        [
            "--submission",
            str(SUBMISSIONS_DIR / "clef-2.submission.json"),
            "--leaderboard",
            str(tmp_lb),
            "--site-data",
            str(tmp_site),
            "--registry",
            str(tmp_reg),
            "--submissions-dir",
            str(SUBMISSIONS_DIR),
            "--submissions-fullctx-dir",
            str(SUBMISSIONS_FULLCTX_DIR),
            "--llms-txt",
            str(tmp_llms),
            "--key",
            "clef-2-dm",
            "--label",
            "Clef 2",
            "--family",
            "Cloudflare Clef",
            "--edition",
            "decision_model",
            "--color",
            "#06b6d4",
        ]
    )

    updated_lb = json.loads(tmp_lb.read_text(encoding="utf-8"))
    reingested = next(m for m in updated_lb["v07_models"] if m["key"] == "clef-2-dm")
    for rf in (
        "full_ctx_delta_v",
        "full_ctx_se",
        "full_ctx_trap_sel",
        "interactive_delta_v",
        "info_rent_dv",
        "info_rent_se",
        "info_rent_p",
    ):
        assert reingested[rf] == canonical[rf]

    updated_reg = json.loads(tmp_reg.read_text(encoding="utf-8"))
    clef_reg = updated_reg["models"]["clef-2-dm"]
    assert (
        clef_reg["fullctx_submission_file"]
        == "results/submissions_fullctx/clef-2.submission.json"
    )
    assert "fullctx_summary" in clef_reg
    assert "price_in_per_m" in clef_reg


def test_ingest_synthetic_24th_model_recomputes_276_pairs_and_llms_txt(
    tmp_path: Path,
) -> None:
    """Ingesting a synthetic 24th model updates v07_models to 24, pairwise_choice_a to 276 pairs, registry, and llms.txt."""
    mod = _load_ingest_module()
    base_lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    base_n = len(base_lb["v07_models"])
    assert base_n == 23
    expected_n = base_n + 1
    expected_pairs = expected_n * (expected_n - 1) // 2
    assert expected_pairs == 276

    tmp_lb = tmp_path / "leaderboard_v0.7.json"
    tmp_site = tmp_path / "benchmark_data.json"
    tmp_reg = tmp_path / "model_registry.json"
    tmp_llms = tmp_path / "llms.txt"
    shutil.copy2(LEADERBOARD_JSON, tmp_lb)
    shutil.copy2(REGISTRY_JSON, tmp_reg)

    mod.main(
        [
            "--submission",
            str(SUBMISSIONS_DIR / "gemini-4-neon.submission.json"),
            "--leaderboard",
            str(tmp_lb),
            "--site-data",
            str(tmp_site),
            "--registry",
            str(tmp_reg),
            "--submissions-dir",
            str(SUBMISSIONS_DIR),
            "--submissions-fullctx-dir",
            str(SUBMISSIONS_FULLCTX_DIR),
            "--llms-txt",
            str(tmp_llms),
            "--key",
            "synthetic-20th-model",
            "--label",
            "Synthetic 20th Model",
            "--family",
            "Synthetic Lab",
            "--color",
            "#38bdf8",
        ]
    )

    updated_lb = json.loads(tmp_lb.read_text(encoding="utf-8"))
    updated_site = json.loads(tmp_site.read_text(encoding="utf-8"))
    assert updated_lb == updated_site
    assert len(updated_lb["v07_models"]) == expected_n
    assert len(updated_lb["pairwise_choice_a"]) == expected_pairs
    # Floor-free delta-method TrapSel must NOT collapse at model #23 (253 pairs)
    sig_ts_253 = sum(
        1
        for r in updated_lb["pairwise_choice_a"]
        if r["trapsel_p_holm_all_pairs"] < 0.05
    )
    assert sig_ts_253 >= 150, f"TrapSel Holm collapsed at 253 pairs: {sig_ts_253}"

    new_pairs = [
        r
        for r in updated_lb["pairwise_choice_a"]
        if "synthetic-20th-model" in r["pair_key"]
    ]
    assert len(new_pairs) == base_n

    updated_reg = json.loads(tmp_reg.read_text(encoding="utf-8"))
    assert "synthetic-20th-model" in updated_reg["models"]
    assert len(updated_reg["models"]) == expected_n

    llms_text = tmp_llms.read_text(encoding="utf-8")
    assert f"{expected_n} Verified Models" in llms_text
    assert (
        f"all-{expected_pairs} paired Holm-Bonferroni tests across all {expected_n} matched-budget models"
        in llms_text
    )
    assert "Synthetic 20th Model" in llms_text
