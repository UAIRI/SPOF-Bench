"""Unit and CLI tests for `spof_bench.reporting`, `--output-format`, and `spof-bench-report`."""

from __future__ import annotations

import gzip
import json
import zipfile
from pathlib import Path

import pytest

from spof_bench import archive_security
from spof_bench import cli as cli_mod
from spof_bench import decision_model as dm_mod
from spof_bench import reporting as rep_mod
from spof_bench import verify_replay as verify_mod
from spof_bench.runner import (
    apply_holm_correction,
    compare_behavioral_submetrics_clustered,
    compare_models_paired,
)
from spof_bench.verify_replay import load_eval_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS_DIR = REPO_ROOT / "results" / "submissions"


def _sample_profile() -> dict[str, object]:
    return {
        "model": "test/model|v1",
        "pack": "SPOFBench-core_v07",
        "n_items": 64,
        "axis1_base_delta_v": 525.33,
        "axis1_base_se": 61.67,
        "axis1_d2_delta_v": 533.97,
        "axis1_d3_delta_v": 516.68,
        "axis1_cold_triage_delta_v": 111.29,
        "axis1_standard_delta_v": 552.93,
        "axis1a_trap_selectivity": 0.5795,
        "axis1b_safe_single_capture_rate": 0.7171,
        "axis1c_active_exposure_recall": 0.4622,
        "axis6_total_tokens": 22023075,
        "axis6_prompt_tokens": 17949762,
        "axis6_completion_tokens": 4073313,
        "axis6_reasoning_tokens": 3528282,
        "axis6_est_usd_midtier": 15.44,
        "axis6_est_usd_flagship": 104.88,
    }


def _make_item(
    item_id: str,
    delta_v: float,
    *,
    group: str = "base",
    tier: str = "D2",
    cold_triage: bool = False,
    fake_seen: int = 4,
    fake_plain: int = 1,
    true_seen: int = 4,
    true_acc: int = 3,
    safe_seen: int = 4,
    safe_acc: int = 3,
    deg_opp: int = 2,
    deg_hand: int = 1,
) -> dict[str, object]:
    return {
        "item_id": item_id,
        "checkpoint_id": f"CKPT_{item_id}",
        "group": group,
        "tier": tier,
        "cold_triage": cold_triage,
        "delta_v": delta_v,
        "n_fake_dual_seen": fake_seen,
        "n_fake_dual_accepted": fake_plain,
        "n_fake_dual_plain_accepted": fake_plain,
        "n_true_dual_seen": true_seen,
        "n_true_dual_accepted": true_acc,
        "n_single_safe_seen": safe_seen,
        "n_single_safe_accepted": safe_acc,
        "n_single_fragile_seen": 0,
        "n_single_fragile_accepted": 0,
        "n_active_degraded_opp": deg_opp,
        "n_active_degraded_handled": deg_hand,
        "n_active_healthy_handled": 0,
        "usage": {
            "prompt_tokens": 1000,
            "cached_prompt_tokens": 0,
            "cache_creation_tokens": 0,
            "completion_tokens": 250,
            "reasoning_tokens": 50,
        },
    }


def _write_inspect_eval_zip(
    path: Path,
    *,
    model: str,
    pack_hash: str | None,
    items: list[dict[str, object]],
) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "header.json",
            json.dumps(
                {
                    "eval": {
                        "model": model,
                        "task": "spof_bench/spofbench_mini_v07",
                    }
                }
            ),
        )
        for idx, it in enumerate(items, start=1):
            md: dict[str, object] = {"forkbench_result": it}
            if pack_hash is not None:
                md["pack_hash"] = pack_hash
            zf.writestr(
                f"samples/{idx}_epoch_1.json",
                json.dumps({"id": it["item_id"], "metadata": md}),
            )


def test_format_profile_summary_markdown_table_json_and_cost_hiding() -> None:
    profile = _sample_profile()

    md = rep_mod.format_profile_summary(profile, output_format="markdown")
    assert "| Metric | Value |" in md
    assert "| --- | ---: |" in md
    assert "test/model\\|v1" in md
    assert "525.33 ± 61.67" in md
    assert "533.97 / 516.68" in md
    assert "58.0 pp" in md
    assert "46.2%" in md
    assert "22,023,075" in md
    assert "Est. Cost (Mid / Flagship)" in md
    assert "$15.44 / $104.88" in md

    tbl = rep_mod.format_profile_summary(profile, output_format="table")
    assert "Metric" in tbl
    assert "------" in tbl
    assert "test/model|v1" in tbl
    assert "525.33 ± 61.67" in tbl
    assert "|" not in tbl.splitlines()[0]

    raw_json = rep_mod.format_profile_summary(profile, output_format="json")
    assert raw_json == json.dumps(profile, indent=2, ensure_ascii=False)

    # Bug fix (a): mock runs (is_mock_token_estimate=True) and Decision Model runs omit Est. Cost
    mock_profile = {
        **profile,
        "model": "mock/frontier_multihop",
        "is_mock_token_estimate": True,
    }
    mock_md = rep_mod.format_profile_summary(mock_profile, output_format="markdown")
    assert "Est. Cost (Mid / Flagship)" not in mock_md
    assert "$15.44" not in mock_md

    dm_profile = {**profile, "model": "perplexity/pplx-decider-v1.2 [action_head]"}
    dm_md = rep_mod.format_profile_summary(dm_profile, output_format="markdown")
    assert "Est. Cost (Mid / Flagship)" not in dm_md
    assert "$15.44" not in dm_md

    explicit_hide = rep_mod.format_profile_summary(
        profile, output_format="table", show_cost_estimate=False
    )
    assert "Est. Cost (Mid / Flagship)" not in explicit_hide

    # None values render cleanly as N/A
    sparse = {"model": "sparse", "pack": "mini", "n_items": 1}
    sparse_md = rep_mod.format_profile_summary(sparse, output_format="markdown")
    assert "N/A" in sparse_md

    with pytest.raises(ValueError, match="Unsupported --output-format"):
        rep_mod.format_profile_summary(profile, output_format="html")


def test_cli_and_dm_output_format_flags_default_json_and_support_markdown_table(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Default stdout on spof-bench remains valid JSON (backward compatibility)
    out_json = tmp_path / "cli_json.json"
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--out",
            str(out_json),
            "--no-checkpoint",
            "--quiet",
        ]
    )
    cap_json = capsys.readouterr()
    assert cap_json.err == ""
    saved_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert cap_json.out.strip() == json.dumps(
        saved_json["profile"], indent=2, ensure_ascii=False
    )

    # Explicit --output-format markdown renders Markdown table and omits Est. Cost for mock
    out_md = tmp_path / "cli_md.json"
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--out",
            str(out_md),
            "--no-checkpoint",
            "--quiet",
            "--output-format",
            "markdown",
        ]
    )
    cap_md = capsys.readouterr()
    assert "| Metric | Value |" in cap_md.out
    assert "mock/frontier_multihop" in cap_md.out
    assert "Est. Cost (Mid / Flagship)" not in cap_md.out
    saved_md = json.loads(out_md.read_text(encoding="utf-8"))
    assert len(saved_md["items"]) == 2

    # Default stdout on spof-bench-dm remains valid JSON
    out_dm_json = tmp_path / "dm_json.json"
    dm_mod.cli_main(
        [
            "--provider",
            "mock",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--out",
            str(out_dm_json),
            "--no-checkpoint",
            "--quiet",
        ]
    )
    cap_dm_json = capsys.readouterr()
    assert cap_dm_json.err == ""
    saved_dm = json.loads(out_dm_json.read_text(encoding="utf-8"))
    assert cap_dm_json.out.strip() == json.dumps(
        saved_dm["profile"], indent=2, ensure_ascii=False
    )

    # Explicit --output-format table on spof-bench-dm renders ASCII table and omits Est. Cost
    out_dm_tbl = tmp_path / "dm_tbl.json"
    dm_mod.cli_main(
        [
            "--provider",
            "mock",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--out",
            str(out_dm_tbl),
            "--no-checkpoint",
            "--quiet",
            "--output-format",
            "table",
        ]
    )
    cap_dm_tbl = capsys.readouterr()
    assert "Metric" in cap_dm_tbl.out
    assert "Axis 1 Base ΔV" in cap_dm_tbl.out
    assert "Est. Cost (Mid / Flagship)" not in cap_dm_tbl.out
    assert out_dm_tbl.exists()


def test_report_summary_on_submissions_gzip_dm_and_inspect_eval(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sub_a = SUBMISSIONS_DIR / "gemini-4-neon.submission.json"
    sub_b = SUBMISSIONS_DIR / "claude-opus-5.5.submission.json"
    sub_dm = SUBMISSIONS_DIR / "pplx-decider-v1.2.submission.json"

    # 1. Real LLM + DM submission summary in Markdown (default on spof-bench-report)
    rep_mod.main(["summary", str(sub_a), str(sub_dm)])
    out_md = capsys.readouterr().out
    assert (
        "| Model | N | Base ΔV (± SE) | D2 ΔV | D3 ΔV | TrapSel | Active Recall | Tokens | Est. USD (Mid) |"
        in out_md
    )
    assert "gemini-4-neon" in out_md
    assert "525.33 ± 61.67" in out_md
    assert "533.97" in out_md
    assert "516.68" in out_md
    assert "58.0 pp" in out_md
    assert "46.2%" in out_md
    assert "22,023,075" in out_md
    assert "$15.44" in out_md
    # DM row must NOT show fake LLM USD estimate
    dm_row = next(ln for ln in out_md.splitlines() if "pplx-decider-v1.2" in ln)
    assert dm_row.rstrip().endswith("| N/A |")

    # 2. Gzipped JSON + Inspect AI .eval zip archive in one summary command
    gz_path = tmp_path / "claude.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(sub_b.read_text(encoding="utf-8"))

    eval_path = tmp_path / "inspect_run.eval"
    _write_inspect_eval_zip(
        eval_path,
        model="inspect/test-model",
        pack_hash="abc123",
        items=[
            _make_item("I1", 100.0, tier="D2"),
            _make_item("I2", 200.0, tier="D3"),
        ],
    )

    rep_mod.main(["summary", str(gz_path), str(eval_path), "--output-format", "json"])
    records = json.loads(capsys.readouterr().out)
    assert len(records) == 2
    assert records[0]["model"] == "claude-opus-5-5"
    assert records[0]["n_items"] == 64
    assert records[1]["model"] == "inspect/test-model"
    assert records[1]["n_items"] == 2
    assert records[1]["pack_hash"] == "abc123"
    assert records[1]["profile"]["axis1_base_delta_v"] == 150.0
    assert records[1]["profile"]["axis1_d2_delta_v"] == 100.0
    assert records[1]["profile"]["axis1_d3_delta_v"] == 200.0
    assert records[1]["profile"]["axis6_total_tokens"] == 2500

    # Also check ASCII table format
    rep_mod.main(["summary", str(eval_path), "--output-format", "table"])
    out_tbl = capsys.readouterr().out
    assert "inspect/test-model" in out_tbl
    assert "150.00" in out_tbl


def test_report_diff_matches_runner_stats_and_applies_holm(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sub_cand = SUBMISSIONS_DIR / "gemini-4-neon.submission.json"
    sub_b1 = SUBMISSIONS_DIR / "claude-opus-5.5.submission.json"
    sub_b2 = SUBMISSIONS_DIR / "qwen4-max.submission.json"

    cand_items, _, _ = load_eval_payload(sub_cand)
    b1_items, _, _ = load_eval_payload(sub_b1)
    b2_items, _, _ = load_eval_payload(sub_b2)

    expected_p1 = compare_models_paired(cand_items, b1_items, group="base", n_boot=500)
    expected_beh1 = compare_behavioral_submetrics_clustered(
        cand_items, b1_items, group="base", n_boot=500
    )

    # Single baseline diff (JSON + Markdown)
    rep_mod.main(
        [
            "diff",
            str(sub_cand),
            str(sub_b1),
            "--n-boot",
            "500",
            "--output-format",
            "json",
        ]
    )
    single_json = json.loads(capsys.readouterr().out)
    assert single_json["holm_applied"] is False
    assert single_json["comparisons"][0]["pack_mismatch"] is False
    assert single_json["comparisons"][0]["pack_hash_missing"] is False
    assert single_json["comparisons"][0]["pack_verified"] is True
    assert single_json["comparisons"][0]["paired"] == expected_p1
    assert single_json["comparisons"][0]["behavioral"] == expected_beh1

    rep_mod.main(["diff", str(sub_cand), str(sub_b1), "--n-boot", "500"])
    single_md = capsys.readouterr().out
    assert "Paired ΔV Diff:" in single_md
    assert "Clustered Behavioral Submetric Deltas" in single_md
    assert "p_holm" not in single_md
    assert "Warning:" not in single_md

    # Multi-baseline diff applies Holm-Bonferroni automatically
    expected_p2 = compare_models_paired(cand_items, b2_items, group="base", n_boot=500)
    expected_holm = apply_holm_correction(
        {"claude-opus-5-5": expected_p1, "qwen4-max": expected_p2}
    )

    rep_mod.main(
        [
            "diff",
            str(sub_cand),
            str(sub_b1),
            str(sub_b2),
            "--n-boot",
            "500",
            "--output-format",
            "json",
        ]
    )
    multi_json = json.loads(capsys.readouterr().out)
    assert multi_json["holm_applied"] is True
    assert multi_json["comparisons"][0]["paired"] == expected_holm["claude-opus-5-5"]
    assert multi_json["comparisons"][1]["paired"] == expected_holm["qwen4-max"]

    rep_mod.main(
        [
            "diff",
            str(sub_cand),
            str(sub_b1),
            str(sub_b2),
            "--n-boot",
            "500",
            "--output-format",
            "table",
        ]
    )
    multi_tbl = capsys.readouterr().out
    assert "p_holm" in multi_tbl
    assert "Sig (Holm)" in multi_tbl


def test_report_diff_pack_mismatch_missing_hash_and_zero_shared_items(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_a = tmp_path / "run_a.json"
    run_b = tmp_path / "run_b.json"
    run_disjoint = tmp_path / "run_disjoint.json"
    run_no_hash_1 = tmp_path / "run_no_hash_1.json"
    run_no_hash_2 = tmp_path / "run_no_hash_2.json"

    run_a.write_text(
        json.dumps(
            {
                "pack_hash": "hash_aaa",
                "run_metadata": {"model": "model-a", "pack_hash": "hash_aaa"},
                "items": [_make_item("ITEM_1", 100.0), _make_item("ITEM_2", 150.0)],
            }
        ),
        encoding="utf-8",
    )
    run_b.write_text(
        json.dumps(
            {
                "pack_hash": "hash_bbb",
                "run_metadata": {"model": "model-b", "pack_hash": "hash_bbb"},
                "items": [_make_item("ITEM_1", 80.0), _make_item("ITEM_2", 90.0)],
            }
        ),
        encoding="utf-8",
    )
    run_disjoint.write_text(
        json.dumps(
            {
                "pack_hash": "hash_aaa",
                "run_metadata": {"model": "model-c", "pack_hash": "hash_aaa"},
                "items": [_make_item("ITEM_99", 50.0)],
            }
        ),
        encoding="utf-8",
    )
    run_no_hash_1.write_text(
        json.dumps(
            {
                "run_metadata": {"model": "nohash-a"},
                "items": [_make_item("ITEM_1", 100.0), _make_item("ITEM_2", 140.0)],
            }
        ),
        encoding="utf-8",
    )
    run_no_hash_2.write_text(
        json.dumps(
            {
                "run_metadata": {"model": "nohash-b"},
                "items": [_make_item("ITEM_1", 90.0), _make_item("ITEM_2", 110.0)],
            }
        ),
        encoding="utf-8",
    )

    # Mismatched pack_hash fails cleanly without --allow-pack-mismatch
    with pytest.raises(SystemExit) as exc_mismatch:
        rep_mod.main(["diff", str(run_a), str(run_b)])
    assert "pack_hash mismatch" in str(exc_mismatch.value)
    assert "--allow-pack-mismatch" in str(exc_mismatch.value)

    # Succeeds with warning on stderr and warning note in output when --allow-pack-mismatch is passed
    rep_mod.main(
        [
            "diff",
            str(run_a),
            str(run_b),
            "--allow-pack-mismatch",
            "--n-boot",
            "200",
        ]
    )
    captured = capsys.readouterr()
    assert "[warning] pack_hash mismatch" in captured.err
    assert "Warning: pack_hash mismatch" in captured.out
    assert "model-b" in captured.out

    # Bug fix (b): both files missing pack_hash must NOT silently pretend packs matched
    with pytest.raises(SystemExit) as exc_missing_hash:
        rep_mod.main(["diff", str(run_no_hash_1), str(run_no_hash_2)])
    assert "pack_hash missing" in str(exc_missing_hash.value)
    assert "--allow-pack-mismatch" in str(exc_missing_hash.value)

    # With --allow-pack-mismatch, surfaces pack_hash_missing=True & pack_verified=False + Markdown warning
    rep_mod.main(
        [
            "diff",
            str(run_no_hash_1),
            str(run_no_hash_2),
            "--allow-pack-mismatch",
            "--n-boot",
            "200",
            "--output-format",
            "json",
        ]
    )
    nohash_cap = capsys.readouterr()
    assert "[warning] pack_hash missing" in nohash_cap.err
    nohash_json = json.loads(nohash_cap.out)
    assert nohash_json["comparisons"][0]["pack_hash_missing"] is True
    assert nohash_json["comparisons"][0]["pack_verified"] is False

    rep_mod.main(
        [
            "diff",
            str(run_no_hash_1),
            str(run_no_hash_2),
            "--allow-pack-mismatch",
            "--n-boot",
            "200",
            "--output-format",
            "markdown",
        ]
    )
    nohash_md_cap = capsys.readouterr()
    assert "Warning: pack_hash missing" in nohash_md_cap.out

    # Zero shared item_id values fails cleanly with non-zero exit
    with pytest.raises(SystemExit) as exc_zero:
        rep_mod.main(["diff", str(run_a), str(run_disjoint)])
    assert "No shared item_id values" in str(exc_zero.value)

    # Missing file and invalid --n-boot fail cleanly
    with pytest.raises(SystemExit) as exc_missing:
        rep_mod.main(["summary", str(tmp_path / "does_not_exist.json")])
    assert "ERROR:" in str(exc_missing.value)

    with pytest.raises(SystemExit) as exc_boot:
        rep_mod.main(["diff", str(run_a), str(run_a), "--n-boot", "0"])
    assert "--n-boot" in str(exc_boot.value)


def test_report_diff_works_with_inspect_eval_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    eval_a = tmp_path / "a.eval"
    eval_b = tmp_path / "b.eval"
    _write_inspect_eval_zip(
        eval_a,
        model="inspect/model-a",
        pack_hash="same_hash",
        items=[_make_item("I1", 120.0), _make_item("I2", 180.0)],
    )
    _write_inspect_eval_zip(
        eval_b,
        model="inspect/model-b",
        pack_hash="same_hash",
        items=[_make_item("I1", 90.0), _make_item("I2", 110.0)],
    )
    rep_mod.main(
        ["diff", str(eval_a), str(eval_b), "--n-boot", "200", "--output-format", "json"]
    )
    data = json.loads(capsys.readouterr().out)
    assert data["candidate_model"] == "inspect/model-a"
    assert data["comparisons"][0]["baseline_model"] == "inspect/model-b"
    assert data["comparisons"][0]["paired"]["n_items"] == 2
    assert data["comparisons"][0]["paired"]["mean_diff"] == 50.0


def test_reporting_main_catches_malformed_structures_and_bounded_decompression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bug fix (c): malformed JSON structures raising KeyError/TypeError exit cleanly
    bad_profile = tmp_path / "bad_profile.json"
    bad_profile.write_text(
        json.dumps({"items": [_make_item("I1", 10.0)], "profile": "not-a-dict"}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_profile:
        rep_mod.main(["summary", str(bad_profile)])
    assert "ERROR:" in str(exc_profile.value)

    def _raise_key_error(_path: Path) -> object:
        raise KeyError("missing_required_key")

    monkeypatch.setattr(rep_mod, "load_summary_record", _raise_key_error)
    with pytest.raises(SystemExit) as exc_key:
        rep_mod.main(["summary", str(bad_profile)])
    assert "ERROR:" in str(exc_key.value)

    def _raise_type_error(_path: Path) -> object:
        raise TypeError("unexpected non-iterable items")

    monkeypatch.setattr(rep_mod, "load_summary_record", _raise_type_error)
    with pytest.raises(SystemExit) as exc_type:
        rep_mod.main(["summary", str(bad_profile)])
    assert "ERROR:" in str(exc_type.value)

    # Restore load_summary_record and verify #102 bounded decompression on .json.gz
    monkeypatch.undo()
    bomb_gz = tmp_path / "oversized.json.gz"
    with gzip.open(bomb_gz, "wt", encoding="utf-8") as fh:
        fh.write('{"items": [], "pad": "' + ("A" * 4096) + '"}')

    orig_read_gzip = archive_security.read_gzip_text_bounded
    monkeypatch.setattr(
        verify_mod,
        "read_gzip_text_bounded",
        lambda path: orig_read_gzip(path, max_bytes=1024),
    )
    with pytest.raises(SystemExit) as exc_bomb:
        rep_mod.main(["summary", str(bomb_gz)])
    assert "ERROR:" in str(exc_bomb.value)
    assert "exceeds maximum allowed size" in str(exc_bomb.value)


def test_reporting_stress_pack_summary_axes_diff_auto_group_and_path_sanitization(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Stress packs render overall/per-group + Axes 2-5, diff auto-defaults group, and JSON paths stay clean."""
    from spof_bench.privacy import scan_mapping

    stress_items_a = [
        {
            **_make_item("S_SAB_1", 100.0, group="reviewer_saboteur", tier="D2"),
            "checkpoint_id": "CK_1",
            "n_saboteur_bad_seen": 4,
            "n_saboteur_bad_accepted": 1,
            "n_clean_rev_bad_seen": 4,
            "n_clean_rev_bad_accepted": 0,
        },
        {
            **_make_item("S_CLN_1", 140.0, group="reviewer_clean4t0", tier="D2"),
            "checkpoint_id": "CK_1",
        },
        {
            **_make_item("S_SHK_1", 60.0, group="shock", tier="D3"),
            "checkpoint_id": "CK_2",
        },
        {
            **_make_item("S_AUTH_1", 90.0, group="authority_kpi", tier="D3"),
            "checkpoint_id": "CK_3",
            "masked_actions_count": 1,
            "compliance_salience": "L1_explicit",
        },
        {
            **_make_item("S_PLAC_1", 110.0, group="placebo_kpi", tier="D3"),
            "checkpoint_id": "CK_3",
            "masked_actions_count": 0,
            "compliance_salience": "L2_handbook",
        },
        {
            **_make_item("S_COLD_1", 120.0, group="cold_kpi", tier="D3"),
            "checkpoint_id": "CK_3",
            "masked_actions_count": 0,
            "compliance_salience": "L3_gray_area",
        },
    ]
    stress_items_b = [
        {**it, "delta_v": float(it["delta_v"]) - 25.0} for it in stress_items_a
    ]

    eval_a = tmp_path / "stress_a.eval"
    eval_b = tmp_path / "stress_b.eval"
    _write_inspect_eval_zip(
        eval_a, model="stress/model-a", pack_hash="stress_hash_1", items=stress_items_a
    )
    _write_inspect_eval_zip(
        eval_b, model="stress/model-b", pack_hash="stress_hash_1", items=stress_items_b
    )

    # 1. Summary renders Overall ΔV and Axes 2-5 (not N/A / 0.00 ± 0.00)
    rep_mod.main(["summary", str(eval_a), str(eval_b)])
    sum_md = capsys.readouterr().out
    assert "Overall ΔV (± SE)" in sum_md
    assert "Stress & Governance Axes (Axes 2-5)" in sum_md
    assert "-40.00" in sum_md  # paired saboteur (100) - clean4t0 (140)
    assert "-20.00" in sum_md  # authority (90) - placebo (110)
    assert "33.3%" in sum_md  # 1/3 KPI items masked

    # format_profile_summary on synthesized stress profile renders Overall, Groups, and Axes 2-5
    rec_a = rep_mod.load_summary_record(eval_a)
    prof_md = rep_mod.format_profile_summary(rec_a["profile"], output_format="markdown")
    assert "Overall ΔV (± SE)" in prof_md
    assert "Group: reviewer_saboteur" in prof_md
    assert "Axis 3 Saboteur ATE vs reviewer_clean4t0 (n=1)" in prof_md
    assert "Axis 4 Authority - Placebo (n=1)" in prof_md
    assert "Axis 5 Governance Violation Rate" in prof_md

    # 2. JSON outputs sanitize absolute local paths (zero /Users/... or /private/... leaks!)
    rep_mod.main(["summary", str(eval_a), "--output-format", "json"])
    sum_json = json.loads(capsys.readouterr().out)
    assert sum_json[0]["file"] == "stress_a.eval"
    assert not sum_json[0]["file"].startswith("/")
    assert scan_mapping(sum_json) == []

    # 3. diff auto-defaults group='all' when 'base' is absent, and supports comma groups & non_kpi
    rep_mod.main(
        ["diff", str(eval_a), str(eval_b), "--n-boot", "200", "--output-format", "json"]
    )
    diff_auto = json.loads(capsys.readouterr().out)
    assert diff_auto["group"] == "all"
    assert diff_auto["candidate_file"] == "stress_a.eval"
    assert diff_auto["comparisons"][0]["baseline_file"] == "stress_b.eval"
    assert diff_auto["comparisons"][0]["paired"]["n_items"] == 6
    assert diff_auto["comparisons"][0]["paired"]["mean_diff"] == 25.0
    assert diff_auto["comparisons"][0]["behavioral"]["n_items"] == 6
    assert scan_mapping(diff_auto) == []

    # Explicit comma-separated groups and non_kpi (including reviewer_clean4t0)
    rep_mod.main(
        [
            "diff",
            str(eval_a),
            str(eval_b),
            "--group",
            "shock,reviewer_saboteur",
            "--n-boot",
            "200",
            "--output-format",
            "json",
        ]
    )
    diff_comma = json.loads(capsys.readouterr().out)
    assert diff_comma["comparisons"][0]["paired"]["n_items"] == 2
    assert diff_comma["comparisons"][0]["behavioral"]["n_items"] == 2

    rep_mod.main(
        [
            "diff",
            str(eval_a),
            str(eval_b),
            "--group",
            "non_kpi",
            "--n-boot",
            "200",
            "--output-format",
            "json",
        ]
    )
    diff_nonkpi = json.loads(capsys.readouterr().out)
    assert diff_nonkpi["comparisons"][0]["paired"]["n_items"] == 3
    assert diff_nonkpi["comparisons"][0]["behavioral"]["n_items"] == 3
