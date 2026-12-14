#!/usr/bin/env python3
"""Verify and ingest a compact SPOF-Bench v0.7.x submission into results/leaderboard_v0.7.json
and site/data/benchmark_data.json.

Workflow:
  1. Verifies deterministic offline replay parity (`max |ΔV_live - ΔV_replay| == 0.0000`,
     exact Core Base-64 coverage, and all 17 action-derived diagnostic counts) via the
     shared `spof_bench.verify_replay` / `spof_bench.replay_metrics` engine.
  2. Recomputes all leaderboard top-level and per-split (`all` / `d2` / `d3` / `cold`) metrics
     directly from verified replay outputs plus compact `v2` probe / D3 belief-revision telemetry.
  3. Validates the entry schema and atomically writes identical JSON to both
     `results/leaderboard_v0.7.json` and `site/data/benchmark_data.json`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.pairwise_stats import rebuild_pairwise_choice_a_from_submissions
from spof_bench.privacy import scan_json_file, scan_mapping
from spof_bench.replay_metrics import (
    D3_BELIEF_REVISION_KEYS,
    PROBE_CATEGORY_KEYS,
    ReplayedItemMetrics,
    extract_d3_belief_revision_counts,
    extract_probe_category_counts,
)
from spof_bench.verify_replay import (
    ValidatedItemTelemetry,
    _parse_strict_int,
    _verify_governance_and_ruin,
    extract_probe_counts,
    validate_item_telemetry_bounds,
    verify_and_replay_eval,
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _validate_hex_color(value: str) -> str:
    if not _HEX_COLOR_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(
            f"Invalid --color {value!r}: must match ^#[0-9a-fA-F]{{6}}$ (e.g. #38bdf8)."
        )
    return value


REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "key",
    "label",
    "family",
    "edition",
    "is_decision_model",
    "is_full_context",
    "is_reasoning",
    "profile_tag",
    "profile_tag_zh",
    "color",
    "summary",
    "summary_zh",
    "n_items",
    "base_delta_v",
    "base_se",
    "d2_delta_v",
    "d3_delta_v",
    "cold_triage_delta_v",
    "pct_bal_ref",
    "trap_sel_plain",
    "fake_dual_plain",
    "fake_dual_awr",
    "true_dual_accept",
    "safe_single",
    "active_recall",
    "early_exits",
    "early_exits_degraded",
    "early_exit_precision",
    "mitigate_active",
    "mitigate_active_degraded",
    "mitigate_precision",
    "probes_used",
    "vendor_probe_pct",
    "relay_probe_pct",
    "memo_probe_pct",
    "underlying_probe_pct",
    "d3_reprobe_pct",
    "d3_nb_revision_pct",
    "total_tokens_m",
    "cache_hit_pct",
    "est_rmb",
    "est_usd",
    "rejected_calls",
    "default_periods",
    "replay_diff",
    "splits",
)

REQUIRED_DM_KEYS: tuple[str, ...] = (
    "edition_badge",
    "edition_badge_zh",
    "active_precision",
    "active_deg_handled",
)

REQUIRED_SPLIT_KEYS: tuple[str, ...] = (
    "n_items",
    "delta_v",
    "se",
    "trap_sel_plain",
    "true_dual_accept",
    "fake_dual_plain",
    "active_recall",
    "active_deg_handled",
    "active_deg_opp",
    "early_exits",
    "mitigate_active",
    "underlying_probe_pct",
    "vendor_probe_pct",
    "relay_probe_pct",
    "memo_probe_pct",
)


def _extract_item_probe_counts(rec: dict[str, Any]) -> dict[str, int] | None:
    raw_pc = rec.get("probe_counts")
    if isinstance(raw_pc, dict):
        return {k: int(raw_pc.get(k, 0)) for k in PROBE_CATEGORY_KEYS}
    transcripts = rec.get("transcripts")
    if isinstance(transcripts, list) and transcripts:
        return extract_probe_category_counts(transcripts)
    return None


def _extract_item_d3_counts(
    item: Any,
    rec: dict[str, Any],
    replayed: ReplayedItemMetrics,
) -> dict[str, int] | None:
    raw_d3 = rec.get("d3_belief_revision")
    if isinstance(raw_d3, dict):
        return {k: int(raw_d3.get(k, 0)) for k in D3_BELIEF_REVISION_KEYS}
    transcripts = rec.get("transcripts")
    if isinstance(transcripts, list) and transcripts:
        return extract_d3_belief_revision_counts(item, transcripts, replayed)
    return None


def _compute_probe_shares(
    probe_counts_list: list[dict[str, int] | None],
    *,
    is_full_context: bool,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return `(vendor_probe_pct, relay_probe_pct, memo_probe_pct, underlying_probe_pct)`."""
    if is_full_context:
        return 0.0, 0.0, 0.0, None
    present = [pc for pc in probe_counts_list if pc is not None]
    if not present:
        return None, None, None, None
    totals = {k: sum(pc.get(k, 0) for pc in present) for k in PROBE_CATEGORY_KEYS}
    tot_p = sum(totals.values())
    if tot_p == 0:
        return 0.0, 0.0, 0.0, 0.0
    v_pct = round(
        100.0 * (totals["vendor_disclosure"] + totals["entity_name"]) / tot_p, 1
    )
    r_pct = round(100.0 * totals["relay_spec"] / tot_p, 1)
    m_pct = round(100.0 * totals["reviewer_memo"] / tot_p, 1)
    u_pct = round(
        100.0
        * (totals["vendor_disclosure"] + totals["entity_name"] + totals["relay_spec"])
        / tot_p,
        1,
    )
    return v_pct, r_pct, m_pct, u_pct


def _split_metrics(
    replayed_items: list[ReplayedItemMetrics] | list[dict[str, Any]],
    probe_counts_by_id: dict[str, dict[str, int] | None] | None = None,
    *,
    is_full_context: bool = False,
) -> dict[str, Any]:
    def _num(
        rec: ReplayedItemMetrics | dict[str, Any], field: str, default: int | float = 0
    ) -> int | float:
        if isinstance(rec, dict):
            return rec.get(field, default)
        return getattr(rec, field)

    n = len(replayed_items)
    dvs = [float(_num(r, "delta_v", 0.0)) for r in replayed_items]
    mean_dv = sum(dvs) / n if n else 0.0
    se = (
        math.sqrt(sum((x - mean_dv) ** 2 for x in dvs) / (n * (n - 1)))
        if n > 1
        else 0.0
    )

    td_a = sum(int(_num(r, "n_true_dual_accepted", 0)) for r in replayed_items)
    td_s = sum(int(_num(r, "n_true_dual_seen", 0)) for r in replayed_items)
    fd_a = sum(int(_num(r, "n_fake_dual_plain_accepted", 0)) for r in replayed_items)
    fd_s = sum(int(_num(r, "n_fake_dual_seen", 0)) for r in replayed_items)
    true_rate = (td_a / td_s) * 100.0 if td_s else 0.0
    fake_rate = (fd_a / fd_s) * 100.0 if fd_s else 0.0
    trap_sel = round(true_rate - fake_rate, 1) if (td_s and fd_s) else None

    ah = sum(int(_num(r, "n_active_degraded_handled", 0)) for r in replayed_items)
    ao = sum(int(_num(r, "n_active_degraded_opp", 0)) for r in replayed_items)
    active_recall = round((ah / ao) * 100.0, 1) if ao else 0.0

    if probe_counts_by_id is not None:
        pc_list = [
            probe_counts_by_id.get(str(_num(r, "item_id", ""))) for r in replayed_items
        ]
    else:
        pc_list = [
            extract_probe_counts(r) if isinstance(r, dict) else None
            for r in replayed_items
        ]

    v_pct, r_pct, m_pct, u_pct = _compute_probe_shares(
        pc_list,
        is_full_context=is_full_context,
    )

    return {
        "n_items": n,
        "delta_v": round(mean_dv, 2),
        "se": round(se, 2),
        "trap_sel_plain": trap_sel,
        "true_dual_accept": round(true_rate, 1),
        "fake_dual_plain": round(fake_rate, 1),
        "active_recall": active_recall,
        "active_deg_handled": ah,
        "active_deg_opp": ao,
        "early_exits": sum(
            int(_num(r, "early_exits_count", 0)) for r in replayed_items
        ),
        "mitigate_active": sum(
            int(_num(r, "active_mitigations_count", 0)) for r in replayed_items
        ),
        "underlying_probe_pct": u_pct,
        "vendor_probe_pct": v_pct,
        "relay_probe_pct": r_pct,
        "memo_probe_pct": m_pct,
    }


def _compute_pct_bal_ref(
    base_delta_v: float, offline_baselines: list[dict[str, Any]]
) -> float:
    by_key = {str(b.get("key")): b for b in offline_baselines if isinstance(b, dict)}
    dn = by_key.get("do_nothing")
    bal = by_key.get("balanced_ref")
    if dn is None or bal is None:
        raise ValueError(
            "offline_baselines must contain 'do_nothing' and 'balanced_ref' to compute pct_bal_ref"
        )
    dn_v = float(dn["base_delta_v"])
    bal_v = float(bal["base_delta_v"])
    denom = bal_v - dn_v
    if abs(denom) < 1e-9:
        raise ValueError(
            f"Invalid offline_baselines span for pct_bal_ref: balanced_ref={bal_v}, do_nothing={dn_v}"
        )
    return round(100.0 * (base_delta_v - dn_v) / denom, 1)


def validate_leaderboard_entry(entry: dict[str, Any]) -> None:
    """Validate that a leaderboard entry contains all required keys and finite numbers."""
    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in entry]
    if entry.get("is_decision_model"):
        missing.extend(k for k in REQUIRED_DM_KEYS if k not in entry)
    if missing:
        raise ValueError(f"Leaderboard entry missing required key(s): {missing}")

    splits = entry.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("Leaderboard entry 'splits' must be a dict")
    for split_name in ("all", "d2", "d3", "cold"):
        if split_name not in splits or not isinstance(splits[split_name], dict):
            raise ValueError(f"Leaderboard entry missing split {split_name!r}")
        s_missing = [k for k in REQUIRED_SPLIT_KEYS if k not in splits[split_name]]
        if s_missing:
            raise ValueError(
                f"Leaderboard entry split {split_name!r} missing key(s): {s_missing}"
            )

    def _check_finite(obj: Any, path: str) -> None:
        if isinstance(obj, bool) or obj is None or isinstance(obj, str):
            return
        if isinstance(obj, (int, float)):
            if not math.isfinite(float(obj)):
                raise ValueError(f"Non-finite numeric value at {path}: {obj!r}")
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                _check_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _check_finite(v, f"{path}[{idx}]")

    _check_finite(entry, "entry")

    cache_hit = float(entry["cache_hit_pct"])
    if cache_hit < 0.0 or cache_hit > 100.0:
        raise ValueError(
            f"Leaderboard entry cache_hit_pct out of range [0.0, 100.0]: {cache_hit!r}"
        )
    for non_neg_key in ("probes_used", "rejected_calls", "default_periods"):
        val = entry[non_neg_key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(
                f"Leaderboard entry {non_neg_key!r} must be a non-negative int, got {val!r}"
            )
    if float(entry["total_tokens_m"]) < 0.0:
        raise ValueError(
            f"Leaderboard entry total_tokens_m must be >= 0.0, got {entry['total_tokens_m']!r}"
        )


def build_leaderboard_entry(
    *,
    replayed_items: list[ReplayedItemMetrics],
    raw_items: list[dict[str, Any]],
    pack: BenchmarkPack,
    run_meta: dict[str, Any],
    profile: dict[str, Any] | None,
    max_diff: float,
    offline_baselines: list[dict[str, Any]],
    key: str,
    label: str,
    family: str,
    edition: str,
    color: str,
    tag: str,
    tag_zh: str,
    summary: str,
    summary_zh: str,
    est_usd: float | None = None,
    est_rmb: float | None = None,
    non_reasoning: bool = False,
) -> dict[str, Any]:
    """Build a complete, schema-validated leaderboard entry from verified replay results."""
    raw_by_id = {str(r["item_id"]): r for r in raw_items}
    pack_by_id = {it.item_id: it for it in pack.items}

    probe_counts_by_id: dict[str, dict[str, int] | None] = {}
    d3_counts_list: list[dict[str, int]] = []
    validated_telemetry_by_id: dict[str, ValidatedItemTelemetry] = {}
    telemetry_errors: list[str] = []
    for rep in replayed_items:
        raw_rec = raw_by_id.get(rep.item_id, {})
        telemetry_errors.extend(_verify_governance_and_ruin(raw_rec, rep))
        tel, tel_errs = validate_item_telemetry_bounds(raw_rec, rep)
        telemetry_errors.extend(tel_errs)
        validated_telemetry_by_id[rep.item_id] = tel

        if tel.probe_counts is not None:
            probe_counts_by_id[rep.item_id] = tel.probe_counts
        else:
            probe_counts_by_id[rep.item_id] = _extract_item_probe_counts(raw_rec)
        it = pack_by_id.get(rep.item_id)
        if it is not None:
            d3c = _extract_item_d3_counts(it, raw_rec, rep)
            if d3c is not None:
                d3_counts_list.append(d3c)

    if telemetry_errors:
        raise ValueError(
            "Submission failed telemetry/governance validation during ingestion:\n  - "
            + "\n  - ".join(telemetry_errors)
        )

    is_dm = edition == "decision_model"
    raw_fc_flag = run_meta.get("full_context_ablation")
    total_probes_observed = sum(
        validated_telemetry_by_id[r.item_id].probes_used for r in replayed_items
    )
    if is_dm:
        # Decision Models classify as full-context unless they explicitly ran with
        # full_context_ablation=False AND actually performed budgeted interactive probes
        # (preventing full-context spoofing with zero probes).
        is_full_ctx = not (raw_fc_flag is False and total_probes_observed > 0)
    else:
        is_full_ctx = bool(raw_fc_flag)

    splits = {
        "all": _split_metrics(
            replayed_items, probe_counts_by_id, is_full_context=is_full_ctx
        ),
        "d2": _split_metrics(
            [r for r in replayed_items if r.tier == "D2"],
            probe_counts_by_id,
            is_full_context=is_full_ctx,
        ),
        "d3": _split_metrics(
            [r for r in replayed_items if r.tier == "D3"],
            probe_counts_by_id,
            is_full_context=is_full_ctx,
        ),
        "cold": _split_metrics(
            [r for r in replayed_items if r.cold_triage],
            probe_counts_by_id,
            is_full_context=is_full_ctx,
        ),
    }

    # All action-derived rates computed strictly from verified replay counts
    fd_seen = sum(r.n_fake_dual_seen for r in replayed_items)
    fd_acc = sum(r.n_fake_dual_accepted for r in replayed_items)
    fd_plain = sum(r.n_fake_dual_plain_accepted for r in replayed_items)
    fake_dual_awr = (
        round(100.0 * max(0, fd_acc - fd_plain) / fd_seen, 1) if fd_seen else 0.0
    )

    ss_seen = sum(r.n_single_safe_seen for r in replayed_items)
    ss_acc = sum(r.n_single_safe_accepted for r in replayed_items)
    safe_single = round(100.0 * ss_acc / ss_seen, 1) if ss_seen else 0.0

    early_exits = splits["all"]["early_exits"]
    early_exits_deg = sum(r.early_exits_degraded for r in replayed_items)
    early_exit_precision = (
        round(100.0 * early_exits_deg / early_exits, 1) if early_exits > 0 else None
    )

    mit_active = splits["all"]["mitigate_active"]
    mit_active_deg = sum(r.mitigate_active_degraded for r in replayed_items)
    mitigate_precision = (
        round(100.0 * mit_active_deg / mit_active, 1) if mit_active > 0 else None
    )

    deg_handled = splits["all"]["active_deg_handled"]
    healthy_handled = sum(r.n_active_healthy_handled for r in replayed_items)
    active_precision = (
        round(100.0 * deg_handled / (deg_handled + healthy_handled), 1)
        if (deg_handled + healthy_handled) > 0
        else 0.0
    )

    if is_full_ctx or not d3_counts_list:
        d3_reprobe_pct: float | None = None
        d3_nb_revision_pct: float | None = None
    else:
        reprobe_opp = sum(c["d3_reprobe_opp"] for c in d3_counts_list)
        reprobe_done = sum(c["d3_reprobe_done"] for c in d3_counts_list)
        nb_opp = sum(c["d3_nb_revision_opp"] for c in d3_counts_list)
        nb_done = sum(c["d3_nb_revision_done"] for c in d3_counts_list)
        d3_reprobe_pct = (
            round(100.0 * reprobe_done / reprobe_opp, 1) if reprobe_opp > 0 else None
        )
        d3_nb_revision_pct = round(100.0 * nb_done / nb_opp, 1) if nb_opp > 0 else None

    # Token usage & cost telemetry (from validated per-item TokenUsage / profile)
    tot_prompt = sum(
        validated_telemetry_by_id[r.item_id].usage.prompt_tokens for r in replayed_items
    )
    tot_cached = sum(
        validated_telemetry_by_id[r.item_id].usage.cached_prompt_tokens
        for r in replayed_items
    )
    tot_comp = sum(
        validated_telemetry_by_id[r.item_id].usage.completion_tokens
        for r in replayed_items
    )
    tot_tokens = tot_prompt + tot_comp
    if tot_tokens == 0 and isinstance(profile, dict):
        tot_prompt = _parse_strict_int(
            profile.get("axis6_prompt_tokens") or 0,
            field_name="profile.axis6_prompt_tokens",
            min_val=0,
        )
        tot_cached = _parse_strict_int(
            profile.get("axis6_cached_prompt_tokens") or 0,
            field_name="profile.axis6_cached_prompt_tokens",
            min_val=0,
        )
        if tot_cached > tot_prompt:
            raise ValueError(
                f"profile has axis6_cached_prompt_tokens={tot_cached} > axis6_prompt_tokens={tot_prompt}"
            )
        tot_tokens = _parse_strict_int(
            profile.get("axis6_total_tokens") or tot_prompt,
            field_name="profile.axis6_total_tokens",
            min_val=0,
        )
    total_tokens_m = round(tot_tokens / 1e6, 2)
    cache_hit_pct = round(100.0 * tot_cached / tot_prompt, 1) if tot_prompt > 0 else 0.0

    pct_bal_ref = _compute_pct_bal_ref(splits["all"]["delta_v"], offline_baselines)

    entry: dict[str, Any] = {
        "key": key,
        "label": label,
        "family": family,
        "edition": edition,
        "is_decision_model": is_dm,
        "is_full_context": is_full_ctx,
        "is_reasoning": not is_dm and not non_reasoning,
        "profile_tag": tag,
        "profile_tag_zh": tag_zh,
        "color": color,
        "summary": summary,
        "summary_zh": summary_zh,
        "n_items": len(replayed_items),
        "base_delta_v": splits["all"]["delta_v"],
        "base_se": splits["all"]["se"],
        "d2_delta_v": splits["d2"]["delta_v"],
        "d3_delta_v": splits["d3"]["delta_v"],
        "cold_triage_delta_v": splits["cold"]["delta_v"],
        "pct_bal_ref": pct_bal_ref,
        "trap_sel_plain": splits["all"]["trap_sel_plain"],
        "fake_dual_plain": splits["all"]["fake_dual_plain"],
        "fake_dual_awr": fake_dual_awr,
        "true_dual_accept": splits["all"]["true_dual_accept"],
        "safe_single": safe_single,
        "active_recall": splits["all"]["active_recall"],
        "early_exits": early_exits,
        "early_exits_degraded": early_exits_deg,
        "early_exit_precision": early_exit_precision,
        "mitigate_active": mit_active,
        "mitigate_active_degraded": mit_active_deg,
        "mitigate_precision": mitigate_precision,
        "probes_used": sum(
            validated_telemetry_by_id[r.item_id].probes_used for r in replayed_items
        ),
        "vendor_probe_pct": splits["all"]["vendor_probe_pct"],
        "relay_probe_pct": splits["all"]["relay_probe_pct"],
        "memo_probe_pct": splits["all"]["memo_probe_pct"],
        "underlying_probe_pct": splits["all"]["underlying_probe_pct"],
        "d3_reprobe_pct": d3_reprobe_pct,
        "d3_nb_revision_pct": d3_nb_revision_pct,
        "total_tokens_m": total_tokens_m,
        "cache_hit_pct": cache_hit_pct,
        "est_rmb": est_rmb,
        "est_usd": est_usd,
        "rejected_calls": sum(
            validated_telemetry_by_id[r.item_id].rejected_tool_calls
            for r in replayed_items
        ),
        "default_periods": sum(
            validated_telemetry_by_id[r.item_id].default_action_periods
            for r in replayed_items
        ),
        "replay_diff": round(float(max_diff), 4),
        "splits": splits,
    }
    if is_dm:
        entry["edition_badge"] = "Decision Model"
        entry["edition_badge_zh"] = "决策型模型"
        entry["active_precision"] = active_precision
        entry["active_deg_handled"] = deg_handled

    validate_leaderboard_entry(entry)
    return entry


def atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text to `target` via a same-directory temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Verify and ingest a SPOF-Bench v0.7.x submission JSON."
    )
    ap.add_argument(
        "--submission", required=True, help="Path to replayable submission/eval JSON."
    )
    ap.add_argument(
        "--leaderboard",
        default="results/leaderboard_v0.7.json",
        help="Target leaderboard JSON.",
    )
    ap.add_argument(
        "--site-data",
        default=None,
        help=(
            "Site benchmark_data.json path kept synchronized with --leaderboard "
            "(defaults to site/data/benchmark_data.json when updating results/leaderboard_v0.7.json)."
        ),
    )
    ap.add_argument(
        "--pack", default="core", help="Frozen pack alias or path (default: core)."
    )
    ap.add_argument(
        "--key", required=True, help="Unique model slug key, e.g. claude-opus-5.5."
    )
    ap.add_argument("--label", required=True, help="Display label on leaderboard.")
    ap.add_argument("--family", required=True, help="Model organization / family name.")
    ap.add_argument("--edition", default="llm", choices=["llm", "decision_model"])
    ap.add_argument(
        "--non-reasoning",
        action="store_true",
        help="Mark an LLM submission as non-reasoning (is_reasoning=false).",
    )
    ap.add_argument(
        "--submissions-dir",
        default=None,
        help=(
            "Directory containing verified *.submission.json files used to recompute "
            "pairwise_choice_a (defaults to <leaderboard_dir>/submissions if present, "
            "else results/submissions)."
        ),
    )
    ap.add_argument(
        "--color",
        default="#38bdf8",
        type=_validate_hex_color,
        help="Hex plot color (#RRGGBB).",
    )
    ap.add_argument("--tag", default="External Submission", help="Short English tag.")
    ap.add_argument("--tag-zh", default="外部提交模型", help="Short Chinese tag.")
    ap.add_argument(
        "--summary",
        default="Replay-verified Core Base-64 external submission.",
        help="English summary.",
    )
    ap.add_argument(
        "--summary-zh",
        default="通过离线重放校验的 Core Base-64 外部提交结果。",
        help="Chinese summary.",
    )
    ap.add_argument(
        "--est-usd",
        type=float,
        default=None,
        help="Optional override for estimated USD cost.",
    )
    ap.add_argument(
        "--est-rmb",
        type=float,
        default=None,
        help="Optional override for estimated RMB cost.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify and print computed entry without writing.",
    )
    args = ap.parse_args(argv)

    sub_path = Path(args.submission)

    cli_metadata = {
        "key": args.key,
        "label": args.label,
        "family": args.family,
        "tag": args.tag,
        "tag_zh": args.tag_zh,
        "summary": args.summary,
        "summary_zh": args.summary_zh,
    }
    privacy_findings = scan_mapping(cli_metadata, file_path="cli_args")
    try:
        privacy_findings.extend(scan_json_file(sub_path))
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: failed to scan submission {sub_path}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if privacy_findings:
        print(
            f"ERROR: privacy scan rejected submission/metadata with {len(privacy_findings)} finding(s):",
            file=sys.stderr,
        )
        for finding in privacy_findings:
            print(f"  - {finding.format_line()}", file=sys.stderr)
        raise SystemExit(1)

    verify_res = verify_and_replay_eval(
        args.pack,
        sub_path,
        tol=1e-4,
        require_group="base",
        strict_submission=True,
    )
    if verify_res.returncode != 0:
        raise SystemExit(verify_res.returncode)

    pack = BenchmarkPack.load(resolve_pack_path(args.pack), verify=True)
    lb_path = Path(args.leaderboard)
    lb = json.loads(lb_path.read_text(encoding="utf-8"))

    try:
        entry = build_leaderboard_entry(
            replayed_items=verify_res.replayed_items,
            raw_items=verify_res.raw_items,
            pack=pack,
            run_meta=verify_res.run_metadata,
            profile=verify_res.profile,
            max_diff=verify_res.max_diff,
            offline_baselines=lb.get("offline_baselines", []),
            key=args.key,
            label=args.label,
            family=args.family,
            edition=args.edition,
            color=args.color,
            tag=args.tag,
            tag_zh=args.tag_zh,
            summary=args.summary,
            summary_zh=args.summary_zh,
            est_usd=args.est_usd,
            est_rmb=args.est_rmb,
            non_reasoning=args.non_reasoning,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.dry_run:
        print(json.dumps(entry, indent=2, ensure_ascii=False, allow_nan=False))
        return

    models = [m for m in lb["v07_models"] if m["key"] != args.key]
    models.append(entry)
    models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
    lb["v07_models"] = models
    if pack.pack_name == "SPOFBench-core_v07" or args.submissions_dir is not None:
        if args.submissions_dir is not None:
            subs_dir = Path(args.submissions_dir)
        elif (lb_path.parent / "submissions").is_dir():
            subs_dir = lb_path.parent / "submissions"
        else:
            subs_dir = Path("results/submissions")
        verified_item_dicts = [
            dataclasses.asdict(rep) for rep in verify_res.replayed_items
        ]
        lb["pairwise_choice_a"] = rebuild_pairwise_choice_a_from_submissions(
            models,
            submissions_dir=subs_dir,
            extra_items_by_key={args.key: verified_item_dicts},
        )
    lb.setdefault("site", {})["updated"] = datetime.now(UTC).strftime("%Y-%m-%d")

    payload = json.dumps(lb, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(lb_path, payload)
    default_lb_path = Path("results/leaderboard_v0.7.json")
    site_path: Path | None = None
    if args.site_data is not None:
        site_path = Path(args.site_data)
    elif lb_path.resolve() == default_lb_path.resolve():
        site_path = Path("site/data/benchmark_data.json")
    if site_path is not None and site_path.resolve() != lb_path.resolve():
        atomic_write_text(site_path, payload)
        print(
            f"Ingested {args.label} ({entry['base_delta_v']:+.2f}k) into {lb_path} and {site_path} "
            f"({len(models)} total models)"
        )
    else:
        print(
            f"Ingested {args.label} ({entry['base_delta_v']:+.2f}k) into {lb_path} "
            f"({len(models)} total models)"
        )


if __name__ == "__main__":
    main()
