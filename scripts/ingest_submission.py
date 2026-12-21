#!/usr/bin/env python3
"""Verify and ingest a compact SPOF-Bench v0.7.x submission into results/leaderboard_v0.7.json,
site/data/benchmark_data.json, results/model_registry.json, and site/llms.txt.

Workflow:
  1. Verifies deterministic offline replay parity (`max |ΔV_live - ΔV_replay| == 0.0000`,
     exact Core Base-64 coverage, all 17 action-derived diagnostic counts, governance/ruin
     parity, and strict telemetry bounds) via `spof_bench.verify_replay` / `spof_bench.replay_metrics`.
  2. Recomputes all leaderboard top-level and per-split (`all` / `d2` / `d3` / `cold`) metrics
     directly from verified replay outputs plus compact `v2` probe / D3 belief-revision telemetry
     (preserving legacy v1 telemetry fallbacks from `results/model_registry.json` when applicable)
     and attaches paired Full-Context `info_rent_*` statistics when a paired full-context run exists.
  3. Recomputes `pairwise_choice_a` across all paired submissions via `spof_bench.stats`,
     updates `results/model_registry.json`, atomically writes identical JSON to both
     `results/leaderboard_v0.7.json` and `site/data/benchmark_data.json`, and regenerates `site/llms.txt`.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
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
from spof_bench.privacy import scan_json_file, scan_mapping
from spof_bench.replay_metrics import (
    D3_BELIEF_REVISION_KEYS,
    PROBE_CATEGORY_KEYS,
    ReplayedItemMetrics,
    extract_d3_belief_revision_counts,
    extract_probe_category_counts,
)
from spof_bench.stats import compute_info_rent, compute_pairwise_choice_a
from spof_bench.verify_replay import (
    ValidatedItemTelemetry,
    _parse_strict_int,
    _verify_governance_and_ruin,
    extract_probe_counts,
    validate_item_telemetry_bounds,
    verify_and_replay_eval,
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


def _validate_safe_slug(value: str, *, label: str) -> str:
    if not value or ".." in value or not _SAFE_SLUG_RE.fullmatch(value):
        raise ValueError(
            f"Unsafe {label} {value!r}: must match {_SAFE_SLUG_RE.pattern!r} without '..'"
        )
    return value


def _validate_model_key(value: str) -> str:
    try:
        return _validate_safe_slug(value, label="--key")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _resolve_contained_path(
    base_dir: Path, raw_path: Path | str, *, label: str
) -> Path:
    base_resolved = base_dir.resolve()
    rel = Path(raw_path)
    if rel.is_absolute():
        raise ValueError(f"Unsafe {label} {raw_path!r}: absolute paths are not allowed")
    resolved = (base_resolved / rel).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Unsafe {label} {raw_path!r}: escapes base directory {base_resolved}"
        ) from exc
    return resolved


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

INFO_RENT_KEYS: tuple[str, ...] = (
    "full_ctx_delta_v",
    "full_ctx_se",
    "full_ctx_trap_sel",
    "interactive_delta_v",
    "info_rent_dv",
    "info_rent_se",
    "info_rent_p",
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
        return {
            k: _parse_strict_int(
                raw_d3.get(k, 0),
                field_name=f"item[{replayed.item_id}].d3_belief_revision.{k}",
                min_val=0,
            )
            for k in D3_BELIEF_REVISION_KEYS
        }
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
    mean_dv = math.fsum(dvs) / n if n else 0.0
    se = (
        math.sqrt(math.fsum((x - mean_dv) ** 2 for x in dvs) / (n * (n - 1)))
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
            probe_counts_by_id.get(
                str(r.get("item_id", "")) if isinstance(r, dict) else r.item_id
            )
            for r in replayed_items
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
    for d3_pct_key in ("d3_reprobe_pct", "d3_nb_revision_pct"):
        d3_val = entry[d3_pct_key]
        if d3_val is not None:
            d3_num = float(d3_val)
            if d3_num < 0.0 or d3_num > 100.0:
                raise ValueError(
                    f"Leaderboard entry {d3_pct_key} out of range [0.0, 100.0]: {d3_val!r}"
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
    existing_registry_entry: dict[str, Any] | None = None,
    non_reasoning: bool = False,
) -> dict[str, Any]:
    """Build a complete, schema-validated leaderboard entry from verified replay results."""
    _validate_safe_slug(key, label="model key")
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
            try:
                d3c = _extract_item_d3_counts(it, raw_rec, rep)
            except ValueError as exc:
                telemetry_errors.append(str(exc))
                d3c = None
            if d3c is not None:
                expected_mig_opp = (
                    len(rep.migrations_in_window) if rep.tier == "D3" else 0
                )
                for done_k, opp_k in (
                    ("d3_reprobe_done", "d3_reprobe_opp"),
                    ("d3_nb_revision_done", "d3_nb_revision_opp"),
                ):
                    done_v = d3c[done_k]
                    opp_v = d3c[opp_k]
                    if opp_v != expected_mig_opp:
                        telemetry_errors.append(
                            f"item[{rep.item_id}]: {opp_k}={opp_v} != expected {expected_mig_opp}"
                        )
                    if done_v < 0 or done_v > opp_v:
                        telemetry_errors.append(
                            f"item[{rep.item_id}]: {done_k}={done_v} out of range [0, {opp_v}]"
                        )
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
        is_full_ctx = bool(raw_fc_flag) or (
            raw_fc_flag is False and total_probes_observed == 0
        )

    legacy = (
        existing_registry_entry.get("legacy_telemetry")
        if isinstance(existing_registry_entry, dict) and not is_full_ctx
        else None
    ) or {}
    legacy_splits = legacy.get("splits") or {}
    if non_reasoning:
        is_reasoning = False
    elif (
        isinstance(existing_registry_entry, dict)
        and "is_reasoning" in existing_registry_entry
    ):
        is_reasoning = bool(existing_registry_entry["is_reasoning"])
    else:
        is_reasoning = not is_dm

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

    # Preserve non-null legacy v1 probe shares when v1 submission omits probe_counts
    if not is_full_ctx and legacy_splits:
        for sp_name, sp_dict in splits.items():
            leg_sp = legacy_splits.get(sp_name)
            if not isinstance(leg_sp, dict):
                continue
            for pf in (
                "vendor_probe_pct",
                "relay_probe_pct",
                "memo_probe_pct",
                "underlying_probe_pct",
            ):
                if sp_dict.get(pf) is None and leg_sp.get(pf) is not None:
                    sp_dict[pf] = leg_sp[pf]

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

    if is_full_ctx or is_dm:
        d3_reprobe_pct: float | None = None
        d3_nb_revision_pct: float | None = None
    elif d3_counts_list:
        reprobe_opp = sum(c["d3_reprobe_opp"] for c in d3_counts_list)
        reprobe_done = sum(c["d3_reprobe_done"] for c in d3_counts_list)
        nb_opp = sum(c["d3_nb_revision_opp"] for c in d3_counts_list)
        nb_done = sum(c["d3_nb_revision_done"] for c in d3_counts_list)
        if reprobe_done < 0 or reprobe_done > reprobe_opp:
            raise ValueError(
                f"d3_reprobe_done={reprobe_done} out of range [0, {reprobe_opp}]"
            )
        if nb_done < 0 or nb_done > nb_opp:
            raise ValueError(
                f"d3_nb_revision_done={nb_done} out of range [0, {nb_opp}]"
            )
        d3_reprobe_pct = (
            round(100.0 * reprobe_done / reprobe_opp, 1) if reprobe_opp > 0 else None
        )
        d3_nb_revision_pct = round(100.0 * nb_done / nb_opp, 1) if nb_opp > 0 else None
    else:
        d3_reprobe_pct = legacy.get("d3_reprobe_pct")
        d3_nb_revision_pct = legacy.get("d3_nb_revision_pct")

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
    if isinstance(profile, dict):
        has_profile_tokens = any(
            profile.get(k) is not None
            for k in (
                "axis6_prompt_tokens",
                "axis6_cached_prompt_tokens",
                "axis6_total_tokens",
            )
        )
        if has_profile_tokens:
            raw_p = profile.get("axis6_prompt_tokens")
            prof_prompt = (
                0
                if raw_p is None
                else _parse_strict_int(
                    raw_p,
                    field_name="profile.axis6_prompt_tokens",
                    min_val=0,
                )
            )
            raw_c = profile.get("axis6_cached_prompt_tokens")
            prof_cached = (
                0
                if raw_c is None
                else _parse_strict_int(
                    raw_c,
                    field_name="profile.axis6_cached_prompt_tokens",
                    min_val=0,
                )
            )
            if prof_cached > prof_prompt:
                raise ValueError(
                    f"profile has axis6_cached_prompt_tokens={prof_cached} > axis6_prompt_tokens={prof_prompt}"
                )
            raw_t = profile.get("axis6_total_tokens")
            prof_total = (
                prof_prompt
                if raw_t is None
                else _parse_strict_int(
                    raw_t,
                    field_name="profile.axis6_total_tokens",
                    min_val=0,
                )
            )
            if prof_total < prof_prompt:
                raise ValueError(
                    f"profile has axis6_total_tokens={prof_total} < axis6_prompt_tokens={prof_prompt}"
                )
            if tot_tokens == 0:
                tot_prompt = prof_prompt
                tot_cached = prof_cached
                tot_tokens = prof_total
    if tot_cached < 0 or tot_prompt < tot_cached or tot_tokens < tot_prompt:
        raise ValueError(
            f"Invalid monotonic token totals: total={tot_tokens}, prompt={tot_prompt}, cached={tot_cached}"
        )
    total_tokens_m = round(tot_tokens / 1e6, 2)
    cache_hit_pct = round(100.0 * tot_cached / tot_prompt, 1) if tot_prompt > 0 else 0.0

    if est_usd is None and isinstance(existing_registry_entry, dict):
        if not is_full_ctx:
            est_usd = existing_registry_entry.get("est_usd")
        if (
            est_usd is None
            and is_dm
            and existing_registry_entry.get("price_in_per_m") is not None
        ):
            in_cost = (
                tot_prompt * float(existing_registry_entry["price_in_per_m"]) / 1e6
            )
            out_price = existing_registry_entry.get("price_out_per_m")
            out_cost = (
                tot_comp * float(out_price) / 1e6 if out_price is not None else 0.0
            )
            est_usd = round(in_cost + out_cost, 2)
    if (
        est_rmb is None
        and isinstance(existing_registry_entry, dict)
        and not is_full_ctx
    ):
        est_rmb = existing_registry_entry.get("est_rmb")

    pct_bal_ref = _compute_pct_bal_ref(splits["all"]["delta_v"], offline_baselines)

    entry: dict[str, Any] = {
        "key": key,
        "label": label,
        "family": family,
        "edition": edition,
        "is_decision_model": is_dm,
        "is_full_context": is_full_ctx,
        "is_reasoning": is_reasoning,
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
        "probes_used": total_probes_observed,
        "vendor_probe_pct": splits["all"]["vendor_probe_pct"]
        if splits["all"]["vendor_probe_pct"] is not None
        else legacy.get("vendor_probe_pct"),
        "relay_probe_pct": splits["all"]["relay_probe_pct"]
        if splits["all"]["relay_probe_pct"] is not None
        else legacy.get("relay_probe_pct"),
        "memo_probe_pct": splits["all"]["memo_probe_pct"]
        if splits["all"]["memo_probe_pct"] is not None
        else legacy.get("memo_probe_pct"),
        "underlying_probe_pct": splits["all"]["underlying_probe_pct"]
        if splits["all"]["underlying_probe_pct"] is not None
        else legacy.get("underlying_probe_pct"),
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
        entry["edition_badge"] = (
            "Decision Model · Full-Ctx" if is_full_ctx else "Decision Model"
        )
        entry["edition_badge_zh"] = "决策型模型 · 全量" if is_full_ctx else "决策型模型"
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


def _load_render_llms_txt() -> Any:
    """Load `render_llms_txt` from sibling `scripts/build_site_data.py`."""
    build_script = Path(__file__).resolve().parent / "build_site_data.py"
    spec = importlib.util.spec_from_file_location("_spof_build_site_data", build_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {build_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render_llms_txt


def _resolve_submission_items_for_pairwise(
    models: list[dict[str, Any]],
    *,
    ingested_key: str,
    ingested_items: list[dict[str, Any]],
    registry_models: dict[str, dict[str, Any]],
    submissions_dir: Path,
) -> dict[str, list[dict[str, Any]]] | None:
    """Load per-item submission records for all models in `models` for pairwise stats."""
    items_by_key: dict[str, list[dict[str, Any]]] = {ingested_key: ingested_items}
    cwd_base = Path.cwd().resolve()
    for m in models:
        mkey = _validate_safe_slug(str(m["key"]), label="model key")
        if mkey == ingested_key:
            continue
        reg_entry = registry_models.get(mkey)
        candidates: list[Path] = []
        if isinstance(reg_entry, dict) and reg_entry.get("submission_file"):
            reg_sub_raw = str(reg_entry["submission_file"])
            reg_sub = _resolve_contained_path(
                cwd_base, reg_sub_raw, label=f"registry submission_file for {mkey}"
            )
            candidates.append(reg_sub)
            candidates.append(
                _resolve_contained_path(
                    submissions_dir,
                    _validate_safe_slug(
                        reg_sub.name, label=f"registry submission filename for {mkey}"
                    ),
                    label=f"submissions_dir entry for {mkey}",
                )
            )
        candidates.append(
            _resolve_contained_path(
                submissions_dir,
                f"{mkey}.submission.json",
                label=f"submission path for {mkey}",
            )
        )
        if mkey.endswith("-dm"):
            stripped_key = _validate_safe_slug(
                mkey.removesuffix("-dm"), label=f"stripped model key for {mkey}"
            )
            candidates.append(
                _resolve_contained_path(
                    submissions_dir,
                    f"{stripped_key}.submission.json",
                    label=f"submission path for {stripped_key}",
                )
            )
        sub_path = next((p for p in candidates if p.is_file()), None)
        if sub_path is None:
            return None
        sub_data = json.loads(sub_path.read_text(encoding="utf-8"))
        items_by_key[mkey] = list(sub_data.get("items", []))
    if not items_by_key:
        return None
    common_ids: set[str] | None = None
    for item_list in items_by_key.values():
        ids = {str(it["item_id"]) for it in item_list if "item_id" in it}
        common_ids = ids if common_ids is None else (common_ids & ids)
        if not common_ids:
            return None
    return items_by_key


def _resolve_fullctx_submission_path(
    key: str,
    *,
    existing_registry_entry: dict[str, Any] | None,
    submissions_fullctx_dir: Path,
) -> Path | None:
    """Locate a paired full-context submission JSON for a Decision Model key if present."""
    safe_key = _validate_safe_slug(key, label="model key")
    cwd_base = Path.cwd().resolve()
    candidates: list[Path] = []
    if isinstance(existing_registry_entry, dict) and existing_registry_entry.get(
        "fullctx_submission_file"
    ):
        reg_fc_raw = str(existing_registry_entry["fullctx_submission_file"])
        reg_fc = _resolve_contained_path(
            cwd_base, reg_fc_raw, label=f"fullctx_submission_file for {safe_key}"
        )
        candidates.append(reg_fc)
        candidates.append(
            _resolve_contained_path(
                submissions_fullctx_dir,
                _validate_safe_slug(
                    reg_fc.name, label=f"fullctx submission filename for {safe_key}"
                ),
                label=f"submissions_fullctx_dir entry for {safe_key}",
            )
        )
    candidates.append(
        _resolve_contained_path(
            submissions_fullctx_dir,
            f"{safe_key}.submission.json",
            label=f"fullctx submission path for {safe_key}",
        )
    )
    if safe_key.endswith("-dm"):
        stripped_key = _validate_safe_slug(
            safe_key.removesuffix("-dm"), label=f"stripped model key for {safe_key}"
        )
        candidates.append(
            _resolve_contained_path(
                submissions_fullctx_dir,
                f"{stripped_key}.submission.json",
                label=f"fullctx submission path for {stripped_key}",
            )
        )
    return next((p for p in candidates if p.is_file()), None)


def _attach_info_rent_if_paired(
    entry: dict[str, Any],
    *,
    raw_items: list[dict[str, Any]],
    lb: dict[str, Any],
    existing_registry_entry: dict[str, Any] | None,
    submissions_fullctx_dir: Path,
    prior_entry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute or preserve paired Full-Context minus Interactive info-rent fields on ``entry``."""
    if not entry.get("is_decision_model") or entry.get("is_full_context"):
        return None

    fc_path = _resolve_fullctx_submission_path(
        str(entry["key"]),
        existing_registry_entry=existing_registry_entry,
        submissions_fullctx_dir=submissions_fullctx_dir,
    )
    if fc_path is not None:
        fc_sub = json.loads(fc_path.read_text(encoding="utf-8"))
        fc_items = list(fc_sub.get("items", []))
        int_by_id = {str(r["item_id"]): float(r["delta_v"]) for r in raw_items}
        fc_by_id = {str(r["item_id"]): float(r["delta_v"]) for r in fc_items}
        common_ids = sorted(set(int_by_id.keys()) & set(fc_by_id.keys()))
        if len(common_ids) >= 2:
            rent = compute_info_rent(
                [fc_by_id[i] for i in common_ids],
                [int_by_id[i] for i in common_ids],
            )
            fc_pr = fc_sub.get("profile") or {}
            fc_all = _split_metrics(fc_items, is_full_context=True)
            fc_base_dv = (
                float(fc_pr["axis1_base_delta_v"])
                if "axis1_base_delta_v" in fc_pr
                else fc_all["delta_v"]
            )
            fc_base_se = (
                float(fc_pr["axis1_base_se"])
                if "axis1_base_se" in fc_pr
                else fc_all["se"]
            )
            fc_trap_sel = (
                round(float(fc_pr["axis1a_trap_selectivity"]) * 100.0, 1)
                if "axis1a_trap_selectivity" in fc_pr
                else fc_all["trap_sel_plain"]
            )
            rent_fields: dict[str, Any] = {
                "full_ctx_delta_v": fc_base_dv,
                "full_ctx_se": fc_base_se,
                "full_ctx_trap_sel": fc_trap_sel,
                "interactive_delta_v": entry["base_delta_v"],
                **rent,
            }
            entry.update(rent_fields)
            fc_key = f"{entry['key']}-fc"
            for fc_model in lb.get("v07_fullctx_models", []):
                if isinstance(fc_model, dict) and fc_model.get("key") == fc_key:
                    fc_model.update(rent_fields)
            return rent_fields

    if isinstance(prior_entry, dict) and all(k in prior_entry for k in INFO_RENT_KEYS):
        if prior_entry.get("base_delta_v") == entry.get("base_delta_v"):
            preserved = {k: prior_entry[k] for k in INFO_RENT_KEYS}
            entry.update(preserved)
            return preserved
    return None


def _build_registry_entry(
    entry: dict[str, Any],
    *,
    submission_file: str,
    existing_registry_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build or update a model registry entry preserving legacy & dual-track metadata."""
    existing_legacy = (
        existing_registry_entry.get("legacy_telemetry")
        if isinstance(existing_registry_entry, dict)
        else None
    ) or {}
    splits_legacy: dict[str, dict[str, Any]] = {}
    for sp_name, sp_val in entry.get("splits", {}).items():
        splits_legacy[sp_name] = {
            "underlying_probe_pct": sp_val.get("underlying_probe_pct"),
            "vendor_probe_pct": sp_val.get("vendor_probe_pct"),
            "relay_probe_pct": sp_val.get("relay_probe_pct"),
            "memo_probe_pct": sp_val.get("memo_probe_pct"),
        }
    legacy_telemetry: dict[str, Any] = {
        "early_exits_degraded": entry.get("early_exits_degraded"),
        "early_exit_precision": entry.get("early_exit_precision"),
        "mitigate_active_degraded": entry.get("mitigate_active_degraded"),
        "mitigate_precision": entry.get("mitigate_precision"),
        "vendor_probe_pct": entry.get("vendor_probe_pct"),
        "relay_probe_pct": entry.get("relay_probe_pct"),
        "memo_probe_pct": entry.get("memo_probe_pct"),
        "underlying_probe_pct": entry.get("underlying_probe_pct"),
        "d3_reprobe_pct": entry.get("d3_reprobe_pct"),
        "d3_nb_revision_pct": entry.get("d3_nb_revision_pct"),
        "splits": splits_legacy,
    }
    if entry.get("is_decision_model"):
        legacy_telemetry["active_precision"] = entry.get("active_precision")
        legacy_telemetry["active_deg_handled"] = entry.get("active_deg_handled")
    # Preserve any non-null historical fields if current entry still has None
    for k, v in existing_legacy.items():
        if k == "splits":
            continue
        if legacy_telemetry.get(k) is None and v is not None:
            legacy_telemetry[k] = v

    reg_entry: dict[str, Any] = {
        "key": entry["key"],
        "submission_file": submission_file,
    }
    if isinstance(existing_registry_entry, dict) and existing_registry_entry.get(
        "fullctx_submission_file"
    ):
        reg_entry["fullctx_submission_file"] = existing_registry_entry[
            "fullctx_submission_file"
        ]
    reg_entry.update(
        {
            "label": entry["label"],
            "family": entry["family"],
            "edition": entry["edition"],
            "is_decision_model": bool(entry["is_decision_model"]),
            "is_full_context": bool(entry["is_full_context"]),
            "is_reasoning": bool(entry["is_reasoning"]),
            "profile_tag": entry["profile_tag"],
            "profile_tag_zh": entry["profile_tag_zh"],
            "color": entry["color"],
            "summary": entry["summary"],
            "summary_zh": entry["summary_zh"],
        }
    )
    if isinstance(existing_registry_entry, dict):
        for fc_meta_key in (
            "fullctx_profile_tag",
            "fullctx_profile_tag_zh",
            "fullctx_summary",
            "fullctx_summary_zh",
        ):
            if fc_meta_key in existing_registry_entry:
                reg_entry[fc_meta_key] = existing_registry_entry[fc_meta_key]
    reg_entry["est_usd"] = entry.get("est_usd")
    reg_entry["est_rmb"] = entry.get("est_rmb")
    if (
        isinstance(existing_registry_entry, dict)
        and "price_in_per_m" in existing_registry_entry
    ):
        reg_entry["price_in_per_m"] = existing_registry_entry["price_in_per_m"]
    reg_entry["legacy_telemetry"] = legacy_telemetry
    return reg_entry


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
        "--registry",
        default=None,
        help=(
            "Model registry JSON path (reads results/model_registry.json by default for legacy "
            "fallbacks; writes back when --registry is passed or updating results/leaderboard_v0.7.json)."
        ),
    )
    ap.add_argument(
        "--submissions-dir",
        default="results/submissions",
        help="Directory containing committed *.submission.json files for pairwise recomputation.",
    )
    ap.add_argument(
        "--submissions-fullctx-dir",
        default="results/submissions_fullctx",
        help="Directory containing paired Full-Context *.submission.json files for DM info-rent calculation.",
    )
    ap.add_argument(
        "--llms-txt",
        default=None,
        help=(
            "Path to generated llms.txt (defaults to site/llms.txt when updating "
            "results/leaderboard_v0.7.json)."
        ),
    )
    ap.add_argument(
        "--pack", default="core", help="Frozen pack alias or path (default: core)."
    )
    ap.add_argument(
        "--key",
        required=True,
        type=_validate_model_key,
        help="Unique model slug key, e.g. claude-opus-5.5.",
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

    verify_kwargs: dict[str, Any] = {
        "tol": 1e-4,
        "require_group": "base",
        "strict_submission": True,
    }
    if "skip_privacy_scan" in inspect.signature(verify_and_replay_eval).parameters:
        verify_kwargs["skip_privacy_scan"] = True
    verify_res = verify_and_replay_eval(
        args.pack,
        sub_path,
        **verify_kwargs,
    )
    if verify_res.returncode != 0:
        raise SystemExit(verify_res.returncode)

    pack = BenchmarkPack.load(resolve_pack_path(args.pack), verify=True)
    lb_path = Path(args.leaderboard)
    lb = json.loads(lb_path.read_text(encoding="utf-8"))

    default_registry_path = Path("results/model_registry.json")
    registry_read_path = (
        Path(args.registry) if args.registry is not None else default_registry_path
    )
    registry_data: dict[str, Any] = {
        "schema_version": "spofbench_model_registry_v1",
        "updated": lb.get("site", {}).get("updated", "2026-12-14"),
        "models": {},
    }
    if registry_read_path.is_file():
        registry_data = json.loads(registry_read_path.read_text(encoding="utf-8"))
    registry_models: dict[str, dict[str, Any]] = dict(registry_data.get("models") or {})
    existing_reg_entry = registry_models.get(args.key)
    prior_entry = next(
        (m for m in lb.get("v07_models", []) if m.get("key") == args.key), None
    )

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
            existing_registry_entry=existing_reg_entry,
            non_reasoning=args.non_reasoning,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    _attach_info_rent_if_paired(
        entry,
        raw_items=verify_res.raw_items,
        lb=lb,
        existing_registry_entry=existing_reg_entry,
        submissions_fullctx_dir=Path(args.submissions_fullctx_dir),
        prior_entry=prior_entry,
    )

    if args.dry_run:
        print(json.dumps(entry, indent=2, ensure_ascii=False, allow_nan=False))
        return

    models = [m for m in lb["v07_models"] if m["key"] != args.key]
    models.append(entry)
    models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
    lb["v07_models"] = models
    updated_str = datetime.now(UTC).strftime("%Y-%m-%d")
    lb.setdefault("site", {})["updated"] = updated_str

    items_by_key = _resolve_submission_items_for_pairwise(
        models,
        ingested_key=args.key,
        ingested_items=verify_res.raw_items,
        registry_models=registry_models,
        submissions_dir=Path(args.submissions_dir),
    )
    if items_by_key is not None:
        lb["pairwise_choice_a"] = compute_pairwise_choice_a(models, items_by_key)

    payload = json.dumps(lb, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(lb_path, payload)
    default_lb_path = Path("results/leaderboard_v0.7.json")
    is_default_lb = lb_path.resolve() == default_lb_path.resolve()

    registry_write_path: Path | None = None
    if args.registry is not None:
        registry_write_path = Path(args.registry)
    elif is_default_lb:
        registry_write_path = default_registry_path
    if registry_write_path is not None:
        try:
            sub_rel = sub_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            sub_rel = str(sub_path)
        registry_models[args.key] = _build_registry_entry(
            entry,
            submission_file=sub_rel,
            existing_registry_entry=existing_reg_entry,
        )
        registry_data["schema_version"] = "spofbench_model_registry_v1"
        registry_data["updated"] = updated_str
        registry_data["models"] = registry_models
        atomic_write_text(
            registry_write_path,
            json.dumps(registry_data, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
        )

    site_path: Path | None = None
    if args.site_data is not None:
        site_path = Path(args.site_data)
    elif is_default_lb:
        site_path = Path("site/data/benchmark_data.json")
    if site_path is not None and site_path.resolve() != lb_path.resolve():
        atomic_write_text(site_path, payload)

    llms_path: Path | None = None
    if args.llms_txt is not None:
        llms_path = Path(args.llms_txt)
    elif is_default_lb:
        llms_path = Path("site/llms.txt")
    if llms_path is not None:
        render_llms_txt = _load_render_llms_txt()
        atomic_write_text(llms_path, render_llms_txt(lb))

    if site_path is not None and site_path.resolve() != lb_path.resolve():
        print(
            f"Ingested {args.label} ({entry['base_delta_v']:+.2f}k) into {lb_path} and {site_path} "
            f"({len(models)} total models, {len(lb.get('pairwise_choice_a', []))} pairs)"
        )
    else:
        print(
            f"Ingested {args.label} ({entry['base_delta_v']:+.2f}k) into {lb_path} "
            f"({len(models)} total models, {len(lb.get('pairwise_choice_a', []))} pairs)"
        )


if __name__ == "__main__":
    main()
