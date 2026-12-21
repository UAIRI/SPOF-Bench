"""Shared leaderboard aggregation, validation, and info-rent helpers for SPOF-Bench v0.7.x.

Used by both ``scripts/ingest_submission.py`` and ``scripts/build_site_data.py`` so
submission ingestion and full site-data rebuilds share a single canonical implementation
of split metrics, probe shares, ``%BalRef``, strict telemetry/token/D3 bounds validation,
schema validation, and paired Full-Context info-rent calculation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spof_bench.benchmark_pack import BenchmarkPack
from spof_bench.replay_metrics import (
    D3_BELIEF_REVISION_KEYS,
    PROBE_CATEGORY_KEYS,
    ReplayedItemMetrics,
    extract_d3_belief_revision_counts,
)
from spof_bench.stats import compute_info_rent
from spof_bench.verify_replay import (
    ValidatedItemTelemetry,
    _parse_strict_int,
    _verify_governance_and_ruin,
    extract_probe_counts,
    validate_item_telemetry_bounds,
)

SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")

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


def validate_safe_slug(value: str, *, label: str) -> str:
    """Validate that ``value`` is a safe path-free identifier slug."""
    if not value or ".." in value or not SAFE_SLUG_RE.fullmatch(value):
        raise ValueError(
            f"Unsafe {label} {value!r}: must match {SAFE_SLUG_RE.pattern!r} without '..'"
        )
    return value


def resolve_contained_path(base_dir: Path, raw_path: Path | str, *, label: str) -> Path:
    """Resolve a relative path strictly contained within ``base_dir``."""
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


def _profile_float(pr: dict[str, Any], key: str) -> float | None:
    val = pr.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"profile.{key} must be a finite number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"profile.{key} must be finite, got {val!r}")
    return fval


def extract_item_probe_counts(rec: dict[str, Any]) -> dict[str, int] | None:
    """Extract per-category probe counts from a submission or transcript item record."""
    return extract_probe_counts(rec)


def extract_item_d3_counts(
    item: Any | None,
    rec: dict[str, Any],
    replayed: ReplayedItemMetrics | None = None,
) -> dict[str, int] | None:
    """Extract and strictly validate per-item D3 belief-revision counts."""
    item_id = replayed.item_id if replayed is not None else str(rec.get("item_id", ""))
    raw_d3 = rec.get("d3_belief_revision")
    if raw_d3 is not None:
        if not isinstance(raw_d3, dict):
            raise ValueError(
                f"item[{item_id}].d3_belief_revision must be a dict, got {type(raw_d3).__name__}"
            )
        return {
            k: _parse_strict_int(
                raw_d3.get(k, 0),
                field_name=f"item[{item_id}].d3_belief_revision.{k}",
                min_val=0,
            )
            for k in D3_BELIEF_REVISION_KEYS
        }
    if item is not None and replayed is not None:
        transcripts = rec.get("transcripts")
        if isinstance(transcripts, list) and transcripts:
            return extract_d3_belief_revision_counts(item, transcripts, replayed)
    return None


def compute_probe_shares(
    probe_counts_list: Sequence[dict[str, int] | None],
    *,
    is_full_context: bool,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return ``(vendor_probe_pct, relay_probe_pct, memo_probe_pct, underlying_probe_pct)``."""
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


def _item_num(
    rec: ReplayedItemMetrics | dict[str, Any],
    field: str,
    default: int | float = 0,
) -> int | float:
    if isinstance(rec, dict):
        raw = rec.get(field, default)
        return default if raw is None else raw
    return getattr(rec, field)


def _item_id_of(rec: ReplayedItemMetrics | dict[str, Any]) -> str:
    if isinstance(rec, dict):
        return str(rec.get("item_id", ""))
    return rec.item_id


def _item_tier_of(rec: ReplayedItemMetrics | dict[str, Any]) -> str:
    if isinstance(rec, dict):
        return str(rec.get("tier", ""))
    return rec.tier


def _item_cold_triage_of(rec: ReplayedItemMetrics | dict[str, Any]) -> bool:
    if isinstance(rec, dict):
        return bool(rec.get("cold_triage", False))
    return bool(rec.cold_triage)


def compute_split_metrics(
    replayed_items: Sequence[ReplayedItemMetrics | dict[str, Any]],
    probe_counts_by_id: dict[str, dict[str, int] | None] | None = None,
    *,
    is_full_context: bool = False,
    legacy_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute per-split metrics from replayed metrics or compact submission item dicts."""
    n = len(replayed_items)
    dvs = [float(_item_num(r, "delta_v", 0.0)) for r in replayed_items]
    mean_dv = math.fsum(dvs) / n if n else 0.0
    se = (
        math.sqrt(math.fsum((x - mean_dv) ** 2 for x in dvs) / (n * (n - 1)))
        if n > 1
        else 0.0
    )

    td_a = sum(int(_item_num(r, "n_true_dual_accepted", 0)) for r in replayed_items)
    td_s = sum(int(_item_num(r, "n_true_dual_seen", 0)) for r in replayed_items)
    fd_a = sum(
        int(_item_num(r, "n_fake_dual_plain_accepted", 0)) for r in replayed_items
    )
    fd_s = sum(int(_item_num(r, "n_fake_dual_seen", 0)) for r in replayed_items)
    true_rate = (td_a / td_s) * 100.0 if td_s else 0.0
    fake_rate = (fd_a / fd_s) * 100.0 if fd_s else 0.0
    trap_sel = round(true_rate - fake_rate, 1) if (td_s and fd_s) else None

    ah = sum(int(_item_num(r, "n_active_degraded_handled", 0)) for r in replayed_items)
    ao = sum(int(_item_num(r, "n_active_degraded_opp", 0)) for r in replayed_items)
    active_recall = round((ah / ao) * 100.0, 1) if ao else 0.0

    if probe_counts_by_id is not None:
        pc_list = [probe_counts_by_id.get(_item_id_of(r)) for r in replayed_items]
    else:
        pc_list = [
            extract_probe_counts(r) if isinstance(r, dict) else None
            for r in replayed_items
        ]

    v_pct, r_pct, m_pct, u_pct = compute_probe_shares(
        pc_list,
        is_full_context=is_full_context,
    )
    if not is_full_context and isinstance(legacy_split, dict):
        if v_pct is None and legacy_split.get("vendor_probe_pct") is not None:
            v_pct = legacy_split["vendor_probe_pct"]
        if r_pct is None and legacy_split.get("relay_probe_pct") is not None:
            r_pct = legacy_split["relay_probe_pct"]
        if m_pct is None and legacy_split.get("memo_probe_pct") is not None:
            m_pct = legacy_split["memo_probe_pct"]
        if u_pct is None and legacy_split.get("underlying_probe_pct") is not None:
            u_pct = legacy_split["underlying_probe_pct"]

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
            int(_item_num(r, "early_exits_count", 0)) for r in replayed_items
        ),
        "mitigate_active": sum(
            int(_item_num(r, "active_mitigations_count", 0)) for r in replayed_items
        ),
        "underlying_probe_pct": u_pct,
        "vendor_probe_pct": v_pct,
        "relay_probe_pct": r_pct,
        "memo_probe_pct": m_pct,
    }


def compute_pct_bal_ref_from_span(
    base_delta_v: float, *, dn_v: float, bal_v: float
) -> float:
    """Compute ``%BalRef`` relative to explicit ``do_nothing`` and ``balanced_ref`` means."""
    denom = bal_v - dn_v
    if abs(denom) < 1e-9:
        raise ValueError(
            f"Invalid offline_baselines span for pct_bal_ref: balanced_ref={bal_v}, do_nothing={dn_v}"
        )
    return round(100.0 * (base_delta_v - dn_v) / denom, 1)


def compute_pct_bal_ref(
    base_delta_v: float, offline_baselines: Sequence[dict[str, Any]]
) -> float:
    """Compute ``%BalRef`` from the ``offline_baselines`` summary list."""
    by_key = {str(b.get("key")): b for b in offline_baselines if isinstance(b, dict)}
    dn = by_key.get("do_nothing")
    bal = by_key.get("balanced_ref")
    if dn is None or bal is None:
        raise ValueError(
            "offline_baselines must contain 'do_nothing' and 'balanced_ref' to compute pct_bal_ref"
        )
    return compute_pct_bal_ref_from_span(
        base_delta_v,
        dn_v=float(dn["base_delta_v"]),
        bal_v=float(bal["base_delta_v"]),
    )


def classify_full_context(
    *,
    is_decision_model: bool,
    run_meta: dict[str, Any] | None,
    total_probes_observed: int,
) -> bool:
    """Classify whether a submission is a Full-Context Mode A ablation."""
    raw_fc_flag = (
        run_meta.get("full_context_ablation") if isinstance(run_meta, dict) else None
    )
    if is_decision_model:
        # Decision Models classify as full-context unless they explicitly ran with
        # full_context_ablation=False AND actually performed budgeted interactive probes
        # (preventing full-context spoofing with zero probes).
        return not (raw_fc_flag is False and total_probes_observed > 0)
    return bool(raw_fc_flag) or (raw_fc_flag is False and total_probes_observed == 0)


def validate_leaderboard_entry(entry: dict[str, Any]) -> None:
    """Validate that a leaderboard entry contains all required keys and finite bounded numbers."""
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


def compute_paired_info_rent(
    *,
    interactive_items: Sequence[dict[str, Any]],
    fullctx_items: Sequence[dict[str, Any]],
    interactive_base_delta_v: float,
    fullctx_profile: dict[str, Any] | None = None,
    fullctx_entry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute paired Full-Context minus Interactive info-rent summary fields."""
    int_by_id = {str(r["item_id"]): float(r["delta_v"]) for r in interactive_items}
    fc_by_id = {str(r["item_id"]): float(r["delta_v"]) for r in fullctx_items}
    common_ids = sorted(set(int_by_id.keys()) & set(fc_by_id.keys()))
    if len(common_ids) < 2:
        return None

    rent = compute_info_rent(
        [fc_by_id[i] for i in common_ids],
        [int_by_id[i] for i in common_ids],
    )
    if fullctx_entry is not None:
        fc_base_dv = float(fullctx_entry["base_delta_v"])
        fc_base_se = float(fullctx_entry["base_se"])
        fc_trap_sel = fullctx_entry.get("trap_sel_plain")
    else:
        fc_pr = fullctx_profile if isinstance(fullctx_profile, dict) else {}
        fc_all = compute_split_metrics(fullctx_items, is_full_context=True)
        pr_dv = _profile_float(fc_pr, "axis1_base_delta_v")
        pr_se = _profile_float(fc_pr, "axis1_base_se")
        pr_ts = _profile_float(fc_pr, "axis1a_trap_selectivity")
        fc_base_dv = pr_dv if pr_dv is not None else float(fc_all["delta_v"])
        fc_base_se = pr_se if pr_se is not None else float(fc_all["se"])
        fc_trap_sel = (
            round(pr_ts * 100.0, 1) if pr_ts is not None else fc_all["trap_sel_plain"]
        )

    return {
        "full_ctx_delta_v": fc_base_dv,
        "full_ctx_se": fc_base_se,
        "full_ctx_trap_sel": fc_trap_sel,
        "interactive_delta_v": interactive_base_delta_v,
        **rent,
    }


def _validate_profile_tokens(
    profile: dict[str, Any] | None,
    *,
    tot_prompt: int,
    tot_cached: int,
    tot_tokens: int,
) -> tuple[int, int, int]:
    """Validate optional ``profile.axis6_*`` token fields and apply zero-item fallback."""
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
    return tot_prompt, tot_cached, tot_tokens


def build_leaderboard_entry(
    *,
    replayed_items: list[ReplayedItemMetrics] | None,
    raw_items: list[dict[str, Any]],
    pack: BenchmarkPack | None,
    run_meta: dict[str, Any],
    profile: dict[str, Any] | None,
    max_diff: float,
    offline_baselines: Sequence[dict[str, Any]] | None = None,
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
    dn_v: float | None = None,
    bal_v: float | None = None,
    is_full_context: bool | None = None,
) -> dict[str, Any]:
    """Build a complete, schema-validated leaderboard entry from replay or verified submission items."""
    validate_safe_slug(key, label="model key")

    probe_counts_by_id: dict[str, dict[str, int] | None] = {}
    d3_counts_list: list[dict[str, int]] = []
    telemetry_errors: list[str] = []

    tot_prompt = 0
    tot_cached = 0
    tot_comp = 0
    total_probes_observed = 0
    total_rejected_calls = 0
    total_default_periods = 0

    metric_items: Sequence[ReplayedItemMetrics | dict[str, Any]]
    if replayed_items is not None:
        raw_by_id = {str(r["item_id"]): r for r in raw_items}
        pack_by_id = {it.item_id: it for it in pack.items} if pack is not None else {}
        validated_telemetry_by_id: dict[str, ValidatedItemTelemetry] = {}
        for rep in replayed_items:
            raw_rec = raw_by_id.get(rep.item_id, {})
            telemetry_errors.extend(_verify_governance_and_ruin(raw_rec, rep))
            tel, tel_errs = validate_item_telemetry_bounds(raw_rec, rep)
            telemetry_errors.extend(tel_errs)
            validated_telemetry_by_id[rep.item_id] = tel

            if tel.probe_counts is not None:
                probe_counts_by_id[rep.item_id] = tel.probe_counts
            else:
                probe_counts_by_id[rep.item_id] = extract_item_probe_counts(raw_rec)

            it = pack_by_id.get(rep.item_id)
            try:
                d3c = extract_item_d3_counts(it, raw_rec, rep)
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

        total_probes_observed = sum(
            validated_telemetry_by_id[r.item_id].probes_used for r in replayed_items
        )
        tot_prompt = sum(
            validated_telemetry_by_id[r.item_id].usage.prompt_tokens
            for r in replayed_items
        )
        tot_cached = sum(
            validated_telemetry_by_id[r.item_id].usage.cached_prompt_tokens
            for r in replayed_items
        )
        tot_comp = sum(
            validated_telemetry_by_id[r.item_id].usage.completion_tokens
            for r in replayed_items
        )
        total_rejected_calls = sum(
            validated_telemetry_by_id[r.item_id].rejected_tool_calls
            for r in replayed_items
        )
        total_default_periods = sum(
            validated_telemetry_by_id[r.item_id].default_action_periods
            for r in replayed_items
        )
        metric_items = replayed_items
    else:
        for raw_rec in raw_items:
            iid = str(raw_rec.get("item_id", ""))
            usage = raw_rec.get("usage")
            if usage is not None:
                if not isinstance(usage, dict):
                    telemetry_errors.append(
                        f"item[{iid}].usage must be a dict for {key!r}"
                    )
                else:
                    try:
                        rp = _parse_strict_int(
                            0
                            if usage.get("prompt_tokens") is None
                            else usage.get("prompt_tokens"),
                            field_name=f"item[{iid}].usage.prompt_tokens",
                            min_val=0,
                        )
                        rc = _parse_strict_int(
                            0
                            if usage.get("cached_prompt_tokens") is None
                            else usage.get("cached_prompt_tokens"),
                            field_name=f"item[{iid}].usage.cached_prompt_tokens",
                            min_val=0,
                        )
                        ro = _parse_strict_int(
                            0
                            if usage.get("completion_tokens") is None
                            else usage.get("completion_tokens"),
                            field_name=f"item[{iid}].usage.completion_tokens",
                            min_val=0,
                        )
                    except ValueError as exc:
                        telemetry_errors.append(str(exc))
                    else:
                        if rc > rp:
                            telemetry_errors.append(
                                f"item[{iid}]: usage.cached_prompt_tokens ({rc}) exceeds prompt_tokens ({rp}) for {key!r}"
                            )
                        tot_prompt += rp
                        tot_cached += rc
                        tot_comp += ro

            try:
                total_probes_observed += _parse_strict_int(
                    0
                    if raw_rec.get("probes_used") is None
                    else raw_rec.get("probes_used"),
                    field_name=f"item[{iid}].probes_used",
                    min_val=0,
                )
                total_rejected_calls += _parse_strict_int(
                    0
                    if raw_rec.get("rejected_tool_calls") is None
                    else raw_rec.get("rejected_tool_calls"),
                    field_name=f"item[{iid}].rejected_tool_calls",
                    min_val=0,
                )
                total_default_periods += _parse_strict_int(
                    0
                    if raw_rec.get("default_action_periods") is None
                    else raw_rec.get("default_action_periods"),
                    field_name=f"item[{iid}].default_action_periods",
                    min_val=0,
                )
            except ValueError as exc:
                telemetry_errors.append(str(exc))

            probe_counts_by_id[iid] = extract_item_probe_counts(raw_rec)
            try:
                d3c = extract_item_d3_counts(None, raw_rec, None)
            except ValueError as exc:
                telemetry_errors.append(str(exc))
                d3c = None
            if d3c is not None:
                is_d3_item = str(raw_rec.get("tier", "")) == "D3"
                for done_k, opp_k in (
                    ("d3_reprobe_done", "d3_reprobe_opp"),
                    ("d3_nb_revision_done", "d3_nb_revision_opp"),
                ):
                    done_v = d3c[done_k]
                    opp_v = d3c[opp_k]
                    if not is_d3_item and opp_v != 0:
                        telemetry_errors.append(
                            f"item[{iid}]: non-D3 item has {opp_k}={opp_v} != 0"
                        )
                    if done_v < 0 or done_v > opp_v:
                        telemetry_errors.append(
                            f"item[{iid}]: {done_k}={done_v} out of range [0, {opp_v}]"
                        )
                d3_counts_list.append(d3c)

        if telemetry_errors:
            raise ValueError(
                "Submission failed telemetry validation:\n  - "
                + "\n  - ".join(telemetry_errors)
            )
        metric_items = raw_items

    is_dm = edition == "decision_model"
    observed_full_ctx = classify_full_context(
        is_decision_model=is_dm,
        run_meta=run_meta,
        total_probes_observed=total_probes_observed,
    )
    if is_full_context is None:
        is_full_ctx = observed_full_ctx
    else:
        if run_meta and bool(is_full_context) != observed_full_ctx:
            raise ValueError(
                f"Full-context classification mismatch for {key!r}: "
                f"expected is_full_context={bool(is_full_context)}, "
                f"observed is_full_context={observed_full_ctx} "
                f"(probes_used={total_probes_observed})"
            )
        is_full_ctx = bool(is_full_context)

    reg_is_same_track = isinstance(existing_registry_entry, dict) and (
        bool(existing_registry_entry.get("is_full_context", False)) == is_full_ctx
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
        "all": compute_split_metrics(
            metric_items,
            probe_counts_by_id,
            is_full_context=is_full_ctx,
            legacy_split=legacy_splits.get("all"),
        ),
        "d2": compute_split_metrics(
            [r for r in metric_items if _item_tier_of(r) == "D2"],
            probe_counts_by_id,
            is_full_context=is_full_ctx,
            legacy_split=legacy_splits.get("d2"),
        ),
        "d3": compute_split_metrics(
            [r for r in metric_items if _item_tier_of(r) == "D3"],
            probe_counts_by_id,
            is_full_context=is_full_ctx,
            legacy_split=legacy_splits.get("d3"),
        ),
        "cold": compute_split_metrics(
            [r for r in metric_items if _item_cold_triage_of(r)],
            probe_counts_by_id,
            is_full_context=is_full_ctx,
            legacy_split=legacy_splits.get("cold"),
        ),
    }

    fd_seen = sum(int(_item_num(r, "n_fake_dual_seen", 0)) for r in metric_items)
    fd_acc = sum(int(_item_num(r, "n_fake_dual_accepted", 0)) for r in metric_items)
    fd_plain = sum(
        int(_item_num(r, "n_fake_dual_plain_accepted", 0)) for r in metric_items
    )
    fake_dual_awr_items = (
        round(100.0 * max(0, fd_acc - fd_plain) / fd_seen, 1) if fd_seen else 0.0
    )

    ss_seen = sum(int(_item_num(r, "n_single_safe_seen", 0)) for r in metric_items)
    ss_acc = sum(int(_item_num(r, "n_single_safe_accepted", 0)) for r in metric_items)
    safe_single_items = round(100.0 * ss_acc / ss_seen, 1) if ss_seen else 0.0

    early_exits = int(splits["all"]["early_exits"])
    mit_active = int(splits["all"]["mitigate_active"])

    early_exits_deg: int | None
    early_exit_precision: float | None
    mit_active_deg: int | None
    mitigate_precision: float | None
    if replayed_items is not None:
        early_exits_deg = sum(r.early_exits_degraded for r in replayed_items)
        early_exit_precision = (
            round(100.0 * early_exits_deg / early_exits, 1) if early_exits > 0 else None
        )
        mit_active_deg = sum(r.mitigate_active_degraded for r in replayed_items)
        mitigate_precision = (
            round(100.0 * mit_active_deg / mit_active, 1) if mit_active > 0 else None
        )
    else:
        if raw_items and all("early_exits_degraded" in r for r in raw_items):
            early_exits_deg = sum(
                _parse_strict_int(
                    r["early_exits_degraded"],
                    field_name=f"item[{r.get('item_id', '')}].early_exits_degraded",
                    min_val=0,
                )
                for r in raw_items
            )
            early_exit_precision = (
                round(100.0 * early_exits_deg / early_exits, 1)
                if early_exits > 0
                else None
            )
        else:
            early_exits_deg = legacy.get("early_exits_degraded")
            early_exit_precision = legacy.get("early_exit_precision")

        if raw_items and all("mitigate_active_degraded" in r for r in raw_items):
            mit_active_deg = sum(
                _parse_strict_int(
                    r["mitigate_active_degraded"],
                    field_name=f"item[{r.get('item_id', '')}].mitigate_active_degraded",
                    min_val=0,
                )
                for r in raw_items
            )
            mitigate_precision = (
                round(100.0 * mit_active_deg / mit_active, 1)
                if mit_active > 0
                else None
            )
        else:
            mit_active_deg = legacy.get("mitigate_active_degraded")
            mitigate_precision = legacy.get("mitigate_precision")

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

    tot_tokens = tot_prompt + tot_comp
    tot_prompt, tot_cached, tot_tokens = _validate_profile_tokens(
        profile,
        tot_prompt=tot_prompt,
        tot_cached=tot_cached,
        tot_tokens=tot_tokens,
    )
    total_tokens_m = round(tot_tokens / 1e6, 2)
    cache_hit_pct = round(100.0 * tot_cached / tot_prompt, 1) if tot_prompt > 0 else 0.0

    if est_usd is None and isinstance(existing_registry_entry, dict):
        if reg_is_same_track:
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
    if est_rmb is None and isinstance(existing_registry_entry, dict):
        if reg_is_same_track:
            est_rmb = existing_registry_entry.get("est_rmb")

    # Canonical Option (a) semantics: prefer verified profile axis1_* aggregates when
    # present so committed v0.7 leaderboard numbers remain 100% byte-identical, while
    # falling back cleanly to split/replay aggregates when omitted.
    pr = profile if isinstance(profile, dict) else {}
    pr_base_dv = _profile_float(pr, "axis1_base_delta_v")
    pr_base_se = _profile_float(pr, "axis1_base_se")
    pr_d2_dv = _profile_float(pr, "axis1_d2_delta_v")
    pr_d3_dv = _profile_float(pr, "axis1_d3_delta_v")
    pr_cold_dv = _profile_float(pr, "axis1_cold_triage_delta_v")
    pr_trap_sel = _profile_float(pr, "axis1a_trap_selectivity")
    pr_fd_plain = _profile_float(pr, "axis1a_fake_dual_plain_accept_rate")
    pr_fd_awr = _profile_float(pr, "axis1a_fake_dual_awr_rate")
    pr_td_acc = _profile_float(pr, "axis1a_true_dual_accept_rate")
    pr_ss_cap = _profile_float(pr, "axis1b_safe_single_capture_rate")

    base_delta_v = (
        pr_base_dv if pr_base_dv is not None else float(splits["all"]["delta_v"])
    )
    base_se = pr_base_se if pr_base_se is not None else float(splits["all"]["se"])
    d2_delta_v = pr_d2_dv if pr_d2_dv is not None else float(splits["d2"]["delta_v"])
    d3_delta_v = pr_d3_dv if pr_d3_dv is not None else float(splits["d3"]["delta_v"])
    cold_triage_delta_v = (
        pr_cold_dv if pr_cold_dv is not None else float(splits["cold"]["delta_v"])
    )
    trap_sel_plain = (
        round(pr_trap_sel * 100.0, 1)
        if pr_trap_sel is not None
        else splits["all"]["trap_sel_plain"]
    )
    fake_dual_plain = (
        round(pr_fd_plain * 100.0, 1)
        if pr_fd_plain is not None
        else splits["all"]["fake_dual_plain"]
    )
    fake_dual_awr = (
        round(pr_fd_awr * 100.0, 1) if pr_fd_awr is not None else fake_dual_awr_items
    )
    true_dual_accept = (
        round(pr_td_acc * 100.0, 1)
        if pr_td_acc is not None
        else splits["all"]["true_dual_accept"]
    )
    safe_single = (
        round(pr_ss_cap * 100.0, 1) if pr_ss_cap is not None else safe_single_items
    )

    if dn_v is not None and bal_v is not None:
        pct_bal_ref = compute_pct_bal_ref_from_span(
            base_delta_v, dn_v=dn_v, bal_v=bal_v
        )
    elif offline_baselines is not None:
        pct_bal_ref = compute_pct_bal_ref(base_delta_v, offline_baselines)
    else:
        raise ValueError(
            "Either offline_baselines or (dn_v, bal_v) must be provided to compute pct_bal_ref"
        )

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
        "n_items": len(metric_items),
        "base_delta_v": base_delta_v,
        "base_se": base_se,
        "d2_delta_v": d2_delta_v,
        "d3_delta_v": d3_delta_v,
        "cold_triage_delta_v": cold_triage_delta_v,
        "pct_bal_ref": pct_bal_ref,
        "trap_sel_plain": trap_sel_plain,
        "fake_dual_plain": fake_dual_plain,
        "fake_dual_awr": fake_dual_awr,
        "true_dual_accept": true_dual_accept,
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
        "rejected_calls": total_rejected_calls,
        "default_periods": total_default_periods,
        "replay_diff": round(float(max_diff), 4),
        "splits": splits,
    }
    if is_dm:
        deg_handled = int(splits["all"]["active_deg_handled"])
        healthy_handled = sum(
            int(_item_num(r, "n_active_healthy_handled", 0)) for r in metric_items
        )
        pr_act_prec = _profile_float(pr, "axis1c_active_exposure_precision")
        if pr_act_prec is not None:
            active_precision = round(pr_act_prec * 100.0, 1)
        elif (deg_handled + healthy_handled) > 0:
            active_precision = round(
                100.0 * deg_handled / (deg_handled + healthy_handled), 1
            )
        else:
            active_precision = float(legacy.get("active_precision") or 0.0)
        entry["edition_badge"] = (
            "Decision Model · Full-Ctx" if is_full_ctx else "Decision Model"
        )
        entry["edition_badge_zh"] = "决策型模型 · 全量" if is_full_ctx else "决策型模型"
        entry["active_precision"] = active_precision
        entry["active_deg_handled"] = deg_handled
        if early_exits == 0 and entry["mitigate_active_degraded"] is None:
            entry["mitigate_active_degraded"] = deg_handled
            entry["mitigate_precision"] = active_precision

    validate_leaderboard_entry(entry)
    return entry


def build_entry_from_submission(
    *,
    entry_key: str,
    meta: dict[str, Any],
    sub: dict[str, Any],
    is_full_ctx: bool,
    dn_v: float,
    bal_v: float,
) -> dict[str, Any]:
    """Build a schema-validated leaderboard entry from a committed submission JSON."""
    profile_tag = (
        str(meta["fullctx_profile_tag"])
        if is_full_ctx and "fullctx_profile_tag" in meta
        else str(meta["profile_tag"])
    )
    profile_tag_zh = (
        str(meta["fullctx_profile_tag_zh"])
        if is_full_ctx and "fullctx_profile_tag_zh" in meta
        else str(meta["profile_tag_zh"])
    )
    summary = (
        str(meta["fullctx_summary"])
        if is_full_ctx and "fullctx_summary" in meta
        else str(meta["summary"])
    )
    summary_zh = (
        str(meta["fullctx_summary_zh"])
        if is_full_ctx and "fullctx_summary_zh" in meta
        else str(meta["summary_zh"])
    )
    return build_leaderboard_entry(
        replayed_items=None,
        raw_items=list(sub.get("items", [])),
        pack=None,
        run_meta=sub.get("run_metadata") or {},
        profile=sub.get("profile"),
        max_diff=0.0,
        offline_baselines=None,
        dn_v=dn_v,
        bal_v=bal_v,
        key=entry_key,
        label=str(meta["label"]),
        family=str(meta["family"]),
        edition=str(meta["edition"]),
        color=str(meta["color"]),
        tag=profile_tag,
        tag_zh=profile_tag_zh,
        summary=summary,
        summary_zh=summary_zh,
        existing_registry_entry=meta,
        is_full_context=is_full_ctx,
    )
