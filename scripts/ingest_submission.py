#!/usr/bin/env python3
"""Verify and ingest a compact SPOF-Bench v0.7.0 submission into results/leaderboard_v0.7.json.

Workflow:
  1. Verifies deterministic offline replay parity (`max |ΔV_live - ΔV_replay| == 0.0000`)
     against the frozen `forkbench_core_v0.7.json` pack (64 base items required for main board).
  2. Recomputes official Choice A pooled and per-split (`All / D2 / D3 / Cold`) metrics directly
     from the verified items.
  3. Upserts the verified entry into `results/leaderboard_v0.7.json` sorted by `base_delta_v`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.privacy import scan_json_file, scan_mapping
from spof_bench.verify_replay import extract_probe_counts, load_eval_payload, verify_eval

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _validate_hex_color(value: str) -> str:
    if not _HEX_COLOR_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(
            f"Invalid --color {value!r}: must match ^#[0-9a-fA-F]{{6}}$ (e.g. #38bdf8)."
        )
    return value


def _compute_pct_bal_ref(base_delta_v: float, leaderboard_data: dict[str, Any] | None) -> float | None:
    if not isinstance(leaderboard_data, dict):
        return None
    baselines = leaderboard_data.get("offline_baselines")
    if not isinstance(baselines, list):
        return None
    bl_map = {b.get("key"): b for b in baselines if isinstance(b, dict)}
    bal_v = bl_map.get("balanced_ref", {}).get("base_delta_v")
    dn_v = bl_map.get("do_nothing", {}).get("base_delta_v")
    if bal_v is None or dn_v is None:
        return None
    bal_f = float(bal_v)
    dn_f = float(dn_v)
    if bal_f == dn_f:
        return None
    return round(100.0 * (base_delta_v - dn_f) / (bal_f - dn_f), 1)


def _split_metrics(items: list[dict[str, Any]], is_full_context: bool) -> dict[str, Any]:
    n = len(items)
    dvs = [float(r["delta_v"]) for r in items]
    mean_dv = sum(dvs) / n if n else 0.0
    se = math.sqrt(sum((x - mean_dv) ** 2 for x in dvs) / (n * (n - 1))) if n > 1 else 0.0
    td_a = sum(int(r.get("n_true_dual_accepted", 0)) for r in items)
    td_s = sum(int(r.get("n_true_dual_seen", 0)) for r in items)
    fd_a = sum(int(r.get("n_fake_dual_plain_accepted", r.get("n_fake_dual_accepted", 0))) for r in items)
    fd_s = sum(int(r.get("n_fake_dual_seen", 0)) for r in items)
    true_rate = (td_a / td_s) * 100.0 if td_s else 0.0
    fake_rate = (fd_a / fd_s) * 100.0 if fd_s else 0.0
    trap_sel = round(true_rate - fake_rate, 1) if (td_s and fd_s) else None
    ah = sum(int(r.get("n_active_degraded_handled", 0)) for r in items)
    ao = sum(int(r.get("n_active_degraded_opp", 0)) for r in items)

    if is_full_context:
        u_pct: float | None = None
        v_pct: float | None = 0.0
        r_pct: float | None = 0.0
        m_pct: float | None = 0.0
    else:
        counts = {"vendor_disclosure": 0, "entity_name": 0, "relay_spec": 0, "reviewer_memo": 0, "other": 0}
        has_probe_source = False
        for r in items:
            item_counts = extract_probe_counts(r)
            if item_counts is not None:
                has_probe_source = True
                for k, v in item_counts.items():
                    counts[k] += v
        if not has_probe_source:
            u_pct = None
            v_pct = None
            r_pct = None
            m_pct = None
        else:
            tot_p = sum(counts.values())
            if tot_p == 0:
                u_pct = 0.0
                v_pct = 0.0
                r_pct = 0.0
                m_pct = 0.0
            else:
                v_pct = round(100.0 * (counts["vendor_disclosure"] + counts["entity_name"]) / tot_p, 1)
                r_pct = round(100.0 * counts["relay_spec"] / tot_p, 1)
                m_pct = round(100.0 * counts["reviewer_memo"] / tot_p, 1)
                u_pct = round(
                    100.0 * (counts["vendor_disclosure"] + counts["entity_name"] + counts["relay_spec"]) / tot_p,
                    1,
                )

    return {
        "n_items": n,
        "delta_v": round(mean_dv, 2),
        "se": round(se, 2),
        "trap_sel_plain": trap_sel,
        "true_dual_accept": round(true_rate, 1),
        "fake_dual_plain": round(fake_rate, 1),
        "active_recall": round((ah / ao) * 100.0, 1) if ao else 0.0,
        "active_deg_handled": ah,
        "active_deg_opp": ao,
        "early_exits": sum(int(r.get("early_exits_count", 0)) for r in items),
        "mitigate_active": sum(int(r.get("active_mitigations_count", 0)) for r in items),
        "underlying_probe_pct": u_pct,
        "vendor_probe_pct": v_pct,
        "relay_probe_pct": r_pct,
        "memo_probe_pct": m_pct,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Verify and ingest a SPOF-Bench v0.7.0 submission JSON.")
    ap.add_argument("--submission", required=True, help="Path to replayable submission/eval JSON.")
    ap.add_argument("--leaderboard", default="results/leaderboard_v0.7.json", help="Target leaderboard JSON.")
    ap.add_argument("--pack", default="core", help="Frozen pack alias or path (default: core).")
    ap.add_argument("--key", required=True, help="Unique model slug key, e.g. claude-opus-5.5.")
    ap.add_argument("--label", required=True, help="Display label on leaderboard.")
    ap.add_argument("--family", required=True, help="Model organization / family name.")
    ap.add_argument("--edition", default="llm", choices=["llm", "decision_model"])
    ap.add_argument("--color", default="#38bdf8", type=_validate_hex_color, help="Hex plot color (#RRGGBB).")
    ap.add_argument("--tag", default="External Submission", help="Short English tag.")
    ap.add_argument("--tag-zh", default="外部提交模型", help="Short Chinese tag.")
    ap.add_argument("--summary", default="Replay-verified Core Base-64 external submission.", help="English summary.")
    ap.add_argument("--summary-zh", default="通过离线重放校验的 Core Base-64 外部提交结果。", help="Chinese summary.")
    ap.add_argument("--held-out-verified", action="store_true", help="Mark entry as verified on the maintainer-hosted held-out private split.")
    ap.add_argument("--held-out-split-version", default=None, help="Private split version label (e.g. 'Private Split v0.7'). Requires --held-out-verified.")
    ap.add_argument("--held-out-verified-date", default=None, help="ISO date YYYY-MM-DD of held-out verification (defaults to today UTC when --held-out-verified is set).")
    ap.add_argument("--held-out-delta-v", type=float, default=None, help="Optional Base ΔV ($k) measured on the held-out private split. Requires --held-out-verified.")
    ap.add_argument("--dry-run", action="store_true", help="Verify and print computed entry without writing.")
    args = ap.parse_args(argv)

    if not args.held_out_verified and (
        args.held_out_split_version is not None
        or args.held_out_verified_date is not None
        or args.held_out_delta_v is not None
    ):
        ap.error(
            "--held-out-split-version, --held-out-verified-date, and --held-out-delta-v require --held-out-verified"
        )
    if args.held_out_verified_date is not None:
        try:
            datetime.strptime(args.held_out_verified_date, "%Y-%m-%d")
        except ValueError as exc:
            ap.error(f"--held-out-verified-date must be YYYY-MM-DD (got {args.held_out_verified_date!r}): {exc}")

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

    rc = verify_eval(args.pack, sub_path, tol=1e-4)
    if rc != 0:
        raise SystemExit(rc)

    pack = BenchmarkPack.load(resolve_pack_path(args.pack), verify=True)
    expected_base_ids = {it.item_id for it in pack.items if it.group == "base"}
    items, run_meta, profile = load_eval_payload(sub_path)
    got_ids = {r["item_id"] for r in items}
    if got_ids != expected_base_ids:
        raise SystemExit(
            f"ERROR: Core Base-64 submission must cover all {len(expected_base_ids)} base items "
            f"(missing={len(expected_base_ids - got_ids)}, extra={len(got_ids - expected_base_ids)})."
        )

    lb_path = Path(args.leaderboard)
    lb_data: dict[str, Any] | None = None
    if lb_path.exists():
        lb_data = json.loads(lb_path.read_text(encoding="utf-8"))

    is_dm = args.edition == "decision_model"
    is_full_ctx = True if is_dm else bool(run_meta.get("full_context_ablation", False))
    splits = {
        "all": _split_metrics(items, is_full_context=is_full_ctx),
        "d2": _split_metrics([r for r in items if r.get("tier") == "D2"], is_full_context=is_full_ctx),
        "d3": _split_metrics([r for r in items if r.get("tier") == "D3"], is_full_context=is_full_ctx),
        "cold": _split_metrics([r for r in items if r.get("cold_triage")], is_full_context=is_full_ctx),
    }

    pct_bal_ref = _compute_pct_bal_ref(splits["all"]["delta_v"], lb_data)

    fd_s = sum(int(r.get("n_fake_dual_seen", 0)) for r in items)
    fd_awr = sum(
        max(0, int(r.get("n_fake_dual_accepted", 0)) - int(r.get("n_fake_dual_plain_accepted", r.get("n_fake_dual_accepted", 0))))
        for r in items
    )
    ss_a = sum(int(r.get("n_single_safe_accepted", 0)) for r in items)
    ss_s = sum(int(r.get("n_single_safe_seen", 0)) for r in items)
    fake_dual_awr = round((fd_awr / fd_s) * 100.0, 1) if fd_s else 0.0
    safe_single = round((ss_a / ss_s) * 100.0, 1) if ss_s else 0.0

    exits_tot = splits["all"]["early_exits"]
    mit_tot = splits["all"]["mitigate_active"]
    deg_handled = splits["all"]["active_deg_handled"]
    hlth_handled = sum(int(r.get("n_active_healthy_handled", 0)) for r in items)

    if isinstance(profile, dict) and profile.get("axis1c_active_exposure_precision") is not None:
        act_prec_pct: float | None = round(float(profile["axis1c_active_exposure_precision"]) * 100.0, 1)
        prec_counts = profile.get("axis1c_active_exposure_precision_counts")
        if isinstance(prec_counts, list) and len(prec_counts) >= 1:
            deg_handled = int(prec_counts[0])
    else:
        tot_handled = deg_handled + hlth_handled
        act_prec_pct = round((deg_handled / tot_handled) * 100.0, 1) if tot_handled > 0 else (0.0 if is_dm else None)

    early_exits_degraded: int | None = None
    early_exit_precision: float | None = None
    mitigate_active_degraded: int | None = None
    mitigate_precision: float | None = None
    if is_dm:
        mitigate_active_degraded = deg_handled if exits_tot == 0 else None
        mitigate_precision = act_prec_pct if exits_tot == 0 else None
    else:
        if exits_tot == 0 and mit_tot == 0:
            early_exits_degraded = 0
            mitigate_active_degraded = 0
        elif exits_tot == 0 and mit_tot > 0:
            early_exits_degraded = 0
            mitigate_active_degraded = deg_handled
            mitigate_precision = act_prec_pct
        elif mit_tot == 0 and exits_tot > 0:
            mitigate_active_degraded = 0
            early_exits_degraded = deg_handled
            early_exit_precision = act_prec_pct

    entry: dict[str, Any] = {
        "key": args.key,
        "label": args.label,
        "family": args.family,
        "edition": args.edition,
        "is_decision_model": is_dm,
        "is_full_context": is_full_ctx,
        "is_reasoning": not is_dm,
        "profile_tag": args.tag,
        "profile_tag_zh": args.tag_zh,
        "color": args.color,
        "summary": args.summary,
        "summary_zh": args.summary_zh,
        "n_items": len(items),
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
        "early_exits": exits_tot,
        "early_exits_degraded": early_exits_degraded,
        "early_exit_precision": early_exit_precision,
        "mitigate_active": mit_tot,
        "mitigate_active_degraded": mitigate_active_degraded,
        "mitigate_precision": mitigate_precision,
        "probes_used": sum(int(r.get("probes_used", 0)) for r in items),
        "vendor_probe_pct": splits["all"]["vendor_probe_pct"],
        "relay_probe_pct": splits["all"]["relay_probe_pct"],
        "memo_probe_pct": splits["all"]["memo_probe_pct"],
        "underlying_probe_pct": splits["all"]["underlying_probe_pct"],
        "d3_reprobe_pct": None,
        "d3_nb_revision_pct": None,
        "rejected_calls": sum(int(r.get("rejected_tool_calls", 0)) for r in items),
        "default_periods": sum(int(r.get("default_action_periods", 0)) for r in items),
        "replay_diff": 0.0,
        "splits": splits,
    }
    if is_dm:
        entry["edition_badge"] = "Decision Model"
        entry["edition_badge_zh"] = "决策型模型"
        entry["active_precision"] = act_prec_pct
        entry["active_deg_handled"] = deg_handled
    if args.held_out_verified:
        entry["held_out_verified"] = True
        entry["held_out_split_version"] = args.held_out_split_version or "Private Split v0.7"
        entry["held_out_verified_date"] = args.held_out_verified_date or datetime.now(UTC).strftime("%Y-%m-%d")
        if args.held_out_delta_v is not None:
            entry["held_out_delta_v"] = round(float(args.held_out_delta_v), 2)

    if args.dry_run:
        print(json.dumps(entry, indent=2, ensure_ascii=False))
        return

    lb = lb_data if lb_data is not None else json.loads(lb_path.read_text(encoding="utf-8"))
    models = [m for m in lb["v07_models"] if m["key"] != args.key]
    models.append(entry)
    models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
    lb["v07_models"] = models
    lb.setdefault("site", {})["updated"] = datetime.now(UTC).strftime("%Y-%m-%d")
    lb_path.write_text(json.dumps(lb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Ingested {args.label} ({entry['base_delta_v']:+.2f}k) into {lb_path} ({len(models)} total models)")


if __name__ == "__main__":
    main()
