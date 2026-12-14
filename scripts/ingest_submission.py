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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forkbench.benchmark_pack import BenchmarkPack, resolve_pack_path
from forkbench.verify_replay import load_eval_payload, verify_eval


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

    counts = {"vendor_disclosure": 0, "entity_name": 0, "relay_spec": 0, "reviewer_memo": 0, "other": 0}
    for r in items:
        ptc = r.get("probe_type_counts")
        if isinstance(ptc, dict):
            for k in counts:
                v = ptc.get(k, 0)
                if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    counts[k] += v
        elif isinstance(r.get("transcripts"), list):
            for tr in r["transcripts"]:
                if not isinstance(tr, dict):
                    continue
                for msg in tr.get("messages") or []:
                    if not isinstance(msg, dict) or msg.get("role") != "assistant":
                        continue
                    for tc in msg.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") or {}
                        if not isinstance(fn, dict) or fn.get("name") != "probe_document":
                            continue
                        raw_args = fn.get("arguments", "{}")
                        try:
                            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            if not isinstance(args, dict):
                                args = {}
                        except Exception:
                            args = {}
                        q = str(args.get("doc_id") or args.get("entity_name") or "")
                        pt = q.split(":")[0] if ":" in q else "entity_name"
                        if pt in counts:
                            counts[pt] += 1
                        else:
                            counts["other"] += 1

    tot_p = sum(counts.values())
    if is_full_context or tot_p == 0:
        v_pct = 0.0
        r_pct = 0.0
        m_pct = 0.0
        u_pct: float | None = None if is_full_context else 0.0
    else:
        v_pct = round(100.0 * (counts["vendor_disclosure"] + counts["entity_name"]) / tot_p, 1)
        r_pct = round(100.0 * counts["relay_spec"] / tot_p, 1)
        m_pct = round(100.0 * counts["reviewer_memo"] / tot_p, 1)
        u_pct = round(100.0 * (counts["vendor_disclosure"] + counts["entity_name"] + counts["relay_spec"]) / tot_p, 1)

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
    ap.add_argument("--color", default="#38bdf8", help="Hex plot color.")
    ap.add_argument("--tag", default="External Submission", help="Short English tag.")
    ap.add_argument("--tag-zh", default="外部提交模型", help="Short Chinese tag.")
    ap.add_argument("--summary", default="Replay-verified Core Base-64 external submission.", help="English summary.")
    ap.add_argument("--summary-zh", default="通过离线重放校验的 Core Base-64 外部提交结果。", help="Chinese summary.")
    ap.add_argument("--dry-run", action="store_true", help="Verify and print computed entry without writing.")
    args = ap.parse_args(argv)

    sub_path = Path(args.submission)
    rc = verify_eval(args.pack, sub_path, tol=1e-4)
    if rc != 0:
        raise SystemExit(rc)

    pack = BenchmarkPack.load(resolve_pack_path(args.pack), verify=True)
    expected_base_ids = {it.item_id for it in pack.items if it.group == "base"}
    items, run_meta, _ = load_eval_payload(sub_path)
    got_ids = {r["item_id"] for r in items}
    if got_ids != expected_base_ids:
        raise SystemExit(
            f"ERROR: Core Base-64 submission must cover all {len(expected_base_ids)} base items "
            f"(missing={len(expected_base_ids - got_ids)}, extra={len(got_ids - expected_base_ids)})."
        )

    is_dm = args.edition == "decision_model"
    is_full_ctx = bool(run_meta.get("full_context_ablation", is_dm))
    splits = {
        "all": _split_metrics(items, is_full_context=is_full_ctx),
        "d2": _split_metrics([r for r in items if r.get("tier") == "D2"], is_full_context=is_full_ctx),
        "d3": _split_metrics([r for r in items if r.get("tier") == "D3"], is_full_context=is_full_ctx),
        "cold": _split_metrics([r for r in items if r.get("cold_triage")], is_full_context=is_full_ctx),
    }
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
        "trap_sel_plain": splits["all"]["trap_sel_plain"],
        "fake_dual_plain": splits["all"]["fake_dual_plain"],
        "true_dual_accept": splits["all"]["true_dual_accept"],
        "active_recall": splits["all"]["active_recall"],
        "early_exits": splits["all"]["early_exits"],
        "mitigate_active": splits["all"]["mitigate_active"],
        "probes_used": sum(int(r.get("probes_used", 0)) for r in items),
        "rejected_calls": sum(int(r.get("rejected_tool_calls", 0)) for r in items),
        "default_periods": sum(int(r.get("default_action_periods", 0)) for r in items),
        "replay_diff": 0.0,
        "splits": splits,
    }
    if is_dm:
        entry["edition_badge"] = "Decision Model"
        entry["edition_badge_zh"] = "决策型模型"

    if args.dry_run:
        print(json.dumps(entry, indent=2, ensure_ascii=False))
        return

    lb_path = Path(args.leaderboard)
    lb = json.loads(lb_path.read_text(encoding="utf-8"))
    models = [m for m in lb["v07_models"] if m["key"] != args.key]
    models.append(entry)
    models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
    lb["v07_models"] = models
    lb.setdefault("site", {})["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lb_path.write_text(json.dumps(lb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Ingested {args.label} ({entry['base_delta_v']:+.2f}k) into {lb_path} ({len(models)} total models)")


if __name__ == "__main__":
    main()
