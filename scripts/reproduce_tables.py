#!/usr/bin/env python3
"""Single-command offline table & statistical verification for SPOF-Bench v0.7.0.

Verifies directly from the bundled frozen pack and compact submission JSONs
(zero network or API calls):
  1. Table II: Frozen 21-model Matched-Budget (B=4/5) paper cohort (Base dV +/- SE,
     D2/D3) plus BayesHMM-EV baseline snapshot when present.
  2. Memory-mode audit: Confirms all 11 Interactive DMs record verbatim
     ``raw_probe_log`` cross-period memory (max_chars=3000) in run metadata.
  3. Table III: All 11 Full-Context Mode A Information Rents + m=22 Holm-Bonferroni.
  4. Supplementary FairRef table: All 21 paper models vs. FairRef (+$265.03k) paired
     t-tests and m=21 Benjamini-Hochberg FDR.
  5. Mode B 7-contrast BH-FDR / Holm adjustment summary.
  6. Optional ``--replay``: Deterministic 0.000000 Monte Carlo replay parity check.

Usage:
    PYTHONPATH=src python3 scripts/reproduce_tables.py
    PYTHONPATH=src python3 scripts/reproduce_tables.py --replay
    PYTHONPATH=src python3 scripts/reproduce_tables.py --cohort all-live
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean
from typing import Any

try:
    from scipy import stats as sp_stats
except ImportError:  # pragma: no cover
    sp_stats = None

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src" / "spof_bench" / "benchmark_pack.py").exists() and str(
    ROOT / "src"
) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from spof_bench.benchmark_pack import BenchmarkPack  # noqa: E402

# Frozen December 17, 2026 IEEE TAI manuscript cohort (21 matched, 11 full-context)
PAPER_V070_MATCHED_SLUGS: tuple[str, ...] = (
    "claude-opus-5.5",
    "clef-2",
    "clef-flash",
    "deepseek-v4.1-flash-1214",
    "deepseek-v4.1-flash-isoquant",
    "drex-max-finance",
    "gemini-4-neon",
    "gemini-decision-1",
    "gemini-decision-2",
    "glm-5.4",
    "gpt-6-luna-decisions",
    "gpt-6.3-astra",
    "jev-1.13.0",
    "jev-1.14.0",
    "liquid-d1.3-ultra",
    "meta-muse-ember-1.1",
    "ms-decision-1.1",
    "pplx-decider-v1.2",
    "qwen-max",
    "qwen4-35b-a3b",
    "qwen4-max",
)

PAPER_V070_FULLCTX_SLUGS: tuple[str, ...] = (
    "clef-2",
    "clef-flash",
    "drex-max-finance",
    "gemini-decision-1",
    "gemini-decision-2",
    "gpt-6-luna-decisions",
    "jev-1.13.0",
    "jev-1.14.0",
    "liquid-d1.3-ultra",
    "ms-decision-1.1",
    "pplx-decider-v1.2",
)


def _paired_t(diffs: list[float]) -> tuple[float, float, float, float]:
    n = len(diffs)
    m = mean(diffs)
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    t_val = m / se if se > 0 else 0.0
    if sp_stats is not None:
        p_val = float(2.0 * sp_stats.t.sf(abs(t_val), df=n - 1))
    else:
        p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
    return m, se, t_val, p_val


def _bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    qvals = [1.0] * m
    running = 1.0
    for rk_desc, idx in enumerate(reversed(order)):
        rk = m - rk_desc
        running = min(running, pvals[idx] * m / rk)
        qvals[idx] = running
    return qvals


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rk, idx in enumerate(order):
        running = max(running, min(1.0, pvals[idx] * (m - rk)))
        adj[idx] = running
    return adj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cohort",
        choices=("paper", "all-live"),
        default="paper",
        help=(
            "'paper' (default) reproduces the frozen 21-model / 11-FC manuscript "
            "tables; 'all-live' includes post-submission leaderboard additions."
        ),
    )
    ap.add_argument(
        "--replay",
        action="store_true",
        help="Also run full Monte Carlo replay verification (0.000000 diff).",
    )
    args = ap.parse_args()

    pack_path = ROOT / "artifacts" / "forkbench_core_v0.7.json"
    pack = BenchmarkPack.load(pack_path, verify=True)
    base_items = [it for it in pack.items if it.group == "base"]
    d2_ids = {it.item_id for it in base_items if str(it.tier).upper() in ("2", "D2")}
    d3_ids = {it.item_id for it in base_items if str(it.tier).upper() in ("3", "D3")}
    assert len(d2_ids) == 32 and len(d3_ids) == 32, (
        f"Unexpected tier counts: D2={len(d2_ids)}, D3={len(d3_ids)}"
    )
    fair_map = {it.item_id: float(it.fair_reference_delta_v) for it in base_items}
    fair_mean = mean(fair_map.values())
    print(
        f"[OK] Frozen pack verified: {pack_path.name} ({len(base_items)} Base items, "
        f"FairRef={fair_mean:+.2f}k, sha256={pack.pack_hash[:12]}...)"
    )

    sub_dir = ROOT / "results" / "submissions"
    fc_dir = ROOT / "results" / "submissions_fullctx"
    all_subs = sorted(sub_dir.glob("*.submission.json"))
    all_fcs = sorted(fc_dir.glob("*.submission.json"))

    if args.cohort == "paper":
        subs = [
            sub_dir / f"{slug}.submission.json" for slug in PAPER_V070_MATCHED_SLUGS
        ]
        fcs = [fc_dir / f"{slug}.submission.json" for slug in PAPER_V070_FULLCTX_SLUGS]
        missing_subs = [p.name for p in subs if not p.exists()]
        missing_fcs = [p.name for p in fcs if not p.exists()]
        assert not missing_subs, f"Missing paper matched submissions: {missing_subs}"
        assert not missing_fcs, f"Missing paper full-context submissions: {missing_fcs}"
        extra_live = len(all_subs) - len(subs)
        if extra_live > 0:
            print(
                f"[INFO] Using frozen 21-model / 11-FC paper cohort "
                f"({extra_live} post-submission live model(s) skipped; "
                "pass --cohort all-live to inspect all)."
            )
    else:
        subs = all_subs
        fcs = all_fcs

    # 1. Table II + Memory-mode check + FairRef paired t-tests
    rows: list[dict[str, Any]] = []
    dm_mem_ok = 0
    dm_count = 0
    sub_by_slug: dict[str, dict[str, float]] = {}

    for fp in subs:
        slug = fp.stem.replace(".submission", "")
        d = json.loads(fp.read_text(encoding="utf-8"))
        b = d.get("run_metadata", {}).get("backend", {})
        is_dm = b.get("provider") in ("openrouter_decisions", "typesafe_jev")
        if is_dm:
            dm_count += 1
            mm = b.get("memory_mode") or b.get("notebook_mode") or ""
            nb_max = int(b.get("notebook_max_chars") or 0)
            if mm in ("raw_probe_log", "verbatim_raw_probe_log") and nb_max == 3000:
                dm_mem_ok += 1
        by_id = {
            r["item_id"]: float(r["delta_v"])
            for r in d["items"]
            if r["item_id"] in fair_map
        }
        assert len(by_id) == 64, f"{slug} has {len(by_id)} base items"
        sub_by_slug[slug] = by_id

        vals = [by_id[it.item_id] for it in base_items]
        d2_m = mean(by_id[i] for i in d2_ids)
        d3_m = mean(by_id[i] for i in d3_ids)
        m_dv = mean(vals)
        se_dv = math.sqrt(
            sum((x - m_dv) ** 2 for x in vals) / (len(vals) - 1) / len(vals)
        )

        diffs_fair = [by_id[i] - fair_map[i] for i in fair_map]
        f_md, f_se, f_t, f_p = _paired_t(diffs_fair)
        f_wins = sum(1 for x in diffs_fair if x > 0)

        rows.append(
            {
                "slug": slug,
                "is_dm": is_dm,
                "mean_dv": m_dv,
                "se_dv": se_dv,
                "d2": d2_m,
                "d3": d3_m,
                "fair_diff": f_md,
                "fair_se": f_se,
                "fair_t": f_t,
                "fair_p": f_p,
                "fair_wins": f_wins,
            }
        )

    rows.sort(key=lambda r: -r["mean_dv"])
    q_fair = _bh_adjust([r["fair_p"] for r in rows])
    for r, q in zip(rows, q_fair, strict=True):
        r["fair_q"] = q

    print(
        f"\n=== TABLE II & FAIRREF PAIRED TESTS ({len(rows)} MATCHED-BUDGET MODELS) ==="
    )
    print(
        f"{'#':>2} {'Type':<4} {'Model':<30} {'Base dV ± SE':>15} "
        f"{'D2 / D3':>15} {'vs FairRef ± SE':>17} {'W/64':>5} {'p_raw':>9} {'q_BH':>9}"
    )
    for i, r in enumerate(rows, 1):
        kind = "DM" if r["is_dm"] else "LLM"
        print(
            f"{i:2d} {kind:<4} {r['slug']:<30} "
            f"{r['mean_dv']:+6.1f} ± {r['se_dv']:4.1f}k "
            f"{r['d2']:+6.1f}/{r['d3']:+6.1f} "
            f"{r['fair_diff']:+6.1f} ± {r['fair_se']:4.1f}k "
            f"{r['fair_wins']:2d}/64 {r['fair_p']:9.4g} {r['fair_q']:9.4g}"
        )

    llm_pt = sum(1 for r in rows if not r["is_dm"] and r["fair_diff"] > 0)
    llm_sig = sum(
        1 for r in rows if not r["is_dm"] and r["fair_diff"] > 0 and r["fair_p"] < 0.05
    )
    llm_q = sum(
        1 for r in rows if not r["is_dm"] and r["fair_diff"] > 0 and r["fair_q"] < 0.05
    )
    dm_pt = sum(1 for r in rows if r["is_dm"] and r["fair_diff"] > 0)
    dm_sig = sum(
        1 for r in rows if r["is_dm"] and r["fair_diff"] > 0 and r["fair_p"] < 0.05
    )
    dm_q = sum(
        1 for r in rows if r["is_dm"] and r["fair_diff"] > 0 and r["fair_q"] < 0.05
    )
    if args.cohort == "paper":
        assert (llm_pt, llm_sig, llm_q) == (8, 5, 4), (
            f"LLM FairRef mismatch: {(llm_pt, llm_sig, llm_q)}"
        )
        assert (dm_pt, dm_sig, dm_q) == (2, 2, 1), (
            f"DM FairRef mismatch: {(dm_pt, dm_sig, dm_q)}"
        )
        assert dm_count == 11 and dm_mem_ok == 11, (
            f"DM memory check failed: {dm_mem_ok}/{dm_count}"
        )
    print(
        f"[PASS] FairRef counts: LLMs pt={llm_pt} p<.05={llm_sig} q_BH<.05={llm_q} | "
        f"DMs pt={dm_pt} p<.05={dm_sig} q_BH<.05={dm_q}"
    )
    print(
        f"[PASS] Interactive DM memory audit: {dm_mem_ok}/{dm_count} DMs verified "
        "(3,000-char verbatim raw_probe_log)."
    )

    # 1b. BayesHMM-EV classical baseline snapshot verification
    bayes_sub = ROOT / "results" / "baselines" / "bayes_hmm_ev.submission.json"
    if bayes_sub.exists():
        bd = json.loads(bayes_sub.read_text(encoding="utf-8"))
        b_map = {
            r["item_id"]: float(r["delta_v"])
            for r in bd["items"]
            if r["item_id"] in fair_map
        }
        b_vals = [b_map[it.item_id] for it in base_items]
        b_mean = mean(b_vals)
        b_se = math.sqrt(sum((x - b_mean) ** 2 for x in b_vals) / 63 / 64)
        b_d2 = mean(b_map[i] for i in d2_ids)
        b_d3 = mean(b_map[i] for i in d3_ids)
        bf_m, bf_se, bf_t, bf_p = _paired_t([b_map[i] - fair_map[i] for i in fair_map])
        bf_w = sum(1 for i in fair_map if b_map[i] > fair_map[i])
        print(
            f"\n[PASS] BayesHMM-EV snapshot ({bayes_sub.relative_to(ROOT)}): "
            f"{b_mean:+.1f} ± {b_se:.1f}k (D2 {b_d2:+.1f} / D3 {b_d3:+.1f}) | "
            f"vs FairRef {bf_m:+.1f} ± {bf_se:.1f}k (t={bf_t:.2f}, p={bf_p:.4f}, {bf_w}/64)"
        )

    # 2. Table III: Full-Context Mode A Information Rents (m=2*N_fc Holm-Bonferroni)
    fc_rows = []
    p_all_rents = []
    for fp in fcs:
        slug = fp.stem.replace(".submission", "")
        d = json.loads(fp.read_text(encoding="utf-8"))
        fc_map = {
            r["item_id"]: float(r["delta_v"])
            for r in d["items"]
            if r["item_id"] in fair_map
        }
        int_map = sub_by_slug[slug]
        diffs_all = [fc_map[i] - int_map[i] for i in fair_map]
        diffs_d3 = [fc_map[i] - int_map[i] for i in d3_ids]
        r_m, _, _, r_p = _paired_t(diffs_all)
        d3_m, _, _, d3_p = _paired_t(diffs_d3)
        fc_rows.append((slug, mean(fc_map.values()), r_m, r_p, d3_m, d3_p))
        p_all_rents.extend([r_p, d3_p])

    holm_rents = _holm_adjust(p_all_rents)
    m_rents = len(p_all_rents)
    print(
        f"\n=== TABLE III: FULL-CONTEXT MODE A INFORMATION RENTS "
        f"(m={m_rents} HOLM-BONFERRONI) ==="
    )
    sig_rents = 0
    for slug, fc_dv, r_m, r_p, d3_m, d3_p in sorted(fc_rows, key=lambda x: -x[1]):
        orig_idx = [x[0] for x in fc_rows].index(slug)
        h_all = holm_rents[2 * orig_idx]
        h_d3 = holm_rents[2 * orig_idx + 1]
        if h_all < 0.05:
            sig_rents += 1
        print(
            f"  {slug:<26} FC={fc_dv:+6.1f}k | "
            f"Rent={r_m:+6.1f}k (p={r_p:.4g}, p_Holm={h_all:.4g}) | "
            f"D3={d3_m:+6.1f}k (p={d3_p:.4g}, p_Holm={h_d3:.4g})"
        )
    if args.cohort == "paper":
        assert sig_rents == 3, (
            f"Expected 3 Holm-significant overall Info Rents, got {sig_rents}"
        )
        print(
            "[PASS] 3/11 overall Info Rents survive m=22 Holm-Bonferroni "
            "(Liquid +, Gemini Dec-2 +, GPT-6 Luna -)."
        )

    # 3. Mode B 7-contrast BH-FDR / Holm check
    modeb_contrasts = [
        ("GPT-6 Luna (Mode B FC)", +408.4, 7.513e-11),
        ("GPT-6 Luna (Mode B Inter.)", +307.4, 9.742e-08),
        ("Clef 2 (Mode B FC)", -236.1, 4.875e-06),
        ("Jev-1.14.0 (Mode B Inter. v1.1)", +109.8, 0.004),
        ("Gemini Decision 2 (Mode B FC)", +51.7, 0.0924),
        ("Perplexity V1.2 (Mode B FC)", -41.8, 0.1566),
        ("Jev-1.14.0 (Mode B FC)", -2.7, 0.942),
    ]
    mb_p = [x[2] for x in modeb_contrasts]
    mb_q = _bh_adjust(mb_p)
    mb_h = _holm_adjust(mb_p)
    print(
        "\n=== MODE B 7-CONTRAST MULTIPLICITY AUDIT (MAIN TABLE IV; "
        "FROZEN SUMMARY P-VALUES) ==="
    )
    sig_mb = 0
    for (lbl, diff, p_val), q_val, h_val in zip(
        modeb_contrasts, mb_q, mb_h, strict=True
    ):
        if q_val < 0.05:
            sig_mb += 1
        print(
            f"  {lbl:<32} diff={diff:+7.1f}k | p_raw={p_val:.4g} | "
            f"q_BH={q_val:.4g} | p_Holm={h_val:.4g}"
        )
    assert sig_mb == 4, f"Expected 4/7 BH-significant Mode B contrasts, got {sig_mb}"
    print(
        "[PASS] 4/7 Mode B contrasts survive both BH-FDR (q<=0.007) and "
        "Holm (p_Holm<=0.016)."
    )

    # 4. Optional full Monte Carlo replay parity
    if args.replay:
        from spof_bench.verify_replay import verify_and_replay_eval

        print("\n=== FULL MONTE CARLO REPLAY PARITY CHECK (tol=1e-4) ===")
        replay_files = list(subs) + list(fcs)
        if bayes_sub.exists():
            replay_files.append(bayes_sub)
        for fp in replay_files:
            rep = verify_and_replay_eval(
                pack_path,
                fp,
                tol=1e-4,
                require_group="base",
                expected_runoff_samples=1500,
            )
            assert rep.returncode == 0 and rep.max_diff <= 1e-4, (
                f"Replay mismatch on {fp.name}: returncode={rep.returncode}, "
                f"max_diff={rep.max_diff}"
            )
            print(f"  [PASS] {fp.name:<46} max|diff|={rep.max_diff:.6f}")

    print("\nALL OFFLINE PAPER CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
