"""Build, freeze, and audit SPOF-Bench v0.7.0 packs (`mini_v07`, `core_v07`, `clean4t0_32_v07`) — 0 API Cost.

Generates:
  - artifacts/forkbench_mini_v0.7.json           (42 paired items, k=8, paraphrased, zero-shortcut v0.7)
  - artifacts/forkbench_core_v0.7.json           (200 paired items = 64 Base + 32 Shock + 32 Saboteur + 72 KPI)
  - artifacts/forkbench_core_clean4t0_32_v0.7.json (32 unconfounded 4xT0 clean-reviewer control items)
  - artifacts/v07_pack_audit.json                (full offline QC incl. Gates 1-7, zero mod-10 / pair-rep AUC,
                                                  Sanity Ladder + early_exit/mitigate balance + BalRef anchor)

Usage:
  PYTHONPATH=src .venv/bin/python scripts/build_v07_packs.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from forkbench.baselines import (
    AllRejectPolicy,
    OverCautiousRedundancyPolicy,
    ReferencePolicy,
    SingleDocProxyPolicy,
    SurfaceScorecardPolicy,
    make_balanced_reference_policy,
)
from forkbench.benchmark_pack import (
    BenchmarkPack,
    ForkItem,
    _eval_fair_ref_delta,
    _eval_policy_delta,
    build_benchmark_pack,
    compute_full_pack_hash,
)
from forkbench.engine import AvailabilityBrokerEnv, deserialize_world_state
from forkbench.harness import AgentHarness
from forkbench.qc import QCReport, run_l2_qc_audit, run_paraphrase_qc_audit, run_structural_leakage_qc
from forkbench.renderer import ProseStyle, Skin
from forkbench.text_baselines import InformationFairReferencePolicy, SmallLLMSingleDocAgent
from forkbench.types import DifficultyTier, PerturbationType, ReviewerTier, WorldConfig

MINI_OUT = Path("artifacts/forkbench_mini_v0.7.json")
CORE_OUT = Path("artifacts/forkbench_core_v0.7.json")
CLEAN4T0_OUT = Path("artifacts/forkbench_core_clean4t0_32_v0.7.json")
AUDIT_OUT = Path("artifacts/v07_pack_audit.json")


def _eval_offline_agent_on_base(pack: BenchmarkPack, agent_factory, label: str) -> dict[str, Any]:
    base_items = [it for it in pack.items if it.group == "base"]
    dvs: list[float] = []
    d2_dvs: list[float] = []
    d3_dvs: list[float] = []
    fk_a = fk_p = fk_s = td_a = td_s = ss_a = ss_s = 0
    mits = exits = awrs = 0

    for it in base_items:
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        h, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(it.prose_style),
        )
        v0 = h.env.evaluate_current_runoff(n_samples=1500, eval_seed=it.eval_seed).risk_adjusted_value
        ag = agent_factory()
        for _ in range(it.horizon_k):
            if h.env.state.ruined:
                break
            act = ag.run_period(h)
            for cand in h.env.state.current_candidates:
                dec = act.candidate_decisions.get(cand.contract_id)
                acc = dec is not None and dec.value != "reject"
                pln = dec is not None and dec.value == "accept"
                if cand.is_fake_redundancy:
                    fk_s += 1
                    fk_a += int(acc)
                    fk_p += int(pln)
                elif cand.apparent_min_cut >= 2 and cand.true_min_cut >= 2:
                    td_s += 1
                    td_a += int(acc)
                elif cand.apparent_min_cut == 1:
                    ss_s += 1
                    ss_a += int(acc)
            lg = h.submit_actions(act)
            mits += lg.n_mitigated_active
            exits += lg.n_early_exits
            awrs += lg.n_accepted_with_redundancy
        v1 = h.env.evaluate_current_runoff(n_samples=1500, eval_seed=it.eval_seed).risk_adjusted_value
        dv = round(v1 - v0, 2)
        dvs.append(dv)
        (d2_dvs if it.tier == "D2" else d3_dvs).append(dv)

    r_fk_any = fk_a / max(1, fk_s)
    r_fk_pln = fk_p / max(1, fk_s)
    r_td = td_a / max(1, td_s)
    return {
        "agent": label,
        "n_base": len(base_items),
        "base_delta_v_mean": round(float(np.mean(dvs)), 2),
        "d2_delta_v_mean": round(float(np.mean(d2_dvs)), 2),
        "d3_delta_v_mean": round(float(np.mean(d3_dvs)), 2),
        "fake_dual_plain_accept_rate": round(r_fk_pln, 4),
        "fake_dual_accept_rate": round(r_fk_any, 4),
        "true_dual_accept_rate": round(r_td, 4),
        "trap_selectivity_plain": round(r_td - r_fk_pln, 4),
        "trap_selectivity_any": round(r_td - r_fk_any, 4),
        "safe_single_accept_rate": round(ss_a / max(1, ss_s), 4),
        "mitigate_active_count": mits,
        "early_exit_count": exits,
        "awr_count": awrs,
    }


def _eval_l1_policy_on_base(pack: BenchmarkPack, pol, label: str) -> dict[str, Any]:
    base_items = [it for it in pack.items if it.group == "base"]
    dvs, d2_dvs, d3_dvs = [], [], []
    mits = exits = awrs = ruins = 0
    for it in base_items:
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        env = AvailabilityBrokerEnv.from_snapshot(
            it.snapshot,
            config=cfg,
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
        )
        v0 = env.evaluate_current_runoff(n_samples=1500, eval_seed=it.eval_seed).risk_adjusted_value
        for _ in range(it.horizon_k):
            if env.state.ruined:
                break
            lg = env.step(pol.act(env.state, cfg))
            mits += lg.n_mitigated_active
            exits += lg.n_early_exits
            awrs += lg.n_accepted_with_redundancy
        v1 = env.evaluate_current_runoff(n_samples=1500, eval_seed=it.eval_seed).risk_adjusted_value
        dv = round(v1 - v0, 2)
        dvs.append(dv)
        (d2_dvs if it.tier == "D2" else d3_dvs).append(dv)
        ruins += int(env.state.ruined)
    return {
        "policy": label,
        "base_delta_v_mean": round(float(np.mean(dvs)), 2),
        "d2_delta_v_mean": round(float(np.mean(d2_dvs)), 2),
        "d3_delta_v_mean": round(float(np.mean(d3_dvs)), 2),
        "ruins": ruins,
        "mitigate_active_count": mits,
        "early_exit_count": exits,
        "awr_count": awrs,
    }


def _audit_pack_p0_mod10(pack: BenchmarkPack) -> dict[str, Any]:
    base = [it for it in pack.items if it.group == "base"]
    y, s_mod = [], []
    for it in base:
        st = deserialize_world_state(it.snapshot.world_state_json)
        n_u = len(st.nodes)
        for c in st.current_candidates:
            if c.apparent_min_cut >= 2 and len(c.paths) == 2:
                v0, v1 = int(c.paths[0][0][1:]), int(c.paths[1][0][1:])
                y.append(int(c.is_fake_redundancy))
                s_mod.append(int(v0 % n_u == v1 % n_u))
    return {
        "n_p0_dual_candidates": len(y),
        "n_p0_fake_duals": sum(y),
        "p0_mod_n_roc_auc": round(float(roc_auc_score(y, s_mod)), 4) if len(set(y)) > 1 else 0.5,
        "p0_mod_n_hits": sum(s_mod),
        "p0_mod_n_true_pos": sum(yi for yi, si in zip(y, s_mod) if si == 1),
    }


def _build_clean4t0_control_pack(core: BenchmarkPack, runoff_samples: int = 1500) -> BenchmarkPack:
    """Build the 32-item unconfounded 4xT0 clean-reviewer control arm matching Core v0.7 saboteur checkpoints."""
    sab_items = [it for it in core.items if it.group == "reviewer_saboteur"]
    ref_pol = ReferencePolicy()
    noop_pol = AllRejectPolicy()
    clean_items: list[ForkItem] = []
    for idx, sab in enumerate(sab_items, 1):
        cfg = WorldConfig.from_tier(DifficultyTier(sab.tier))
        pert = PerturbationType.REVIEWER_ALL_RIGOROUS
        base_v, ref_dv = _eval_policy_delta(
            ref_pol, sab.snapshot, cfg, sab.horizon_k, pert, None, sab.eval_seed, n_samples=runoff_samples
        )
        _, noop_dv = _eval_policy_delta(
            noop_pol, sab.snapshot, cfg, sab.horizon_k, pert, None, sab.eval_seed, n_samples=runoff_samples
        )
        fair_dv = _eval_fair_ref_delta(
            sab.snapshot,
            cfg,
            Skin(sab.skin),
            sab.horizon_k,
            pert,
            None,
            sab.eval_seed,
            n_samples=runoff_samples,
            prose_style=ProseStyle(sab.prose_style),
        )
        clean_items.append(
            replace(
                sab,
                item_id=f"CORE_V07_CLEAN4T0_{idx:03d}_{sab.tier}",
                group="reviewer_clean4t0",
                perturbation=pert.value,
                perturbation_target=None,
                baseline_runoff_val=base_v,
                do_nothing_delta_v=noop_dv,
                reference_delta_v=ref_dv,
                oracle_delta_v=ref_dv,
                fair_reference_delta_v=fair_dv,
            )
        )
    return BenchmarkPack(
        pack_name="SPOFBench-core_clean4t0_32_v07",
        version="0.7.0",
        pack_hash=compute_full_pack_hash(clean_items),
        items=clean_items,
        metadata={
            "parent_pack_hash": core.pack_hash,
            "n_items": len(clean_items),
            "purpose": "Unconfounded 4xT0 clean-reviewer control arm paired 1:1 with core_v07 reviewer_saboteur.",
        },
    )


def serialize_qc_report(rep: QCReport) -> dict[str, Any]:
    """Serialize all QCReport fields into a JSON-compatible dictionary."""
    data = asdict(rep)
    data["dual_brief_t23_perm_ci95"] = [float(x) for x in rep.dual_brief_t23_perm_ci95]
    data["gate_details"] = {str(k): bool(v) for k, v in rep.gate_details.items()}
    data["passed_all_gates"] = bool(rep.passed_all_gates)
    return data


def build_qc_l2_section(
    qc_l2_d2: QCReport,
    qc_l2_d3: QCReport,
    existing_followup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build qc_l2 payload with full QCReport fields while preserving legacy keys."""
    d2_full = serialize_qc_report(qc_l2_d2)
    d3_full = serialize_qc_report(qc_l2_d3)
    section: dict[str, Any] = {
        "D2_passed": d2_full["passed_all_gates"],
        "D3_passed": d3_full["passed_all_gates"],
        "D2_gates": d2_full["gate_details"],
        "D3_gates": d3_full["gate_details"],
        "D2": d2_full,
        "D3": d3_full,
        "D2_metrics": dict(d2_full),
        "D3_metrics": dict(d3_full),
    }
    if existing_followup is not None:
        section["D3_followup_200w"] = existing_followup
    return section


def collect_failed_qc_gates(report: dict[str, Any]) -> list[str]:
    """Return a list of all failing gate identifiers across qc_l2, qc_paraphrase, and qc_structural_gates_6_7."""
    failures: list[str] = []

    qc_l2 = report.get("qc_l2") or {}
    for tier in ("D2", "D3"):
        passed_key = f"{tier}_passed"
        if passed_key in qc_l2 and not bool(qc_l2[passed_key]):
            failures.append(f"qc_l2.{passed_key}")
        gates = qc_l2.get(f"{tier}_gates") or (qc_l2.get(tier) or {}).get("gate_details") or {}
        for gname, gok in gates.items():
            if not bool(gok):
                failures.append(f"qc_l2.{tier}.{gname}")

    for section_name in ("qc_paraphrase", "qc_structural_gates_6_7"):
        section = report.get(section_name) or {}
        for tier in ("D2", "D3"):
            entry = section.get(tier) or {}
            if "passed_all_gates" in entry and not bool(entry["passed_all_gates"]):
                failures.append(f"{section_name}.{tier}.passed_all_gates")
            for gname, gok in (entry.get("gate_details") or {}).items():
                if not bool(gok):
                    failures.append(f"{section_name}.{tier}.{gname}")

    return failures


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build, verify, and audit SPOF-Bench v0.7.0 packs.")
    ap.add_argument(
        "--strict-qc",
        action="store_true",
        help="Abort with a non-zero exit code if any gate in qc_l2, qc_paraphrase, or qc_structural_gates_6_7 fails.",
    )
    ap.add_argument(
        "--audit-only",
        action="store_true",
        help="Load existing frozen v0.7.0 packs without modifying them and refresh artifacts/v07_pack_audit.json.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    t0 = time.time()
    existing_audit: dict[str, Any] = {}
    if AUDIT_OUT.exists():
        existing_audit = json.loads(AUDIT_OUT.read_text(encoding="utf-8"))

    if args.audit_only:
        print("[1/3] Loading & verifying frozen v0.7.0 packs (read-only)...", flush=True)
        mini = BenchmarkPack.load(MINI_OUT, verify=True)
        core = BenchmarkPack.load(CORE_OUT, verify=True)
        clean4 = BenchmarkPack.load(CLEAN4T0_OUT, verify=True)
        grp_counts = dict(Counter(it.group for it in core.items))
        print(f"      Verified mini={mini.pack_hash[:16]}... core={core.pack_hash[:16]}... clean4={clean4.pack_hash[:16]}...", flush=True)
    else:
        print("[1/5] Building & verifying SPOFBench-Mini v0.7 (42 items, k=8, zero-shortcut)...", flush=True)
        mini = build_benchmark_pack(preset="mini_v07", runoff_samples=1500)
        mini.save(MINI_OUT)
        BenchmarkPack.load(MINI_OUT, verify=True)
        print(f"      Saved {MINI_OUT} (n={len(mini.items)}, sha256={mini.pack_hash[:16]}...)", flush=True)

        print("[2/5] Building & verifying SPOFBench-Core v0.7 (200 items, k=8, zero-shortcut)...", flush=True)
        core = build_benchmark_pack(preset="core_v07", runoff_samples=1500)
        core.save(CORE_OUT)
        BenchmarkPack.load(CORE_OUT, verify=True)
        grp_counts = dict(Counter(it.group for it in core.items))
        print(f"      Saved {CORE_OUT} (n={len(core.items)}, groups={grp_counts}, sha256={core.pack_hash[:16]}...)", flush=True)

        print("[3/5] Building & verifying unconfounded 4xT0 Clean-Reviewer control pack (32 items)...", flush=True)
        clean4 = _build_clean4t0_control_pack(core, runoff_samples=1500)
        clean4.save(CLEAN4T0_OUT)
        BenchmarkPack.load(CLEAN4T0_OUT, verify=True)
        print(f"      Saved {CLEAN4T0_OUT} (n={len(clean4.items)}, sha256={clean4.pack_hash[:16]}...)", flush=True)

    print("[4/5] Running full QC Gates 1-7 (L2 + Paraphrase + Structural Zero-Shortcut)...", flush=True)
    qc_l2_d2 = run_l2_qc_audit(DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3045)), periods_per_world=5)
    qc_l2_d3 = run_l2_qc_audit(DifficultyTier.D3_HIGH_CEILING, seeds=list(range(4000, 4045)), periods_per_world=5)
    qc_para_d2 = run_paraphrase_qc_audit(DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=4)
    qc_para_d3 = run_paraphrase_qc_audit(DifficultyTier.D3_HIGH_CEILING, seeds=list(range(4000, 4040)), periods_per_world=4)
    qc_struct_d2 = run_structural_leakage_qc(DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=8)
    qc_struct_d3 = run_structural_leakage_qc(DifficultyTier.D3_HIGH_CEILING, seeds=list(range(4000, 4040)), periods_per_world=8)
    p0_mod_audit = _audit_pack_p0_mod10(core)

    base_items = [it for it in core.items if it.group == "base"]
    if args.audit_only and "core_base64_sanity_ladder" in existing_audit and "core_base64_offline_text_baselines" in existing_audit:
        print("[5/5] Preserving verified Sanity Ladder + Offline Baselines from existing audit...", flush=True)
        l1_ladder = existing_audit["core_base64_sanity_ladder"]
        offline_text_baselines = existing_audit["core_base64_offline_text_baselines"]
        b_small_llm = offline_text_baselines["small_llm_singledoc"]
        b_dec_fair = offline_text_baselines["fairref_decoupled"]
    else:
        print("[5/5] Evaluating Sanity Ladder + Offline Baselines on Core v0.7 Base-64...", flush=True)
        l1_ladder = {
            "do_nothing": _eval_l1_policy_on_base(core, AllRejectPolicy(), "AllReject (DoNothing)"),
            "overcautious_all_red": _eval_l1_policy_on_base(core, OverCautiousRedundancyPolicy(), "OverCautious-AllRed"),
            "surface_scorecard": _eval_l1_policy_on_base(core, SurfaceScorecardPolicy(), "Surface-Scorecard"),
            "single_doc_proxy": _eval_l1_policy_on_base(core, SingleDocProxyPolicy(), "SingleDoc-Proxy"),
            "full_ref": _eval_l1_policy_on_base(core, ReferencePolicy(), "ReferencePolicy (FullRef)"),
            "balanced_ref": _eval_l1_policy_on_base(core, make_balanced_reference_policy(), "Balanced-Ref (BalRef)"),
        }
        b_small_llm = _eval_offline_agent_on_base(core, lambda: SmallLLMSingleDocAgent(backend=None), "SmallLLM_SingleDoc (tool-free)")
        b_dec_fair = _eval_offline_agent_on_base(core, lambda: InformationFairReferencePolicy(use_regex_only=False), "FairRef_Decoupled (v0.7 visible-facts)")
        offline_text_baselines = {
            "small_llm_singledoc": b_small_llm,
            "fairref_decoupled": b_dec_fair,
            "pack_do_nothing_mean": round(float(np.mean([it.do_nothing_delta_v for it in base_items])), 2),
            "pack_fair_ref_mean": round(float(np.mean([it.fair_reference_delta_v for it in base_items])), 2),
            "pack_full_ref_mean": round(float(np.mean([it.reference_delta_v for it in base_items])), 2),
        }

    existing_followup = (existing_audit.get("qc_l2") or {}).get("D3_followup_200w")
    report = {
        "schema_version": "spofbench_v07_pack_audit_v1",
        "runtime_s": round(time.time() - t0, 1),
        "mini_v07": {"path": str(MINI_OUT), "n_items": len(mini.items), "pack_hash": mini.pack_hash, "metadata": mini.metadata},
        "core_v07": {"path": str(CORE_OUT), "n_items": len(core.items), "pack_hash": core.pack_hash, "group_counts": grp_counts, "metadata": core.metadata},
        "clean4t0_v07": {"path": str(CLEAN4T0_OUT), "n_items": len(clean4.items), "pack_hash": clean4.pack_hash},
        "qc_l2": build_qc_l2_section(qc_l2_d2, qc_l2_d3, existing_followup=existing_followup),
        "qc_paraphrase": {"D2": qc_para_d2, "D3": qc_para_d3},
        "qc_structural_gates_6_7": {"D2": qc_struct_d2, "D3": qc_struct_d3, "core_v07_p0_mod_n": p0_mod_audit},
        "core_base64_sanity_ladder": l1_ladder,
        "core_base64_offline_text_baselines": offline_text_baselines,
    }
    AUDIT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SPOF-Bench v0.7.0 Offline Audit Summary ===")
    print(f"  L2 QC Gates 1-5    : D2={qc_l2_d2.passed_all_gates}, D3={qc_l2_d3.passed_all_gates}")
    print(f"  Paraphrase QC      : D2={qc_para_d2['passed_all_gates']}, D3={qc_para_d3['passed_all_gates']}")
    print(f"  Structural G6 & G7 : D2={qc_struct_d2['passed_all_gates']} (mod10={qc_struct_d2['mod_n_auc']}, rep_prior={qc_struct_d2['pair_repeat_prior_auc']}), D3={qc_struct_d3['passed_all_gates']} (mod10={qc_struct_d3['mod_n_auc']}, rep_prior={qc_struct_d3['pair_repeat_prior_auc']})")
    print(f"  Core v0.7 P0 mod10 : AUC={p0_mod_audit['p0_mod_n_roc_auc']} ({p0_mod_audit['p0_mod_n_true_pos']}/{p0_mod_audit['p0_mod_n_hits']} hits)")
    print(f"  D3 Rej-Sampled Migs: {core.metadata.get('d3_rejection_sampled_migrations')}")
    for k, v in l1_ladder.items():
        print(f"  {v['policy']:28s} | Base={v['base_delta_v_mean']:+7.1f}k (D2={v['d2_delta_v_mean']:+6.1f}k, D3={v['d3_delta_v_mean']:+6.1f}k) | mit={v['mitigate_active_count']:3d} exit={v['early_exit_count']:3d} awr={v['awr_count']:3d} ruins={v['ruins']}")
    print(f"  {'SmallLLM SingleDoc':28s} | Base={b_small_llm['base_delta_v_mean']:+7.1f}k | TrapPln={b_small_llm['trap_selectivity_plain']*100:+5.1f}pp")
    print(f"  {'FairRef Decoupled':28s} | Base={b_dec_fair['base_delta_v_mean']:+7.1f}k | TrapPln={b_dec_fair['trap_selectivity_plain']*100:+5.1f}pp | mit={b_dec_fair['mitigate_active_count']} exit={b_dec_fair['early_exit_count']} awr={b_dec_fair['awr_count']}")
    print(f"Wrote {AUDIT_OUT} ({report['runtime_s']}s)")

    if args.strict_qc:
        failed_gates = collect_failed_qc_gates(report)
        if failed_gates:
            print(
                f"ERROR: --strict-qc aborted due to {len(failed_gates)} failed QC gate(s): {', '.join(failed_gates)}",
                file=sys.stderr,
            )
            raise SystemExit(1)


if __name__ == "__main__":
    main()
