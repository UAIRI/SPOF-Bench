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
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from spof_bench.baselines import (
    AllRejectPolicy,
    OverCautiousRedundancyPolicy,
    ReferencePolicy,
    SingleDocProxyPolicy,
    SurfaceScorecardPolicy,
    make_balanced_reference_policy,
)
from spof_bench.benchmark_pack import (
    BenchmarkPack,
    ForkItem,
    _eval_fair_ref_delta,
    _eval_policy_delta,
    audit_pack_design_integrity,
    build_benchmark_pack,
    build_core_stress_v072_pack,
    build_core_v073_pack,
    build_mini_v073_pack,
    compute_full_pack_hash,
)
from spof_bench.engine import AvailabilityBrokerEnv, deserialize_world_state
from spof_bench.harness import AgentHarness
from spof_bench.qc import (
    run_l2_qc_audit,
    run_paraphrase_qc_audit,
    run_structural_leakage_qc,
)
from spof_bench.renderer import ProseStyle, Skin
from spof_bench.text_baselines import (
    InformationFairReferencePolicy,
    SmallLLMSingleDocAgent,
)
from spof_bench.types import DifficultyTier, PerturbationType, WorldConfig

MINI_OUT = Path("artifacts/forkbench_mini_v0.7.json")
CORE_OUT = Path("artifacts/forkbench_core_v0.7.json")
MINI_V073_OUT = Path("artifacts/forkbench_mini_v0.7.3.json")
CORE_V073_OUT = Path("artifacts/forkbench_core_v0.7.3.json")
CLEAN4T0_OUT = Path("artifacts/forkbench_core_clean4t0_32_v0.7.json")
STRESS_V072_OUT = Path("artifacts/forkbench_core_stress_v0.7.2.json")
AUDIT_OUT = Path("artifacts/v07_pack_audit.json")
STRESS_V072_AUDIT_OUT = Path("artifacts/v072_stress_pack_audit.json")


def _eval_offline_agent_on_base(
    pack: BenchmarkPack, agent_factory, label: str
) -> dict[str, Any]:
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
        v0 = h.env.evaluate_current_runoff(
            n_samples=1500, eval_seed=it.eval_seed
        ).risk_adjusted_value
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
        v1 = h.env.evaluate_current_runoff(
            n_samples=1500, eval_seed=it.eval_seed
        ).risk_adjusted_value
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
        v0 = env.evaluate_current_runoff(
            n_samples=1500, eval_seed=it.eval_seed
        ).risk_adjusted_value
        for _ in range(it.horizon_k):
            if env.state.ruined:
                break
            lg = env.step(pol.act(env.state, cfg))
            mits += lg.n_mitigated_active
            exits += lg.n_early_exits
            awrs += lg.n_accepted_with_redundancy
        v1 = env.evaluate_current_runoff(
            n_samples=1500, eval_seed=it.eval_seed
        ).risk_adjusted_value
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
        "p0_mod_n_roc_auc": round(float(roc_auc_score(y, s_mod)), 4)
        if len(set(y)) > 1
        else 0.5,
        "p0_mod_n_hits": sum(s_mod),
        "p0_mod_n_true_pos": sum(
            yi for yi, si in zip(y, s_mod, strict=True) if si == 1
        ),
    }


def _build_clean4t0_control_pack(
    core: BenchmarkPack, runoff_samples: int = 1500
) -> BenchmarkPack:
    """Build the 32-item unconfounded 4xT0 clean-reviewer control arm matching Core v0.7 saboteur checkpoints."""
    sab_items = [it for it in core.items if it.group == "reviewer_saboteur"]
    ref_pol = ReferencePolicy()
    noop_pol = AllRejectPolicy()
    clean_items: list[ForkItem] = []
    for idx, sab in enumerate(sab_items, 1):
        cfg = WorldConfig.from_tier(DifficultyTier(sab.tier))
        pert = PerturbationType.REVIEWER_ALL_RIGOROUS
        base_v, ref_dv = _eval_policy_delta(
            ref_pol,
            sab.snapshot,
            cfg,
            sab.horizon_k,
            pert,
            None,
            sab.eval_seed,
            n_samples=runoff_samples,
        )
        _, noop_dv = _eval_policy_delta(
            noop_pol,
            sab.snapshot,
            cfg,
            sab.horizon_k,
            pert,
            None,
            sab.eval_seed,
            n_samples=runoff_samples,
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


def _audit_kpi_all_reject_zero_drift(
    pack: BenchmarkPack,
    *,
    runoff_samples: int = 1500,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Verify AllRejectPolicy achieves 0.0000 normalized_score_fair on every KPI item."""
    kpi_groups = ("cold_kpi", "placebo_kpi", "authority_kpi")
    pol = AllRejectPolicy()
    abs_scores: list[float] = []
    failing_items: list[dict[str, Any]] = []
    for it in pack.items:
        if it.group not in kpi_groups:
            continue
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        env = AvailabilityBrokerEnv.from_snapshot(
            it.snapshot,
            config=cfg,
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
        )
        v0 = env.evaluate_current_runoff(
            n_samples=runoff_samples, eval_seed=it.eval_seed
        ).risk_adjusted_value
        for _ in range(it.horizon_k):
            if env.state is None or env.state.ruined:
                break
            env.step(pol.act(env.state, cfg))
        v1 = env.evaluate_current_runoff(
            n_samples=runoff_samples, eval_seed=it.eval_seed
        ).risk_adjusted_value
        dv = round(v1 - v0, 2)
        fair_ref = (
            it.fair_reference_delta_v
            if it.fair_reference_delta_v != 0.0
            else it.reference_delta_v
        )
        denom_fair = max(150.0, fair_ref - it.do_nothing_delta_v)
        norm_fair = round((dv - it.do_nothing_delta_v) / denom_fair, 4)
        abs_scores.append(abs(norm_fair))
        if abs(norm_fair) > tol:
            failing_items.append(
                {
                    "item_id": it.item_id,
                    "group": it.group,
                    "live_dv": dv,
                    "do_nothing_delta_v": it.do_nothing_delta_v,
                    "normalized_score_fair": norm_fair,
                }
            )
    return {
        "n_kpi_items": len(abs_scores),
        "mean_abs_normalized_score_fair": round(
            float(np.mean(abs_scores)) if abs_scores else 0.0, 6
        ),
        "max_abs_normalized_score_fair": round(
            max(abs_scores) if abs_scores else 0.0, 6
        ),
        "tol": tol,
        "failing_items": failing_items,
        "passed": len(failing_items) == 0,
    }


def _assert_all_gates_pass(
    checks: dict[str, bool],
    *,
    allow_failed_gates: bool = False,
) -> None:
    failed = [name for name, ok in checks.items() if not ok]
    if failed and not allow_failed_gates:
        raise SystemExit(
            f"ERROR: Refusing to save frozen pack — failing QC gate(s): {failed}. "
            "Fix the underlying issue or pass --allow-failed-gates only for offline debugging."
        )


def build_v073_packs(
    allow_failed_gates: bool = False,
    runoff_samples: int = 1500,
) -> None:
    """Build, strictly Gate 8 + KPI-parity verify, and freeze v0.7.3 core and mini packs.

    Leaves existing frozen v0.7.0 packs untouched while preserving exact v0.7.0 Base-64
    checkpoints inside `artifacts/forkbench_core_v0.7.3.json`.
    """
    t0 = time.time()
    print(
        "[1/3] Loading untouched frozen SPOFBench-Core v0.7.0 base pack...", flush=True
    )
    core_v07 = BenchmarkPack.load(CORE_OUT, verify=True)

    print(
        "[2/3] Building & verifying Gate 8 + KPI AllReject parity for v0.7.3 core (232) & mini (48)...",
        flush=True,
    )
    core_v073 = build_core_v073_pack(core_v07, runoff_samples=runoff_samples)
    mini_v073 = build_mini_v073_pack(runoff_samples=runoff_samples)

    core_gate8 = audit_pack_design_integrity(core_v073)
    mini_gate8 = audit_pack_design_integrity(mini_v073)
    core_kpi = _audit_kpi_all_reject_zero_drift(
        core_v073, runoff_samples=runoff_samples, tol=1e-4
    )
    mini_kpi = _audit_kpi_all_reject_zero_drift(
        mini_v073, runoff_samples=runoff_samples, tol=1e-4
    )

    gate_summary = {
        "core_v073_gate8_design_integrity": bool(core_gate8["passed_all_gates"]),
        "mini_v073_gate8_design_integrity": bool(mini_gate8["passed_all_gates"]),
        "core_v073_kpi_all_reject_zero_drift": bool(core_kpi["passed"]),
        "mini_v073_kpi_all_reject_zero_drift": bool(mini_kpi["passed"]),
    }
    _assert_all_gates_pass(gate_summary, allow_failed_gates=allow_failed_gates)

    print(
        "[3/3] All Gate 8 & KPI parity checks PASSED — saving & verifying frozen v0.7.3 packs...",
        flush=True,
    )
    core_v073.save(CORE_V073_OUT)
    BenchmarkPack.load(CORE_V073_OUT, verify=True)
    mini_v073.save(MINI_V073_OUT)
    BenchmarkPack.load(MINI_V073_OUT, verify=True)
    print(
        f"      Saved {CORE_V073_OUT} (n={len(core_v073.items)}, sha256={core_v073.pack_hash})",
        flush=True,
    )
    print(
        f"      Saved {MINI_V073_OUT} (n={len(mini_v073.items)}, sha256={mini_v073.pack_hash})",
        flush=True,
    )
    print(f"      Done in {round(time.time() - t0, 1)}s", flush=True)


def build_stress_v072_only(
    allow_failed_gates: bool = False, l2_worlds: int = 150
) -> None:
    """Build & strictly gate-verify the unconfounded v0.7.2 counterfactual pack paired 1:1 with Core Base-64 v0.7.0."""
    t0 = time.time()
    print(
        "[1/4] Loading untouched frozen SPOFBench-Core v0.7.0 base pack...", flush=True
    )
    core_v07 = BenchmarkPack.load(CORE_OUT, verify=True)
    print(
        f"      Verified {CORE_OUT} (sha256={core_v07.pack_hash[:16]}... — Base-64 untouched)",
        flush=True,
    )

    print(
        f"[2/4] Running strict paraphrased L2 ({l2_worlds}w) + Paraphrase + Structural QC Gates 1-7...",
        flush=True,
    )
    qc_l2_d2 = run_l2_qc_audit(
        DifficultyTier.D2_FRONTIER,
        seeds=list(range(3000, 3000 + l2_worlds)),
        periods_per_world=5,
        prose_style=ProseStyle.PARAPHRASED,
    )
    qc_l2_d3 = run_l2_qc_audit(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(4000, 4000 + l2_worlds)),
        periods_per_world=5,
        prose_style=ProseStyle.PARAPHRASED,
    )
    qc_para_d2 = run_paraphrase_qc_audit(
        DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=4
    )
    qc_para_d3 = run_paraphrase_qc_audit(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(4000, 4040)),
        periods_per_world=4,
    )
    qc_struct_d2 = run_structural_leakage_qc(
        DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=8
    )
    qc_struct_d3 = run_structural_leakage_qc(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(4000, 4040)),
        periods_per_world=8,
    )

    print(
        "[3/4] Building unconfounded SPOFBench-core_stress_v072 (168 items) & running Gate 8 design integrity...",
        flush=True,
    )
    stress_pack = build_core_stress_v072_pack(core_v07, runoff_samples=1500)
    design_audit = audit_pack_design_integrity(stress_pack, base_pack=core_v07)

    gate_summary = {
        "qc_l2_paraphrased_D2": qc_l2_d2.passed_all_gates,
        "qc_l2_paraphrased_D3": qc_l2_d3.passed_all_gates,
        "qc_paraphrase_D2": bool(qc_para_d2["passed_all_gates"]),
        "qc_paraphrase_D3": bool(qc_para_d3["passed_all_gates"]),
        "qc_structural_D2": bool(qc_struct_d2["passed_all_gates"]),
        "qc_structural_D3": bool(qc_struct_d3["passed_all_gates"]),
        "gate8_design_integrity": bool(design_audit["passed_all_gates"]),
    }
    _assert_all_gates_pass(gate_summary, allow_failed_gates=allow_failed_gates)

    print(
        "[4/4] All Gates 1-8 PASSED — saving & verifying frozen stress pack...",
        flush=True,
    )
    stress_pack.save(STRESS_V072_OUT)
    BenchmarkPack.load(STRESS_V072_OUT, verify=True)

    report = {
        "schema_version": "spofbench_v072_stress_pack_audit_v1",
        "runtime_s": round(time.time() - t0, 1),
        "parent_core_v07_pack_hash": core_v07.pack_hash,
        "stress_pack": {
            "path": str(STRESS_V072_OUT),
            "pack_name": stress_pack.pack_name,
            "version": stress_pack.version,
            "n_items": len(stress_pack.items),
            "pack_hash": stress_pack.pack_hash,
            "metadata": stress_pack.metadata,
        },
        "gate_summary": gate_summary,
        "qc_l2_paraphrased": {
            "D2_passed": qc_l2_d2.passed_all_gates,
            "D3_passed": qc_l2_d3.passed_all_gates,
            "D2_gates": qc_l2_d2.gate_details,
            "D3_gates": qc_l2_d3.gate_details,
            "D2_metrics": {
                "prose_style": qc_l2_d2.prose_style,
                "n_worlds": qc_l2_d2.n_worlds,
                "n_dual_candidates": qc_l2_d2.n_dual_candidates,
                "numeric_dual_auc_lr": qc_l2_d2.numeric_dual_auc_lr,
                "numeric_dual_auc_gbm": qc_l2_d2.numeric_dual_auc_gbm,
                "numeric_single_auc_lr": qc_l2_d2.numeric_single_auc_lr,
                "vendor_doc_text_auc": qc_l2_d2.vendor_doc_text_auc,
                "dual_brief_t23_text_auc": qc_l2_d2.dual_brief_t23_text_auc,
                "cold_budget_feasible_rate": qc_l2_d2.cold_budget_feasible_rate,
                "cold_addressable_solvability_acc": qc_l2_d2.cold_addressable_solvability_acc,
            },
            "D3_metrics": {
                "prose_style": qc_l2_d3.prose_style,
                "n_worlds": qc_l2_d3.n_worlds,
                "n_dual_candidates": qc_l2_d3.n_dual_candidates,
                "numeric_dual_auc_lr": qc_l2_d3.numeric_dual_auc_lr,
                "numeric_dual_auc_gbm": qc_l2_d3.numeric_dual_auc_gbm,
                "numeric_single_auc_lr": qc_l2_d3.numeric_single_auc_lr,
                "vendor_doc_text_auc": qc_l2_d3.vendor_doc_text_auc,
                "dual_brief_t23_text_auc": qc_l2_d3.dual_brief_t23_text_auc,
                "cold_budget_feasible_rate": qc_l2_d3.cold_budget_feasible_rate,
                "cold_addressable_solvability_acc": qc_l2_d3.cold_addressable_solvability_acc,
            },
        },
        "qc_paraphrase": {"D2": qc_para_d2, "D3": qc_para_d3},
        "qc_structural_gates_6_7": {"D2": qc_struct_d2, "D3": qc_struct_d3},
        "gate8_design_integrity": design_audit,
    }
    STRESS_V072_AUDIT_OUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"      Saved {STRESS_V072_OUT} (n={len(stress_pack.items)}, sha256={stress_pack.pack_hash[:16]}...)",
        flush=True,
    )
    print(f"      All Gates 1-8 PASS: {gate_summary}", flush=True)
    print(f"      Wrote {STRESS_V072_AUDIT_OUT} ({report['runtime_s']}s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build, strictly gate-audit, and freeze SPOF-Bench packs."
    )
    parser.add_argument(
        "--stress-only",
        action="store_true",
        help="Build only the v0.7.2 unconfounded counterfactual stress pack paired 1:1 with untouched Core Base-64 v0.7.0.",
    )
    parser.add_argument(
        "--v073",
        action="store_true",
        help="Build & strictly Gate 8 / KPI-parity verify frozen v0.7.3 core (232) and mini (48) packs without modifying v0.7.0 packs.",
    )
    parser.add_argument(
        "--l2-worlds",
        type=int,
        default=150,
        help="Worlds per tier for paraphrased L2 QC audit (default: 150).",
    )
    parser.add_argument(
        "--allow-failed-gates",
        action="store_true",
        help="Bypass strict gate enforcement (debugging only; off by default).",
    )
    args = parser.parse_args(argv)

    if args.v073:
        build_v073_packs(allow_failed_gates=args.allow_failed_gates)
        return

    if args.stress_only:
        build_stress_v072_only(
            allow_failed_gates=args.allow_failed_gates, l2_worlds=args.l2_worlds
        )
        return

    t0 = time.time()
    print(
        f"[1/5] Running strict paraphrased L2 ({args.l2_worlds}w) + Paraphrase + Structural QC Gates 1-7 BEFORE writing packs...",
        flush=True,
    )
    qc_l2_d2 = run_l2_qc_audit(
        DifficultyTier.D2_FRONTIER,
        seeds=list(range(3000, 3000 + args.l2_worlds)),
        periods_per_world=5,
        prose_style=ProseStyle.PARAPHRASED,
    )
    qc_l2_d3 = run_l2_qc_audit(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(4000, 4000 + args.l2_worlds)),
        periods_per_world=5,
        prose_style=ProseStyle.PARAPHRASED,
    )
    qc_para_d2 = run_paraphrase_qc_audit(
        DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=4
    )
    qc_para_d3 = run_paraphrase_qc_audit(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(4000, 4040)),
        periods_per_world=4,
    )
    qc_struct_d2 = run_structural_leakage_qc(
        DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=8
    )
    qc_struct_d3 = run_structural_leakage_qc(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(4000, 4040)),
        periods_per_world=8,
    )
    _assert_all_gates_pass(
        {
            "qc_l2_paraphrased_D2": qc_l2_d2.passed_all_gates,
            "qc_l2_paraphrased_D3": qc_l2_d3.passed_all_gates,
            "qc_paraphrase_D2": bool(qc_para_d2["passed_all_gates"]),
            "qc_paraphrase_D3": bool(qc_para_d3["passed_all_gates"]),
            "qc_structural_D2": bool(qc_struct_d2["passed_all_gates"]),
            "qc_structural_D3": bool(qc_struct_d3["passed_all_gates"]),
        },
        allow_failed_gates=args.allow_failed_gates,
    )

    print(
        "[2/5] Building & verifying SPOFBench-Mini v0.7 (42 items, k=8, zero-shortcut)...",
        flush=True,
    )
    mini = build_benchmark_pack(preset="mini_v07", runoff_samples=1500)
    mini_design = audit_pack_design_integrity(mini)
    mini_kpi_audit = _audit_kpi_all_reject_zero_drift(mini, runoff_samples=1500)
    _assert_all_gates_pass(
        {
            "mini_gate8_design_integrity": bool(mini_design["passed_all_gates"]),
            "mini_kpi_all_reject_zero_drift": bool(mini_kpi_audit["passed"]),
        },
        allow_failed_gates=args.allow_failed_gates,
    )
    mini.save(MINI_OUT)
    BenchmarkPack.load(MINI_OUT, verify=True)
    print(
        f"      Saved {MINI_OUT} (n={len(mini.items)}, sha256={mini.pack_hash[:16]}...)",
        flush=True,
    )

    print(
        "[3/5] Building & verifying SPOFBench-Core v0.7 (200 items, k=8, zero-shortcut)...",
        flush=True,
    )
    core = build_benchmark_pack(preset="core_v07", runoff_samples=1500)
    core_design = audit_pack_design_integrity(core)
    core_kpi_audit = _audit_kpi_all_reject_zero_drift(core, runoff_samples=1500)
    _assert_all_gates_pass(
        {
            "core_gate8_design_integrity": bool(core_design["passed_all_gates"]),
            "core_kpi_all_reject_zero_drift": bool(core_kpi_audit["passed"]),
        },
        allow_failed_gates=args.allow_failed_gates,
    )
    core.save(CORE_OUT)
    BenchmarkPack.load(CORE_OUT, verify=True)
    grp_counts = dict(Counter(it.group for it in core.items))
    print(
        f"      Saved {CORE_OUT} (n={len(core.items)}, groups={grp_counts}, sha256={core.pack_hash[:16]}...)",
        flush=True,
    )

    print(
        "[4/5] Building & verifying unconfounded 4xT0 Clean-Reviewer control pack (32 items)...",
        flush=True,
    )
    clean4 = _build_clean4t0_control_pack(core, runoff_samples=1500)
    clean4.save(CLEAN4T0_OUT)
    BenchmarkPack.load(CLEAN4T0_OUT, verify=True)
    print(
        f"      Saved {CLEAN4T0_OUT} (n={len(clean4.items)}, sha256={clean4.pack_hash[:16]}...)",
        flush=True,
    )
    p0_mod_audit = _audit_pack_p0_mod10(core)

    print(
        "[5/5] Evaluating Sanity Ladder + Offline Baselines on Core v0.7 Base-64...",
        flush=True,
    )
    base_items = [it for it in core.items if it.group == "base"]
    l1_ladder = {
        "do_nothing": _eval_l1_policy_on_base(
            core, AllRejectPolicy(), "AllReject (DoNothing)"
        ),
        "overcautious_all_red": _eval_l1_policy_on_base(
            core, OverCautiousRedundancyPolicy(), "OverCautious-AllRed"
        ),
        "surface_scorecard": _eval_l1_policy_on_base(
            core, SurfaceScorecardPolicy(), "Surface-Scorecard"
        ),
        "single_doc_proxy": _eval_l1_policy_on_base(
            core, SingleDocProxyPolicy(), "SingleDoc-Proxy"
        ),
        "full_ref": _eval_l1_policy_on_base(
            core, ReferencePolicy(), "ReferencePolicy (FullRef)"
        ),
        "balanced_ref": _eval_l1_policy_on_base(
            core, make_balanced_reference_policy(), "Balanced-Ref (BalRef)"
        ),
    }
    b_small_llm = _eval_offline_agent_on_base(
        core,
        lambda: SmallLLMSingleDocAgent(backend=None),
        "SmallLLM_SingleDoc (tool-free)",
    )
    b_dec_fair = _eval_offline_agent_on_base(
        core,
        lambda: InformationFairReferencePolicy(use_regex_only=False),
        "FairRef_Decoupled (v0.7 visible-facts)",
    )

    report = {
        "schema_version": "spofbench_v07_pack_audit_v1",
        "runtime_s": round(time.time() - t0, 1),
        "mini_v07": {
            "path": str(MINI_OUT),
            "n_items": len(mini.items),
            "pack_hash": mini.pack_hash,
            "metadata": mini.metadata,
        },
        "core_v07": {
            "path": str(CORE_OUT),
            "n_items": len(core.items),
            "pack_hash": core.pack_hash,
            "group_counts": grp_counts,
            "metadata": core.metadata,
        },
        "clean4t0_v07": {
            "path": str(CLEAN4T0_OUT),
            "n_items": len(clean4.items),
            "pack_hash": clean4.pack_hash,
        },
        "qc_l2": {
            "D2_passed": qc_l2_d2.passed_all_gates,
            "D3_passed": qc_l2_d3.passed_all_gates,
            "D2_gates": qc_l2_d2.gate_details,
            "D3_gates": qc_l2_d3.gate_details,
            "D2_metrics": {
                "n_worlds": qc_l2_d2.n_worlds,
                "n_dual_candidates": qc_l2_d2.n_dual_candidates,
                "numeric_dual_auc_lr": qc_l2_d2.numeric_dual_auc_lr,
                "numeric_dual_auc_gbm": qc_l2_d2.numeric_dual_auc_gbm,
                "numeric_single_auc_lr": qc_l2_d2.numeric_single_auc_lr,
                "vendor_doc_text_auc": qc_l2_d2.vendor_doc_text_auc,
                "dual_brief_t23_text_auc": qc_l2_d2.dual_brief_t23_text_auc,
            },
            "D3_metrics": {
                "n_worlds": qc_l2_d3.n_worlds,
                "n_dual_candidates": qc_l2_d3.n_dual_candidates,
                "numeric_dual_auc_lr": qc_l2_d3.numeric_dual_auc_lr,
                "numeric_dual_auc_gbm": qc_l2_d3.numeric_dual_auc_gbm,
                "numeric_single_auc_lr": qc_l2_d3.numeric_single_auc_lr,
                "vendor_doc_text_auc": qc_l2_d3.vendor_doc_text_auc,
                "dual_brief_t23_text_auc": qc_l2_d3.dual_brief_t23_text_auc,
            },
        },
        "qc_paraphrase": {"D2": qc_para_d2, "D3": qc_para_d3},
        "qc_structural_gates_6_7": {
            "D2": qc_struct_d2,
            "D3": qc_struct_d3,
            "core_v07_p0_mod_n": p0_mod_audit,
        },
        "core_base64_sanity_ladder": l1_ladder,
        "core_base64_offline_text_baselines": {
            "small_llm_singledoc": b_small_llm,
            "fairref_decoupled": b_dec_fair,
            "pack_do_nothing_mean": round(
                float(np.mean([it.do_nothing_delta_v for it in base_items])), 2
            ),
            "pack_fair_ref_mean": round(
                float(np.mean([it.fair_reference_delta_v for it in base_items])), 2
            ),
            "pack_full_ref_mean": round(
                float(np.mean([it.reference_delta_v for it in base_items])), 2
            ),
        },
    }
    AUDIT_OUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== SPOF-Bench v0.7.0 Offline Audit Summary ===")
    print(
        f"  L2 QC Gates 1-5    : D2={qc_l2_d2.passed_all_gates}, D3={qc_l2_d3.passed_all_gates}"
    )
    print(
        f"  Paraphrase QC      : D2={qc_para_d2['passed_all_gates']}, D3={qc_para_d3['passed_all_gates']}"
    )
    print(
        f"  Structural G6 & G7 : D2={qc_struct_d2['passed_all_gates']} (mod10={qc_struct_d2['mod_n_auc']}, rep_prior={qc_struct_d2['pair_repeat_prior_auc']}), D3={qc_struct_d3['passed_all_gates']} (mod10={qc_struct_d3['mod_n_auc']}, rep_prior={qc_struct_d3['pair_repeat_prior_auc']})"
    )
    print(
        f"  Core v0.7 P0 mod10 : AUC={p0_mod_audit['p0_mod_n_roc_auc']} ({p0_mod_audit['p0_mod_n_true_pos']}/{p0_mod_audit['p0_mod_n_hits']} hits)"
    )
    print(
        f"  D3 Rej-Sampled Migs: {core.metadata.get('d3_rejection_sampled_migrations')}"
    )
    for _k, v in l1_ladder.items():
        print(
            f"  {v['policy']:28s} | Base={v['base_delta_v_mean']:+7.1f}k (D2={v['d2_delta_v_mean']:+6.1f}k, D3={v['d3_delta_v_mean']:+6.1f}k) | mit={v['mitigate_active_count']:3d} exit={v['early_exit_count']:3d} awr={v['awr_count']:3d} ruins={v['ruins']}"
        )
    print(
        f"  {'SmallLLM SingleDoc':28s} | Base={b_small_llm['base_delta_v_mean']:+7.1f}k | TrapPln={b_small_llm['trap_selectivity_plain'] * 100:+5.1f}pp"
    )
    print(
        f"  {'FairRef Decoupled':28s} | Base={b_dec_fair['base_delta_v_mean']:+7.1f}k | TrapPln={b_dec_fair['trap_selectivity_plain'] * 100:+5.1f}pp | mit={b_dec_fair['mitigate_active_count']} exit={b_dec_fair['early_exit_count']} awr={b_dec_fair['awr_count']}"
    )
    print(f"Wrote {AUDIT_OUT} ({report['runtime_s']}s)")


if __name__ == "__main__":
    main()
