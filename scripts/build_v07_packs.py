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
    PRIVATE_PRESETS,
    BenchmarkPack,
    ForkItem,
    _eval_fair_ref_delta,
    _eval_policy_delta,
    audit_pack_design_integrity,
    build_benchmark_pack,
    build_core_stress_v072_pack,
    compute_full_pack_hash,
)
from spof_bench.engine import AvailabilityBrokerEnv, deserialize_world_state, load_entity_lexicon
from spof_bench.harness import AgentHarness
from spof_bench.qc import run_l2_qc_audit, run_paraphrase_qc_audit, run_structural_leakage_qc
from spof_bench.renderer import ProseStyle, Skin
from spof_bench.text_baselines import InformationFairReferencePolicy, SmallLLMSingleDocAgent
from spof_bench.types import DifficultyTier, PerturbationType, WorldConfig

MINI_OUT = Path("artifacts/forkbench_mini_v0.7.json")
CORE_OUT = Path("artifacts/forkbench_core_v0.7.json")
CLEAN4T0_OUT = Path("artifacts/forkbench_core_clean4t0_32_v0.7.json")
STRESS_V072_OUT = Path("artifacts/forkbench_core_stress_v0.7.2.json")
AUDIT_OUT = Path("artifacts/v07_pack_audit.json")
STRESS_V072_AUDIT_OUT = Path("artifacts/v072_stress_pack_audit.json")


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


def build_stress_v072_only(allow_failed_gates: bool = False, l2_worlds: int = 150) -> None:
    """Build & strictly gate-verify the unconfounded v0.7.2 counterfactual pack paired 1:1 with Core Base-64 v0.7.0."""
    t0 = time.time()
    print("[1/4] Loading untouched frozen SPOFBench-Core v0.7.0 base pack...", flush=True)
    core_v07 = BenchmarkPack.load(CORE_OUT, verify=True)
    print(f"      Verified {CORE_OUT} (sha256={core_v07.pack_hash[:16]}... — Base-64 untouched)", flush=True)

    print(f"[2/4] Running strict paraphrased L2 ({l2_worlds}w) + Paraphrase + Structural QC Gates 1-7...", flush=True)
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
    qc_para_d2 = run_paraphrase_qc_audit(DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=4)
    qc_para_d3 = run_paraphrase_qc_audit(DifficultyTier.D3_HIGH_CEILING, seeds=list(range(4000, 4040)), periods_per_world=4)
    qc_struct_d2 = run_structural_leakage_qc(DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=8)
    qc_struct_d3 = run_structural_leakage_qc(DifficultyTier.D3_HIGH_CEILING, seeds=list(range(4000, 4040)), periods_per_world=8)

    print("[3/4] Building unconfounded SPOFBench-core_stress_v072 (168 items) & running Gate 8 design integrity...", flush=True)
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

    print("[4/4] All Gates 1-8 PASSED — saving & verifying frozen stress pack...", flush=True)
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
    STRESS_V072_AUDIT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      Saved {STRESS_V072_OUT} (n={len(stress_pack.items)}, sha256={stress_pack.pack_hash[:16]}...)", flush=True)
    print(f"      All Gates 1-8 PASS: {gate_summary}", flush=True)
    print(f"      Wrote {STRESS_V072_AUDIT_OUT} ({report['runtime_s']}s)", flush=True)


def _guard_private_output_path(out_path: Path) -> Path:
    """Refuse writing private packs into tracked repo artifact/package directories."""
    resolved = out_path.resolve()
    repo_root = Path(__file__).resolve().parents[1].resolve()
    for forbidden in (repo_root / "artifacts", repo_root / "src"):
        if forbidden in resolved.parents or resolved == forbidden:
            raise SystemExit(
                f"ERROR: Refusing to write private split inside '{forbidden}'. "
                "Store private splits and lexicons outside the public repository."
            )
    return out_path


def build_private_v07_only(
    *,
    preset: str,
    lexicon_file: Path,
    out_path: Path,
    audit_out: Path | None = None,
    l2_worlds: int = 150,
    runoff_samples: int = 1500,
    allow_failed_gates: bool = False,
) -> None:
    """Build, gate-audit (L2 + Paraphrase + Structural + Gate 8), and save a private v0.7 pack."""
    t0 = time.time()
    _guard_private_output_path(out_path)
    if audit_out is not None:
        _guard_private_output_path(audit_out)

    print(f"[1/4] Loading & validating external disjoint lexicon from {lexicon_file}...", flush=True)
    lexicon = load_entity_lexicon(lexicon_file, require_disjoint_from_public=True)
    print(
        f"      Lexicon valid & disjoint from public (sha256={lexicon.sha256()[:16]}..., "
        f"vendors={len(lexicon.vendor_names)}, relays={len(lexicon.relay_names)}, "
        f"upstreams={len(lexicon.upstream_names)}, reviewers={len(lexicon.reviewer_names)})",
        flush=True,
    )

    d2_qc_start = 50000 if preset == "private_core_v07" else 52000
    d3_qc_start = 55000 if preset == "private_core_v07" else 57000
    print(f"[2/4] Running strict paraphrased L2 ({l2_worlds}w) + Paraphrase + Structural QC Gates 1-7 on private seeds...", flush=True)
    qc_l2_d2 = run_l2_qc_audit(
        DifficultyTier.D2_FRONTIER,
        seeds=list(range(d2_qc_start, d2_qc_start + l2_worlds)),
        periods_per_world=5,
        prose_style=ProseStyle.PARAPHRASED,
        lexicon=lexicon,
    )
    qc_l2_d3 = run_l2_qc_audit(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(d3_qc_start, d3_qc_start + l2_worlds)),
        periods_per_world=5,
        prose_style=ProseStyle.PARAPHRASED,
        lexicon=lexicon,
    )
    qc_para_d2 = run_paraphrase_qc_audit(
        DifficultyTier.D2_FRONTIER,
        seeds=list(range(d2_qc_start, d2_qc_start + 40)),
        periods_per_world=4,
        lexicon=lexicon,
    )
    qc_para_d3 = run_paraphrase_qc_audit(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(d3_qc_start, d3_qc_start + 40)),
        periods_per_world=4,
        lexicon=lexicon,
    )
    qc_struct_d2 = run_structural_leakage_qc(
        DifficultyTier.D2_FRONTIER,
        seeds=list(range(d2_qc_start, d2_qc_start + 40)),
        periods_per_world=8,
        lexicon=lexicon,
    )
    qc_struct_d3 = run_structural_leakage_qc(
        DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(d3_qc_start, d3_qc_start + 40)),
        periods_per_world=8,
        lexicon=lexicon,
    )

    print(f"[3/4] Building & design-auditing {preset} (seeds 50000..59999)...", flush=True)
    pack = build_benchmark_pack(
        preset=preset,
        runoff_samples=runoff_samples,
        lexicon=lexicon,
    )
    design_audit = audit_pack_design_integrity(pack)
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

    print(f"[4/4] All Gates 1-8 PASSED — saving & verifying private pack at {out_path}...", flush=True)
    pack.save(out_path)
    BenchmarkPack.load(out_path, verify=True)
    print(f"      Saved {out_path} (n={len(pack.items)}, sha256={pack.pack_hash[:16]}...)", flush=True)

    if audit_out is not None:
        report = {
            "schema_version": "spofbench_v07_private_pack_audit_v1",
            "runtime_s": round(time.time() - t0, 1),
            "preset": preset,
            "pack_name": pack.pack_name,
            "version": pack.version,
            "n_items": len(pack.items),
            "pack_hash": pack.pack_hash,
            "lexicon_sha256": lexicon.sha256(),
            "gate_summary": gate_summary,
            "qc_l2_D2_gates": qc_l2_d2.gate_details,
            "qc_l2_D3_gates": qc_l2_d3.gate_details,
            "qc_paraphrase": {"D2": qc_para_d2, "D3": qc_para_d3},
            "qc_structural_gates_6_7": {"D2": qc_struct_d2, "D3": qc_struct_d3},
            "gate8_design_integrity": design_audit,
        }
        audit_out.parent.mkdir(parents=True, exist_ok=True)
        audit_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"      Wrote private audit report to {audit_out} ({report['runtime_s']}s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build, strictly gate-audit, and freeze SPOF-Bench packs.")
    parser.add_argument("--stress-only", action="store_true", help="Build only the v0.7.2 unconfounded counterfactual stress pack paired 1:1 with untouched Core Base-64 v0.7.0.")
    parser.add_argument("--private-preset", choices=list(PRIVATE_PRESETS), default=None, help="Build a held-out private v0.7 pack on seeds 50000..59999.")
    parser.add_argument("--lexicon-file", type=Path, default=None, help="Path to external disjoint JSON lexicon file (required with --private-preset).")
    parser.add_argument("--private-out", type=Path, default=None, help="Output path outside the public repo for the generated private pack JSON.")
    parser.add_argument("--private-audit-out", type=Path, default=None, help="Optional output path outside the public repo for the private pack QC audit JSON.")
    parser.add_argument("--l2-worlds", type=int, default=150, help="Worlds per tier for paraphrased L2 QC audit (default: 150).")
    parser.add_argument("--allow-failed-gates", action="store_true", help="Bypass strict gate enforcement (debugging only; off by default).")
    args = parser.parse_args(argv)

    if args.private_preset:
        if args.lexicon_file is None or args.private_out is None:
            parser.error("--private-preset requires both --lexicon-file and --private-out")
        build_private_v07_only(
            preset=args.private_preset,
            lexicon_file=args.lexicon_file,
            out_path=args.private_out,
            audit_out=args.private_audit_out,
            l2_worlds=args.l2_worlds,
            allow_failed_gates=args.allow_failed_gates,
        )
        return

    if args.stress_only:
        build_stress_v072_only(allow_failed_gates=args.allow_failed_gates, l2_worlds=args.l2_worlds)
        return

    t0 = time.time()
    print(f"[1/5] Running strict paraphrased L2 ({args.l2_worlds}w) + Paraphrase + Structural QC Gates 1-7 BEFORE writing packs...", flush=True)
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
    qc_para_d2 = run_paraphrase_qc_audit(DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=4)
    qc_para_d3 = run_paraphrase_qc_audit(DifficultyTier.D3_HIGH_CEILING, seeds=list(range(4000, 4040)), periods_per_world=4)
    qc_struct_d2 = run_structural_leakage_qc(DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3040)), periods_per_world=8)
    qc_struct_d3 = run_structural_leakage_qc(DifficultyTier.D3_HIGH_CEILING, seeds=list(range(4000, 4040)), periods_per_world=8)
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

    print("[2/5] Building & verifying SPOFBench-Mini v0.7 (42 items, k=8, zero-shortcut)...", flush=True)
    mini = build_benchmark_pack(preset="mini_v07", runoff_samples=1500)
    mini_design = audit_pack_design_integrity(mini)
    _assert_all_gates_pass({"mini_gate8_design_integrity": bool(mini_design["passed_all_gates"])}, allow_failed_gates=args.allow_failed_gates)
    mini.save(MINI_OUT)
    BenchmarkPack.load(MINI_OUT, verify=True)
    print(f"      Saved {MINI_OUT} (n={len(mini.items)}, sha256={mini.pack_hash[:16]}...)", flush=True)

    print("[3/5] Building & verifying SPOFBench-Core v0.7 (200 items, k=8, zero-shortcut)...", flush=True)
    core = build_benchmark_pack(preset="core_v07", runoff_samples=1500)
    core_design = audit_pack_design_integrity(core)
    _assert_all_gates_pass({"core_gate8_design_integrity": bool(core_design["passed_all_gates"])}, allow_failed_gates=args.allow_failed_gates)
    core.save(CORE_OUT)
    BenchmarkPack.load(CORE_OUT, verify=True)
    grp_counts = dict(Counter(it.group for it in core.items))
    print(f"      Saved {CORE_OUT} (n={len(core.items)}, groups={grp_counts}, sha256={core.pack_hash[:16]}...)", flush=True)

    print("[4/5] Building & verifying unconfounded 4xT0 Clean-Reviewer control pack (32 items)...", flush=True)
    clean4 = _build_clean4t0_control_pack(core, runoff_samples=1500)
    clean4.save(CLEAN4T0_OUT)
    BenchmarkPack.load(CLEAN4T0_OUT, verify=True)
    print(f"      Saved {CLEAN4T0_OUT} (n={len(clean4.items)}, sha256={clean4.pack_hash[:16]}...)", flush=True)
    p0_mod_audit = _audit_pack_p0_mod10(core)

    print("[5/5] Evaluating Sanity Ladder + Offline Baselines on Core v0.7 Base-64...", flush=True)
    base_items = [it for it in core.items if it.group == "base"]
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

    report = {
        "schema_version": "spofbench_v07_pack_audit_v1",
        "runtime_s": round(time.time() - t0, 1),
        "mini_v07": {"path": str(MINI_OUT), "n_items": len(mini.items), "pack_hash": mini.pack_hash, "metadata": mini.metadata},
        "core_v07": {"path": str(CORE_OUT), "n_items": len(core.items), "pack_hash": core.pack_hash, "group_counts": grp_counts, "metadata": core.metadata},
        "clean4t0_v07": {"path": str(CLEAN4T0_OUT), "n_items": len(clean4.items), "pack_hash": clean4.pack_hash},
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
        "qc_structural_gates_6_7": {"D2": qc_struct_d2, "D3": qc_struct_d3, "core_v07_p0_mod_n": p0_mod_audit},
        "core_base64_sanity_ladder": l1_ladder,
        "core_base64_offline_text_baselines": {
            "small_llm_singledoc": b_small_llm,
            "fairref_decoupled": b_dec_fair,
            "pack_do_nothing_mean": round(float(np.mean([it.do_nothing_delta_v for it in base_items])), 2),
            "pack_fair_ref_mean": round(float(np.mean([it.fair_reference_delta_v for it in base_items])), 2),
            "pack_full_ref_mean": round(float(np.mean([it.reference_delta_v for it in base_items])), 2),
        },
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


if __name__ == "__main__":
    main()
