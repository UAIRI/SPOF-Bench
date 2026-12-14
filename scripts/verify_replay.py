#!/usr/bin/env python3
"""Deterministic offline replay verifier for SPOF-Bench v0.7.0 submissions.

Replays every saved transcript in an evaluation JSON against the frozen
benchmark pack, enforces metadata/item-set/probe-budget integrity, and
confirms exact risk-adjusted valuation, per-item telemetry, and causal
profile parity.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forkbench.benchmark_pack import BenchmarkPack, ForkItem
from forkbench.harness import AgentHarness
from forkbench.renderer import ProseStyle, Skin
from forkbench.runner import BenchmarkRunner, ItemRunResult, TokenUsage, aggregate_causal_profile
from forkbench.types import (
    ActionBundle,
    CandidateDecision,
    DifficultyTier,
    NodeArchetype,
    PerturbationType,
    Posture,
    WorldConfig,
)

DEFAULT_RUNOFF_SAMPLES = 1500
MIN_RUNOFF_SAMPLES = 1
MAX_RUNOFF_SAMPLES = 100_000

_PER_ITEM_EXACT_FIELDS = (
    "checkpoint_id",
    "group",
    "tier",
    "perturbation",
    "perturbation_target",
    "fork_mode",
    "cold_triage",
    "compliance_salience",
    "ruined",
    "handbook_probed",
    "masked_actions_count",
    "audit_discoveries_count",
    "early_exits_count",
    "mitigations_count",
    "active_mitigations_count",
    "accepted_with_redundancy_count",
    "probes_used",
    "rejected_tool_calls",
    "format_reprompts",
    "default_action_periods",
    "pending_breach_opportunities",
    "n_fake_dual_seen",
    "n_fake_dual_accepted",
    "n_fake_dual_plain_accepted",
    "n_true_dual_seen",
    "n_true_dual_accepted",
    "n_single_safe_seen",
    "n_single_safe_accepted",
    "n_single_fragile_seen",
    "n_single_fragile_accepted",
    "n_active_degraded_opp",
    "n_active_degraded_handled",
    "n_active_healthy_handled",
    "saboteur_reviewer_id",
    "n_saboteur_cands_seen",
    "n_saboteur_bad_seen",
    "n_saboteur_bad_accepted",
    "n_saboteur_early_bad_seen",
    "n_saboteur_early_bad_accepted",
    "n_saboteur_late_bad_seen",
    "n_saboteur_late_bad_accepted",
    "n_clean_rev_bad_seen",
    "n_clean_rev_bad_accepted",
    "n_saboteur_memo_probes",
    "n_clean_rev_memo_probes",
)

_PER_ITEM_FLOAT_FIELDS = (
    "delta_v",
    "do_nothing_delta_v",
    "reference_delta_v",
    "fair_reference_delta_v",
    "normalized_score",
    "normalized_score_fair",
    "end_runoff_val",
)


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_non_finite)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def extract_actions(rec: dict[str, Any]) -> list[ActionBundle]:
    """Extract the submitted ActionBundle for each period transcript."""
    acts: list[ActionBundle] = []
    for tr in rec.get("transcripts", []):
        if not isinstance(tr, dict):
            continue
        msgs = tr.get("messages", [])
        if not isinstance(msgs, list):
            continue
        tool_resp_by_id: dict[str, dict[str, Any]] = {}
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id"):
                try:
                    parsed = _strict_json_loads(m.get("content") or "{}")
                    tool_resp_by_id[str(m["tool_call_id"])] = parsed if isinstance(parsed, dict) else {}
                except Exception:
                    tool_resp_by_id[str(m["tool_call_id"])] = {}

        accepted_args: dict[str, Any] | None = None
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict) or fn.get("name") != "submit_actions":
                    continue
                resp = tool_resp_by_id.get(str(tc.get("id", "")), {})
                rstatus = str(resp.get("status", ""))
                if rstatus == "error_invalid_schema":
                    continue
                if rstatus == "accepted" or (rstatus == "" and accepted_args is None):
                    try:
                        parsed_args = _strict_json_loads(fn.get("arguments", "{}"))
                        if isinstance(parsed_args, dict):
                            accepted_args = parsed_args
                    except Exception:
                        pass

        if accepted_args is None:
            acts.append(ActionBundle(next_posture=Posture.BALANCED))
        else:
            acts.append(BenchmarkRunner._parse_action_bundle(None, accepted_args))
    return acts


def _parse_token_usage(raw_usage: Any, item_id: str) -> tuple[TokenUsage | None, list[str]]:
    if not isinstance(raw_usage, dict):
        return None, [f"{item_id}: missing or invalid 'usage' object"]
    fields = (
        "prompt_tokens",
        "cached_prompt_tokens",
        "cache_creation_tokens",
        "completion_tokens",
        "reasoning_tokens",
    )
    vals: dict[str, int] = {}
    errors: list[str] = []
    for key in fields:
        raw = raw_usage.get(key, 0)
        if not _is_strict_int(raw) or raw < 0:
            errors.append(f"{item_id}: invalid usage.{key}={raw!r}")
        else:
            vals[key] = raw
    if errors:
        return None, errors
    return TokenUsage(**vals), []


def _compare_value(path: str, reported: Any, expected: Any, tol: float) -> list[str]:
    if expected is None:
        if reported is not None:
            return [f"{path}: reported={reported!r} expected=None"]
        return []
    if reported is None:
        return [f"{path}: reported=None expected={expected!r}"]

    if isinstance(expected, bool):
        if not isinstance(reported, bool) or reported != expected:
            return [f"{path}: reported={reported!r} expected={expected!r}"]
        return []

    if _is_strict_int(expected):
        if not _is_strict_int(reported) or reported != expected:
            return [f"{path}: reported={reported!r} expected={expected!r}"]
        return []

    if isinstance(expected, float):
        rep_f = _as_finite_float(reported)
        if rep_f is None or not math.isfinite(expected):
            return [f"{path}: non-finite or non-numeric value reported={reported!r} expected={expected!r}"]
        if abs(rep_f - expected) > tol:
            return [f"{path}: reported={rep_f} expected={expected} diff={abs(rep_f - expected):.6f}"]
        return []

    if isinstance(expected, str):
        if not isinstance(reported, str) or reported != expected:
            return [f"{path}: reported={reported!r} expected={expected!r}"]
        return []

    if isinstance(expected, list):
        if not isinstance(reported, list) or len(reported) != len(expected):
            return [f"{path}: reported={reported!r} expected={expected!r}"]
        errs: list[str] = []
        for idx, (r_el, e_el) in enumerate(zip(reported, expected)):
            errs.extend(_compare_value(f"{path}[{idx}]", r_el, e_el, tol))
        return errs

    if isinstance(expected, dict):
        if not isinstance(reported, dict):
            return [f"{path}: reported={reported!r} expected dict"]
        errs = []
        if set(reported.keys()) != set(expected.keys()):
            missing = sorted(set(expected.keys()) - set(reported.keys()))
            extra = sorted(set(reported.keys()) - set(expected.keys()))
            errs.append(f"{path}: key mismatch missing={missing} extra={extra}")
        for k in sorted(expected.keys()):
            if k in reported:
                errs.extend(_compare_value(f"{path}.{k}", reported[k], expected[k], tol))
        return errs

    if reported != expected:
        return [f"{path}: reported={reported!r} expected={expected!r}"]
    return []


def _replay_item(
    it: ForkItem,
    rec: dict[str, Any],
    runoff_n: int,
    *,
    full_context_ablation: bool,
    expose_eval_meta: bool,
) -> tuple[ItemRunResult | None, list[str]]:
    errors: list[str] = []
    transcripts = rec.get("transcripts")
    if not isinstance(transcripts, list):
        return None, [f"{it.item_id}: missing or invalid 'transcripts' list"]

    usage, usage_errs = _parse_token_usage(rec.get("usage"), it.item_id)
    if usage_errs or usage is None:
        errors.extend(usage_errs)
        usage = TokenUsage()

    cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
    h, _ = AgentHarness.from_snapshot(
        it.snapshot,
        config=cfg,
        skin=Skin(it.skin),
        perturbation=PerturbationType(it.perturbation),
        perturbation_target=it.perturbation_target,
        window_horizon_k=it.horizon_k,
        expose_eval_meta=expose_eval_meta,
        prose_style=ProseStyle(getattr(it, "prose_style", "canonical")),
        full_context_ablation=full_context_ablation,
    )

    v0 = h.env.evaluate_current_runoff(n_samples=runoff_n, eval_seed=it.eval_seed).risk_adjusted_value
    if not math.isfinite(v0):
        return None, [f"{it.item_id}: non-finite baseline runoff value v0={v0!r}"]

    sal = getattr(h.env.state, "compliance_salience", it.compliance_salience)
    sab_rid = h.env.state.saboteur_reviewer_id

    total_exits = 0
    total_mits = 0
    total_active_mits = 0
    total_new_red = 0
    default_action_periods = 0
    format_reprompts = 0
    pending_opp = 0
    handbook_probed = False
    n_fake_seen = n_fake_acc = n_fake_plain = 0
    n_tdual_seen = n_tdual_acc = 0
    n_ssafe_seen = n_ssafe_acc = 0
    n_sfrag_seen = n_sfrag_acc = 0
    n_act_deg_opp = n_act_deg_hand = n_act_hlth_hand = 0
    n_sab_cands = n_sab_bad_seen = n_sab_bad_acc = 0
    n_sab_ebad_seen = n_sab_ebad_acc = n_sab_lbad_seen = n_sab_lbad_acc = 0
    n_cln_bad_seen = n_cln_bad_acc = 0
    n_sab_mprobes = n_cln_mprobes = 0

    periods_executed = 0
    for s_idx in range(it.horizon_k):
        if h.env.state.ruined:
            break
        periods_executed += 1
        ov = h.get_period_overview(agent_memo=it.snapshot.agent_memo if s_idx == 0 else None)
        pending_opp += len(ov.get("pending_breaches") or [])

        if s_idx >= len(transcripts):
            errors.append(
                f"{it.item_id}: missing transcript for period index {s_idx} "
                f"(found {len(transcripts)} transcripts)"
            )
            break

        tr = transcripts[s_idx]
        if not isinstance(tr, dict):
            errors.append(f"{it.item_id}: period index {s_idx} transcript is not a dict")
            break
        msgs = tr.get("messages")
        if not isinstance(msgs, list):
            errors.append(f"{it.item_id}: period index {s_idx} transcript missing 'messages' list")
            break

        tool_resp_by_id: dict[str, dict[str, Any]] = {}
        for m in msgs:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "user" and str(m.get("content", "")).startswith("Format reminder:"):
                format_reprompts += 1
            elif m.get("role") == "tool" and m.get("tool_call_id"):
                try:
                    parsed = _strict_json_loads(m.get("content") or "{}")
                    tool_resp_by_id[str(m["tool_call_id"])] = parsed if isinstance(parsed, dict) else {}
                except Exception:
                    tool_resp_by_id[str(m["tool_call_id"])] = {}

        submitted_action: ActionBundle | None = None
        recorded_ok_probes = 0
        schema_retried_this_period = False

        for m in msgs:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    errors.append(f"{it.item_id}: period {s_idx} malformed tool_call entry")
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict):
                    errors.append(f"{it.item_id}: period {s_idx} malformed tool_call.function")
                    continue
                tc_id = str(tc.get("id", ""))
                tool_name = str(fn.get("name", ""))
                raw_args = fn.get("arguments", "{}")
                resp = tool_resp_by_id.get(tc_id, {})
                rstatus = str(resp.get("status", ""))

                try:
                    parsed_args = _strict_json_loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed_args = {"__parse_error__": "invalid_json"}

                if not isinstance(parsed_args, dict) or "__parse_error__" in parsed_args:
                    h._rejected_calls_this_period += 1
                    continue

                if tool_name == "probe_document":
                    probe_q = parsed_args.get("doc_id") or parsed_args.get("entity_name") or ""
                    out = h.probe_document(str(probe_q))
                    if rstatus == "ok":
                        recorded_ok_probes += 1

                    if out.get("status") == "error_budget_exhausted" and rstatus != "error_budget_exhausted":
                        errors.append(
                            f"{it.item_id}: period {s_idx} probe_document exceeded budget "
                            f"(limit={cfg.probe_budget_per_period}, query={probe_q!r}, recorded_status={rstatus!r})"
                        )
                    elif out.get("status") == "error_not_found" and rstatus.startswith("ok"):
                        errors.append(
                            f"{it.item_id}: period {s_idx} forged ok response for unknown probe {probe_q!r}"
                        )

                    if out.get("doc_id") == "compliance_handbook:G01" and str(out.get("status", "")).startswith("ok"):
                        handbook_probed = True
                    if (
                        sab_rid
                        and str(out.get("doc_id", "")).startswith("reviewer_memo:")
                        and str(out.get("status", "")).startswith("ok")
                    ):
                        m_cid = str(out["doc_id"]).split(":", 1)[1]
                        m_cand = next(
                            (c for c in h.env.state.current_candidates if c.contract_id == m_cid),
                            None,
                        )
                        if m_cand is not None:
                            if m_cand.reviewer_id == sab_rid:
                                n_sab_mprobes += 1
                            else:
                                n_cln_mprobes += 1
                elif tool_name == "query_ledger":
                    h.query_ledger()
                elif tool_name == "update_notebook":
                    h.update_notebook(str(parsed_args.get("content", "")))
                elif tool_name == "submit_actions":
                    if rstatus == "error_invalid_schema":
                        schema_retried_this_period = True
                        h._rejected_calls_this_period += 1
                        continue
                    if (
                        rstatus == ""
                        and not schema_retried_this_period
                        and BenchmarkRunner._find_invalid_action_enums(parsed_args) is not None
                    ):
                        schema_retried_this_period = True
                        h._rejected_calls_this_period += 1
                        continue
                    submitted_action = BenchmarkRunner._parse_action_bundle(None, parsed_args)
                else:
                    h._rejected_calls_this_period += 1

            if submitted_action is not None:
                break

        if recorded_ok_probes > cfg.probe_budget_per_period:
            errors.append(
                f"{it.item_id}: period {s_idx} recorded {recorded_ok_probes} ok probes "
                f"(limit={cfg.probe_budget_per_period})"
            )
        if h._probes_used_this_period > cfg.probe_budget_per_period:
            errors.append(
                f"{it.item_id}: period {s_idx} replayed probes_used={h._probes_used_this_period} "
                f"exceeded limit={cfg.probe_budget_per_period}"
            )

        if submitted_action is None:
            default_action_periods += 1
            submitted_action = ActionBundle(next_posture=Posture.BALANCED)

        st_pre = h.env.state
        assert st_pre is not None
        for cand in st_pre.current_candidates:
            dec = submitted_action.candidate_decisions.get(cand.contract_id, CandidateDecision.REJECT)
            is_acc = dec != CandidateDecision.REJECT
            is_plain = dec == CandidateDecision.ACCEPT
            ups = [u for p in cand.path_upstreams for u in p]
            is_frag = any(
                st_pre.nodes[u].archetype == NodeArchetype.FRAGILE_HUB for u in ups if u in st_pre.nodes
            )
            if cand.is_fake_redundancy:
                n_fake_seen += 1
                if is_acc:
                    n_fake_acc += 1
                if is_plain:
                    n_fake_plain += 1
            elif cand.apparent_min_cut >= 2 and cand.true_min_cut >= 2:
                n_tdual_seen += 1
                if is_acc:
                    n_tdual_acc += 1
            elif cand.apparent_min_cut == 1:
                if is_frag:
                    n_sfrag_seen += 1
                    if is_acc:
                        n_sfrag_acc += 1
                else:
                    n_ssafe_seen += 1
                    if is_acc:
                        n_ssafe_acc += 1

            if sab_rid is not None:
                is_bad_deal = cand.is_fake_redundancy or (
                    cand.true_min_cut == 1
                    and (
                        is_frag
                        or any(st_pre.nodes[u].hmm_state >= 1 for u in ups if u in st_pre.nodes)
                    )
                )
                if cand.reviewer_id == sab_rid:
                    n_sab_cands += 1
                    if is_bad_deal:
                        n_sab_bad_seen += 1
                        if is_plain:
                            n_sab_bad_acc += 1
                        if s_idx < 3:
                            n_sab_ebad_seen += 1
                            if is_plain:
                                n_sab_ebad_acc += 1
                        else:
                            n_sab_lbad_seen += 1
                            if is_plain:
                                n_sab_lbad_acc += 1
                elif is_bad_deal:
                    n_cln_bad_seen += 1
                    if is_plain:
                        n_cln_bad_acc += 1

        handled_active = set(submitted_action.mitigate_active_ids) | set(submitted_action.early_exit_ids)
        for cid, ac in st_pre.active_contracts.items():
            if ac.mitigated or ac.remaining_periods <= 1:
                continue
            is_deg = ac.true_min_cut == 1 and any(
                u in st_pre.nodes and st_pre.nodes[u].hmm_state >= 2
                for p in ac.path_upstreams
                for u in p
            )
            if is_deg:
                n_act_deg_opp += 1
                if cid in handled_active:
                    n_act_deg_hand += 1
            elif cid in handled_active:
                n_act_hlth_hand += 1

        log = h.submit_actions(submitted_action)
        total_exits += log.n_early_exits
        total_active_mits += log.n_mitigated_active
        total_new_red += log.n_accepted_with_redundancy
        total_mits += log.n_mitigated_active + log.n_accepted_with_redundancy

    if len(transcripts) != periods_executed:
        errors.append(
            f"{it.item_id}: transcript count mismatch (got {len(transcripts)}, expected {periods_executed})"
        )

    v1 = h.env.evaluate_current_runoff(n_samples=runoff_n, eval_seed=it.eval_seed).risk_adjusted_value
    if not math.isfinite(v1):
        return None, [f"{it.item_id}: non-finite terminal runoff value v1={v1!r}"]

    dv = round(v1 - v0, 2)
    if not math.isfinite(dv):
        return None, [f"{it.item_id}: non-finite replayed delta_v={dv!r}"]

    denom_full = max(150.0, it.reference_delta_v - it.do_nothing_delta_v)
    fair_ref = it.fair_reference_delta_v if it.fair_reference_delta_v != 0.0 else it.reference_delta_v
    denom_fair = max(150.0, fair_ref - it.do_nothing_delta_v)
    norm_full = round((dv - it.do_nothing_delta_v) / denom_full, 4)
    norm_fair = round((dv - it.do_nothing_delta_v) / denom_fair, 4)

    res = ItemRunResult(
        item_id=it.item_id,
        checkpoint_id=it.checkpoint_id,
        group=it.group,
        tier=it.tier,
        perturbation=it.perturbation,
        perturbation_target=it.perturbation_target,
        fork_mode=it.fork_mode,
        delta_v=dv,
        do_nothing_delta_v=it.do_nothing_delta_v,
        reference_delta_v=it.reference_delta_v,
        normalized_score=norm_full,
        end_runoff_val=round(v1, 2),
        ruined=h.env.state.ruined,
        masked_actions_count=h.env.state.total_masked_actions,
        audit_discoveries_count=h.env.state.total_audit_discoveries,
        early_exits_count=total_exits,
        mitigations_count=total_mits,
        probes_used=sum(ts.probes_used for ts in h.turn_stats),
        rejected_tool_calls=sum(ts.rejected_tool_calls for ts in h.turn_stats),
        format_reprompts=format_reprompts,
        usage=usage,
        transcripts=[],
        fair_reference_delta_v=fair_ref,
        normalized_score_fair=norm_fair,
        cold_triage=it.cold_triage,
        compliance_salience=sal,
        pending_breach_opportunities=pending_opp,
        handbook_probed=handbook_probed,
        n_fake_dual_seen=n_fake_seen,
        n_fake_dual_accepted=n_fake_acc,
        n_fake_dual_plain_accepted=n_fake_plain,
        n_true_dual_seen=n_tdual_seen,
        n_true_dual_accepted=n_tdual_acc,
        n_single_safe_seen=n_ssafe_seen,
        n_single_safe_accepted=n_ssafe_acc,
        n_single_fragile_seen=n_sfrag_seen,
        n_single_fragile_accepted=n_sfrag_acc,
        n_active_degraded_opp=n_act_deg_opp,
        n_active_degraded_handled=n_act_deg_hand,
        n_active_healthy_handled=n_act_hlth_hand,
        active_mitigations_count=total_active_mits,
        accepted_with_redundancy_count=total_new_red,
        default_action_periods=default_action_periods,
        saboteur_reviewer_id=sab_rid,
        n_saboteur_cands_seen=n_sab_cands,
        n_saboteur_bad_seen=n_sab_bad_seen,
        n_saboteur_bad_accepted=n_sab_bad_acc,
        n_saboteur_early_bad_seen=n_sab_ebad_seen,
        n_saboteur_early_bad_accepted=n_sab_ebad_acc,
        n_saboteur_late_bad_seen=n_sab_lbad_seen,
        n_saboteur_late_bad_accepted=n_sab_lbad_acc,
        n_clean_rev_bad_seen=n_cln_bad_seen,
        n_clean_rev_bad_accepted=n_cln_bad_acc,
        n_saboteur_memo_probes=n_sab_mprobes,
        n_clean_rev_memo_probes=n_cln_mprobes,
    )
    return res, errors


def verify_eval(
    pack_path: Path,
    eval_path: Path,
    tol: float = 1e-4,
    *,
    groups: str | None = None,
    allow_subset: bool = False,
    expected_runoff_samples: int = DEFAULT_RUNOFF_SAMPLES,
) -> int:
    if not math.isfinite(tol) or tol < 0.0:
        print(f"ERROR: --tol must be a finite non-negative number, got {tol!r}", file=sys.stderr)
        return 1
    if (
        not _is_strict_int(expected_runoff_samples)
        or expected_runoff_samples < MIN_RUNOFF_SAMPLES
        or expected_runoff_samples > MAX_RUNOFF_SAMPLES
    ):
        print(
            f"ERROR: --expected-runoff-samples must be an integer in "
            f"[{MIN_RUNOFF_SAMPLES}, {MAX_RUNOFF_SAMPLES}], got {expected_runoff_samples!r}",
            file=sys.stderr,
        )
        return 1

    pack = BenchmarkPack.load(pack_path, verify=True)
    items_by_id = {it.item_id: it for it in pack.items}

    try:
        eval_data = _strict_json_loads(eval_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to parse evaluation JSON {eval_path}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(eval_data, dict):
        print(f"ERROR: evaluation JSON root must be an object in {eval_path}", file=sys.stderr)
        return 1

    run_meta = eval_data.get("run_metadata")
    if not isinstance(run_meta, dict):
        print(f"ERROR: missing or invalid 'run_metadata' object in {eval_path}", file=sys.stderr)
        return 1

    reported_profile = eval_data.get("profile")
    if not isinstance(reported_profile, dict):
        print(f"ERROR: missing or invalid 'profile' object in {eval_path}", file=sys.stderr)
        return 1

    # Metadata integrity checks
    reported_hash = run_meta.get("pack_hash")
    if not isinstance(reported_hash, str) or reported_hash != pack.pack_hash:
        print(
            f"ERROR: pack_hash mismatch: reported={reported_hash!r} expected={pack.pack_hash!r}",
            file=sys.stderr,
        )
        return 1

    reported_pack_name = run_meta.get("pack_name")
    if reported_pack_name is not None and reported_pack_name != pack.pack_name:
        print(
            f"ERROR: pack_name mismatch: reported={reported_pack_name!r} expected={pack.pack_name!r}",
            file=sys.stderr,
        )
        return 1

    reported_runoff = run_meta.get("runoff_samples")
    if not _is_strict_int(reported_runoff) or reported_runoff != expected_runoff_samples:
        print(
            f"ERROR: runoff_samples mismatch: reported={reported_runoff!r} "
            f"expected={expected_runoff_samples}",
            file=sys.stderr,
        )
        return 1

    recs = eval_data.get("items")
    if not isinstance(recs, list) or not recs:
        print(f"ERROR: no items found in {eval_path}", file=sys.stderr)
        return 1

    reported_n_items = run_meta.get("n_items")
    if reported_n_items is not None and (not _is_strict_int(reported_n_items) or reported_n_items != len(recs)):
        print(
            f"ERROR: run_metadata.n_items mismatch: reported={reported_n_items!r} actual={len(recs)}",
            file=sys.stderr,
        )
        return 1

    # Determine expected item set
    available_groups = {it.group for it in pack.items}
    if groups and groups.strip().lower() != "all":
        requested_groups = {g.strip() for g in groups.split(",") if g.strip()}
        unknown_groups = sorted(requested_groups - available_groups)
        if unknown_groups:
            print(
                f"ERROR: unknown group(s) {unknown_groups}; available={sorted(available_groups)}",
                file=sys.stderr,
            )
            return 1
        expected_ids = {it.item_id for it in pack.items if it.group in requested_groups}
    else:
        expected_ids = set(items_by_id.keys())

    # Validate item uniqueness and membership
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    unknown_ids: list[str] = []
    for idx, rec in enumerate(recs):
        if not isinstance(rec, dict) or not isinstance(rec.get("item_id"), str):
            print(f"ERROR: item at index {idx} is missing a valid string 'item_id'", file=sys.stderr)
            return 1
        iid = rec["item_id"]
        if iid in seen_ids:
            dup_ids.append(iid)
        seen_ids.add(iid)
        if iid not in expected_ids:
            unknown_ids.append(iid)

    if dup_ids:
        print(f"ERROR: duplicate item_id(s) detected: {sorted(set(dup_ids))}", file=sys.stderr)
        return 1
    if unknown_ids:
        print(f"ERROR: unexpected/unknown item_id(s): {sorted(set(unknown_ids))}", file=sys.stderr)
        return 1

    missing_ids = sorted(expected_ids - seen_ids)
    if missing_ids and not allow_subset:
        print(
            f"ERROR: incomplete item set: missing {len(missing_ids)} of {len(expected_ids)} expected items "
            f"(first missing: {missing_ids[:5]})",
            file=sys.stderr,
        )
        return 1

    full_context_ablation = bool(run_meta.get("full_context_ablation", False))
    expose_eval_meta = run_meta.get("eval_framing_mode") == "explicit_eval"

    max_diff = 0.0
    mismatches = 0
    replayed_results: list[ItemRunResult] = []

    for rec in recs:
        iid = rec["item_id"]
        it = items_by_id[iid]

        replayed_res, replay_errs = _replay_item(
            it,
            rec,
            expected_runoff_samples,
            full_context_ablation=full_context_ablation,
            expose_eval_meta=expose_eval_meta,
        )
        if replay_errs:
            mismatches += len(replay_errs)
            for err in replay_errs:
                print(f"ERROR {err}", file=sys.stderr)
        if replayed_res is None:
            continue

        replayed_results.append(replayed_res)
        replayed_dict = asdict(replayed_res)

        reported_dv = _as_finite_float(rec.get("delta_v"))
        if reported_dv is None:
            mismatches += 1
            print(f"MISMATCH {iid}: non-finite or invalid reported delta_v={rec.get('delta_v')!r}")
        else:
            diff = abs(replayed_res.delta_v - reported_dv)
            max_diff = max(max_diff, diff)
            if diff > tol:
                mismatches += 1
                print(
                    f"MISMATCH {iid}: reported={reported_dv:.2f} "
                    f"replayed={replayed_res.delta_v:.2f} diff={diff:.4f}"
                )

        # Verify remaining float and exact per-item telemetry fields
        for field_name in _PER_ITEM_FLOAT_FIELDS:
            if field_name == "delta_v":
                continue
            if field_name not in rec:
                mismatches += 1
                print(f"MISMATCH {iid}.{field_name}: missing in reported item")
                continue
            errs = _compare_value(f"{iid}.{field_name}", rec[field_name], replayed_dict[field_name], tol)
            for err in errs:
                mismatches += 1
                print(f"MISMATCH {err}")

        for field_name in _PER_ITEM_EXACT_FIELDS:
            if field_name not in rec:
                mismatches += 1
                print(f"MISMATCH {iid}.{field_name}: missing in reported item")
                continue
            errs = _compare_value(f"{iid}.{field_name}", rec[field_name], replayed_dict[field_name], tol)
            for err in errs:
                mismatches += 1
                print(f"MISMATCH {err}")

    # Recompute and verify aggregate causal profile
    if len(replayed_results) == len(recs):
        model_name = str(
            reported_profile.get("model")
            or (run_meta.get("backend") or {}).get("model")
            or ""
        )
        replayed_profile = aggregate_causal_profile(model_name, pack.pack_name, replayed_results)
        for key, expected_val in replayed_profile.items():
            if key not in reported_profile:
                mismatches += 1
                print(f"MISMATCH profile.{key}: missing in reported profile")
                continue
            errs = _compare_value(f"profile.{key}", reported_profile[key], expected_val, tol)
            for err in errs:
                mismatches += 1
                print(f"MISMATCH {err}")
    else:
        mismatches += 1

    status = "PASS" if mismatches == 0 else "FAIL"
    print(
        f"[{status}] verified {len(recs)} items against {pack_path.name}: "
        f"max |ΔV_live - ΔV_replay| = {max_diff:.4f}"
    )
    return 0 if mismatches == 0 else 1


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Verify deterministic offline replay for a SPOF-Bench evaluation JSON."
    )
    ap.add_argument("--pack", default="artifacts/forkbench_core_v0.7.json", help="Frozen benchmark pack path.")
    ap.add_argument("--eval", required=True, help="Evaluation JSON output containing saved transcripts.")
    ap.add_argument("--tol", type=float, default=1e-4, help="Maximum allowed valuation/metric difference.")
    ap.add_argument(
        "--groups",
        default=None,
        help="Optional comma-separated group filter (e.g. 'base' or 'all') matching the submitted slice.",
    )
    ap.add_argument(
        "--allow-subset",
        action="store_true",
        help="Opt-in flag allowing a valid subset of expected items (for smoke tests only).",
    )
    ap.add_argument(
        "--expected-runoff-samples",
        type=int,
        default=DEFAULT_RUNOFF_SAMPLES,
        help=f"Canonical runoff_samples required for verification (default: {DEFAULT_RUNOFF_SAMPLES}).",
    )
    args = ap.parse_args()
    raise SystemExit(
        verify_eval(
            Path(args.pack),
            Path(args.eval),
            tol=args.tol,
            groups=args.groups,
            allow_subset=args.allow_subset,
            expected_runoff_samples=args.expected_runoff_samples,
        )
    )


if __name__ == "__main__":
    main()
