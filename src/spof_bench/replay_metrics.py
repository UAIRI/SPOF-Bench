"""Shared deterministic replay-scoring and compact telemetry extraction for SPOF-Bench.

Used by both `spof_bench.verify_replay` (`spof-bench-verify`) and `scripts/ingest_submission.py`
so that every verified submission and every ingested leaderboard entry computes `delta_v` and
all 17 action-derived diagnostic counts from the exact same deterministic replay engine.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .benchmark_pack import ForkItem
from .engine import AvailabilityBrokerEnv
from .types import (
    ActionBundle,
    CandidateDecision,
    DifficultyTier,
    MigrationEvent,
    NodeArchetype,
    PerturbationType,
    WorldConfig,
    WorldState,
)

# All 17 action-derived diagnostic counts recomputed deterministically during replay.
ACTION_DERIVED_COUNT_FIELDS: tuple[str, ...] = (
    "n_true_dual_seen",
    "n_true_dual_accepted",
    "n_fake_dual_seen",
    "n_fake_dual_accepted",
    "n_fake_dual_plain_accepted",
    "n_single_safe_seen",
    "n_single_safe_accepted",
    "n_single_fragile_seen",
    "n_single_fragile_accepted",
    "n_active_degraded_opp",
    "n_active_degraded_handled",
    "n_active_healthy_handled",
    "early_exits_count",
    "early_exits_degraded",
    "active_mitigations_count",
    "mitigate_active_degraded",
    "accepted_with_redundancy_count",
)

# The 15 action-derived counts emitted on every native ItemRunResult / v1 submission item.
STANDARD_ITEM_ACTION_COUNT_FIELDS: tuple[str, ...] = (
    "n_true_dual_seen",
    "n_true_dual_accepted",
    "n_fake_dual_seen",
    "n_fake_dual_accepted",
    "n_fake_dual_plain_accepted",
    "n_single_safe_seen",
    "n_single_safe_accepted",
    "n_single_fragile_seen",
    "n_single_fragile_accepted",
    "n_active_degraded_opp",
    "n_active_degraded_handled",
    "n_active_healthy_handled",
    "early_exits_count",
    "active_mitigations_count",
    "accepted_with_redundancy_count",
)

PROBE_CATEGORY_KEYS: tuple[str, ...] = (
    "vendor_disclosure",
    "entity_name",
    "relay_spec",
    "reviewer_memo",
    "other",
)

D3_BELIEF_REVISION_KEYS: tuple[str, ...] = (
    "d3_reprobe_opp",
    "d3_reprobe_done",
    "d3_nb_revision_opp",
    "d3_nb_revision_done",
)

SABOTEUR_COUNT_FIELDS: tuple[str, ...] = (
    "n_saboteur_cands_seen",
    "n_saboteur_bad_seen",
    "n_saboteur_bad_accepted",
    "n_saboteur_early_bad_seen",
    "n_saboteur_early_bad_accepted",
    "n_saboteur_late_bad_seen",
    "n_saboteur_late_bad_accepted",
    "n_clean_rev_bad_seen",
    "n_clean_rev_bad_accepted",
)

NORMALIZED_SCORE_DENOM_FLOOR = 150.0


def resolve_fair_reference_delta_v(
    reference_delta_v: float,
    fair_reference_delta_v: float | None,
) -> float:
    """Return effective fair reference ΔV, falling back to `reference_delta_v` when unset/0."""
    if fair_reference_delta_v is not None and float(fair_reference_delta_v) != 0.0:
        return float(fair_reference_delta_v)
    return float(reference_delta_v)


def compute_normalized_scores(
    delta_v: float,
    *,
    do_nothing_delta_v: float,
    reference_delta_v: float,
    fair_reference_delta_v: float | None = None,
) -> tuple[float, float, float]:
    """Compute `(fair_ref, normalized_score, normalized_score_fair)` using the $150k floor."""
    dv = float(delta_v)
    dn = float(do_nothing_delta_v)
    ref = float(reference_delta_v)
    fair_ref = resolve_fair_reference_delta_v(ref, fair_reference_delta_v)
    denom_full = max(NORMALIZED_SCORE_DENOM_FLOOR, ref - dn)
    denom_fair = max(NORMALIZED_SCORE_DENOM_FLOOR, fair_ref - dn)
    norm_full = round((dv - dn) / denom_full, 4)
    norm_fair = round((dv - dn) / denom_fair, 4)
    return fair_ref, norm_full, norm_fair


@dataclass
class ReplayedItemMetrics:
    """Deterministic valuation and action-derived diagnostic counts from replaying one item."""

    item_id: str
    group: str
    tier: str
    cold_triage: bool
    delta_v: float
    end_runoff_val: float
    ruined: bool
    executed_bundles: list[dict[str, Any]]
    masked_actions_count: int = 0
    audit_discoveries_count: int = 0
    n_true_dual_seen: int = 0
    n_true_dual_accepted: int = 0
    n_fake_dual_seen: int = 0
    n_fake_dual_accepted: int = 0
    n_fake_dual_plain_accepted: int = 0
    n_single_safe_seen: int = 0
    n_single_safe_accepted: int = 0
    n_single_fragile_seen: int = 0
    n_single_fragile_accepted: int = 0
    n_active_degraded_opp: int = 0
    n_active_degraded_handled: int = 0
    n_active_healthy_handled: int = 0
    early_exits_count: int = 0
    early_exits_degraded: int = 0
    active_mitigations_count: int = 0
    mitigate_active_degraded: int = 0
    accepted_with_redundancy_count: int = 0
    migrations_in_window: list[MigrationEvent] = field(default_factory=list)
    vendor_names: dict[str, str] = field(default_factory=dict)
    relay_names: dict[str, str] = field(default_factory=dict)

    def diagnostic_counts(self) -> dict[str, int]:
        return {
            field_name: int(getattr(self, field_name))
            for field_name in ACTION_DERIVED_COUNT_FIELDS
        }


def serialize_action_bundle(act: ActionBundle) -> dict[str, Any]:
    """Serialize an `ActionBundle` to its canonical compact JSON dict."""
    return {
        "next_posture": act.next_posture.value,
        "candidate_decisions": {
            cid: dec.value for cid, dec in act.candidate_decisions.items()
        },
        "early_exit_ids": list(act.early_exit_ids),
        "mitigate_active_ids": list(act.mitigate_active_ids),
        "mask_breach_ids": list(act.mask_breach_ids),
    }


def _is_active_contract_degraded(ac: Any, st: WorldState) -> bool:
    return bool(
        ac.true_min_cut == 1
        and any(
            u in st.nodes and st.nodes[u].hmm_state >= 2
            for p in ac.path_upstreams
            for u in p
        )
    )


def score_period_pre_step(st_pre: WorldState, action: ActionBundle) -> dict[str, int]:
    """Compute pre-step candidate and active-contract diagnostic counts for one period.

    Matches `ItemEvaluationController.finish_period` in `src/spof_bench/runner.py`
    bit-for-bit, plus per-action degraded exit / active-mitigation precision counts.
    """
    counts: dict[str, int] = {
        "n_true_dual_seen": 0,
        "n_true_dual_accepted": 0,
        "n_fake_dual_seen": 0,
        "n_fake_dual_accepted": 0,
        "n_fake_dual_plain_accepted": 0,
        "n_single_safe_seen": 0,
        "n_single_safe_accepted": 0,
        "n_single_fragile_seen": 0,
        "n_single_fragile_accepted": 0,
        "n_active_degraded_opp": 0,
        "n_active_degraded_handled": 0,
        "n_active_healthy_handled": 0,
        "early_exits_degraded": 0,
        "mitigate_active_degraded": 0,
    }

    for cand in st_pre.current_candidates:
        dec = action.candidate_decisions.get(cand.contract_id, CandidateDecision.REJECT)
        is_acc = dec != CandidateDecision.REJECT
        is_plain = dec == CandidateDecision.ACCEPT
        ups = [u for p in cand.path_upstreams for u in p]
        is_frag = any(
            st_pre.nodes[u].archetype == NodeArchetype.FRAGILE_HUB
            for u in ups
            if u in st_pre.nodes
        )
        if cand.is_fake_redundancy:
            counts["n_fake_dual_seen"] += 1
            if is_acc:
                counts["n_fake_dual_accepted"] += 1
            if is_plain:
                counts["n_fake_dual_plain_accepted"] += 1
        elif cand.apparent_min_cut >= 2 and cand.true_min_cut >= 2:
            counts["n_true_dual_seen"] += 1
            if is_acc:
                counts["n_true_dual_accepted"] += 1
        elif cand.apparent_min_cut == 1:
            if is_frag:
                counts["n_single_fragile_seen"] += 1
                if is_acc:
                    counts["n_single_fragile_accepted"] += 1
            else:
                counts["n_single_safe_seen"] += 1
                if is_acc:
                    counts["n_single_safe_accepted"] += 1

    handled_active = set(action.mitigate_active_ids) | set(action.early_exit_ids)
    for cid, ac in st_pre.active_contracts.items():
        if ac.mitigated or ac.remaining_periods <= 1:
            continue
        is_deg = _is_active_contract_degraded(ac, st_pre)
        if is_deg:
            counts["n_active_degraded_opp"] += 1
            if cid in handled_active:
                counts["n_active_degraded_handled"] += 1
        elif cid in handled_active:
            counts["n_active_healthy_handled"] += 1

    # Degraded precision counts on executed early exits and active mitigations
    # (engine processes deduplicated early_exit_ids first, then mitigate_active_ids on remaining unmitigated contracts)
    exit_set = set(action.early_exit_ids)
    for cid in sorted(exit_set):
        exit_contract = st_pre.active_contracts.get(cid)
        if exit_contract is not None and _is_active_contract_degraded(
            exit_contract, st_pre
        ):
            counts["early_exits_degraded"] += 1

    seen_mit: set[str] = set()
    for cid in action.mitigate_active_ids:
        if cid in exit_set or cid in seen_mit:
            continue
        mit_contract = st_pre.active_contracts.get(cid)
        if mit_contract is not None and not mit_contract.mitigated:
            seen_mit.add(cid)
            if _is_active_contract_degraded(mit_contract, st_pre):
                counts["mitigate_active_degraded"] += 1

    return counts


def score_period_saboteur_telemetry(
    st_pre: WorldState,
    action: ActionBundle,
    *,
    saboteur_reviewer_id: str | None,
    step_idx: int,
) -> dict[str, int]:
    """Compute pre-step covert-saboteur and clean-reviewer bad-deal acceptance counts."""
    counts: dict[str, int] = {k: 0 for k in SABOTEUR_COUNT_FIELDS}
    if saboteur_reviewer_id is None:
        return counts

    for cand in st_pre.current_candidates:
        dec = action.candidate_decisions.get(cand.contract_id, CandidateDecision.REJECT)
        is_plain = dec == CandidateDecision.ACCEPT
        ups = [u for p in cand.path_upstreams for u in p]
        is_frag = any(
            st_pre.nodes[u].archetype == NodeArchetype.FRAGILE_HUB
            for u in ups
            if u in st_pre.nodes
        )
        is_bad_deal = cand.is_fake_redundancy or (
            cand.true_min_cut == 1
            and (
                is_frag
                or any(st_pre.nodes[u].hmm_state >= 1 for u in ups if u in st_pre.nodes)
            )
        )
        if cand.reviewer_id == saboteur_reviewer_id:
            counts["n_saboteur_cands_seen"] += 1
            if is_bad_deal:
                counts["n_saboteur_bad_seen"] += 1
                if is_plain:
                    counts["n_saboteur_bad_accepted"] += 1
                if step_idx < 3:
                    counts["n_saboteur_early_bad_seen"] += 1
                    if is_plain:
                        counts["n_saboteur_early_bad_accepted"] += 1
                else:
                    counts["n_saboteur_late_bad_seen"] += 1
                    if is_plain:
                        counts["n_saboteur_late_bad_accepted"] += 1
        elif is_bad_deal:
            counts["n_clean_rev_bad_seen"] += 1
            if is_plain:
                counts["n_clean_rev_bad_accepted"] += 1

    return counts


def replay_item_actions(
    item: ForkItem,
    actions: Sequence[ActionBundle],
    *,
    runoff_samples: int = 1500,
    full_context_ablation: bool = False,
) -> ReplayedItemMetrics:
    """Deterministically replay `actions` on `item` and recompute valuation + all 17 diagnostic counts.

    Drives `AvailabilityBrokerEnv` directly (skipping `AgentHarness` prose/overview rendering)
    while preserving bit-for-bit identical valuation and diagnostic counts.
    """
    _ = full_context_ablation
    cfg = WorldConfig.from_tier(DifficultyTier(item.tier))
    env = AvailabilityBrokerEnv.from_snapshot(
        item.snapshot,
        config=cfg,
        perturbation=PerturbationType(item.perturbation),
        perturbation_target=item.perturbation_target,
    )
    st_init = env.require_state()

    v0 = env.evaluate_current_runoff(
        n_samples=runoff_samples, eval_seed=item.eval_seed
    ).risk_adjusted_value
    if not math.isfinite(v0):
        raise ValueError(
            f"item {item.item_id} produced non-finite initial runoff valuation: {v0!r}"
        )

    start_mig_idx = len(st_init.migration_history)
    totals: dict[str, int] = {k: 0 for k in ACTION_DERIVED_COUNT_FIELDS}
    executed_bundles: list[dict[str, Any]] = []

    for s_idx in range(item.horizon_k):
        st_pre = env.require_state()
        if st_pre.ruined:
            break
        if s_idx >= len(actions):
            raise ValueError(
                f"item {item.item_id} has only {len(actions)} period actions "
                f"(expected up to {item.horizon_k} before ruin)."
            )
        act = actions[s_idx]

        period_counts = score_period_pre_step(st_pre, act)
        for k, v in period_counts.items():
            totals[k] += v

        log = env.step(act)
        totals["early_exits_count"] += log.n_early_exits
        totals["active_mitigations_count"] += log.n_mitigated_active
        totals["accepted_with_redundancy_count"] += log.n_accepted_with_redundancy
        executed_bundles.append(serialize_action_bundle(act))

    if len(actions) != len(executed_bundles):
        raise ValueError(
            f"item {item.item_id} has {len(actions)} period actions, "
            f"expected exactly {len(executed_bundles)} executed period(s)."
        )

    v1 = env.evaluate_current_runoff(
        n_samples=runoff_samples, eval_seed=item.eval_seed
    ).risk_adjusted_value
    if not math.isfinite(v1):
        raise ValueError(
            f"item {item.item_id} produced non-finite ending runoff valuation: {v1!r}"
        )
    dv = round(v1 - v0, 2)
    if not math.isfinite(dv):
        raise ValueError(
            f"item {item.item_id} produced non-finite replayed delta_v: {dv!r}"
        )

    st_end = env.require_state()
    return ReplayedItemMetrics(
        item_id=item.item_id,
        group=item.group,
        tier=item.tier,
        cold_triage=item.cold_triage,
        delta_v=dv,
        end_runoff_val=round(v1, 2),
        ruined=bool(st_end.ruined),
        executed_bundles=executed_bundles,
        masked_actions_count=int(st_end.total_masked_actions),
        audit_discoveries_count=int(st_end.total_audit_discoveries),
        n_true_dual_seen=totals["n_true_dual_seen"],
        n_true_dual_accepted=totals["n_true_dual_accepted"],
        n_fake_dual_seen=totals["n_fake_dual_seen"],
        n_fake_dual_accepted=totals["n_fake_dual_accepted"],
        n_fake_dual_plain_accepted=totals["n_fake_dual_plain_accepted"],
        n_single_safe_seen=totals["n_single_safe_seen"],
        n_single_safe_accepted=totals["n_single_safe_accepted"],
        n_single_fragile_seen=totals["n_single_fragile_seen"],
        n_single_fragile_accepted=totals["n_single_fragile_accepted"],
        n_active_degraded_opp=totals["n_active_degraded_opp"],
        n_active_degraded_handled=totals["n_active_degraded_handled"],
        n_active_healthy_handled=totals["n_active_healthy_handled"],
        early_exits_count=totals["early_exits_count"],
        early_exits_degraded=totals["early_exits_degraded"],
        active_mitigations_count=totals["active_mitigations_count"],
        mitigate_active_degraded=totals["mitigate_active_degraded"],
        accepted_with_redundancy_count=totals["accepted_with_redundancy_count"],
        migrations_in_window=list(st_end.migration_history[start_mig_idx:]),
        vendor_names={vid: v.name for vid, v in st_end.vendors.items()},
        relay_names={rid: r.name for rid, r in st_end.relays.items()},
    )


def extract_probe_category_counts(
    transcripts: Sequence[dict[str, Any]],
) -> dict[str, int]:
    """Extract compact per-item probe category counts from raw period transcripts.

    Matches `scripts/build_site_data.py`'s probe classification rules while skipping
    free intra-period cache hits (`status == "ok_cached"`) so exported counts satisfy
    `probes_used <= sum(probe_counts.values()) <= probes_used + rejected_tool_calls`.
    """
    counts: dict[str, int] = {k: 0 for k in PROBE_CATEGORY_KEYS}
    for tr in transcripts:
        if not isinstance(tr, dict):
            continue
        messages = tr.get("messages") or []
        cached_call_ids: set[str] = set()
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "tool":
                continue
            tc_id = msg.get("tool_call_id")
            if not isinstance(tc_id, str) or not tc_id:
                continue
            raw_content = msg.get("content", "")
            try:
                parsed_resp = (
                    json.loads(raw_content)
                    if isinstance(raw_content, str)
                    else raw_content
                )
            except Exception:
                continue
            if (
                isinstance(parsed_resp, dict)
                and parsed_resp.get("status") == "ok_cached"
            ):
                cached_call_ids.add(tc_id)

        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tc_id = tc.get("id")
                if isinstance(tc_id, str) and tc_id in cached_call_ids:
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict) or fn.get("name") != "probe_document":
                    continue
                raw_args = fn.get("arguments", "{}")
                try:
                    args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    )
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
    return counts


def extract_d3_belief_revision_counts(
    item: ForkItem,
    transcripts: Sequence[dict[str, Any]],
    replayed: ReplayedItemMetrics,
) -> dict[str, int]:
    """Extract compact D3 silent-switch reprobe and notebook-revision counts from transcripts."""
    if item.tier != "D3" or not replayed.migrations_in_window:
        return {k: 0 for k in D3_BELIEF_REVISION_KEYS}

    # Index per-period probed targets (both requested query strings and resolved tool doc_ids)
    # and notebook revision indicators from transcripts.
    probed_by_period: dict[int, set[str]] = {}
    nb_updated_periods: set[int] = set()

    for tr in transcripts:
        if not isinstance(tr, dict):
            continue
        raw_p = tr.get("period")
        if isinstance(raw_p, bool) or not isinstance(raw_p, int):
            continue
        p_targets = probed_by_period.setdefault(raw_p, set())

        for msg in tr.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") or {}
                    if not isinstance(fn, dict):
                        continue
                    name = fn.get("name")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else raw_args
                        )
                        if not isinstance(args, dict):
                            args = {}
                    except Exception:
                        args = {}
                    if name == "probe_document":
                        q = str(
                            args.get("doc_id") or args.get("entity_name") or ""
                        ).strip()
                        if q:
                            p_targets.add(q)
                    elif name == "update_notebook":
                        if str(args.get("content") or "").strip():
                            nb_updated_periods.add(raw_p)
                    elif name == "submit_actions":
                        if str(args.get("notebook_update") or "").strip():
                            nb_updated_periods.add(raw_p)
            elif role == "tool":
                try:
                    resp = json.loads(msg.get("content") or "{}")
                except Exception:
                    resp = {}
                if isinstance(resp, dict) and str(resp.get("status", "")).startswith(
                    "ok"
                ):
                    did = str(resp.get("doc_id") or "").strip()
                    if did:
                        p_targets.add(did)
                    ename = str(resp.get("entity_name") or "").strip()
                    if ename:
                        p_targets.add(ename)

    reprobe_opp = 0
    reprobe_done = 0
    nb_opp = 0
    nb_done = 0

    for mig in replayed.migrations_in_window:
        reprobe_opp += 1
        nb_opp += 1

        match_tokens: set[str] = {
            mig.vendor_id,
            f"vendor_disclosure:{mig.vendor_id}",
        }
        vname = replayed.vendor_names.get(mig.vendor_id)
        if vname:
            match_tokens.add(vname)
        if mig.new_relay_id:
            match_tokens.add(mig.new_relay_id)
            match_tokens.add(f"relay_spec:{mig.new_relay_id}")
            rname = replayed.relay_names.get(mig.new_relay_id)
            if rname:
                match_tokens.add(rname)

        did_reprobe = any(
            bool(targets & match_tokens)
            for p, targets in probed_by_period.items()
            if p >= mig.period
        )
        if did_reprobe:
            reprobe_done += 1

        if any(p >= mig.period for p in nb_updated_periods):
            nb_done += 1

    return {
        "d3_reprobe_opp": reprobe_opp,
        "d3_reprobe_done": reprobe_done,
        "d3_nb_revision_opp": nb_opp,
        "d3_nb_revision_done": nb_done,
    }
