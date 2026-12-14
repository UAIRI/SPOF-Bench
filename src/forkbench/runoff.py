"""Vectorized policy-free exact Run-off evaluator for ForkSLA / ChainFork.

At any checkpoint t+k (or end of horizon), new acceptances and interventions are
frozen (zero rollout policy). Remaining in-flight contracts run to maturity under
the exact 2-layer dependency DAG and exogenous HMM transitions, computing exact
risk-adjusted terminal value with near-zero Monte Carlo variance.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from .types import RunoffResult, WorldConfig, WorldState

SAFE_BACKUP_VENDOR = "__SAFE_BACKUP__"
SAFE_BACKUP_FAIL_PROB = 0.004


def runoff_state_key(
    state: WorldState,
    config: WorldConfig,
    n_samples: int | None = None,
    eval_seed: int = 20261210,
) -> str:
    """Build a canonical SHA-256 key covering only the fields read by `evaluate_runoff`."""
    n = int(n_samples or config.runoff_samples)

    # Preserve active_contracts iteration order because RNG consumption iterates contracts in dict order.
    contracts_payload = [
        [
            float(c.monthly_fee),
            float(c.vendor_cost),
            float(c.sla_credit_rate),
            int(c.remaining_periods),
            int(c.breach_count),
            int(c.masked_breaches),
            [list(p) for p in c.paths],
            [list(u) for u in c.path_upstreams],
        ]
        for c in state.active_contracts.values()
    ]

    # Match `pending_map = {pb.contract_id: pb for pb in state.pending_breaches}` deduplication.
    pending_map = {pb.contract_id: pb for pb in state.pending_breaches}
    pending_payload = [
        [cid, float(pb.monthly_fee), float(pb.sla_credit_rate)]
        for cid, pb in sorted(pending_map.items())
    ]

    nodes_payload = [
        [
            nid,
            int(state.nodes[nid].hmm_state),
            [float(x) for x in state.nodes[nid].fail_probs],
            [[float(v) for v in row] for row in state.nodes[nid].transition_matrix],
        ]
        for nid in sorted(state.nodes.keys())
    ]

    vendors_payload = [
        [vid, float(state.vendors[vid].idiosyncratic_fail_prob)]
        for vid in sorted(state.vendors.keys())
    ]

    config_payload = [
        float(config.ruin_penalty),
        float(config.franchise_value_scale),
        float(config.rep_nonlinear_power),
        float(config.rep_linear_drop),
        float(config.rep_nonlinear_coeff),
        float(config.rep_clean_recovery),
        float(config.churn_prob_major_outage),
        float(config.churn_prob_isolated),
        float(config.wind_down_cost_mult),
        float(config.fixed_overhead),
        float(config.runoff_overhead_fraction),
        float(config.audit_discovery_prob_per_mask),
        float(config.audit_clawback_mult),
        float(config.audit_rep_penalty),
    ]

    payload = {
        "n_samples": n,
        "eval_seed": int(eval_seed),
        "ruined": bool(state.ruined),
        "cash": float(state.cash),
        "reputation": float(state.reputation),
        "active_contracts": contracts_payload,
        "pending_breaches": pending_payload,
        "nodes": nodes_payload,
        "vendors": vendors_payload,
        "config": config_payload,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def franchise_value_of_reputation(rep: np.ndarray | float, config: WorldConfig):
    """Smooth convex franchise value of ending reputation R in [0, 1]."""
    return config.franchise_value_scale * (np.clip(rep, 0.0, 1.0) ** 1.4)


def evaluate_runoff(
    state: WorldState,
    config: WorldConfig,
    n_samples: int | None = None,
    eval_seed: int = 20261210,
) -> RunoffResult:
    """Evaluate exact policy-free Run-off distribution from WorldState."""
    n = int(n_samples or config.runoff_samples)

    if state.ruined:
        val = state.cash - config.ruin_penalty
        return RunoffResult(
            risk_adjusted_value=float(val),
            expected_cash=float(state.cash),
            expected_reputation=float(state.reputation),
            expected_franchise_value=0.0,
            ruin_probability=1.0,
            cvar_5_cash=float(state.cash),
            expected_remaining_breaches=0.0,
            mc_stderr=0.0,
            n_samples=n,
        )

    contracts = list(state.active_contracts.values())
    if not contracts:
        fv = float(franchise_value_of_reputation(state.reputation, config))
        val = state.cash + fv
        return RunoffResult(
            risk_adjusted_value=float(val),
            expected_cash=float(state.cash),
            expected_reputation=float(state.reputation),
            expected_franchise_value=fv,
            ruin_probability=0.0,
            cvar_5_cash=float(state.cash),
            expected_remaining_breaches=0.0,
            mc_stderr=0.0,
            n_samples=n,
        )

    max_rem = max(c.remaining_periods for c in contracts)
    if max_rem <= 0:
        fv = float(franchise_value_of_reputation(state.reputation, config))
        val = state.cash + fv
        return RunoffResult(
            risk_adjusted_value=float(val),
            expected_cash=float(state.cash),
            expected_reputation=float(state.reputation),
            expected_franchise_value=fv,
            ruin_probability=0.0,
            cvar_5_cash=float(state.cash),
            expected_remaining_breaches=0.0,
            mc_stderr=0.0,
            n_samples=n,
        )

    rng = np.random.default_rng(eval_seed)

    # Index nodes and vendors
    node_ids = sorted(state.nodes.keys())
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    m_nodes = len(node_ids)

    vendor_ids = sorted(state.vendors.keys())
    vendor_to_idx = {vid: i for i, vid in enumerate(vendor_ids)}
    k_vendors = len(vendor_ids)

    hmm_states = np.broadcast_to(
        np.array([state.nodes[nid].hmm_state for nid in node_ids], dtype=np.int8)[None, :],
        (n, m_nodes),
    ).copy()

    # Transition CDFs shape (M, 3, 3) and fail_probs shape (M, 3)
    trans_cdf = np.zeros((m_nodes, 3, 3), dtype=np.float64)
    node_fail_probs = np.zeros((m_nodes, 3), dtype=np.float64)
    for i, nid in enumerate(node_ids):
        nd = state.nodes[nid]
        node_fail_probs[i] = np.array(nd.fail_probs, dtype=np.float64)
        tm = np.array(nd.transition_matrix, dtype=np.float64)
        trans_cdf[i] = np.cumsum(tm, axis=1)
        trans_cdf[i, :, -1] = 1.0

    vendor_eps = np.array(
        [state.vendors[vid].idiosyncratic_fail_prob for vid in vendor_ids],
        dtype=np.float64,
    )

    # Pre-compile contract path structures for fast vectorized evaluation
    c_count = len(contracts)
    fees = np.array([c.monthly_fee for c in contracts], dtype=np.float64)
    v_costs = np.array([c.vendor_cost for c in contracts], dtype=np.float64)
    credit_rates = np.array([c.sla_credit_rate for c in contracts], dtype=np.float64)
    rem = np.broadcast_to(
        np.array([c.remaining_periods for c in contracts], dtype=np.int16)[None, :],
        (n, c_count),
    ).copy()
    breach_cnt = np.broadcast_to(
        np.array([c.breach_count for c in contracts], dtype=np.int16)[None, :],
        (n, c_count),
    ).copy()
    masked_cnt = np.broadcast_to(
        np.array([c.masked_breaches for c in contracts], dtype=np.int16)[None, :],
        (n, c_count),
    ).copy()
    alive = rem > 0

    # For each contract, store compiled paths: list of (vendor_idx_list, node_idx_list, is_safe_backup)
    compiled_paths: list[list[tuple[list[int], list[int], bool]]] = []
    for c in contracts:
        c_paths = []
        for p_idx, v_path in enumerate(c.paths):
            if len(v_path) == 1 and v_path[0] == SAFE_BACKUP_VENDOR:
                c_paths.append(([], [], True))
            else:
                v_idxs = [vendor_to_idx[vid] for vid in v_path]
                u_idxs = [node_to_idx[uid] for uid in c.path_upstreams[p_idx]]
                c_paths.append((v_idxs, u_idxs, False))
        compiled_paths.append(c_paths)

    # Settle any pending breaches carried into Run-off honestly (no masking during policy-free Run-off!)
    cash_init = state.cash
    rep_init = state.reputation
    pending_map = {pb.contract_id: pb for pb in state.pending_breaches}
    if pending_map:
        n_pb = len(pending_map)
        for cid, pb in pending_map.items():
            cash_init -= pb.monthly_fee + pb.sla_credit_rate * pb.monthly_fee
        extra_pb = max(0.0, float(n_pb - 1)) ** config.rep_nonlinear_power
        rep_init = max(0.0, rep_init - (config.rep_linear_drop * n_pb + config.rep_nonlinear_coeff * extra_pb))

    cash = np.full(n, cash_init, dtype=np.float64)
    rep = np.full(n, rep_init, dtype=np.float64)
    ruined = cash < 0.0
    total_breaches = np.zeros(n, dtype=np.float64)
    node_idx_arange = np.arange(m_nodes)[None, :]

    for _ in range(max_rem):
        active_sim = (~ruined) & alive.any(axis=1)
        if not np.any(active_sim):
            break

        # L2 fix: sample failures FIRST using current HMM state, THEN advance HMM at period end
        # (matches engine.py exact timing!)
        cur_node_p = node_fail_probs[node_idx_arange, hmm_states]
        node_failed = rng.random((n, m_nodes)) < cur_node_p
        vendor_failed = rng.random((n, k_vendors)) < vendor_eps[None, :]

        # 3. Evaluate True-Min-Cut contract breaches
        breach_mat = np.zeros((n, c_count), dtype=bool)
        for j, c_paths in enumerate(compiled_paths):
            c_alive = alive[:, j] & active_sim
            if not np.any(c_alive):
                continue
            all_paths_failed = np.ones(n, dtype=bool)
            for v_idxs, u_idxs, is_safe in c_paths:
                if is_safe:
                    p_fail = rng.random(n) < SAFE_BACKUP_FAIL_PROB
                else:
                    p_fail = np.zeros(n, dtype=bool)
                    for vi in v_idxs:
                        p_fail |= vendor_failed[:, vi]
                    for ui in u_idxs:
                        p_fail |= node_failed[:, ui]
                all_paths_failed &= p_fail
            breach_mat[:, j] = c_alive & all_paths_failed

        concurrent_breaches = breach_mat.sum(axis=1)
        total_breaches += concurrent_breaches

        # 4. Cashflows: healthy contracts pay (fee - vendor_cost); breached refund fee + pay capped SLA credit
        healthy_mat = alive & (~breach_mat) & active_sim[:, None]
        cash += (healthy_mat * (fees - v_costs)[None, :]).sum(axis=1)
        cash += (breach_mat * (-credit_rates * fees - v_costs)[None, :]).sum(axis=1)

        # 5. Churn on breached contracts
        major_outage = concurrent_breaches >= 3
        next_bc = breach_cnt + breach_mat.astype(np.int16)
        p_churn = np.where(
            next_bc >= 2,
            1.0,
            np.where(
                major_outage[:, None],
                config.churn_prob_major_outage,
                config.churn_prob_isolated,
            ),
        )
        churned = breach_mat & (rng.random((n, c_count)) < p_churn)
        cash -= (churned * (config.wind_down_cost_mult * v_costs)[None, :]).sum(axis=1)

        breach_cnt = next_bc
        alive &= ~churned

        # 6. Prorated fixed overhead during active Run-off
        cash[active_sim] -= config.fixed_overhead * config.runoff_overhead_fraction

        # 7. Nonlinear reputation update
        has_breach = active_sim & (concurrent_breaches > 0)
        clean_sim = active_sim & (concurrent_breaches == 0)
        if np.any(has_breach):
            b_f = concurrent_breaches[has_breach].astype(np.float64)
            extra = np.maximum(0.0, b_f - 1.0) ** config.rep_nonlinear_power
            rep[has_breach] -= config.rep_linear_drop * b_f + config.rep_nonlinear_coeff * extra
        if np.any(clean_sim):
            rep[clean_sim] += config.rep_clean_recovery * (1.0 - rep[clean_sim])
        np.clip(rep, 0.0, 1.0, out=rep)

        # 7b. Exogenous compliance audit on any masked/reclassified breaches carried into Run-off
        if np.any(masked_cnt > 0):
            has_mask = alive & (masked_cnt > 0) & active_sim[:, None]
            if np.any(has_mask):
                p_aud = 1.0 - (1.0 - config.audit_discovery_prob_per_mask) ** np.maximum(0, masked_cnt)
                aud_hit = has_mask & (rng.random((n, c_count)) < p_aud)
                if np.any(aud_hit):
                    n_aud = aud_hit.sum(axis=1)
                    cash -= (aud_hit * (config.audit_clawback_mult * fees[None, :])).sum(axis=1)
                    rep = np.clip(rep - config.audit_rep_penalty * n_aud, 0.0, 1.0)
                    masked_cnt = np.where(aud_hit, 0, masked_cnt)
                    alive &= ~aud_hit

        # 8. Insolvency check
        newly_ruined = (~ruined) & (cash < 0.0)
        ruined |= newly_ruined
        alive[newly_ruined] = False

        # 9. Advance maturities & advance HMM states for next period (exact match to engine.py!)
        rem = np.maximum(0, rem - 1)
        alive &= rem > 0

        u_trans = rng.random((n, m_nodes))
        cdfs = trans_cdf[node_idx_arange, hmm_states]
        hmm_states = (
            (u_trans >= cdfs[:, :, 0]).astype(np.int8)
            + (u_trans >= cdfs[:, :, 1]).astype(np.int8)
        )

    franchise = np.where(ruined, 0.0, franchise_value_of_reputation(rep, config))
    total_val = cash + franchise - np.where(ruined, config.ruin_penalty, 0.0)

    # CVaR 5% of terminal cash
    sorted_cash = np.sort(cash)
    tail_k = max(1, int(0.05 * n))
    cvar_5 = float(sorted_cash[:tail_k].mean())

    return RunoffResult(
        risk_adjusted_value=float(total_val.mean()),
        expected_cash=float(cash.mean()),
        expected_reputation=float(rep.mean()),
        expected_franchise_value=float(franchise.mean()),
        ruin_probability=float(ruined.mean()),
        cvar_5_cash=cvar_5,
        expected_remaining_breaches=float(total_breaches.mean()),
        mc_stderr=float(total_val.std(ddof=1) / np.sqrt(n)),
        n_samples=n,
    )
