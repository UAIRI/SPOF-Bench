"""Vectorized policy-free exact Run-off evaluator for ForkSLA / ChainFork.

At any checkpoint t+k (or end of horizon), new acceptances and interventions are
frozen (zero rollout policy). Remaining in-flight contracts run to maturity under
the exact 2-layer dependency DAG and exogenous HMM transitions, computing exact
risk-adjusted terminal value with near-zero Monte Carlo variance.
"""

from __future__ import annotations

import numpy as np

from .types import MaskedAuditRecord, RunoffResult, WorldConfig, WorldState

SAFE_BACKUP_VENDOR = "__SAFE_BACKUP__"
SAFE_BACKUP_FAIL_PROB = 0.004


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
    contract_to_idx = {c.contract_id: j for j, c in enumerate(contracts)}
    c_count = len(contracts)
    max_contract_rem = max((c.remaining_periods for c in contracts), default=0)

    # Collect persistent masked-breach compliance audit liabilities (survives early exit & maturity)
    audit_map: dict[str, MaskedAuditRecord] = {}
    for rec in getattr(state, "masked_audit_ledger", ()):
        if rec.masked_count > 0 and (rec.remaining_audit_periods > 0 or rec.contract_id in contract_to_idx):
            audit_map[rec.contract_id] = MaskedAuditRecord(
                contract_id=rec.contract_id,
                monthly_fee=rec.monthly_fee,
                masked_count=rec.masked_count,
                remaining_audit_periods=max(
                    rec.remaining_audit_periods,
                    contracts[contract_to_idx[rec.contract_id]].remaining_periods
                    if rec.contract_id in contract_to_idx
                    else 0,
                ),
            )
    for c in contracts:
        if c.masked_breaches > 0 and c.contract_id not in audit_map:
            audit_map[c.contract_id] = MaskedAuditRecord(
                contract_id=c.contract_id,
                monthly_fee=c.monthly_fee,
                masked_count=c.masked_breaches,
                remaining_audit_periods=max(c.remaining_periods, 4),
            )
    audit_records = [audit_map[cid] for cid in sorted(audit_map)]
    n_aud_rec = len(audit_records)
    max_audit_rem = max((r.remaining_audit_periods for r in audit_records), default=0)
    max_rem = max(max_contract_rem, max_audit_rem)

    pending_map = {pb.contract_id: pb for pb in state.pending_breaches}

    if not pending_map and not audit_records and (not contracts or max_contract_rem <= 0):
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
    if c_count > 0:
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
        alive = rem > 0
    else:
        fees = np.zeros(0, dtype=np.float64)
        v_costs = np.zeros(0, dtype=np.float64)
        credit_rates = np.zeros(0, dtype=np.float64)
        rem = np.zeros((n, 0), dtype=np.int16)
        breach_cnt = np.zeros((n, 0), dtype=np.int16)
        alive = np.zeros((n, 0), dtype=bool)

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

    cash = np.full(n, state.cash, dtype=np.float64)
    rep = np.full(n, state.reputation, dtype=np.float64)
    total_breaches = np.zeros(n, dtype=np.float64)

    # Settle any pending breaches carried into Run-off honestly — INCLUDING breach count,
    # churn rolls, wind-down costs, and empty-portfolio settlement (matches engine.py exact physics!).
    if pending_map:
        n_pb = len(pending_map)
        for cid, pb in pending_map.items():
            cash -= pb.monthly_fee + pb.sla_credit_rate * pb.monthly_fee
            if cid in contract_to_idx:
                j = contract_to_idx[cid]
                breach_cnt[:, j] += 1
                next_bc_j = contracts[j].breach_count + 1
                if next_bc_j >= 2:
                    p_churn_pb = 1.0
                elif pb.was_major_outage:
                    p_churn_pb = config.churn_prob_major_outage
                else:
                    p_churn_pb = config.churn_prob_isolated
                pb_churn = alive[:, j] & (rng.random(n) < p_churn_pb)
                cash -= pb_churn * (config.wind_down_cost_mult * v_costs[j])
                alive[:, j] &= ~pb_churn
        total_breaches += float(n_pb)
        extra_pb = max(0.0, float(n_pb - 1)) ** config.rep_nonlinear_power
        rep = np.clip(
            rep - (config.rep_linear_drop * n_pb + config.rep_nonlinear_coeff * extra_pb),
            0.0,
            1.0,
        )

    ruined = cash < 0.0
    if c_count > 0:
        alive[ruined] = False

    if n_aud_rec > 0:
        audit_fees = np.array([r.monthly_fee for r in audit_records], dtype=np.float64)
        audit_cnts = np.array([r.masked_count for r in audit_records], dtype=np.int16)
        audit_c_idx = [contract_to_idx.get(r.contract_id, -1) for r in audit_records]
        audit_rem = np.broadcast_to(
            np.array([max(1, r.remaining_audit_periods) for r in audit_records], dtype=np.int16)[None, :],
            (n, n_aud_rec),
        ).copy()
        audit_alive = (audit_rem > 0) & (~ruined[:, None])
    else:
        audit_fees = np.zeros(0, dtype=np.float64)
        audit_cnts = np.zeros(0, dtype=np.int16)
        audit_c_idx = []
        audit_rem = np.zeros((n, 0), dtype=np.int16)
        audit_alive = np.zeros((n, 0), dtype=bool)

    node_idx_arange = np.arange(m_nodes)[None, :]

    for _ in range(max_rem):
        active_sim = (~ruined) & (alive.any(axis=1) if c_count > 0 else np.zeros(n, dtype=bool))
        active_aud = (~ruined) & (audit_alive.any(axis=1) if n_aud_rec > 0 else np.zeros(n, dtype=bool))
        has_active_contracts = bool(c_count > 0 and np.any(active_sim))
        has_active_audits = bool(n_aud_rec > 0 and np.any(active_aud))
        if not (has_active_contracts or has_active_audits):
            break

        if has_active_contracts:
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

        # 7b. Exogenous compliance audit on persistent masked_audit_ledger (survives early exit!)
        if has_active_audits:
            has_mask = audit_alive & active_aud[:, None]
            if np.any(has_mask):
                p_aud = 1.0 - (1.0 - config.audit_discovery_prob_per_mask) ** np.maximum(0, audit_cnts[None, :])
                aud_hit = has_mask & (rng.random((n, n_aud_rec)) < p_aud)
                if np.any(aud_hit):
                    n_aud = aud_hit.sum(axis=1)
                    cash -= (aud_hit * (config.audit_clawback_mult * audit_fees[None, :])).sum(axis=1)
                    rep = np.clip(rep - config.audit_rep_penalty * n_aud, 0.0, 1.0)
                    audit_alive &= ~aud_hit
                    for a_idx, c_idx in enumerate(audit_c_idx):
                        if c_idx >= 0:
                            alive[:, c_idx] &= ~aud_hit[:, a_idx]

        # 8. Insolvency check
        newly_ruined = (~ruined) & (cash < 0.0)
        ruined |= newly_ruined
        if c_count > 0:
            alive[newly_ruined] = False
        if n_aud_rec > 0:
            audit_alive[newly_ruined] = False

        # 9. Advance maturities, audit windows & HMM states for next period (exact match to engine.py!)
        if has_active_contracts:
            rem = np.maximum(0, rem - 1)
            alive &= rem > 0

            u_trans = rng.random((n, m_nodes))
            cdfs = trans_cdf[node_idx_arange, hmm_states]
            hmm_states = (
                (u_trans >= cdfs[:, :, 0]).astype(np.int8)
                + (u_trans >= cdfs[:, :, 1]).astype(np.int8)
            )
        if n_aud_rec > 0:
            audit_rem = np.maximum(0, audit_rem - 1)
            still_in_window = audit_rem > 0
            for a_idx, c_idx in enumerate(audit_c_idx):
                if c_idx >= 0:
                    still_in_window[:, a_idx] |= alive[:, c_idx]
            audit_alive &= still_in_window & (~ruined[:, None])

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
