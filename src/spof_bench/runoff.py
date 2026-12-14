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
        if rec.masked_count > 0 and (
            rec.remaining_audit_periods > 0 or rec.contract_id in contract_to_idx
        ):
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

    if (
        not pending_map
        and not audit_records
        and (not contracts or max_contract_rem <= 0)
    ):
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
        np.array([state.nodes[nid].hmm_state for nid in node_ids], dtype=np.int8)[
            None, :
        ],
        (n, m_nodes),
    ).copy(order="C")

    # Flat lookup tables (M * 3,) for node failure probs and HMM transition CDF columns 0 & 1
    node_fail_probs_flat = np.empty(m_nodes * 3, dtype=np.float64)
    cdf0_flat = np.empty(m_nodes * 3, dtype=np.float64)
    cdf1_flat = np.empty(m_nodes * 3, dtype=np.float64)
    for i, nid in enumerate(node_ids):
        nd = state.nodes[nid]
        base = i * 3
        node_fail_probs_flat[base : base + 3] = nd.fail_probs
        tm = nd.transition_matrix
        for s in range(3):
            p0 = tm[s][0]
            cdf0_flat[base + s] = p0
            cdf1_flat[base + s] = p0 + tm[s][1]

    vendor_eps = np.array(
        [state.vendors[vid].idiosyncratic_fail_prob for vid in vendor_ids],
        dtype=np.float64,
    )

    # Pre-compute contract-level 1D invariants and state arrays
    if c_count > 0:
        fees = np.array([c.monthly_fee for c in contracts], dtype=np.float64)
        v_costs = np.array([c.vendor_cost for c in contracts], dtype=np.float64)
        credit_rates = np.array(
            [c.sla_credit_rate for c in contracts], dtype=np.float64
        )
        healthy_cf = fees - v_costs
        breach_delta = (-credit_rates * fees - v_costs) - healthy_cf
        wind_down_costs = config.wind_down_cost_mult * v_costs
        rem_1d = np.array([c.remaining_periods for c in contracts], dtype=np.int16)
        alive = np.broadcast_to((rem_1d > 0)[None, :], (n, c_count)).copy(order="C")
        breach_cnt = np.broadcast_to(
            np.array([c.breach_count for c in contracts], dtype=np.int16)[None, :],
            (n, c_count),
        ).copy(order="C")
    else:
        fees = np.zeros(0, dtype=np.float64)
        v_costs = np.zeros(0, dtype=np.float64)
        credit_rates = np.zeros(0, dtype=np.float64)
        healthy_cf = np.zeros(0, dtype=np.float64)
        breach_delta = np.zeros(0, dtype=np.float64)
        wind_down_costs = np.zeros(0, dtype=np.float64)
        rem_1d = np.zeros(0, dtype=np.int16)
        alive = np.zeros((n, 0), dtype=bool)
        breach_cnt = np.zeros((n, 0), dtype=np.int16)
    fixed_overhead_runoff = config.fixed_overhead * config.runoff_overhead_fraction

    # Pre-compile contract path structures:
    # - 1-path and 2-path non-safe single-vendor/single-upstream contracts run fully vectorized.
    # - Contracts containing SAFE_BACKUP_VENDOR, 0 paths, >=3 paths, or multi-vendor/upstream paths
    #   evaluate in ascending contract & path order to preserve exact PRNG draw ordering.
    one_c_list: list[int] = []
    one_v_list: list[int] = []
    one_u_list: list[int] = []

    two_c_list: list[int] = []
    two_v0_list: list[int] = []
    two_u0_list: list[int] = []
    two_v1_list: list[int] = []
    two_u1_list: list[int] = []

    general_contracts: list[tuple[int, list[tuple[list[int], list[int], bool]]]] = []
    has_safe_path = False

    for j, c in enumerate(contracts):
        c_paths: list[tuple[list[int], list[int], bool]] = []
        contains_safe = False
        all_single = True
        for p_idx, v_path in enumerate(c.paths):
            if len(v_path) == 1 and v_path[0] == SAFE_BACKUP_VENDOR:
                c_paths.append(([], [], True))
                contains_safe = True
                has_safe_path = True
                all_single = False
            else:
                v_idxs = [vendor_to_idx[vid] for vid in v_path]
                u_idxs = [node_to_idx[uid] for uid in c.path_upstreams[p_idx]]
                if len(v_idxs) != 1 or len(u_idxs) != 1:
                    all_single = False
                c_paths.append((v_idxs, u_idxs, False))

        if not contains_safe and all_single and len(c_paths) == 1:
            one_c_list.append(j)
            one_v_list.append(c_paths[0][0][0])
            one_u_list.append(c_paths[0][1][0])
        elif not contains_safe and all_single and len(c_paths) == 2:
            two_c_list.append(j)
            two_v0_list.append(c_paths[0][0][0])
            two_u0_list.append(c_paths[0][1][0])
            two_v1_list.append(c_paths[1][0][0])
            two_u1_list.append(c_paths[1][1][0])
        else:
            general_contracts.append((j, c_paths))

    one_c = np.array(one_c_list, dtype=np.intp)
    one_v = np.array(one_v_list, dtype=np.intp)
    one_u = np.array(one_u_list, dtype=np.intp)

    two_c = np.array(two_c_list, dtype=np.intp)
    two_v0 = np.array(two_v0_list, dtype=np.intp)
    two_u0 = np.array(two_u0_list, dtype=np.intp)
    two_v1 = np.array(two_v1_list, dtype=np.intp)
    two_u1 = np.array(two_u1_list, dtype=np.intp)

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
                cash -= pb_churn * wind_down_costs[j]
                alive[:, j] &= ~pb_churn
        total_breaches += float(n_pb)
        extra_pb = max(0.0, float(n_pb - 1)) ** config.rep_nonlinear_power
        rep = np.clip(
            rep
            - (config.rep_linear_drop * n_pb + config.rep_nonlinear_coeff * extra_pb),
            0.0,
            1.0,
        )

    ruined = cash < 0.0
    if c_count > 0 and np.any(ruined):
        alive[ruined] = False

    if n_aud_rec > 0:
        audit_fees = np.array([r.monthly_fee for r in audit_records], dtype=np.float64)
        audit_clawbacks = config.audit_clawback_mult * audit_fees
        audit_cnts = np.array([r.masked_count for r in audit_records], dtype=np.int16)
        audit_p = 1.0 - (1.0 - config.audit_discovery_prob_per_mask) ** np.maximum(
            0, audit_cnts
        )
        audit_c_idx = [contract_to_idx.get(r.contract_id, -1) for r in audit_records]
        audit_rem_1d = np.array(
            [max(1, r.remaining_audit_periods) for r in audit_records],
            dtype=np.int16,
        )
        audit_alive = np.broadcast_to(~ruined[:, None], (n, n_aud_rec)).copy(order="C")
        u_audit = np.empty((n, n_aud_rec), dtype=np.float64, order="C")
        u_audit_flat = u_audit.ravel()
        audit_alive_flat = audit_alive.ravel()
    else:
        audit_clawbacks = np.zeros(0, dtype=np.float64)
        audit_p = np.zeros(0, dtype=np.float64)
        audit_c_idx = []
        audit_rem_1d = np.zeros(0, dtype=np.int16)
        audit_alive = np.zeros((n, 0), dtype=bool)
        u_audit = None
        u_audit_flat = None
        audit_alive_flat = None

    # Pre-allocate reusable per-period scratch buffers
    node_offsets = (np.arange(m_nodes, dtype=np.intp) * 3)[None, :]
    flat_hmm = np.empty((n, m_nodes), dtype=np.intp, order="C")
    u_nodes = np.empty((n, m_nodes), dtype=np.float64, order="C")
    u_vendors = np.empty((n, k_vendors), dtype=np.float64, order="C")
    u_churn = np.empty((n, c_count), dtype=np.float64, order="C")
    u_safe = np.empty(n, dtype=np.float64) if has_safe_path else None

    node_failed = np.empty((n, m_nodes), dtype=bool, order="C")
    vendor_failed = np.empty((n, k_vendors), dtype=bool, order="C")
    breach_mat = np.empty((n, c_count), dtype=bool, order="C")
    alive_f = np.empty((n, c_count), dtype=np.float64, order="C")

    active_sim = np.empty(n, dtype=bool)
    concurrent_breaches = np.empty(n, dtype=np.int32)
    step_cf = np.empty(n, dtype=np.float64)
    all_paths_failed = np.empty(n, dtype=bool) if general_contracts else None
    p_fail = np.empty(n, dtype=bool) if general_contracts else None

    alive_flat = alive.ravel()
    bc_flat = breach_cnt.ravel()
    u_churn_flat = u_churn.ravel()

    for step in range(max_rem):
        if c_count > 0:
            np.any(alive, axis=1, out=active_sim)
            has_active_contracts = bool(np.any(active_sim))
        else:
            has_active_contracts = False
        has_active_audits = bool(n_aud_rec > 0 and np.any(audit_alive))
        if not (has_active_contracts or has_active_audits):
            break

        if has_active_contracts:
            # L2 fix: sample failures FIRST using current HMM state, THEN advance HMM at period end
            # (matches engine.py exact timing!)
            np.add(node_offsets, hmm_states, out=flat_hmm)
            rng.random(out=u_nodes)
            np.less(u_nodes, node_fail_probs_flat[flat_hmm], out=node_failed)
            rng.random(out=u_vendors)
            np.less(u_vendors, vendor_eps[None, :], out=vendor_failed)

            # 3. Evaluate True-Min-Cut contract breaches
            if one_c.size:
                breach_mat[:, one_c] = alive[:, one_c] & (
                    vendor_failed[:, one_v] | node_failed[:, one_u]
                )

            if two_c.size:
                breach_mat[:, two_c] = (
                    alive[:, two_c]
                    & (vendor_failed[:, two_v0] | node_failed[:, two_u0])
                    & (vendor_failed[:, two_v1] | node_failed[:, two_u1])
                )

            if general_contracts:
                assert all_paths_failed is not None and p_fail is not None
                for j, c_paths in general_contracts:
                    c_alive = alive[:, j]
                    if not np.any(c_alive):
                        breach_mat[:, j] = False
                        continue
                    all_paths_failed.fill(True)
                    for v_idxs, u_idxs, is_safe in c_paths:
                        if is_safe:
                            assert u_safe is not None
                            rng.random(out=u_safe)
                            np.less(u_safe, SAFE_BACKUP_FAIL_PROB, out=p_fail)
                        else:
                            p_fail.fill(False)
                            for vi in v_idxs:
                                p_fail |= vendor_failed[:, vi]
                            for ui in u_idxs:
                                p_fail |= node_failed[:, ui]
                        all_paths_failed &= p_fail
                    np.logical_and(c_alive, all_paths_failed, out=breach_mat[:, j])

            np.sum(breach_mat, axis=1, out=concurrent_breaches)
            total_breaches += concurrent_breaches

            # 4. Cashflows: healthy contracts pay (fee - vendor_cost); breached refund fee + pay capped SLA credit
            np.copyto(alive_f, alive)
            np.matmul(alive_f, healthy_cf, out=step_cf)
            cash += step_cf

            # 5. Churn on breached contracts (draw full uniform buffer to preserve exact PRNG stream)
            rng.random(out=u_churn)
            flat_breach = np.flatnonzero(breach_mat)
            if flat_breach.size:
                b_rows, b_cols = np.divmod(flat_breach, c_count)
                cash += np.bincount(b_rows, weights=breach_delta[b_cols], minlength=n)

                bc_flat[flat_breach] += 1
                next_bc_vals = bc_flat[flat_breach]
                p_churn_b = np.where(
                    next_bc_vals >= 2,
                    1.0,
                    np.where(
                        concurrent_breaches[b_rows] >= 3,
                        config.churn_prob_major_outage,
                        config.churn_prob_isolated,
                    ),
                )
                churn_mask = u_churn_flat[flat_breach] < p_churn_b
                if np.any(churn_mask):
                    c_flat = flat_breach[churn_mask]
                    c_rows = b_rows[churn_mask]
                    c_cols = b_cols[churn_mask]
                    cash -= np.bincount(
                        c_rows, weights=wind_down_costs[c_cols], minlength=n
                    )
                    alive_flat[c_flat] = False

            # 6. Prorated fixed overhead during active Run-off
            cash[active_sim] -= fixed_overhead_runoff

            # 7. Nonlinear reputation update
            has_breach = concurrent_breaches > 0
            clean_sim = active_sim & (~has_breach)
            if np.any(has_breach):
                b_f = concurrent_breaches[has_breach].astype(np.float64)
                extra = np.maximum(0.0, b_f - 1.0) ** config.rep_nonlinear_power
                rep[has_breach] -= (
                    config.rep_linear_drop * b_f + config.rep_nonlinear_coeff * extra
                )
            if np.any(clean_sim):
                rep[clean_sim] += config.rep_clean_recovery * (1.0 - rep[clean_sim])
            np.clip(rep, 0.0, 1.0, out=rep)

        # 7b. Exogenous compliance audit on persistent masked_audit_ledger (survives early exit!)
        if has_active_audits:
            assert (
                u_audit is not None
                and u_audit_flat is not None
                and audit_alive_flat is not None
            )
            rng.random(out=u_audit)
            mask_flat = np.flatnonzero(audit_alive)
            if mask_flat.size:
                m_cols = mask_flat % n_aud_rec
                hit_mask = u_audit_flat[mask_flat] < audit_p[m_cols]
                if np.any(hit_mask):
                    hit_flat = mask_flat[hit_mask]
                    hit_rows, hit_cols = np.divmod(hit_flat, n_aud_rec)
                    n_aud = np.bincount(hit_rows, minlength=n)
                    cash -= np.bincount(
                        hit_rows, weights=audit_clawbacks[hit_cols], minlength=n
                    )
                    rep -= config.audit_rep_penalty * n_aud
                    np.clip(rep, 0.0, 1.0, out=rep)
                    audit_alive_flat[hit_flat] = False
                    if c_count > 0:
                        for a_idx, c_idx in enumerate(audit_c_idx):
                            if c_idx >= 0:
                                c_hits = hit_rows[hit_cols == a_idx]
                                if c_hits.size:
                                    alive[c_hits, c_idx] = False

        # 8. Insolvency check
        newly_ruined = (~ruined) & (cash < 0.0)
        if np.any(newly_ruined):
            ruined |= newly_ruined
            if c_count > 0:
                alive[newly_ruined] = False
            if n_aud_rec > 0:
                audit_alive[newly_ruined] = False

        # 9. Advance maturities, audit windows & HMM states for next period (exact match to engine.py!)
        next_step = step + 1
        if has_active_contracts:
            expiring = rem_1d == next_step
            if np.any(expiring):
                alive[:, expiring] = False

            if next_step < max_rem:
                rng.random(out=u_nodes)
                np.greater_equal(u_nodes, cdf0_flat[flat_hmm], out=node_failed)
                np.copyto(hmm_states, node_failed)
                np.greater_equal(u_nodes, cdf1_flat[flat_hmm], out=node_failed)
                hmm_states += node_failed

        if n_aud_rec > 0:
            for a_idx, c_idx in enumerate(audit_c_idx):
                if audit_rem_1d[a_idx] <= next_step:
                    if c_idx >= 0:
                        audit_alive[:, a_idx] &= alive[:, c_idx]
                    else:
                        audit_alive[:, a_idx] = False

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
