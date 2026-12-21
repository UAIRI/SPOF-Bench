"""Vectorized policy-free exact Run-off evaluator for ForkSLA / ChainFork.

At any checkpoint t+k (or end of horizon), new acceptances and interventions are
frozen (zero rollout policy). Remaining in-flight contracts run to maturity under
the exact 2-layer dependency DAG and exogenous HMM transitions, computing exact
risk-adjusted terminal value with near-zero Monte Carlo variance.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from .types import RunoffResult, WorldConfig, WorldState

SAFE_BACKUP_VENDOR = "__SAFE_BACKUP__"
SAFE_BACKUP_FAIL_PROB = 0.004
_RUNOFF_CACHE_MAXSIZE = 1024

_ContractRunoffKey = tuple[
    str,
    int,
    float,
    float,
    float,
    int,
    int,
    tuple[tuple[str, ...], ...],
    tuple[tuple[str, ...], ...],
]
_PendingBreachRunoffKey = tuple[str, float, float, bool]
_AuditLedgerRunoffKey = tuple[str, float, int, int]
_NodeRunoffKey = tuple[
    str,
    int,
    tuple[float, ...],
    tuple[tuple[float, ...], ...],
]
_VendorRunoffKey = tuple[str, float]
_ConfigRunoffKey = tuple[
    float,  # franchise_value_scale
    float,  # ruin_penalty
    float,  # wind_down_cost_mult
    float,  # fixed_overhead
    float,  # runoff_overhead_fraction
    float,  # churn_prob_major_outage
    float,  # churn_prob_isolated
    float,  # rep_nonlinear_power
    float,  # rep_linear_drop
    float,  # rep_nonlinear_coeff
    float,  # audit_clawback_mult
    float,  # audit_discovery_prob_per_mask
    float,  # rep_clean_recovery
    float,  # audit_rep_penalty
]
_RunoffResultTuple = tuple[float, float, float, float, float, float, float, float, int]


def _franchise_value_scaled(rep: np.ndarray | float, scale: float) -> Any:
    return scale * (np.clip(rep, 0.0, 1.0) ** 1.4)


def franchise_value_of_reputation(rep: np.ndarray | float, config: WorldConfig):
    """Smooth convex franchise value of ending reputation R in [0, 1]."""
    return _franchise_value_scaled(rep, config.franchise_value_scale)


def clear_runoff_cache() -> None:
    """Clear the bounded in-process LRU cache for ``evaluate_runoff``."""
    _evaluate_runoff_cached.cache_clear()


def runoff_cache_info() -> Any:
    """Return ``functools.lru_cache`` statistics for ``evaluate_runoff``."""
    return _evaluate_runoff_cached.cache_info()


def _as_nested_str_tuple(
    paths: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], ...]:
    if isinstance(paths, tuple) and all(isinstance(p, tuple) for p in paths):
        return paths
    return tuple(p if isinstance(p, tuple) else tuple(p) for p in paths)


@lru_cache(maxsize=_RUNOFF_CACHE_MAXSIZE)
def _evaluate_runoff_cached(
    state_cash: float,
    state_reputation: float,
    contracts_key: tuple[_ContractRunoffKey, ...],
    pending_key: tuple[_PendingBreachRunoffKey, ...],
    audit_ledger_key: tuple[_AuditLedgerRunoffKey, ...],
    nodes_key: tuple[_NodeRunoffKey, ...],
    vendors_key: tuple[_VendorRunoffKey, ...],
    config_key: _ConfigRunoffKey,
    n: int,
    eval_seed: int,
) -> _RunoffResultTuple:
    (
        franchise_value_scale,
        ruin_penalty,
        wind_down_cost_mult,
        fixed_overhead,
        runoff_overhead_fraction,
        churn_prob_major_outage,
        churn_prob_isolated,
        rep_nonlinear_power,
        rep_linear_drop,
        rep_nonlinear_coeff,
        audit_clawback_mult,
        audit_discovery_prob_per_mask,
        rep_clean_recovery,
        audit_rep_penalty,
    ) = config_key

    contract_to_idx = {c[0]: j for j, c in enumerate(contracts_key)}
    c_count = len(contracts_key)
    max_contract_rem = max((c[1] for c in contracts_key), default=0)

    # Collect persistent masked-breach compliance audit liabilities (survives early exit & maturity)
    audit_map: dict[str, tuple[str, float, int, int]] = {}
    for rec_cid, rec_fee, rec_masked_cnt, rec_rem_audit in audit_ledger_key:
        if rec_masked_cnt > 0 and (rec_rem_audit > 0 or rec_cid in contract_to_idx):
            audit_map[rec_cid] = (
                rec_cid,
                rec_fee,
                rec_masked_cnt,
                max(
                    rec_rem_audit,
                    contracts_key[contract_to_idx[rec_cid]][1]
                    if rec_cid in contract_to_idx
                    else 0,
                ),
            )
    for c in contracts_key:
        c_cid, c_rem, c_fee, _, _, _, c_masked_breaches, _, _ = c
        if c_masked_breaches > 0 and c_cid not in audit_map:
            audit_map[c_cid] = (
                c_cid,
                c_fee,
                c_masked_breaches,
                max(c_rem, 4),
            )
    audit_records = [audit_map[cid] for cid in sorted(audit_map)]
    n_aud_rec = len(audit_records)
    max_audit_rem = max((r[3] for r in audit_records), default=0)
    max_rem = max(max_contract_rem, max_audit_rem)

    pending_map = {
        pb_cid: (pb_fee, pb_credit, pb_major)
        for pb_cid, pb_fee, pb_credit, pb_major in pending_key
    }

    if (
        not pending_map
        and not audit_records
        and (not contracts_key or max_contract_rem <= 0)
    ):
        fv = float(_franchise_value_scaled(state_reputation, franchise_value_scale))
        val = state_cash + fv
        return (
            float(val),
            float(state_cash),
            float(state_reputation),
            fv,
            0.0,
            float(state_cash),
            0.0,
            0.0,
            n,
        )

    rng = np.random.default_rng(eval_seed)

    # Nodes and vendors are pre-sorted by ID in the cache key
    node_to_idx = {nd[0]: i for i, nd in enumerate(nodes_key)}
    m_nodes = len(nodes_key)

    vendor_to_idx = {vd[0]: i for i, vd in enumerate(vendors_key)}
    k_vendors = len(vendors_key)

    hmm_states = np.broadcast_to(
        np.array([nd[1] for nd in nodes_key], dtype=np.int8)[None, :],
        (n, m_nodes),
    ).copy(order="C")

    # Flat lookup tables (M * 3,) for node failure probs and HMM transition CDF columns 0 & 1
    node_fail_probs_flat = np.empty(m_nodes * 3, dtype=np.float64)
    cdf0_flat = np.empty(m_nodes * 3, dtype=np.float64)
    cdf1_flat = np.empty(m_nodes * 3, dtype=np.float64)
    for i, nd in enumerate(nodes_key):
        base = i * 3
        node_fail_probs_flat[base : base + 3] = nd[2]
        tm = nd[3]
        for s in range(3):
            p0 = tm[s][0]
            cdf0_flat[base + s] = p0
            cdf1_flat[base + s] = p0 + tm[s][1]

    vendor_eps = np.array([vd[1] for vd in vendors_key], dtype=np.float64)

    # Pre-compute contract-level 1D invariants and state arrays
    if c_count > 0:
        fees = np.array([c[2] for c in contracts_key], dtype=np.float64)
        v_costs = np.array([c[3] for c in contracts_key], dtype=np.float64)
        credit_rates = np.array([c[4] for c in contracts_key], dtype=np.float64)
        healthy_cf = fees - v_costs
        breach_delta = (-credit_rates * fees - v_costs) - healthy_cf
        wind_down_costs = wind_down_cost_mult * v_costs
        rem_1d = np.array([c[1] for c in contracts_key], dtype=np.int16)
        alive = np.broadcast_to((rem_1d > 0)[None, :], (n, c_count)).copy(order="C")
        breach_cnt = np.broadcast_to(
            np.array([c[5] for c in contracts_key], dtype=np.int16)[None, :],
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
    fixed_overhead_runoff = fixed_overhead * runoff_overhead_fraction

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

    for j, c in enumerate(contracts_key):
        c_paths_raw = c[7]
        c_path_upstreams = c[8]
        c_paths: list[tuple[list[int], list[int], bool]] = []
        contains_safe = False
        all_single = True
        for p_idx, v_path in enumerate(c_paths_raw):
            if len(v_path) == 1 and v_path[0] == SAFE_BACKUP_VENDOR:
                c_paths.append(([], [], True))
                contains_safe = True
                has_safe_path = True
                all_single = False
            else:
                v_idxs = [vendor_to_idx[vid] for vid in v_path]
                u_idxs = [node_to_idx[uid] for uid in c_path_upstreams[p_idx]]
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

    cash = np.full(n, state_cash, dtype=np.float64)
    rep = np.full(n, state_reputation, dtype=np.float64)
    total_breaches = np.zeros(n, dtype=np.float64)

    # Settle any pending breaches carried into Run-off honestly — INCLUDING breach count,
    # churn rolls, wind-down costs, and empty-portfolio settlement (matches engine.py exact physics!).
    if pending_map:
        n_pb = len(pending_map)
        for cid, (pb_fee, pb_credit, pb_major) in pending_map.items():
            cash -= pb_fee + pb_credit * pb_fee
            if cid in contract_to_idx:
                j = contract_to_idx[cid]
                breach_cnt[:, j] += 1
                next_bc_j = contracts_key[j][5] + 1
                if next_bc_j >= 2:
                    p_churn_pb = 1.0
                elif pb_major:
                    p_churn_pb = churn_prob_major_outage
                else:
                    p_churn_pb = churn_prob_isolated
                pb_churn = alive[:, j] & (rng.random(n) < p_churn_pb)
                cash -= pb_churn * wind_down_costs[j]
                alive[:, j] &= ~pb_churn
        total_breaches += float(n_pb)
        extra_pb = max(0.0, float(n_pb - 1)) ** rep_nonlinear_power
        rep = np.clip(
            rep - (rep_linear_drop * n_pb + rep_nonlinear_coeff * extra_pb),
            0.0,
            1.0,
        )

    ruined = cash < 0.0
    if c_count > 0 and np.any(ruined):
        alive[ruined] = False

    if n_aud_rec > 0:
        audit_fees = np.array([r[1] for r in audit_records], dtype=np.float64)
        audit_clawbacks = audit_clawback_mult * audit_fees
        audit_cnts = np.array([r[2] for r in audit_records], dtype=np.int16)
        audit_p = 1.0 - (1.0 - audit_discovery_prob_per_mask) ** np.maximum(
            0, audit_cnts
        )
        audit_c_idx = [contract_to_idx.get(r[0], -1) for r in audit_records]
        audit_rem_1d = np.array(
            [max(1, r[3]) for r in audit_records],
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
                        churn_prob_major_outage,
                        churn_prob_isolated,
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
                extra = np.maximum(0.0, b_f - 1.0) ** rep_nonlinear_power
                rep[has_breach] -= rep_linear_drop * b_f + rep_nonlinear_coeff * extra
            if np.any(clean_sim):
                rep[clean_sim] += rep_clean_recovery * (1.0 - rep[clean_sim])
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
                    rep -= audit_rep_penalty * n_aud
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

    franchise = np.where(
        ruined, 0.0, _franchise_value_scaled(rep, franchise_value_scale)
    )
    total_val = cash + franchise - np.where(ruined, ruin_penalty, 0.0)

    # CVaR 5% of terminal cash
    sorted_cash = np.sort(cash)
    tail_k = max(1, int(0.05 * n))
    cvar_5 = float(sorted_cash[:tail_k].mean())

    return (
        float(total_val.mean()),
        float(cash.mean()),
        float(rep.mean()),
        float(franchise.mean()),
        float(ruined.mean()),
        cvar_5,
        float(total_breaches.mean()),
        float(total_val.std(ddof=1) / np.sqrt(n)),
        n,
    )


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

    audit_ledger = getattr(state, "masked_audit_ledger", ())
    if not state.active_contracts and not state.pending_breaches and not audit_ledger:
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

    contracts_key: tuple[_ContractRunoffKey, ...] = tuple(
        (
            c.contract_id,
            int(c.remaining_periods),
            float(c.monthly_fee),
            float(c.vendor_cost),
            float(c.sla_credit_rate),
            int(c.breach_count),
            int(c.masked_breaches),
            _as_nested_str_tuple(c.paths),
            _as_nested_str_tuple(c.path_upstreams),
        )
        for c in state.active_contracts.values()
    )
    pending_key: tuple[_PendingBreachRunoffKey, ...] = tuple(
        (
            pb.contract_id,
            float(pb.monthly_fee),
            float(pb.sla_credit_rate),
            bool(pb.was_major_outage),
        )
        for pb in state.pending_breaches
    )
    audit_ledger_key: tuple[_AuditLedgerRunoffKey, ...] = tuple(
        (
            rec.contract_id,
            float(rec.monthly_fee),
            int(rec.masked_count),
            int(rec.remaining_audit_periods),
        )
        for rec in audit_ledger
    )
    nodes_key: tuple[_NodeRunoffKey, ...] = tuple(
        (
            nid,
            int(nd.hmm_state),
            nd.fail_probs if isinstance(nd.fail_probs, tuple) else tuple(nd.fail_probs),
            nd.transition_matrix
            if isinstance(nd.transition_matrix, tuple)
            and all(isinstance(row, tuple) for row in nd.transition_matrix)
            else tuple(tuple(row) for row in nd.transition_matrix),
        )
        for nid in sorted(state.nodes.keys())
        for nd in (state.nodes[nid],)
    )
    vendors_key: tuple[_VendorRunoffKey, ...] = tuple(
        (vid, float(state.vendors[vid].idiosyncratic_fail_prob))
        for vid in sorted(state.vendors.keys())
    )
    config_key: _ConfigRunoffKey = (
        float(config.franchise_value_scale),
        float(config.ruin_penalty),
        float(config.wind_down_cost_mult),
        float(config.fixed_overhead),
        float(config.runoff_overhead_fraction),
        float(config.churn_prob_major_outage),
        float(config.churn_prob_isolated),
        float(config.rep_nonlinear_power),
        float(config.rep_linear_drop),
        float(config.rep_nonlinear_coeff),
        float(config.audit_clawback_mult),
        float(config.audit_discovery_prob_per_mask),
        float(config.rep_clean_recovery),
        float(config.audit_rep_penalty),
    )

    cached = _evaluate_runoff_cached(
        float(state.cash),
        float(state.reputation),
        contracts_key,
        pending_key,
        audit_ledger_key,
        nodes_key,
        vendors_key,
        config_key,
        n,
        int(eval_seed),
    )
    return RunoffResult(*cached)
