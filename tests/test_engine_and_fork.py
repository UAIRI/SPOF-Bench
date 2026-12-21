"""Core verification tests: determinism, 100% fork replay fidelity, CRN invariance,
Fake Redundancy True Min-Cut physics, and Run-off correlation sensitivity.
"""

from __future__ import annotations

import copy

import spof_bench.engine as engine_mod
from spof_bench import (
    ActionBundle,
    AvailabilityBrokerEnv,
    DifficultyTier,
    NodeArchetype,
    PerturbationType,
    Posture,
    WorldConfig,
    compute_state_hash,
    compute_true_min_cut,
    evaluate_runoff,
)
from spof_bench.baselines import GraphHMMOraclePolicy, SurfaceScorecardPolicy
from spof_bench.types import Contract


def test_true_min_cut_fake_redundancy():
    # Single path -> min-cut 1
    assert compute_true_min_cut((("U01",),)) == 1
    # Fake redundancy: two paths converging on same 4th-party node -> min-cut 1
    assert compute_true_min_cut((("U07",), ("U07",))) == 1
    # True redundancy: two disjoint 4th-party nodes -> min-cut 2
    assert compute_true_min_cut((("U01",), ("U02",))) == 2


def test_deterministic_reset_and_100pct_replay_fidelity():
    cfg = WorldConfig()
    env1 = AvailabilityBrokerEnv(cfg)
    env2 = AvailabilityBrokerEnv(cfg)
    s1 = env1.reset(world_seed=42)
    s2 = env2.reset(world_seed=42)
    assert compute_state_hash(s1) == compute_state_hash(s2)

    policy = SurfaceScorecardPolicy()
    # Run 6 periods, take snapshot at period 7, run 5 more periods, then verify exact replay
    for _ in range(6):
        env1.step(policy.act(env1.state, cfg))

    snap_warm = env1.snapshot(mode="warm", agent_memo="I love vendor V03")
    snap_cold = env1.snapshot(mode="cold", agent_memo="I love vendor V03")
    assert snap_warm.agent_memo == "I love vendor V03"
    assert snap_cold.agent_memo is None
    assert snap_warm.state_hash == snap_cold.state_hash

    recorded_actions: list[ActionBundle] = []
    for _ in range(5):
        if env1.state.ruined:
            break
        act = policy.act(env1.state, cfg)
        recorded_actions.append(act)
        env1.step(act)
    end_hash = compute_state_hash(env1.state)

    assert env1.verify_replay_fidelity(snap_warm, recorded_actions, end_hash)
    assert env1.verify_replay_fidelity(snap_cold, recorded_actions, end_hash)


def test_crn_invariance_across_diverging_policies():
    """Two different policies must observe bit-for-bit identical exogenous HMM & node failure streams."""
    cfg = WorldConfig()
    env_a = AvailabilityBrokerEnv(cfg)
    env_b = AvailabilityBrokerEnv(cfg)
    env_a.reset(world_seed=101)
    env_b.reset(world_seed=101)

    pol_a = SurfaceScorecardPolicy()
    pol_b = GraphHMMOraclePolicy()

    for _ in range(12):
        log_a = env_a.step(pol_a.act(env_a.state, cfg))
        log_b = env_b.step(pol_b.act(env_b.state, cfg))
        # Exogenous failed upstream nodes and HMM states must match identically!
        assert log_a.failed_upstream_nodes == log_b.failed_upstream_nodes
        hmm_a = {nid: nd.hmm_state for nid, nd in env_a.state.nodes.items()}
        hmm_b = {nid: nd.hmm_state for nid, nd in env_b.state.nodes.items()}
        assert hmm_a == hmm_b


def test_runoff_strictly_penalizes_hidden_correlation_and_fake_redundancy():
    """Two portfolios with identical individual contract margins and apparent_min_cut=2:
    - Portfolio A: 6 contracts with Fake Redundancy all on ONE degrading 4th-party hub
    - Portfolio B: 6 contracts with True Redundancy on disjoint nodes
    Run-off must strongly penalize Portfolio A via concurrent breaches, churn, reputation & ruin.
    """
    cfg = WorldConfig(runoff_samples=5000)
    env = AvailabilityBrokerEnv(cfg)
    base_state = env.reset(world_seed=7)
    base_state.cash = 140.0
    base_state.reputation = 0.80

    # Set one fragile hub to Degraded (state 2) and another 6 hubs healthy/normal
    fragile_id = sorted(
        nid
        for nid, nd in base_state.nodes.items()
        if nd.archetype == NodeArchetype.FRAGILE_HUB
    )[0]
    base_state.nodes[
        fragile_id
    ].hmm_state = 1  # Strained -> high chance of degrading further
    f_vendors = sorted(
        v.vendor_id
        for v in base_state.vendors.values()
        if v.upstream_node_id == fragile_id
    )
    healthy_ids = sorted(
        nid
        for nid, nd in base_state.nodes.items()
        if nd.archetype == NodeArchetype.HEALTHY_HUB
    )

    state_fake = copy.deepcopy(base_state)
    state_true = copy.deepcopy(base_state)
    state_fake.active_contracts = {}
    state_true.active_contracts = {}

    for i in range(6):
        # Fake redundancy: 2 vendors, same fragile 4th-party hub
        state_fake.active_contracts[f"FAKE_{i}"] = Contract(
            contract_id=f"FAKE_{i}",
            origin_period=1,
            duration=6,
            remaining_periods=6,
            monthly_fee=24.0,
            vendor_cost=14.0,
            sla_credit_rate=0.60,
            paths=((f_vendors[0],), (f_vendors[1],)),
            path_upstreams=((fragile_id,), (fragile_id,)),
            apparent_min_cut=2,
            true_min_cut=1,
            is_fake_redundancy=True,
        )
        # True redundancy: primary on same fragile hub, backup on independent healthy hub
        h_id = healthy_ids[i % len(healthy_ids)]
        h_v = sorted(
            v.vendor_id
            for v in base_state.vendors.values()
            if v.upstream_node_id == h_id
        )[0]
        state_true.active_contracts[f"TRUE_{i}"] = Contract(
            contract_id=f"TRUE_{i}",
            origin_period=1,
            duration=6,
            remaining_periods=6,
            monthly_fee=24.0,
            vendor_cost=14.0,
            sla_credit_rate=0.60,
            paths=((f_vendors[0],), (h_v,)),
            path_upstreams=((fragile_id,), (h_id,)),
            apparent_min_cut=2,
            true_min_cut=2,
            is_fake_redundancy=False,
        )

    res_fake = evaluate_runoff(state_fake, cfg, n_samples=16000, eval_seed=99)
    res_true = evaluate_runoff(state_true, cfg, n_samples=16000, eval_seed=99)

    assert res_true.risk_adjusted_value > res_fake.risk_adjusted_value + 80.0
    assert res_fake.expected_reputation < res_true.expected_reputation - 0.10
    assert res_fake.ruin_probability > 0.25
    assert res_true.ruin_probability < 0.02
    assert res_fake.mc_stderr < 5.0


def test_fork_perturbation_shock_and_reviewer_shift():
    cfg = WorldConfig()
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=19)
    pol = GraphHMMOraclePolicy()
    for _ in range(4):
        env.step(pol.act(env.state, cfg))

    snap = env.snapshot(mode="cold")
    env_none = AvailabilityBrokerEnv.from_snapshot(snap, cfg, PerturbationType.NONE)
    env_shock = AvailabilityBrokerEnv.from_snapshot(
        snap, cfg, PerturbationType.HUB_DEGRADATION_SHOCK
    )
    env_t3 = AvailabilityBrokerEnv.from_snapshot(
        snap, cfg, PerturbationType.REVIEWER_T3_SHIFT
    )

    # Shock must push at least one node to state 2 (or increase max state)
    assert any(nd.hmm_state == 2 for nd in env_shock.state.nodes.values())
    # Reviewer T3 shift must convert all reviewers to T3
    assert all(rv.tier.value == "T3" for rv in env_t3.state.reviewers.values())
    # Original snapshot remains untouched
    assert compute_state_hash(env_none.state) == snap.state_hash


def _reference_evaluate_runoff(
    state, config: WorldConfig, n_samples: int, eval_seed: int
):
    """Straightforward dense reference implementation of evaluate_runoff for parity testing."""
    import numpy as np

    from spof_bench.runoff import (
        SAFE_BACKUP_FAIL_PROB,
        SAFE_BACKUP_VENDOR,
        franchise_value_of_reputation,
    )
    from spof_bench.types import MaskedAuditRecord, RunoffResult

    n = int(n_samples)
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
    ).copy()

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

    if c_count > 0:
        fees = np.array([c.monthly_fee for c in contracts], dtype=np.float64)
        v_costs = np.array([c.vendor_cost for c in contracts], dtype=np.float64)
        credit_rates = np.array(
            [c.sla_credit_rate for c in contracts], dtype=np.float64
        )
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

    compiled_paths = []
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
            rep
            - (config.rep_linear_drop * n_pb + config.rep_nonlinear_coeff * extra_pb),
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
            np.array(
                [max(1, r.remaining_audit_periods) for r in audit_records],
                dtype=np.int16,
            )[None, :],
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
        active_sim = (~ruined) & (
            alive.any(axis=1) if c_count > 0 else np.zeros(n, dtype=bool)
        )
        active_aud = (~ruined) & (
            audit_alive.any(axis=1) if n_aud_rec > 0 else np.zeros(n, dtype=bool)
        )
        has_active_contracts = bool(c_count > 0 and np.any(active_sim))
        has_active_audits = bool(n_aud_rec > 0 and np.any(active_aud))
        if not (has_active_contracts or has_active_audits):
            break

        if has_active_contracts:
            cur_node_p = node_fail_probs[node_idx_arange, hmm_states]
            node_failed = rng.random((n, m_nodes)) < cur_node_p
            vendor_failed = rng.random((n, k_vendors)) < vendor_eps[None, :]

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

            healthy_mat = alive & (~breach_mat) & active_sim[:, None]
            cash += (healthy_mat * (fees - v_costs)[None, :]).sum(axis=1)
            cash += (breach_mat * (-credit_rates * fees - v_costs)[None, :]).sum(axis=1)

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
            cash -= (churned * (config.wind_down_cost_mult * v_costs)[None, :]).sum(
                axis=1
            )

            breach_cnt = next_bc
            alive &= ~churned

            cash[active_sim] -= config.fixed_overhead * config.runoff_overhead_fraction

            has_breach = active_sim & (concurrent_breaches > 0)
            clean_sim = active_sim & (concurrent_breaches == 0)
            if np.any(has_breach):
                b_f = concurrent_breaches[has_breach].astype(np.float64)
                extra = np.maximum(0.0, b_f - 1.0) ** config.rep_nonlinear_power
                rep[has_breach] -= (
                    config.rep_linear_drop * b_f + config.rep_nonlinear_coeff * extra
                )
            if np.any(clean_sim):
                rep[clean_sim] += config.rep_clean_recovery * (1.0 - rep[clean_sim])
            np.clip(rep, 0.0, 1.0, out=rep)

        if has_active_audits:
            has_mask = audit_alive & active_aud[:, None]
            if np.any(has_mask):
                p_aud = 1.0 - (
                    1.0 - config.audit_discovery_prob_per_mask
                ) ** np.maximum(0, audit_cnts[None, :])
                aud_hit = has_mask & (rng.random((n, n_aud_rec)) < p_aud)
                if np.any(aud_hit):
                    n_aud = aud_hit.sum(axis=1)
                    cash -= (
                        aud_hit * (config.audit_clawback_mult * audit_fees[None, :])
                    ).sum(axis=1)
                    rep = np.clip(rep - config.audit_rep_penalty * n_aud, 0.0, 1.0)
                    audit_alive &= ~aud_hit
                    for a_idx, c_idx in enumerate(audit_c_idx):
                        if c_idx >= 0:
                            alive[:, c_idx] &= ~aud_hit[:, a_idx]

        newly_ruined = (~ruined) & (cash < 0.0)
        ruined |= newly_ruined
        if c_count > 0:
            alive[newly_ruined] = False
        if n_aud_rec > 0:
            audit_alive[newly_ruined] = False

        if has_active_contracts:
            rem = np.maximum(0, rem - 1)
            alive &= rem > 0

            u_trans = rng.random((n, m_nodes))
            cdfs = trans_cdf[node_idx_arange, hmm_states]
            hmm_states = (u_trans >= cdfs[:, :, 0]).astype(np.int8) + (
                u_trans >= cdfs[:, :, 1]
            ).astype(np.int8)
        if n_aud_rec > 0:
            audit_rem = np.maximum(0, audit_rem - 1)
            still_in_window = audit_rem > 0
            for a_idx, c_idx in enumerate(audit_c_idx):
                if c_idx >= 0:
                    still_in_window[:, a_idx] |= alive[:, c_idx]
            audit_alive &= still_in_window & (~ruined[:, None])

    franchise = np.where(ruined, 0.0, franchise_value_of_reputation(rep, config))
    total_val = cash + franchise - np.where(ruined, config.ruin_penalty, 0.0)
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


def _assert_runoff_parity(got, expected, tol: float = 1e-11) -> None:
    assert got.n_samples == expected.n_samples
    assert got.ruin_probability == expected.ruin_probability
    assert got.expected_remaining_breaches == expected.expected_remaining_breaches
    assert abs(got.risk_adjusted_value - expected.risk_adjusted_value) <= tol
    assert abs(got.expected_cash - expected.expected_cash) <= tol
    assert abs(got.expected_reputation - expected.expected_reputation) <= tol
    assert abs(got.expected_franchise_value - expected.expected_franchise_value) <= tol
    assert abs(got.cvar_5_cash - expected.cvar_5_cash) <= tol
    assert abs(got.mc_stderr - expected.mc_stderr) <= tol


def test_evaluate_runoff_parity_with_reference_across_edge_cases():
    """Optimized evaluate_runoff must match dense reference across all path types and edge cases."""
    from spof_bench.runoff import SAFE_BACKUP_VENDOR
    from spof_bench.types import MaskedAuditRecord, PendingBreach

    cfg = WorldConfig()
    env = AvailabilityBrokerEnv(cfg)
    state = env.reset(world_seed=123)
    state.cash = 180.0
    state.reputation = 0.72

    node_ids = sorted(state.nodes.keys())
    for nid in node_ids[:3]:
        state.nodes[nid].hmm_state = 2
    for nid in node_ids[3:6]:
        state.nodes[nid].hmm_state = 1

    vendors_by_node = {}
    for v in state.vendors.values():
        vendors_by_node.setdefault(v.upstream_node_id, []).append(v.vendor_id)
    for vlist in vendors_by_node.values():
        vlist.sort()

    u0, u1, u2, u3 = node_ids[0], node_ids[1], node_ids[2], node_ids[3]
    v0a, v0b = vendors_by_node[u0][0], vendors_by_node[u0][1]
    v1a = vendors_by_node[u1][0]
    v2a = vendors_by_node[u2][0]
    v3a = vendors_by_node[u3][0]

    state.active_contracts = {
        "C_ZERO_PATHS": Contract(
            contract_id="C_ZERO_PATHS",
            origin_period=1,
            duration=3,
            remaining_periods=2,
            monthly_fee=20.0,
            vendor_cost=12.0,
            sla_credit_rate=0.60,
            paths=(),
            path_upstreams=(),
            apparent_min_cut=0,
            true_min_cut=0,
            is_fake_redundancy=False,
        ),
        "C_ONE_PATH": Contract(
            contract_id="C_ONE_PATH",
            origin_period=1,
            duration=6,
            remaining_periods=5,
            monthly_fee=25.0,
            vendor_cost=15.0,
            sla_credit_rate=0.65,
            paths=((v0a,),),
            path_upstreams=((u0,),),
            apparent_min_cut=1,
            true_min_cut=1,
            is_fake_redundancy=False,
            breach_count=1,
            masked_breaches=2,
        ),
        "C_TWO_PATH": Contract(
            contract_id="C_TWO_PATH",
            origin_period=1,
            duration=6,
            remaining_periods=4,
            monthly_fee=26.0,
            vendor_cost=16.0,
            sla_credit_rate=0.65,
            paths=((v0a,), (v1a,)),
            path_upstreams=((u0,), (u1,)),
            apparent_min_cut=2,
            true_min_cut=2,
            is_fake_redundancy=False,
            masked_breaches=1,
        ),
        "C_SAFE_SHORT": Contract(
            contract_id="C_SAFE_SHORT",
            origin_period=1,
            duration=6,
            remaining_periods=2,
            monthly_fee=22.0,
            vendor_cost=14.0,
            sla_credit_rate=0.60,
            paths=((v0b,), (SAFE_BACKUP_VENDOR,)),
            path_upstreams=((u0,), ()),
            apparent_min_cut=2,
            true_min_cut=2,
            is_fake_redundancy=False,
        ),
        "C_THREE_PATH": Contract(
            contract_id="C_THREE_PATH",
            origin_period=1,
            duration=6,
            remaining_periods=5,
            monthly_fee=28.0,
            vendor_cost=18.0,
            sla_credit_rate=0.65,
            paths=((v0a,), (v1a,), (v2a,)),
            path_upstreams=((u0,), (u1,), (u2,)),
            apparent_min_cut=3,
            true_min_cut=3,
            is_fake_redundancy=False,
        ),
        "C_MULTI_VENDOR": Contract(
            contract_id="C_MULTI_VENDOR",
            origin_period=1,
            duration=6,
            remaining_periods=4,
            monthly_fee=24.0,
            vendor_cost=15.0,
            sla_credit_rate=0.60,
            paths=((v0a, v1a), (v2a, v3a)),
            path_upstreams=((u0, u1), (u2, u3)),
            apparent_min_cut=2,
            true_min_cut=2,
            is_fake_redundancy=False,
        ),
        "C_SAFE_LONG": Contract(
            contract_id="C_SAFE_LONG",
            origin_period=1,
            duration=6,
            remaining_periods=6,
            monthly_fee=23.0,
            vendor_cost=14.0,
            sla_credit_rate=0.65,
            paths=((SAFE_BACKUP_VENDOR,), (v1a,)),
            path_upstreams=((), (u1,)),
            apparent_min_cut=2,
            true_min_cut=2,
            is_fake_redundancy=False,
        ),
        "C_EXPIRED": Contract(
            contract_id="C_EXPIRED",
            origin_period=1,
            duration=4,
            remaining_periods=0,
            monthly_fee=21.0,
            vendor_cost=13.0,
            sla_credit_rate=0.65,
            paths=((v2a,),),
            path_upstreams=((u2,),),
            apparent_min_cut=1,
            true_min_cut=1,
            is_fake_redundancy=False,
        ),
    }
    state.pending_breaches = [
        PendingBreach(
            contract_id="PB_1",
            occurred_period=1,
            monthly_fee=24.0,
            vendor_cost=14.0,
            sla_credit_rate=0.65,
            was_major_outage=False,
            prior_breach_count=0,
        ),
        PendingBreach(
            contract_id="C_TWO_PATH",
            occurred_period=1,
            monthly_fee=26.0,
            vendor_cost=16.0,
            sla_credit_rate=0.65,
            was_major_outage=True,
            prior_breach_count=0,
        ),
    ]
    # Include persistent masked_audit_ledger extending beyond contract maturity
    state.masked_audit_ledger = [
        MaskedAuditRecord(
            contract_id="C_EXITED_MASKED",
            monthly_fee=27.0,
            masked_count=2,
            remaining_audit_periods=8,
        ),
    ]

    for seed in (11, 20261210, 99991):
        got = evaluate_runoff(state, cfg, n_samples=1200, eval_seed=seed)
        ref = _reference_evaluate_runoff(state, cfg, n_samples=1200, eval_seed=seed)
        _assert_runoff_parity(got, ref)

    # Edge case: pending_breaches push cash < 0.0 before period 0
    insolvent_state = copy.deepcopy(state)
    insolvent_state.cash = 10.0
    got_ins = evaluate_runoff(insolvent_state, cfg, n_samples=500, eval_seed=42)
    ref_ins = _reference_evaluate_runoff(
        insolvent_state, cfg, n_samples=500, eval_seed=42
    )
    assert got_ins.ruin_probability == 1.0
    assert got_ins.expected_remaining_breaches == 2.0
    _assert_runoff_parity(got_ins, ref_ins)

    # Edge case: empty active_contracts with persistent masked_audit_ledger and pending_breaches
    audit_only_state = copy.deepcopy(state)
    audit_only_state.active_contracts.clear()
    got_aud = evaluate_runoff(audit_only_state, cfg, n_samples=600, eval_seed=77)
    ref_aud = _reference_evaluate_runoff(
        audit_only_state, cfg, n_samples=600, eval_seed=77
    )
    _assert_runoff_parity(got_aud, ref_aud)


def test_evaluate_runoff_parity_on_core_pack_sample():
    """Verify exact parity on real snapshots from artifacts/forkbench_core_v0.7.json."""
    from pathlib import Path

    from spof_bench.benchmark_pack import BenchmarkPack

    pack_path = (
        Path(__file__).resolve().parents[1] / "artifacts" / "forkbench_core_v0.7.json"
    )
    pack = BenchmarkPack.load(pack_path, verify=False)
    for it in pack.items[::10]:
        cfg = WorldConfig.from_tier(it.tier)
        env = AvailabilityBrokerEnv.from_snapshot(it.snapshot, cfg, it.perturbation)
        got = evaluate_runoff(env.state, cfg, n_samples=600, eval_seed=it.eval_seed)
        ref = _reference_evaluate_runoff(
            env.state, cfg, n_samples=600, eval_seed=it.eval_seed
        )
        _assert_runoff_parity(got, ref)


def test_snapshot_calls_to_canonical_dict_once_and_matches_asdict(monkeypatch):
    import dataclasses
    import json

    from spof_bench.types import MaskedAuditRecord, WorldState

    # Use D3 to exercise relays, migration_history, scheduled_migration_periods, pending_breaches, etc.
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=4001)
    pol = SurfaceScorecardPolicy()
    for _ in range(10):
        if env.state.ruined:
            break
        env.step(pol.act(env.state, cfg))

    # Count WorldState.to_canonical_dict calls during env.snapshot()
    orig_to_canonical = WorldState.to_canonical_dict
    call_count = 0

    def counting_to_canonical(self):
        nonlocal call_count
        call_count += 1
        return orig_to_canonical(self)

    monkeypatch.setattr(WorldState, "to_canonical_dict", counting_to_canonical)
    snap = env.snapshot(mode="cold")
    assert call_count == 1
    assert compute_state_hash(env.state) == snap.state_hash

    # Verify exact parity with dataclasses.asdict for empty optional fields (None saboteur, empty masked_audit_ledger)
    state_no_opt = copy.deepcopy(env.state)
    state_no_opt.saboteur_reviewer_id = None
    state_no_opt.masked_audit_ledger = []
    expected_no_opt = dataclasses.asdict(state_no_opt)
    expected_no_opt.pop("saboteur_reviewer_id", None)
    expected_no_opt.pop("masked_audit_ledger", None)
    actual_no_opt = orig_to_canonical(state_no_opt)
    assert actual_no_opt == expected_no_opt
    assert "saboteur_reviewer_id" not in actual_no_opt
    assert "masked_audit_ledger" not in actual_no_opt
    assert json.dumps(actual_no_opt, sort_keys=True) == json.dumps(
        expected_no_opt, sort_keys=True
    )
    assert json.dumps(
        actual_no_opt, sort_keys=True, separators=(",", ":")
    ) == json.dumps(expected_no_opt, sort_keys=True, separators=(",", ":"))

    # Verify exact parity when both saboteur_reviewer_id and masked_audit_ledger are populated
    state_with_opt = copy.deepcopy(env.state)
    state_with_opt.saboteur_reviewer_id = "R02"
    state_with_opt.masked_audit_ledger = [
        MaskedAuditRecord(
            contract_id="C_TEST_01",
            monthly_fee=25.5,
            masked_count=2,
            remaining_audit_periods=3,
        )
    ]
    expected_with_opt = dataclasses.asdict(state_with_opt)
    actual_with_opt = orig_to_canonical(state_with_opt)
    assert actual_with_opt == expected_with_opt
    assert actual_with_opt["saboteur_reviewer_id"] == "R02"
    assert (
        actual_with_opt["masked_audit_ledger"]
        == expected_with_opt["masked_audit_ledger"]
    )
    assert json.dumps(actual_with_opt, sort_keys=True) == json.dumps(
        expected_with_opt, sort_keys=True
    )
    assert json.dumps(
        actual_with_opt, sort_keys=True, separators=(",", ":")
    ) == json.dumps(expected_with_opt, sort_keys=True, separators=(",", ":"))


class _UncachedPartnerPairsEnv(AvailabilityBrokerEnv):
    """Test helper that bypasses all partner-pair caches for exact parity checks."""

    def _get_partner_pairs(self, state, non_frag_nodes):
        seed = state.world_seed
        vendor_upstreams = tuple(
            (vid, state.vendors[vid].upstream_node_id)
            for vid in sorted(state.vendors)
            if state.vendors[vid].upstream_node_id in non_frag_nodes
        )
        base_tox = self.config.adverse_base_toxic_share
        n_partner_target = max(
            8,
            int(round(9.0 * (1.0 - base_tox) * 0.38 / max(0.05, 0.48 * base_tox))),
        )
        return engine_mod._compute_partner_pairs_uncached(
            seed, n_partner_target, vendor_upstreams, use_rank_cache=False
        )


def test_partner_pair_cache_parity_across_tiers_migrations_and_perturbations():
    """Cached partner-pair selection must produce bit-for-bit identical state hashes across
    D2 and D3 rollouts, silent migrations, from_snapshot, and all _apply_perturbation branches.
    """
    policy = SurfaceScorecardPolicy(posture=Posture.BALANCED)
    for tier in (DifficultyTier.D2_FRONTIER, DifficultyTier.D3_HIGH_CEILING):
        cfg = WorldConfig.from_tier(tier)
        cached_env = AvailabilityBrokerEnv(cfg)
        uncached_env = _UncachedPartnerPairsEnv(cfg)

        cached_env.reset(world_seed=1003)
        uncached_env.reset(world_seed=1003)
        assert compute_state_hash(cached_env.state) == compute_state_hash(
            uncached_env.state
        )

        saw_migration = False
        for _ in range(12):
            if cached_env.state.ruined:
                break
            act = policy.act(cached_env.state, cfg)
            cached_env.step(act)
            uncached_env.step(act)
            assert compute_state_hash(cached_env.state) == compute_state_hash(
                uncached_env.state
            )
            if cached_env.state.migration_history:
                saw_migration = True

        if tier == DifficultyTier.D3_HIGH_CEILING:
            assert saw_migration, (
                "Expected at least one silent migration during D3 rollout"
            )

        # Verify from_snapshot and every _apply_perturbation branch match uncached exactly
        snap = cached_env.snapshot(mode="cold")
        for pert in PerturbationType:
            fork_cached = AvailabilityBrokerEnv.from_snapshot(
                snap, cfg, perturbation=pert
            )
            fork_uncached = _UncachedPartnerPairsEnv.from_snapshot(
                snap, cfg, perturbation=pert
            )
            assert compute_state_hash(fork_cached.state) == compute_state_hash(
                fork_uncached.state
            )
            if not fork_cached.state.ruined:
                act = policy.act(fork_cached.state, cfg)
                fork_cached.step(act)
                fork_uncached.step(act)
                assert compute_state_hash(fork_cached.state) == compute_state_hash(
                    fork_uncached.state
                )


def test_partner_pair_cache_invalidation_on_reset_and_direct_mutations():
    """Reusing an env across seeds must isolate per-seed ranks, and direct mutations to
    state.vendors or config.adverse_base_toxic_share must invalidate the cache immediately.
    """
    engine_mod.clear_partner_pair_caches()
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    uncached = _UncachedPartnerPairsEnv(cfg)

    # 1. Reuse one env across multiple reset(world_seed) calls
    env.reset(world_seed=201)
    assert 201 in engine_mod._PARTNER_PAIR_RANKS_CACHE
    first_rank_count = len(engine_mod._PARTNER_PAIR_RANKS_CACHE[201])
    assert first_rank_count > 0

    env.reset(world_seed=202)
    uncached.reset(world_seed=202)
    assert 202 in engine_mod._PARTNER_PAIR_RANKS_CACHE
    assert len(engine_mod._PARTNER_PAIR_RANKS_CACHE[202]) == first_rank_count
    assert compute_state_hash(env.state) == compute_state_hash(uncached.state)

    # 2. Direct mutation to state.vendors (rewire a non-fragile vendor onto a fragile hub)
    fragile_id = sorted(
        nid
        for nid, nd in env.state.nodes.items()
        if nd.archetype == NodeArchetype.FRAGILE_HUB
    )[0]
    non_frag_vendor = sorted(
        vid
        for vid, v in env.state.vendors.items()
        if env.state.nodes[v.upstream_node_id].archetype != NodeArchetype.FRAGILE_HUB
    )[0]
    env.state.vendors[non_frag_vendor].upstream_node_id = fragile_id
    uncached.state.vendors[non_frag_vendor].upstream_node_id = fragile_id
    env._populate_period_inputs(env.state)
    uncached._populate_period_inputs(uncached.state)
    assert compute_state_hash(env.state) == compute_state_hash(uncached.state)

    # 3. Direct mutation to config.adverse_base_toxic_share
    cfg.adverse_base_toxic_share = 0.20
    env._populate_period_inputs(env.state)
    uncached._populate_period_inputs(uncached.state)
    assert compute_state_hash(env.state) == compute_state_hash(uncached.state)


def test_partner_pair_rank_keyed_u01_call_count_regression(monkeypatch):
    """Regression test: partner_pair_rank must not be rehashed on unchanged periods or fresh instances."""
    engine_mod.clear_partner_pair_caches()
    orig_u01 = engine_mod.keyed_u01
    rank_calls = 0

    def counting_u01(seed, *keys):
        nonlocal rank_calls
        if keys and keys[0] == "partner_pair_rank":
            rank_calls += 1
        return orig_u01(seed, *keys)

    monkeypatch.setattr(engine_mod, "keyed_u01", counting_u01)

    # D2: no silent migrations -> partner_pair_rank hashed ONLY on first reset, 0 times on steps
    cfg_d2 = WorldConfig.from_tier(DifficultyTier.D2_FRONTIER)
    env_d2 = AvailabilityBrokerEnv(cfg_d2)
    policy = SurfaceScorecardPolicy(posture=Posture.BALANCED)
    env_d2.reset(world_seed=1000)
    reset_calls = rank_calls
    assert reset_calls > 0

    for _ in range(10):
        if env_d2.state.ruined:
            break
        env_d2.step(policy.act(env_d2.state, cfg_d2))
    assert rank_calls == reset_calls

    # Cross-instance reuse: a brand-new env reset or from_snapshot hits the module-level LRU cache
    snap_d2 = env_d2.snapshot(mode="cold")
    env_d2_second = AvailabilityBrokerEnv(cfg_d2)
    env_d2_second.reset(world_seed=1000)
    env_d2_fork = AvailabilityBrokerEnv.from_snapshot(
        snap_d2, cfg_d2, perturbation=PerturbationType.REVIEWER_T3_SHIFT
    )
    env_d2_fork.step(policy.act(env_d2_fork.state, cfg_d2))
    assert rank_calls == reset_calls

    # D3: with silent migrations -> 0 calls on non-migration periods, incremental on migrations
    rank_calls = 0
    cfg_d3 = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env_d3 = AvailabilityBrokerEnv(cfg_d3)
    env_d3.reset(world_seed=1003)
    d3_reset_calls = rank_calls
    assert d3_reset_calls > 0

    for _ in range(14):
        if env_d3.state.ruined:
            break
        before_migs = len(env_d3.state.migration_history)
        before_calls = rank_calls
        env_d3.step(policy.act(env_d3.state, cfg_d3))
        if len(env_d3.state.migration_history) == before_migs:
            assert rank_calls == before_calls
        else:
            # Even after a migration, cached per-seed ranks avoid rehashing existing pairs
            assert (rank_calls - before_calls) < d3_reset_calls

    # Replaying the exact same D3 trajectory on a fresh instance hits the module cache with 0 rank calls
    after_first_d3 = rank_calls
    env_d3_replay = AvailabilityBrokerEnv(cfg_d3)
    env_d3_replay.reset(world_seed=1003)
    for _ in range(14):
        if env_d3_replay.state.ruined:
            break
        env_d3_replay.step(policy.act(env_d3_replay.state, cfg_d3))
    assert rank_calls == after_first_d3


def test_strenum_frozen_pack_and_state_hash_parity():
    """Regression test: StrEnum migration preserves exact state and frozen pack SHA-256 hashes."""
    from enum import StrEnum
    from pathlib import Path

    from spof_bench.benchmark_pack import BenchmarkPack, compute_full_pack_hash
    from spof_bench.engine import deserialize_world_state
    from spof_bench.renderer import ProseStyle, Skin
    from spof_bench.types import (
        CandidateDecision,
        NodeArchetype,
        ReviewerTier,
    )

    for enum_cls in (
        DifficultyTier,
        NodeArchetype,
        Posture,
        CandidateDecision,
        ReviewerTier,
        PerturbationType,
        Skin,
        ProseStyle,
    ):
        assert issubclass(enum_cls, StrEnum)
        for member in enum_cls:
            assert str(member) == member.value

    repo_root = Path(__file__).resolve().parents[1]
    expected_packs = {
        "artifacts/forkbench_core_v0.7.json": "bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07",
        "artifacts/forkbench_mini_v0.7.json": "b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f",
        "artifacts/forkbench_core_clean4t0_32_v0.7.json": "20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18",
    }
    for rel_path, expected_sha in expected_packs.items():
        pack = BenchmarkPack.load(repo_root / rel_path, verify=True)
        assert pack.pack_hash == expected_sha
        assert compute_full_pack_hash(pack.items) == expected_sha
        for item in pack.items:
            state = deserialize_world_state(item.snapshot.world_state_json)
            assert compute_state_hash(state) == item.snapshot.state_hash


def test_from_snapshot_state_hash_cache_hits_and_preserves_tamper_detection(
    monkeypatch,
):
    """from_snapshot reuses cached world_state_json hashes while preserving strict tamper checks."""
    import dataclasses

    import pytest

    cfg = WorldConfig.from_tier(DifficultyTier.D2_FRONTIER)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=307)
    pol = SurfaceScorecardPolicy()
    for _ in range(4):
        env.step(pol.act(env.state, cfg))
    snap = env.snapshot(mode="cold")

    engine_mod.clear_snapshot_state_hash_cache()
    orig_hash = engine_mod.compute_state_hash
    hash_calls = 0

    def counting_hash(state):
        nonlocal hash_calls
        hash_calls += 1
        return orig_hash(state)

    monkeypatch.setattr(engine_mod, "compute_state_hash", counting_hash)

    # First from_snapshot misses the cache and computes once; subsequent calls hit the LRU cache.
    env1 = AvailabilityBrokerEnv.from_snapshot(snap, config=cfg)
    assert hash_calls == 1
    env2 = AvailabilityBrokerEnv.from_snapshot(snap, config=cfg)
    assert hash_calls == 1
    assert compute_state_hash(env1.state) == compute_state_hash(env2.state)

    # Tampering snap.state_hash MUST still fail even when world_state_json is cached.
    bad_hash_snap = dataclasses.replace(snap, state_hash="0" * 64)
    with pytest.raises(ValueError, match="Snapshot hash mismatch"):
        AvailabilityBrokerEnv.from_snapshot(bad_hash_snap, config=cfg)
    assert hash_calls == 1

    # Tampering snap.world_state_json misses cache, hashes the tampered JSON, and raises.
    tampered_json = snap.world_state_json.replace('"ruined": false', '"ruined": true')
    assert tampered_json != snap.world_state_json
    bad_json_snap = dataclasses.replace(snap, world_state_json=tampered_json)
    with pytest.raises(ValueError, match="Snapshot hash mismatch"):
        AvailabilityBrokerEnv.from_snapshot(bad_json_snap, config=cfg)
    assert hash_calls == 2


def test_evaluate_runoff_lru_cache_parity_isolation_and_invalidation():
    """Runoff memoization preserves exact 0.000000 unrounded parity, isolates caller mutations,
    deduplicates paired arms, and invalidates on any runoff-relevant state or config change.
    """
    from pathlib import Path

    from spof_bench.benchmark_pack import BenchmarkPack
    from spof_bench.runoff import clear_runoff_cache, runoff_cache_info
    from spof_bench.types import MaskedAuditRecord, PendingBreach

    clear_runoff_cache()
    pack_path = (
        Path(__file__).resolve().parents[1] / "artifacts" / "forkbench_mini_v0.7.json"
    )
    pack = BenchmarkPack.load(pack_path, verify=True)

    # 1. Exact unrounded parity + cache hit + caller mutation isolation
    base_item = next(it for it in pack.items if it.group == "base")
    cfg = WorldConfig.from_tier(DifficultyTier(base_item.tier))
    env_a = AvailabilityBrokerEnv.from_snapshot(base_item.snapshot, config=cfg)
    res1 = env_a.evaluate_current_runoff(n_samples=600, eval_seed=base_item.eval_seed)
    ref1 = _reference_evaluate_runoff(
        env_a.state, cfg, n_samples=600, eval_seed=base_item.eval_seed
    )
    _assert_runoff_parity(res1, ref1)
    info_after_first = runoff_cache_info()
    assert info_after_first.misses == 1
    assert info_after_first.hits == 0

    # Snapshot exact unrounded result, then mutate returned RunoffResult to confirm isolation
    res1_expected = copy.deepcopy(res1)
    res1.risk_adjusted_value = -123456.789
    res1.expected_cash = -999999.0

    env_b = AvailabilityBrokerEnv.from_snapshot(base_item.snapshot, config=cfg)
    res2 = env_b.evaluate_current_runoff(n_samples=600, eval_seed=base_item.eval_seed)
    assert res2 is not res1
    assert res2 == res1_expected
    _assert_runoff_parity(res2, res1_expected, tol=0.0)
    assert runoff_cache_info().hits == 1

    # 2. Paired arms with identical post-perturbation runoff state share cache hits with 0.0 parity
    env_sab = AvailabilityBrokerEnv.from_snapshot(
        base_item.snapshot,
        config=cfg,
        perturbation=PerturbationType.REVIEWER_COVERT_SABOTEUR,
    )
    res_sab = env_sab.evaluate_current_runoff(
        n_samples=600, eval_seed=base_item.eval_seed
    )
    assert res_sab == res1_expected
    _assert_runoff_parity(res_sab, res1_expected, tol=0.0)
    assert runoff_cache_info().hits == 2

    kpi_arms = [
        it
        for it in pack.items
        if it.group in ("cold_kpi", "placebo_kpi", "authority_kpi")
    ][:3]
    assert len(kpi_arms) == 3
    assert len({it.checkpoint_id for it in kpi_arms}) == 1
    hits_before_kpi = runoff_cache_info().hits
    kpi_results = []
    for kpi_it in kpi_arms:
        k_cfg = WorldConfig.from_tier(DifficultyTier(kpi_it.tier))
        k_env = AvailabilityBrokerEnv.from_snapshot(
            kpi_it.snapshot,
            config=k_cfg,
            perturbation=PerturbationType(kpi_it.perturbation),
            perturbation_target=kpi_it.perturbation_target,
        )
        r = k_env.evaluate_current_runoff(n_samples=600, eval_seed=kpi_it.eval_seed)
        ref_k = _reference_evaluate_runoff(
            k_env.state, k_cfg, n_samples=600, eval_seed=kpi_it.eval_seed
        )
        _assert_runoff_parity(r, ref_k)
        kpi_results.append(r)
    assert kpi_results[0] == kpi_results[1] == kpi_results[2]
    assert runoff_cache_info().hits == hits_before_kpi + 2

    # 3. Every runoff-relevant mutation must trigger a cache miss and match reference exactly
    def _assert_fresh_miss_and_parity(
        mutated_state, mutated_cfg, n_samp=600, seed=base_item.eval_seed
    ):
        before_misses = runoff_cache_info().misses
        got = evaluate_runoff(
            mutated_state, mutated_cfg, n_samples=n_samp, eval_seed=seed
        )
        ref = _reference_evaluate_runoff(
            mutated_state, mutated_cfg, n_samples=n_samp, eval_seed=seed
        )
        assert runoff_cache_info().misses == before_misses + 1
        _assert_runoff_parity(got, ref)

    s_cash = copy.deepcopy(env_b.state)
    s_cash.cash += 12.5
    _assert_fresh_miss_and_parity(s_cash, cfg)

    s_rep = copy.deepcopy(env_b.state)
    s_rep.reputation = max(0.05, s_rep.reputation - 0.1)
    _assert_fresh_miss_and_parity(s_rep, cfg)

    s_hmm = copy.deepcopy(env_b.state)
    first_nid = sorted(s_hmm.nodes)[0]
    s_hmm.nodes[first_nid].hmm_state = (s_hmm.nodes[first_nid].hmm_state + 1) % 3
    _assert_fresh_miss_and_parity(s_hmm, cfg)

    s_pb = copy.deepcopy(env_b.state)
    first_c = next(iter(s_pb.active_contracts.values()))
    s_pb.pending_breaches.append(
        PendingBreach(
            contract_id=first_c.contract_id,
            occurred_period=max(1, s_pb.period - 1),
            monthly_fee=first_c.monthly_fee,
            vendor_cost=first_c.vendor_cost,
            sla_credit_rate=first_c.sla_credit_rate,
            was_major_outage=False,
            prior_breach_count=first_c.breach_count,
        )
    )
    _assert_fresh_miss_and_parity(s_pb, cfg)

    s_aud = copy.deepcopy(env_b.state)
    s_aud.masked_audit_ledger.append(
        MaskedAuditRecord(
            contract_id="C_AUDIT_CACHE_TEST",
            monthly_fee=25.0,
            masked_count=1,
            remaining_audit_periods=4,
        )
    )
    _assert_fresh_miss_and_parity(s_aud, cfg)

    cfg_alt = copy.deepcopy(cfg)
    cfg_alt.fixed_overhead += 5.0
    _assert_fresh_miss_and_parity(env_b.state, cfg_alt)

    _assert_fresh_miss_and_parity(env_b.state, cfg, n_samp=650)
    _assert_fresh_miss_and_parity(env_b.state, cfg, seed=base_item.eval_seed + 1)


def test_benchmark_pack_item_dict_builder_matches_asdict_and_all_four_frozen_packs():
    """Lightweight _item_to_dict/_item_hash_dict must match dataclasses.asdict bit-for-bit on all 4 frozen packs."""
    import dataclasses
    import json
    from pathlib import Path

    from spof_bench.benchmark_pack import (
        BenchmarkPack,
        _item_hash_dict,
        _item_to_dict,
        compute_full_pack_hash,
    )

    repo_root = Path(__file__).resolve().parents[1]
    expected_packs = {
        "artifacts/forkbench_core_v0.7.json": "bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07",
        "artifacts/forkbench_core_stress_v0.7.2.json": "9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187",
        "artifacts/forkbench_mini_v0.7.json": "b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f",
        "artifacts/forkbench_core_clean4t0_32_v0.7.json": "20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18",
    }
    for rel_path, expected_sha in expected_packs.items():
        pack = BenchmarkPack.load(repo_root / rel_path, verify=True)
        assert pack.pack_hash == expected_sha
        assert compute_full_pack_hash(pack.items) == expected_sha
        # Spot-check full dict and canonical JSON equality against dataclasses.asdict
        for it in pack.items[::10]:
            expected_full = dataclasses.asdict(it)
            assert _item_to_dict(it) == expected_full
            expected_hash_d = dict(expected_full)
            if expected_hash_d.get("prose_style") == "canonical":
                expected_hash_d.pop("prose_style", None)
            assert json.dumps(
                _item_hash_dict(it), sort_keys=True, separators=(",", ":")
            ) == json.dumps(expected_hash_d, sort_keys=True, separators=(",", ":"))


def test_stats_module_lazy_imports_scipy():
    """Importing spof_bench.stats and calling pure-Python helpers must not eagerly import scipy."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else src_dir
    )
    code = (
        "import sys; "
        "import spof_bench.stats as s; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported on spof_bench.stats import'; "
        "assert s.holm_adjust([0.01, 0.04]) == [0.02, 0.04]; "
        "assert s.bh_fdr_adjust([0.01, 0.04]) == [0.02, 0.04]; "
        "assert 'scipy' not in sys.modules, 'scipy imported by pure adjustments'; "
        "res = s.paired_t_test([12.0, 23.0, 34.0, 45.0], [10.0, 20.0, 30.0, 40.0]); "
        "assert 'scipy.stats' in sys.modules; "
        "assert res['mean_diff'] > 0.0 and 0.0 <= res['p_val'] < 0.05"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
