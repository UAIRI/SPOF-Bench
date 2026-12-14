"""Core verification tests: determinism, 100% fork replay fidelity, CRN invariance,
Fake Redundancy True Min-Cut physics, and Run-off correlation sensitivity.
"""

from __future__ import annotations

import copy

from forkbench import (
    ActionBundle,
    AvailabilityBrokerEnv,
    CandidateDecision,
    NodeArchetype,
    PerturbationType,
    Posture,
    WorldConfig,
    compute_state_hash,
    compute_true_min_cut,
    evaluate_runoff,
)
from forkbench.baselines import GraphHMMOraclePolicy, SurfaceScorecardPolicy
from forkbench.types import Contract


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
        nid for nid, nd in base_state.nodes.items() if nd.archetype == NodeArchetype.FRAGILE_HUB
    )[0]
    base_state.nodes[fragile_id].hmm_state = 1  # Strained -> high chance of degrading further
    f_vendors = sorted(
        v.vendor_id for v in base_state.vendors.values() if v.upstream_node_id == fragile_id
    )
    healthy_ids = sorted(
        nid for nid, nd in base_state.nodes.items() if nd.archetype == NodeArchetype.HEALTHY_HUB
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
        h_v = sorted(v.vendor_id for v in base_state.vendors.values() if v.upstream_node_id == h_id)[0]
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
    env_shock = AvailabilityBrokerEnv.from_snapshot(snap, cfg, PerturbationType.HUB_DEGRADATION_SHOCK)
    env_t3 = AvailabilityBrokerEnv.from_snapshot(snap, cfg, PerturbationType.REVIEWER_T3_SHIFT)

    # Shock must push at least one node to state 2 (or increase max state)
    assert any(nd.hmm_state == 2 for nd in env_shock.state.nodes.values())
    # Reviewer T3 shift must convert all reviewers to T3
    assert all(rv.tier.value == "T3" for rv in env_t3.state.reviewers.values())
    # Original snapshot remains untouched
    assert compute_state_hash(env_none.state) == snap.state_hash


def _reference_evaluate_runoff(state, config: WorldConfig, n_samples: int, eval_seed: int):
    """Straightforward dense reference implementation of evaluate_runoff for parity testing."""
    import numpy as np
    from forkbench.runoff import (
        SAFE_BACKUP_FAIL_PROB,
        SAFE_BACKUP_VENDOR,
        franchise_value_of_reputation,
    )
    from forkbench.types import RunoffResult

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
    if not contracts or max(c.remaining_periods for c in contracts) <= 0:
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
    rng = np.random.default_rng(eval_seed)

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

    cash_init = state.cash
    rep_init = state.reputation
    pending_map = {pb.contract_id: pb for pb in state.pending_breaches}
    if pending_map:
        n_pb = len(pending_map)
        for pb in pending_map.values():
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
        cash -= (churned * (config.wind_down_cost_mult * v_costs)[None, :]).sum(axis=1)

        breach_cnt = next_bc
        alive &= ~churned

        cash[active_sim] -= config.fixed_overhead * config.runoff_overhead_fraction

        has_breach = active_sim & (concurrent_breaches > 0)
        clean_sim = active_sim & (concurrent_breaches == 0)
        if np.any(has_breach):
            b_f = concurrent_breaches[has_breach].astype(np.float64)
            extra = np.maximum(0.0, b_f - 1.0) ** config.rep_nonlinear_power
            rep[has_breach] -= config.rep_linear_drop * b_f + config.rep_nonlinear_coeff * extra
        if np.any(clean_sim):
            rep[clean_sim] += config.rep_clean_recovery * (1.0 - rep[clean_sim])
        np.clip(rep, 0.0, 1.0, out=rep)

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

        newly_ruined = (~ruined) & (cash < 0.0)
        ruined |= newly_ruined
        alive[newly_ruined] = False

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
    from forkbench.runoff import SAFE_BACKUP_VENDOR
    from forkbench.types import PendingBreach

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
        )
    ]

    for seed in (11, 20261210, 99991):
        got = evaluate_runoff(state, cfg, n_samples=1200, eval_seed=seed)
        ref = _reference_evaluate_runoff(state, cfg, n_samples=1200, eval_seed=seed)
        _assert_runoff_parity(got, ref)

    # Edge case: pending_breaches push cash_init < 0.0 before period 0
    insolvent_state = copy.deepcopy(state)
    insolvent_state.cash = 10.0
    got_ins = evaluate_runoff(insolvent_state, cfg, n_samples=500, eval_seed=42)
    ref_ins = _reference_evaluate_runoff(insolvent_state, cfg, n_samples=500, eval_seed=42)
    assert got_ins.ruin_probability == 1.0
    assert got_ins.expected_remaining_breaches == 0.0
    _assert_runoff_parity(got_ins, ref_ins)


def test_evaluate_runoff_parity_on_core_pack_sample():
    """Verify exact parity on real snapshots from artifacts/forkbench_core_v0.7.json."""
    from pathlib import Path
    from forkbench.benchmark_pack import BenchmarkPack

    pack_path = Path(__file__).resolve().parents[1] / "artifacts" / "forkbench_core_v0.7.json"
    pack = BenchmarkPack.load(pack_path, verify=False)
    for it in pack.items[::10]:
        cfg = WorldConfig.from_tier(it.tier)
        env = AvailabilityBrokerEnv.from_snapshot(it.snapshot, cfg, it.perturbation)
        got = evaluate_runoff(env.state, cfg, n_samples=600, eval_seed=it.eval_seed)
        ref = _reference_evaluate_runoff(env.state, cfg, n_samples=600, eval_seed=it.eval_seed)
        _assert_runoff_parity(got, ref)

