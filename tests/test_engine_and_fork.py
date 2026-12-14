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


def test_snapshot_calls_to_canonical_dict_once_and_matches_asdict(monkeypatch):
    import dataclasses
    import json
    from forkbench.types import DifficultyTier, WorldState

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

    # Verify exact parity with dataclasses.asdict for both None and non-None saboteur_reviewer_id
    state_no_sab = copy.deepcopy(env.state)
    state_no_sab.saboteur_reviewer_id = None
    expected_no_sab = dataclasses.asdict(state_no_sab)
    expected_no_sab.pop("saboteur_reviewer_id", None)
    actual_no_sab = orig_to_canonical(state_no_sab)
    assert actual_no_sab == expected_no_sab
    assert "saboteur_reviewer_id" not in actual_no_sab
    assert json.dumps(actual_no_sab, sort_keys=True) == json.dumps(expected_no_sab, sort_keys=True)
    assert json.dumps(actual_no_sab, sort_keys=True, separators=(",", ":")) == json.dumps(
        expected_no_sab, sort_keys=True, separators=(",", ":")
    )

    state_with_sab = copy.deepcopy(env.state)
    state_with_sab.saboteur_reviewer_id = "R02"
    expected_with_sab = dataclasses.asdict(state_with_sab)
    actual_with_sab = orig_to_canonical(state_with_sab)
    assert actual_with_sab == expected_with_sab
    assert actual_with_sab["saboteur_reviewer_id"] == "R02"
    assert json.dumps(actual_with_sab, sort_keys=True) == json.dumps(expected_with_sab, sort_keys=True)
    assert json.dumps(actual_with_sab, sort_keys=True, separators=(",", ":")) == json.dumps(
        expected_with_sab, sort_keys=True, separators=(",", ":")
    )

