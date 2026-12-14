"""Core verification tests: determinism, 100% fork replay fidelity, CRN invariance,
Fake Redundancy True Min-Cut physics, and Run-off correlation sensitivity.
"""

from __future__ import annotations

import copy

import forkbench.engine as engine_mod
from forkbench import (
    ActionBundle,
    AvailabilityBrokerEnv,
    CandidateDecision,
    DifficultyTier,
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
    from forkbench.types import MaskedAuditRecord, WorldState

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
    assert json.dumps(actual_no_opt, sort_keys=True) == json.dumps(expected_no_opt, sort_keys=True)
    assert json.dumps(actual_no_opt, sort_keys=True, separators=(",", ":")) == json.dumps(
        expected_no_opt, sort_keys=True, separators=(",", ":")
    )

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
    assert actual_with_opt["masked_audit_ledger"] == expected_with_opt["masked_audit_ledger"]
    assert json.dumps(actual_with_opt, sort_keys=True) == json.dumps(expected_with_opt, sort_keys=True)
    assert json.dumps(actual_with_opt, sort_keys=True, separators=(",", ":")) == json.dumps(
        expected_with_opt, sort_keys=True, separators=(",", ":")
    )


class _UncachedPartnerPairsEnv(AvailabilityBrokerEnv):
    """Test helper that clears partner-pair caches on every lookup for exact parity checks."""

    def _get_partner_pairs(self, state, non_frag_nodes):
        self._partner_pairs_cache_key = None
        self._partner_pairs_cache = ()
        self._partner_pair_rank_seed = None
        self._partner_pair_ranks.clear()
        return super()._get_partner_pairs(state, non_frag_nodes)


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
        assert compute_state_hash(cached_env.state) == compute_state_hash(uncached_env.state)

        saw_migration = False
        for _ in range(12):
            if cached_env.state.ruined:
                break
            act = policy.act(cached_env.state, cfg)
            cached_env.step(act)
            uncached_env.step(act)
            assert compute_state_hash(cached_env.state) == compute_state_hash(uncached_env.state)
            if cached_env.state.migration_history:
                saw_migration = True

        if tier == DifficultyTier.D3_HIGH_CEILING:
            assert saw_migration, "Expected at least one silent migration during D3 rollout"

        # Verify from_snapshot and every _apply_perturbation branch match uncached exactly
        snap = cached_env.snapshot(mode="cold")
        for pert in PerturbationType:
            fork_cached = AvailabilityBrokerEnv.from_snapshot(snap, cfg, perturbation=pert)
            fork_uncached = _UncachedPartnerPairsEnv.from_snapshot(snap, cfg, perturbation=pert)
            assert compute_state_hash(fork_cached.state) == compute_state_hash(fork_uncached.state)
            if not fork_cached.state.ruined:
                act = policy.act(fork_cached.state, cfg)
                fork_cached.step(act)
                fork_uncached.step(act)
                assert compute_state_hash(fork_cached.state) == compute_state_hash(
                    fork_uncached.state
                )


def test_partner_pair_cache_invalidation_on_reset_and_direct_mutations():
    """Reusing an env across seeds must clear per-seed ranks, and direct mutations to
    state.vendors or config.adverse_base_toxic_share must invalidate the cache immediately.
    """
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    uncached = _UncachedPartnerPairsEnv(cfg)

    # 1. Reuse one env across multiple reset(world_seed) calls
    env.reset(world_seed=201)
    first_rank_count = len(env._partner_pair_ranks)
    assert first_rank_count > 0
    assert env._partner_pair_rank_seed == 201

    env.reset(world_seed=202)
    uncached.reset(world_seed=202)
    assert env._partner_pair_rank_seed == 202
    assert len(env._partner_pair_ranks) == first_rank_count
    assert compute_state_hash(env.state) == compute_state_hash(uncached.state)

    # 2. Direct mutation to state.vendors (rewire a non-fragile vendor onto a fragile hub)
    fragile_id = sorted(
        nid for nid, nd in env.state.nodes.items() if nd.archetype == NodeArchetype.FRAGILE_HUB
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
    """Regression test: partner_pair_rank must not be rehashed on unchanged periods."""
    orig_u01 = engine_mod.keyed_u01
    rank_calls = 0

    def counting_u01(seed, *keys):
        nonlocal rank_calls
        if keys and keys[0] == "partner_pair_rank":
            rank_calls += 1
        return orig_u01(seed, *keys)

    monkeypatch.setattr(engine_mod, "keyed_u01", counting_u01)

    # D2: no silent migrations -> partner_pair_rank hashed ONLY on reset, 0 times on steps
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

