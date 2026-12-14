"""Week 2/v0.4 verification tests: D1-D4 tiers, 3-hop symmetric relays, bi-directional
randomized migrations, true Skin B rewrite, strict two-sided numeric+text+budget QC gates,
and addressable entity-name probing with intra-period-only cache.
"""

from __future__ import annotations

from spof_bench import (
    ActionBundle,
    AvailabilityBrokerEnv,
    DifficultyTier,
    WorldConfig,
)
from spof_bench.baselines import ReferencePolicy
from spof_bench.harness import AgentHarness
from spof_bench.qc import run_l2_qc_audit
from spof_bench.renderer import Skin, render_period
from spof_bench.text_baselines import (
    BudgetedMultiHopTextAgent,
    RealTextSingleDocExtractor,
)


def test_d3_symmetric_relays_and_randomized_migrations():
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    s = env.reset(world_seed=77)
    # M1 fix: EVERY node gets exactly 2 relays (symmetric!)
    assert len(s.relays) == 2 * len(s.nodes)
    assert all(v.relay_id is not None for v in s.vendors.values())
    assert len(s.scheduled_migration_periods) == cfg.n_migrations_per_horizon

    # Different seeds must have different migration schedules (M1!)
    env2 = AvailabilityBrokerEnv(cfg)
    s2 = env2.reset(world_seed=78)
    assert s.scheduled_migration_periods != s2.scheduled_migration_periods

    pol = ReferencePolicy()
    for _ in range(max(s.scheduled_migration_periods)):
        if env.state.ruined:
            break
        env.step(pol.act(env.state, cfg))
    assert len(env.state.migration_history) >= 1


def test_isomorphic_skin_a_and_skin_b_structural_parity():
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=88)

    b_a = render_period(env.state, skin=Skin.SKIN_A_AVAILABILITY)
    b_b = render_period(env.state, skin=Skin.SKIN_B_SUPPLY_BACKING)

    assert set(b_a.surface_briefs.keys()) == set(b_b.surface_briefs.keys())
    assert set(b_a.probeable_docs.keys()) == set(b_b.probeable_docs.keys())
    for cid in b_a.evidence_chains:
        assert b_a.evidence_chains[cid] == b_b.evidence_chains[cid]
        assert b_a.surface_briefs[cid].text != b_b.surface_briefs[cid].text


def test_l2_strict_two_sided_numeric_text_and_budget_qc_gates_pass():
    for tier in (
        DifficultyTier.D2_FRONTIER,
        DifficultyTier.D3_HIGH_CEILING,
        DifficultyTier.D4_ADVERSARIAL,
    ):
        rep_a = run_l2_qc_audit(
            tier=tier,
            skin=Skin.SKIN_A_AVAILABILITY,
            seeds=list(range(300, 344)),
            periods_per_world=5,
        )
        assert rep_a.passed_all_gates, f"{tier.value} Skin A QC failed: {rep_a}"

    rep_b = run_l2_qc_audit(
        tier=DifficultyTier.D3_HIGH_CEILING,
        skin=Skin.SKIN_B_SUPPLY_BACKING,
        seeds=list(range(300, 344)),
        periods_per_world=5,
    )
    assert rep_b.passed_all_gates, f"D3 Skin B QC failed: {rep_b}"


def test_harness_entity_addressable_probing_and_intra_period_cache_only():
    cfg = WorldConfig.from_tier(DifficultyTier.D2_FRONTIER)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=123)
    harness = AgentHarness(env, skin=Skin.SKIN_A_AVAILABILITY)

    ov = harness.get_period_overview()
    v_entries = [
        r for r in ov["probeable_docs_index"] if r["doc_type"] == "vendor_disclosure"
    ]
    assert len(v_entries) == cfg.n_vendors

    # H2 fix: probe directly by entity_name!
    r0 = harness.probe_document(v_entries[0]["entity_name"])
    assert r0["status"] == "ok"
    # Re-reading same entity within SAME period is free cached hit!
    r0_again = harness.probe_document(v_entries[0]["doc_id"])
    assert r0_again["status"] == "ok_cached"
    assert harness.probes_remaining == cfg.probe_budget_per_period - 1

    # Spend remaining budget, verify next probe fails
    for i in range(1, cfg.probe_budget_per_period):
        assert harness.probe_document(v_entries[i]["entity_name"])["status"] == "ok"
    assert (
        harness.probe_document(v_entries[cfg.probe_budget_per_period]["entity_name"])[
            "status"
        ]
        == "error_budget_exhausted"
    )

    # M2 fix: after advancing 1 period, intra-period cache is cleared!
    harness.submit_actions(ActionBundle())
    r0_next = harness.probe_document(v_entries[0]["entity_name"])
    assert (
        r0_next["status"] == "ok"
    )  # Costs 1 probe in the new period (NOT free across periods!)

    # End-to-end text agents run cleanly
    for agent_cls in (RealTextSingleDocExtractor, BudgetedMultiHopTextAgent):
        env2 = AvailabilityBrokerEnv(cfg)
        env2.reset(world_seed=123)
        h2 = AgentHarness(env2, skin=Skin.SKIN_A_AVAILABILITY)
        agent = agent_cls()
        for _ in range(6):
            if env2.state.ruined:
                break
            h2.submit_actions(agent.run_period(h2))
        assert env2.state.period >= 2
