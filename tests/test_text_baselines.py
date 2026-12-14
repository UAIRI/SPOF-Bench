"""Regression and behavioral-equivalence tests for text baseline period helpers."""

from __future__ import annotations

from collections import Counter
from typing import Any

from spof_bench import AvailabilityBrokerEnv, DifficultyTier, WorldConfig
from spof_bench.harness import AgentHarness
from spof_bench.renderer import ProseStyle, Skin
from spof_bench.text_baselines import (
    BudgetedMultiHopTextAgent,
    InformationFairReferencePolicy,
    RealTextSingleDocExtractor,
    SmallLLMSingleDocAgent,
    _build_single_doc_action_bundle,
)
from spof_bench.types import ActionBundle, CandidateDecision, Posture


def _run_episode(
    agent_factory,
    tier: DifficultyTier,
    seed: int,
    *,
    skin: Skin = Skin.SKIN_A_AVAILABILITY,
    prose_style: ProseStyle = ProseStyle.CANONICAL,
    periods: int = 6,
) -> tuple[list[ActionBundle], list[int], float]:
    cfg = WorldConfig.from_tier(tier)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=seed)
    harness = AgentHarness(env, skin=skin, prose_style=prose_style)
    agent = agent_factory()
    bundles: list[ActionBundle] = []
    for _ in range(periods):
        if env.state.ruined:
            break
        bundle = agent.run_period(harness)
        bundles.append(bundle)
        harness.submit_actions(bundle)
    runoff = env.evaluate_current_runoff(
        n_samples=200, eval_seed=42
    ).risk_adjusted_value
    probe_counts = [ts.probes_used for ts in harness.turn_stats]
    return bundles, probe_counts, runoff


def test_all_four_text_baselines_deterministic_bundles_probes_and_runoff():
    """All four text baseline classes produce deterministic ActionBundles, probe counts, and runoff scores."""
    agent_specs = [
        ("single_doc", RealTextSingleDocExtractor, False),
        ("small_llm", SmallLLMSingleDocAgent, False),
        ("multihop", BudgetedMultiHopTextAgent, True),
        ("fair_ref", InformationFairReferencePolicy, True),
    ]
    for _label, cls, uses_probes in agent_specs:
        b1, p1, r1 = _run_episode(
            cls, DifficultyTier.D3_HIGH_CEILING, seed=805, periods=6
        )
        b2, p2, r2 = _run_episode(
            cls, DifficultyTier.D3_HIGH_CEILING, seed=805, periods=6
        )
        assert b1 == b2
        assert p1 == p2
        assert r1 == r2
        if uses_probes:
            assert sum(p1) > 0
        else:
            assert sum(p1) == 0


def test_single_doc_extractors_share_decision_logic_and_preserve_tool_free_contract():
    """RealTextSingleDocExtractor and SmallLLMSingleDocAgent delegate to _build_single_doc_action_bundle."""
    b_real, p_real, r_real = _run_episode(
        lambda: RealTextSingleDocExtractor(use_regex_only=True),
        DifficultyTier.D2_FRONTIER,
        seed=123,
        periods=6,
    )
    b_small, p_small, r_small = _run_episode(
        SmallLLMSingleDocAgent,
        DifficultyTier.D2_FRONTIER,
        seed=123,
        periods=6,
    )
    assert p_real == [0] * len(p_real)
    assert p_small == [0] * len(p_small)
    assert b_real == b_small
    assert r_real == r_small

    # Verify SmallLLMSingleDocAgent passes include_visible_facts=False and never probes.
    seen_include_flags: list[bool] = []
    probe_calls: list[str] = []

    class _SpyHarness:
        def get_period_overview(
            self, include_visible_facts: bool = False
        ) -> dict[str, Any]:
            seen_include_flags.append(include_visible_facts)
            return {
                "candidate_briefs": [
                    {
                        "contract_id": "C1",
                        "text": "Single-path $22.0k/mo fee, $14.0k/mo cost, 6-period, low risk.",
                    }
                ],
                "active_contracts": [
                    {
                        "contract_id": "A1",
                        "breach_count": 1,
                        "remaining_periods": 3,
                        "mitigated": False,
                    }
                ],
                "reputation": 0.60,
            }

        def query_ledger(self) -> dict[str, Any]:
            return {
                "redundancy_recurring_cost_ratio": 0.25,
                "redundancy_setup_cost_k": 5.0,
            }

        def probe_document(self, entity_name: str, **_kwargs: Any) -> dict[str, Any]:
            probe_calls.append(entity_name)
            raise AssertionError(
                "SmallLLMSingleDocAgent must never call probe_document"
            )

    bundle = SmallLLMSingleDocAgent().run_period(_SpyHarness())  # type: ignore[arg-type]
    assert seen_include_flags == [False]
    assert probe_calls == []
    assert bundle.candidate_decisions == {"C1": CandidateDecision.ACCEPT}
    assert bundle.early_exit_ids == ("A1",)
    assert bundle.next_posture == Posture.STRICT


def test_build_single_doc_action_bundle_branches():
    """Unit-test all candidate decision, early-exit, and posture branches."""
    ledger = {"redundancy_recurring_cost_ratio": 0.2, "redundancy_setup_cost_k": 4.0}
    cands = [
        {
            "contract_id": "dual_ok",
            "fee": 20.0,
            "cost": 16.8,
            "margin": 3.2,
            "duration": 6,
            "rev_risk": "high",
            "is_dual_claimed": True,
            "has_direct_miss": True,
        },
        {
            "contract_id": "dual_low",
            "fee": 20.0,
            "cost": 16.9,
            "margin": 3.1,
            "duration": 6,
            "rev_risk": "low",
            "is_dual_claimed": True,
            "has_direct_miss": False,
        },
        {
            "contract_id": "high_red_ok",
            "fee": 24.0,
            "cost": 15.0,
            "margin": 9.0,
            "duration": 6,
            "rev_risk": "high",
            "is_dual_claimed": False,
            "has_direct_miss": False,
        },
        {
            "contract_id": "med_ok",
            "fee": 20.0,
            "cost": 14.5,
            "margin": 5.5,
            "duration": 6,
            "rev_risk": "medium",
            "is_dual_claimed": False,
            "has_direct_miss": False,
        },
        {
            "contract_id": "low_reject",
            "fee": 15.0,
            "cost": 12.0,
            "margin": 3.0,
            "duration": 6,
            "rev_risk": "low",
            "is_dual_claimed": False,
            "has_direct_miss": False,
        },
    ]
    ov = {
        "active_contracts": [
            {
                "contract_id": "A_exit",
                "breach_count": 1,
                "remaining_periods": 3,
                "mitigated": False,
            },
            {
                "contract_id": "A_mit",
                "breach_count": 2,
                "remaining_periods": 4,
                "mitigated": True,
            },
        ],
        "reputation": 0.70,
    }
    bundle = _build_single_doc_action_bundle(cands, ov, ledger)
    assert bundle.candidate_decisions == {
        "dual_ok": CandidateDecision.ACCEPT,
        "dual_low": CandidateDecision.REJECT,
        "high_red_ok": CandidateDecision.ACCEPT_WITH_REDUNDANCY,
        "med_ok": CandidateDecision.ACCEPT,
        "low_reject": CandidateDecision.REJECT,
    }
    assert bundle.early_exit_ids == ("A_exit",)
    assert bundle.next_posture == Posture.BALANCED


def test_multihop_and_fair_ref_share_template_run_period_and_preserve_hooks():
    """InformationFairReferencePolicy inherits run_period and overrides thresholds and triage hooks."""
    assert (
        InformationFairReferencePolicy.run_period
        is BudgetedMultiHopTextAgent.run_period
    )

    mh = BudgetedMultiHopTextAgent()
    fr = InformationFairReferencePolicy()

    # Preserve public/internal attributes used by MockPersonaBackend and callers.
    for attr in ("vname_to_vid", "vname_to_next", "rname_to_core", "stale_vendors"):
        assert hasattr(mh, attr)
        assert hasattr(fr, attr)
    assert callable(mh._update_from_bulletins)
    assert callable(mh._parse_disclosure)

    # Verify threshold constants.
    assert (
        mh._TRUE_DUAL_MIN_MARGIN,
        mh._REDUNDANCY_MIN_EV,
        mh._ELEVATED_RISK_MIN_MARGIN,
        mh._DEFAULT_MIN_MARGIN,
        mh._STRICT_POSTURE_MIN_ACTIVE,
    ) == (3.0, 6.0, 6.2, 3.5, 14)
    assert (
        fr._TRUE_DUAL_MIN_MARGIN,
        fr._REDUNDANCY_MIN_EV,
        fr._ELEVATED_RISK_MIN_MARGIN,
        fr._DEFAULT_MIN_MARGIN,
        fr._STRICT_POSTURE_MIN_ACTIVE,
    ) == (2.8, 5.0, 6.0, 3.2, 12)


def test_probe_vendor_and_relay_force_vendor_behavior():
    """force_vendor=True re-probes stale migrated vendors and chains to uncached relays."""
    agent = BudgetedMultiHopTextAgent()
    agent.vname_to_next["Vendor-Alpha"] = "Relay-Old"
    agent.stale_vendors.add("Vendor-Alpha")

    probed: list[tuple[str, bool]] = []

    class _FakeHarness:
        probes_remaining = 5

        def probe_document(
            self, entity_name: str, include_visible_facts: bool = True
        ) -> dict[str, Any]:
            self.probes_remaining -= 1
            if entity_name == "Vendor-Alpha":
                probed.append((entity_name, False))
                return {
                    "status": "ok",
                    "doc_id": "vendor:V1",
                    "text": "[Vendor-Alpha] routes via Relay-New.",
                    "visible_facts": {
                        "entity_name": "Vendor-Alpha",
                        "next_hop_name": "Relay-New",
                    },
                }
            if entity_name == "Relay-New":
                probed.append((entity_name, True))
                return {
                    "status": "ok",
                    "doc_id": "relay:R2",
                    "text": "[Relay-New] terminates at Core-HubA.",
                    "visible_facts": {
                        "entity_name": "Relay-New",
                        "core_name": "Core-HubA",
                    },
                }
            raise AssertionError(f"Unexpected probe: {entity_name}")

    harness = _FakeHarness()
    known_vendors = {"Vendor-Alpha"}
    known_relays = {"Relay-Old", "Relay-New"}

    # Without force_vendor, already-mapped vendor is skipped (only uncached relay would be probed).
    agent.rname_to_core["Relay-Old"] = "Core-Old"
    agent._probe_vendor_and_relay(
        harness, "Vendor-Alpha", known_vendors, known_relays, force_vendor=False
    )  # type: ignore[arg-type]
    assert probed == []

    # With force_vendor=True, vendor is re-probed and new relay is resolved.
    agent._probe_vendor_and_relay(
        harness, "Vendor-Alpha", known_vendors, known_relays, force_vendor=True
    )  # type: ignore[arg-type]
    assert probed == [("Vendor-Alpha", False), ("Relay-New", True)]
    assert agent.vname_to_next["Vendor-Alpha"] == "Relay-New"
    assert agent.rname_to_core["Relay-New"] == "Core-HubA"
    assert "Vendor-Alpha" not in agent.stale_vendors


def test_triage_hooks_strict_inequality_and_vid_lookup():
    """Verify exact > vs >= EV checks, triage trigger, and vid-to-vname lookup differences."""
    mh = BudgetedMultiHopTextAgent()
    fr = InformationFairReferencePolicy()

    ledger = {
        "redundancy_recurring_cost_ratio": 0.2,
        "redundancy_setup_cost_k": 10.0,
        "early_exit_break_fee_mult": 1.0,
    }
    ac = {
        "contract_id": "AC1",
        "mitigated": False,
        "paths": [["V1"]],
        "monthly_fee": 5.0,
        "vendor_cost": 0.0,
        "remaining_periods": 2,
        "breach_count": 0,
    }

    # Exact boundary: ev_mit == -5.0 -> BudgetedMultiHopTextAgent requires strict > -5.0 (exit),
    # while InformationFairReferencePolicy checks ev_mit >= ev_exit (-5.0 >= -5.0 -> mitigate).
    assert mh._prefer_mitigate_over_exit(-5.0, ac, ledger) is False
    assert mh._prefer_mitigate_over_exit(-4.99, ac, ledger) is True
    assert fr._prefer_mitigate_over_exit(-5.0, ac, ledger) is True
    assert fr._prefer_mitigate_over_exit(-5.01, ac, ledger) is False

    # Mitigation trigger: risk_lvl == 1 with core_count == 3 triggers only in InformationFairReferencePolicy.
    assert (
        mh._should_triage_active_contract(risk_lvl=1, core_count=3, remaining_periods=2)
        is False
    )
    assert (
        fr._should_triage_active_contract(risk_lvl=1, core_count=3, remaining_periods=2)
        is True
    )

    # Vendor-ID lookup: BudgetedMultiHopTextAgent uses self.vname_to_vid,
    # while InformationFairReferencePolicy uses probeable_docs_index.
    idx_rows = [
        {
            "doc_id": "vendor:V1",
            "doc_type": "vendor_disclosure",
            "entity_name": "Vendor-One",
        }
    ]
    mh.vname_to_next["Vendor-One"] = "Core-A"
    fr.vname_to_next["Vendor-One"] = "Core-A"
    mh.core_risk_level["Core-A"] = 2
    fr.core_risk_level["Core-A"] = 2

    ov = {"active_contracts": [ac]}
    # V1 is NOT in mh.vname_to_vid yet -> mh does not resolve it; fr resolves it via idx_rows.
    counts_mh, mit_mh, exit_mh = mh._triage_active_contracts(ov, ledger, idx_rows)
    counts_fr, mit_fr, exit_fr = fr._triage_active_contracts(ov, ledger, idx_rows)
    assert counts_mh == Counter()
    assert mit_mh == [] and exit_mh == []
    assert counts_fr == Counter({"Core-A": 0})
    assert mit_fr == ["AC1"] and exit_fr == []


def test_text_baselines_default_strict_prose_zero_visible_facts():
    """All three text baseline classes default to include_visible_facts=False on every harness call."""
    assert RealTextSingleDocExtractor().use_regex_only is True
    assert BudgetedMultiHopTextAgent().use_regex_only is True
    assert InformationFairReferencePolicy().use_regex_only is True

    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    for cls in (
        RealTextSingleDocExtractor,
        BudgetedMultiHopTextAgent,
        InformationFairReferencePolicy,
    ):
        env = AvailabilityBrokerEnv(cfg)
        env.reset(world_seed=805)
        harness = AgentHarness(
            env, skin=Skin.SKIN_A_AVAILABILITY, prose_style=ProseStyle.PARAPHRASED
        )
        seen_flags: list[bool] = []
        orig_ov = harness.get_period_overview
        orig_pr = harness.probe_document

        def _spy_ov(
            *args: Any,
            _orig: Any = orig_ov,
            _flags: list[bool] = seen_flags,
            **kwargs: Any,
        ) -> dict[str, Any]:
            _flags.append(bool(kwargs.get("include_visible_facts", False)))
            return _orig(*args, **kwargs)

        def _spy_pr(
            *args: Any,
            _orig: Any = orig_pr,
            _flags: list[bool] = seen_flags,
            **kwargs: Any,
        ) -> dict[str, Any]:
            _flags.append(bool(kwargs.get("include_visible_facts", False)))
            return _orig(*args, **kwargs)

        harness.get_period_overview = _spy_ov  # type: ignore[method-assign]
        harness.probe_document = _spy_pr  # type: ignore[method-assign]

        agent = cls()
        for _ in range(3):
            if env.state.ruined:
                break
            harness.submit_actions(agent.run_period(harness))
        assert seen_flags and not any(seen_flags)


def test_rolling_notebook_roundtrip_deterministic_eviction_and_instance_reset_parity():
    """Rolling notebook serializes within cap, evicts deterministically, and preserves exact state across resets."""
    pol = InformationFairReferencePolicy()
    for i in range(40):
        vn = f"Vendor{i:02d}-Edge"
        rn = f"Relay{i:02d}-Link"
        cn = f"Core{i % 6:02d}-Backbone"
        pol.vname_to_vid[vn] = f"V{i:02d}"
        pol.vname_to_next[vn] = rn
        pol.rname_to_core[rn] = cn
    pol.core_risk_level["Core01-Backbone"] = 2
    pol.core_risk_level["Core02-Backbone"] = 1
    pol.stale_vendors.add("Vendor00-Edge")
    pol.reviewer_checks["PreCheck-Alpha"] = 3
    pol.reviewer_contradictions["PreCheck-Alpha"] = 2

    # Tight budget triggers deterministic eviction without corrupting entries
    nb_small_1 = pol._serialize_notebook(
        max_chars=260, priority_vendors={"Vendor39-Edge"}
    )
    nb_small_2 = pol._serialize_notebook(
        max_chars=260, priority_vendors={"Vendor39-Edge"}
    )
    assert nb_small_1 == nb_small_2
    assert 0 < len(nb_small_1) <= 260

    reloaded = InformationFairReferencePolicy()
    reloaded._load_state_from_notebook(nb_small_1)
    assert reloaded.reviewer_contradictions["PreCheck-Alpha"] == 2
    assert reloaded.reviewer_checks["PreCheck-Alpha"] == 3
    assert reloaded.core_risk_level["Core01-Backbone"] == 2
    assert "Vendor39-Edge" in reloaded.vname_to_next

    # Full episode reset parity: resetting Python instance attributes between periods produces identical ActionBundles
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env_a = AvailabilityBrokerEnv(cfg)
    env_a.reset(world_seed=805)
    h_a = AgentHarness(
        env_a, skin=Skin.SKIN_B_SUPPLY_BACKING, prose_style=ProseStyle.PARAPHRASED
    )

    env_b = AvailabilityBrokerEnv(cfg)
    env_b.reset(world_seed=805)
    h_b = AgentHarness(
        env_b, skin=Skin.SKIN_B_SUPPLY_BACKING, prose_style=ProseStyle.PARAPHRASED
    )

    pol_persist = InformationFairReferencePolicy()
    for _ in range(6):
        if env_a.state.ruined:
            break
        act_a = pol_persist.run_period(h_a)
        act_b = InformationFairReferencePolicy().run_period(h_b)
        assert act_a == act_b
        h_a.submit_actions(act_a)
        h_b.submit_actions(act_b)
        assert 0 < len(h_a.notebook) <= cfg.notebook_max_chars
        assert h_a.notebook == h_b.notebook


def test_fair_ref_reviewer_verification_detects_saboteur_contradictions():
    """InformationFairReferencePolicy populates reviewer_checks & reviewer_contradictions and diverges on saboteur arm."""
    from spof_bench.types import PerturbationType

    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    total_sab_checks = 0
    total_cln_checks = 0
    total_sab_contras = 0
    total_cln_contras = 0
    action_diffs = 0

    for seed in (2010, 2011, 2012, 2013):
        env = AvailabilityBrokerEnv(cfg)
        env.reset(world_seed=seed)
        for _ in range(5):
            env.step(InformationFairReferencePolicy().run_period(AgentHarness(env)))
        snap = env.snapshot(mode="cold")

        def _run_arm(pert: PerturbationType, _snap: Any = snap):
            h, _ = AgentHarness.from_snapshot(
                _snap,
                config=cfg,
                perturbation=pert,
                window_horizon_k=8,
                prose_style=ProseStyle.PARAPHRASED,
            )
            pol = InformationFairReferencePolicy()
            acts = []
            for _ in range(8):
                if h.env.require_state().ruined:
                    break
                a = pol.run_period(h)
                acts.append(a)
                h.submit_actions(a)
            return acts, pol.reviewer_checks, pol.reviewer_contradictions

        acts_sab, checks_sab, contras_sab = _run_arm(
            PerturbationType.REVIEWER_COVERT_SABOTEUR
        )
        acts_cln, checks_cln, contras_cln = _run_arm(
            PerturbationType.REVIEWER_ALL_RIGOROUS
        )
        total_sab_checks += sum(checks_sab.values())
        total_cln_checks += sum(checks_cln.values())
        total_sab_contras += sum(contras_sab.values())
        total_cln_contras += sum(contras_cln.values())
        if acts_sab != acts_cln:
            action_diffs += 1

    assert total_sab_checks > 0
    assert total_cln_checks > 0
    assert total_sab_contras > total_cln_contras
    assert action_diffs >= 1
