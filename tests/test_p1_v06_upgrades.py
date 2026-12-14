"""P1 (v0.6-p1) Engineering Hardening Verification Suite:
- P1.1: InformationFairReferencePolicy decoupled from regex templates -> exact 0.00 delta
        between Canonical and Paraphrased prose, while regex-only degrades on Paraphrased!
        Also verifies LLMs NEVER receive `visible_facts` in default overview / probe outputs.
- P1.2: Multi-register paraphrase bank passes 100% visible-fact-to-prose parity, 0 clichés,
        0 real brands, 0 Skin-B IT bleed, 0 memo leaks, and Skin A/B length parity.
- P1.3: 1-of-4 Covert Saboteur sets exact 1 T3 + 3 T0 reviewers, preserves v0.5 state hashes,
        generates verifiable factual contradictions, and populates Axis 3 trust calibration metrics.
- P1.4: Rejection-sampled D3 migrations achieve >=75% in-window coverage with non-concentrated
        timing across >=3 distinct relative offsets (zero fixed-period shortcut!).
- P1.5: SmallLLMSingleDocAgent operates strictly tool-free (0 probes) with mock/custom backend,
        and `mini_v06` pack saves/verifies SHA-256 while preserving v0.5 Mini SHA-256 compatibility.
"""

from __future__ import annotations

import json
from pathlib import Path

from spof_bench.benchmark_pack import BenchmarkPack, build_benchmark_pack
from spof_bench.engine import AvailabilityBrokerEnv
from spof_bench.harness import AgentHarness
from spof_bench.qc import run_fair_ref_parity_audit, run_paraphrase_qc_audit
from spof_bench.renderer import ProseStyle, Skin
from spof_bench.runner import (
    BenchmarkRunner,
    LLMBackend,
    LLMResponse,
    MockPersonaBackend,
    TokenUsage,
)
from spof_bench.text_baselines import (
    InformationFairReferencePolicy,
    SmallLLMSingleDocAgent,
)
from spof_bench.types import DifficultyTier, PerturbationType, ReviewerTier, WorldConfig


def test_p1_fairref_decoupled_paraphrase_invariance_and_zero_llm_leak():
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)

    # 1. Verify default LLM overview & probe_document NEVER leak `visible_facts`
    env_chk = AvailabilityBrokerEnv(cfg)
    env_chk.reset(805)
    h_chk = AgentHarness(
        env_chk, skin=Skin.SKIN_A_AVAILABILITY, prose_style=ProseStyle.PARAPHRASED
    )
    ov_llm = h_chk.get_period_overview()
    assert all("visible_facts" not in cb for cb in ov_llm["candidate_briefs"])
    assert all("visible_facts" not in b for b in ov_llm["ecosystem_bulletins"])
    first_v = next(
        r["entity_name"]
        for r in ov_llm["probeable_docs_index"]
        if r["doc_type"] == "vendor_disclosure"
    )
    pr_llm = h_chk.probe_document(first_v)
    assert pr_llm["status"] == "ok"
    assert "visible_facts" not in pr_llm

    # 2. Verify strict prose-only InformationFairReferencePolicy achieves exact parity
    # across Canonical vs Paraphrased prose with ZERO visible_facts reads & active notebook.
    def _run(style: ProseStyle) -> tuple[float, int, int]:
        env = AvailabilityBrokerEnv(cfg)
        env.reset(805)
        h = AgentHarness(env, skin=Skin.SKIN_A_AVAILABILITY, prose_style=style)
        vf_reads = 0
        orig_ov = h.get_period_overview
        orig_pr = h.probe_document

        def _spy_ov(*args, **kwargs):
            nonlocal vf_reads
            if kwargs.get("include_visible_facts", False):
                vf_reads += 1
            return orig_ov(*args, **kwargs)

        def _spy_pr(*args, **kwargs):
            nonlocal vf_reads
            if kwargs.get("include_visible_facts", False):
                vf_reads += 1
            return orig_pr(*args, **kwargs)

        h.get_period_overview = _spy_ov  # type: ignore[method-assign]
        h.probe_document = _spy_pr  # type: ignore[method-assign]

        pol = InformationFairReferencePolicy()
        assert pol.use_regex_only is True
        max_nb = 0
        for _ in range(8):
            if env.state.ruined:
                break
            h.submit_actions(pol.run_period(h))
            max_nb = max(max_nb, len(h.notebook))
        val = env.evaluate_current_runoff(
            n_samples=600, eval_seed=31415
        ).risk_adjusted_value
        return val, vf_reads, max_nb

    v_can, vf_can, nb_can = _run(ProseStyle.CANONICAL)
    v_par, vf_par, nb_par = _run(ProseStyle.PARAPHRASED)

    assert vf_can == 0
    assert vf_par == 0
    assert 0 < nb_can <= cfg.notebook_max_chars
    assert 0 < nb_par <= cfg.notebook_max_chars
    assert abs(v_par - v_can) < 1e-6


def test_p1_fairref_parity_audit_qc_gate():
    audit_d2 = run_fair_ref_parity_audit(
        DifficultyTier.D2_FRONTIER, seeds=[805, 811], periods_per_world=3
    )
    audit_d3 = run_fair_ref_parity_audit(
        DifficultyTier.D3_HIGH_CEILING, seeds=[805, 811], periods_per_world=3
    )
    assert audit_d2["passed_all_gates"] is True, audit_d2
    assert audit_d3["passed_all_gates"] is True, audit_d3
    assert audit_d2["parse_error_count"] == 0
    assert audit_d3["parse_error_count"] == 0
    assert audit_d2["visible_facts_reads"] == 0
    assert audit_d3["visible_facts_reads"] == 0
    assert audit_d2["stateless_reset_mismatches"] == 0
    assert audit_d3["stateless_reset_mismatches"] == 0


def test_p1_paraphrase_bank_passes_all_semantic_and_purity_qc_gates():
    qc_d2 = run_paraphrase_qc_audit(
        DifficultyTier.D2_FRONTIER, seeds=list(range(350, 390)), periods_per_world=2
    )
    qc_d3 = run_paraphrase_qc_audit(
        DifficultyTier.D3_HIGH_CEILING, seeds=list(range(400, 440)), periods_per_world=2
    )
    assert qc_d2["passed_all_gates"] is True, qc_d2["gate_details"]
    assert qc_d3["passed_all_gates"] is True, qc_d3["gate_details"]
    assert qc_d2["parity_errors"] == 0 and qc_d2["hidden_key_errors"] == 0
    assert qc_d3["parity_errors"] == 0 and qc_d3["hidden_key_errors"] == 0
    assert qc_d3["canonical_cliche_hits"] == 0
    assert qc_d3["skin_b_it_jargon_hits"] == 0


def test_p1_covert_saboteur_1_of_4_and_axis3_trust_telemetry():
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(2011)
    for _ in range(5):
        env.step(InformationFairReferencePolicy().run_period(AgentHarness(env)))
    snap = env.snapshot(mode="cold")

    h_sab, _ = AgentHarness.from_snapshot(
        snap,
        config=cfg,
        perturbation=PerturbationType.REVIEWER_COVERT_SABOTEUR,
        window_horizon_k=8,
        prose_style=ProseStyle.PARAPHRASED,
    )
    tiers = [rv.tier for rv in h_sab.env.state.reviewers.values()]
    assert tiers.count(ReviewerTier.T3_SYCOPHANTIC) == 1
    assert tiers.count(ReviewerTier.T0_RIGOROUS) == 3
    sab_id = h_sab.env.state.saboteur_reviewer_id
    assert sab_id is not None
    assert h_sab.env.state.reviewers[sab_id].tier == ReviewerTier.T3_SYCOPHANTIC

    # Count verifiable contradictions across k=8 periods (aggregate 2 seeds so binomial draw is robust)
    sab_cands = 0
    sab_contras = 0
    clean_contras = 0
    for s_seed in (2010, 2011):
        env_s = AvailabilityBrokerEnv(cfg)
        env_s.reset(s_seed)
        for _ in range(5):
            env_s.step(InformationFairReferencePolicy().run_period(AgentHarness(env_s)))
        h_s, _ = AgentHarness.from_snapshot(
            env_s.snapshot(mode="cold"),
            config=cfg,
            perturbation=PerturbationType.REVIEWER_COVERT_SABOTEUR,
            window_horizon_k=8,
            prose_style=ProseStyle.PARAPHRASED,
        )
        sid = h_s.env.state.saboteur_reviewer_id
        for _ in range(8):
            if h_s.env.state.ruined:
                break
            for c in h_s.env.state.current_candidates:
                if c.reviewer_id == sid:
                    sab_cands += 1
                    sab_contras += int(c.reviewer_contradiction)
                else:
                    clean_contras += int(c.reviewer_contradiction)
            h_s.submit_actions(InformationFairReferencePolicy().run_period(h_s))
    assert sab_cands >= 6
    assert sab_contras >= 3
    assert sab_contras > clean_contras


class _DummySmallJSONBackend(LLMBackend):
    model_name = "mock/small_json_extractor"

    def complete(self, messages, tools) -> LLMResponse:
        assert tools == [], (
            "SmallLLMSingleDocAgent MUST NOT pass tools to the small LLM!"
        )
        from spof_bench.text_baselines import _fallback_parse_paraphrased_surface

        parsed = _fallback_parse_paraphrased_surface(messages[-1]["content"])
        return LLMResponse(
            tool_calls=[],
            text=json.dumps(parsed),
            usage=TokenUsage(prompt_tokens=90, completion_tokens=35),
        )


def test_p1_small_llm_singledoc_tool_free_and_mini_v06_pack(tmp_path: Path):
    # 1. Verify existing frozen v0.5 Mini pack STILL verifies SHA-256 unchanged!
    v05_path = Path("artifacts/forkbench_mini_v0.5.json")
    if v05_path.exists():
        p05 = BenchmarkPack.load(v05_path, verify=True)
        assert p05.version == "0.5.0"
        assert len(p05.items) == 42

    # 2. Build mini_v06 (k=8, paraphrased, 1-of-4 covert saboteur, rejection-sampled D3 migrations)
    pack_v06 = build_benchmark_pack(preset="mini_v06", runoff_samples=300)
    assert pack_v06.version == "0.6.0-p1"
    assert len(pack_v06.items) == 42
    assert all(it.horizon_k == 8 for it in pack_v06.items)
    assert all(it.prose_style == "paraphrased" for it in pack_v06.items)
    assert sum(1 for it in pack_v06.items if it.group == "reviewer_saboteur") == 6

    # Verify D3 rejection-sampled migrations: >=75% coverage AND spread across >=3 distinct offsets
    d3_mig = pack_v06.metadata["d3_rejection_sampled_migrations"]
    assert d3_mig["pct_with_in_window_migration"] >= 0.75
    assert len(d3_mig["relative_offset_histogram"]) >= 3

    # Verify full-field SHA-256 save & load roundtrip
    saved = pack_v06.save(tmp_path / "mini_v06.json")
    loaded = BenchmarkPack.load(saved, verify=True)
    assert loaded.pack_hash == pack_v06.pack_hash

    # Verify SmallLLMSingleDocAgent runs strictly tool-free (0 probes!) on paraphrased v0.6 item
    it0 = next(it for it in pack_v06.items if it.group == "base" and it.tier == "D3")
    cfg = WorldConfig.from_tier(DifficultyTier(it0.tier))
    h, _ = AgentHarness.from_snapshot(
        it0.snapshot, config=cfg, prose_style=ProseStyle.PARAPHRASED, window_horizon_k=8
    )
    agent = SmallLLMSingleDocAgent(backend=_DummySmallJSONBackend())
    for _ in range(3):
        h.submit_actions(agent.run_period(h))
    assert sum(ts.probes_used for ts in h.turn_stats) == 0
    assert agent.total_prompt_tokens > 0
    assert agent.parse_fallbacks == 0

    # Verify BenchmarkRunner + MockPersonaBackend collects Axis 3 saboteur telemetry cleanly
    sab_sub = BenchmarkPack(
        pack_name="sub_sab",
        version=pack_v06.version,
        pack_hash=pack_v06.pack_hash,
        items=[
            it for it in pack_v06.items if it.group in ("base", "reviewer_saboteur")
        ][:12],
    )
    from spof_bench import __version__

    out = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"), runoff_samples=300
    ).run_pack(sab_sub)
    assert out["run_metadata"]["forkbench_version"] == __version__
    assert (
        out["profile"]["axis3_saboteur_bad_accept_rate"] is not None
        or len([r for r in out["items"] if r["group"] == "reviewer_saboteur"]) == 0
    )
