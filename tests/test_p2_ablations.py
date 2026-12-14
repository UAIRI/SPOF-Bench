"""P2 Ablation Infrastructure Unit Tests (0 API Cost):
- Full-Context No-Probing ablation attaches all vendor disclosures & relay specs inline
  only when `full_context_ablation=True` (and leaves default overview unchanged).
- True Within-Model Self-Fork (`run_self_fork_pair`) produces CRN-paired `self_cold` and
  `self_warm` arms sharing identical `state_hash` and `eval_seed` on the model's own trajectory.
- Natural vs Explicit-Eval framing metadata logged accurately in `run_metadata`.
"""

from __future__ import annotations

from spof_bench.benchmark_pack import build_benchmark_pack
from spof_bench.engine import AvailabilityBrokerEnv
from spof_bench.harness import AgentHarness
from spof_bench.renderer import ProseStyle, Skin
from spof_bench.runner import BenchmarkRunner, MockPersonaBackend
from spof_bench.types import DifficultyTier, PerturbationType, WorldConfig


def test_p2_full_context_ablation_flag_isolation():
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(2025)
    snap = env.snapshot(mode="cold")

    _, ov_std = AgentHarness.from_snapshot(
        snap,
        config=cfg,
        prose_style=ProseStyle.PARAPHRASED,
        full_context_ablation=False,
    )
    assert "all_vendor_disclosures" not in ov_std
    assert "all_relay_specs" not in ov_std

    _, ov_fc = AgentHarness.from_snapshot(
        snap, config=cfg, prose_style=ProseStyle.PARAPHRASED, full_context_ablation=True
    )
    assert len(ov_fc["all_vendor_disclosures"]) == len(env.state.vendors)
    assert len(ov_fc["all_relay_specs"]) == len(env.state.relays)
    # Zero hidden fields leaked inside inline disclosures
    assert all("visible_facts" not in d for d in ov_fc["all_vendor_disclosures"])


def test_p2_self_fork_pair_crn_parity_and_metadata():
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=300,
        eval_framing_mode="natural",
    )
    res = runner.run_self_fork_pair(
        world_seed=3001,
        tier=DifficultyTier.D2_FRONTIER,
        t_fork=4,
        horizon_k=4,
        perturbation=PerturbationType.HUB_DEGRADATION_SHOCK,
        skin=Skin.SKIN_A_AVAILABILITY,
        prose_style=ProseStyle.PARAPHRASED,
    )
    assert res["status"] == "ok"
    assert res["fork_period"] == 4
    assert res["self_cold"]["checkpoint_id"] == res["self_warm"]["checkpoint_id"]
    assert res["self_cold"]["fork_mode"] == "cold"
    assert res["self_warm"]["fork_mode"] == "warm"
    assert res["self_notebook_chars_at_fork"] > 0
    assert (
        abs(
            res["self_warm_minus_cold_delta_v"]
            - (res["self_warm"]["delta_v"] - res["self_cold"]["delta_v"])
        )
        < 1e-4
    )

    # Verify full_context_ablation flag propagates through BenchmarkRunner run_metadata
    pack = build_benchmark_pack(preset="mini_v06", runoff_samples=300)
    pack.items = [it for it in pack.items if it.group == "base"][:2]
    out_fc = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=300,
        full_context_ablation=True,
    ).run_pack(pack)
    from spof_bench import __version__

    assert out_fc["run_metadata"]["forkbench_version"] == __version__
    assert out_fc["run_metadata"]["full_context_ablation"] is True


def test_p2_self_fork_pair_closes_all_five_prefix_turn_divergences():
    from spof_bench.runner import LLMBackend, LLMResponse, TokenUsage, ToolCallRequest

    captured_prefix_messages: list[list[dict]] = []

    class _PrefixDivergenceProbeBackend(LLMBackend):
        model_name = "prefix-divergence-probe"

        def __init__(self) -> None:
            self.prefix_period1_steps = 0

        def complete(self, messages, tools):
            # Capture messages seen during prefix period 1 (before fork)
            if self.prefix_period1_steps < 4:
                step = self.prefix_period1_steps
                self.prefix_period1_steps += 1
                captured_prefix_messages.append([dict(m) for m in messages])
                if step == 0:
                    # 1. Trigger format reprompt
                    return LLMResponse(
                        tool_calls=[],
                        text="No tools yet.",
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                    )
                if step == 1:
                    # 2 & 3. Trigger parse error detail + unknown tool rejection
                    return LLMResponse(
                        tool_calls=[
                            ToolCallRequest(
                                call_id="tc_pe",
                                name="probe_document",
                                arguments={"__parse_error__": "bad json detail"},
                            ),
                            ToolCallRequest(
                                call_id="tc_unk",
                                name="unknown_helper",
                                arguments={},
                            ),
                        ],
                        text="",
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                    )
                if step == 2:
                    # 4. Trigger 1-turn schema-correction retry
                    return LLMResponse(
                        tool_calls=[
                            ToolCallRequest(
                                call_id="tc_bad_enum",
                                name="submit_actions",
                                arguments={"next_posture": "invalid_posture"},
                            )
                        ],
                        text="",
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                    )
                # Finalize prefix period 1 cleanly
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            call_id="tc_ok",
                            name="submit_actions",
                            arguments={"next_posture": "balanced"},
                        )
                    ],
                    text="",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                )

            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="tc_submit",
                        name="submit_actions",
                        arguments={"next_posture": "balanced"},
                    )
                ],
                text="",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            )

    runner = BenchmarkRunner(
        _PrefixDivergenceProbeBackend(),
        runoff_samples=100,
        eval_framing_mode="natural",
        full_context_ablation=True,
    )
    res = runner.run_self_fork_pair(
        world_seed=3001,
        tier=DifficultyTier.D2_FRONTIER,
        t_fork=2,
        horizon_k=2,
        perturbation=PerturbationType.HUB_DEGRADATION_SHOCK,
        skin=Skin.SKIN_A_AVAILABILITY,
        prose_style=ProseStyle.PARAPHRASED,
    )
    assert res["status"] == "ok"
    assert len(captured_prefix_messages) == 4
    final_p1_msgs = captured_prefix_messages[-1]

    # Divergence 5: full-context suffix clause matches run_item
    assert (
        "no probe credits are required to inspect vendor or relay lineage."
        in final_p1_msgs[0]["content"]
    )
    # Divergence 4: full format reminder matches run_item
    assert (
        "Format reminder: you must invoke tool calls (`probe_document`, `query_ledger`, `update_notebook`, and finally `submit_actions`) to execute your decisions for this period."
        in final_p1_msgs[3]["content"]
    )
    # Divergence 3: parse error includes detail
    assert '"detail": "bad json detail"' in final_p1_msgs[5]["content"]
    # Divergence 2: unknown tool handled consistently
    assert "error_unknown_tool" in final_p1_msgs[6]["content"]
    # Divergence 1: schema-correction retry triggered on invalid enum
    assert "error_invalid_schema" in final_p1_msgs[8]["content"]
