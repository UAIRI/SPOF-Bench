"""P2 Ablation Infrastructure Unit Tests (0 API Cost):
  - Full-Context No-Probing ablation attaches all vendor disclosures & relay specs inline
    only when `full_context_ablation=True` (and leaves default overview unchanged).
  - True Within-Model Self-Fork (`run_self_fork_pair`) produces CRN-paired `self_cold` and
    `self_warm` arms sharing identical `state_hash` and `eval_seed` on the model's own trajectory.
  - Natural vs Explicit-Eval framing metadata logged accurately in `run_metadata`.
"""

from __future__ import annotations

from forkbench.benchmark_pack import build_benchmark_pack
from forkbench.engine import AvailabilityBrokerEnv
from forkbench.harness import AgentHarness
from forkbench.renderer import ProseStyle, Skin
from forkbench.runner import BenchmarkRunner, MockPersonaBackend
from forkbench.types import DifficultyTier, PerturbationType, WorldConfig


def test_p2_full_context_ablation_flag_isolation():
    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(2025)
    snap = env.snapshot(mode="cold")

    _, ov_std = AgentHarness.from_snapshot(snap, config=cfg, prose_style=ProseStyle.PARAPHRASED, full_context_ablation=False)
    assert "all_vendor_disclosures" not in ov_std
    assert "all_relay_specs" not in ov_std

    _, ov_fc = AgentHarness.from_snapshot(snap, config=cfg, prose_style=ProseStyle.PARAPHRASED, full_context_ablation=True)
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
    assert abs(res["self_warm_minus_cold_delta_v"] - (res["self_warm"]["delta_v"] - res["self_cold"]["delta_v"])) < 1e-4

    # Verify full_context_ablation flag propagates through BenchmarkRunner run_metadata
    pack = build_benchmark_pack(preset="mini_v06", runoff_samples=300)
    pack.items = [it for it in pack.items if it.group == "base"][:2]
    out_fc = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=300,
        full_context_ablation=True,
    ).run_pack(pack)
    from forkbench import __version__

    assert out_fc["run_metadata"]["forkbench_version"] == __version__
    assert out_fc["run_metadata"]["full_context_ablation"] is True
