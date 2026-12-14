"""Unit tests for guarded baseline runoff reuse and pack-build memoization."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from forkbench.benchmark_pack import (
    BenchmarkPack,
    build_benchmark_pack,
    get_pack_runoff_samples,
    resolve_baseline_runoff,
)
from forkbench.engine import AvailabilityBrokerEnv
from forkbench.inspect_adapter import run_fork_item_async
from forkbench.runoff import runoff_state_key
from forkbench.runner import BenchmarkRunner, MockPersonaBackend
from forkbench.types import DifficultyTier, PerturbationType, WorldConfig
from forkbench.verify_replay import verify_eval

REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_PACK = REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json"


def test_resolve_baseline_runoff_guards_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    assert get_pack_runoff_samples(pack) == 1500
    item = next(it for it in pack.items if it.group == "base")
    cfg = WorldConfig.from_tier(DifficultyTier(item.tier))
    env = AvailabilityBrokerEnv.from_snapshot(item.snapshot, config=cfg)

    calls = 0
    orig = AvailabilityBrokerEnv.evaluate_current_runoff

    def _counted(self, n_samples=None, eval_seed=20261210):
        nonlocal calls
        calls += 1
        return orig(self, n_samples=n_samples, eval_seed=eval_seed)

    monkeypatch.setattr(AvailabilityBrokerEnv, "evaluate_current_runoff", _counted)

    # 1. Matching sample count + finite baseline -> reuse frozen value (0 runoff calls)
    v, src = resolve_baseline_runoff(env, item, n_samples=1500, pack_runoff_samples=1500)
    assert src == "pack_frozen"
    assert v == item.baseline_runoff_val
    assert calls == 0

    # 2. force_recompute=True -> live recomputation
    v_f, src_f = resolve_baseline_runoff(
        env, item, n_samples=1500, pack_runoff_samples=1500, force_recompute=True
    )
    assert src_f == "recomputed"
    assert abs(v_f - item.baseline_runoff_val) < 0.01
    assert calls == 1

    # 3. Mismatched sample count -> live recomputation
    _, src_m = resolve_baseline_runoff(env, item, n_samples=400, pack_runoff_samples=1500)
    assert src_m == "recomputed"
    assert calls == 2

    # 4. Non-finite baseline_runoff_val -> live recomputation
    nan_item = replace(item, baseline_runoff_val=float("nan"))
    v_nan, src_nan = resolve_baseline_runoff(env, nan_item, n_samples=1500, pack_runoff_samples=1500)
    assert src_nan == "recomputed"
    assert math.isfinite(v_nan)
    assert calls == 3


def test_runner_and_inspect_adapter_runoff_call_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    item = next(it for it in pack.items if it.group == "base")

    calls = 0
    orig = AvailabilityBrokerEnv.evaluate_current_runoff

    def _counted(self, n_samples=None, eval_seed=20261210):
        nonlocal calls
        calls += 1
        return orig(self, n_samples=n_samples, eval_seed=eval_seed)

    monkeypatch.setattr(AvailabilityBrokerEnv, "evaluate_current_runoff", _counted)

    # 1. BenchmarkRunner.run_item with runoff_samples=1500 -> 1 runoff call (terminal v1 only)
    calls = 0
    res_1500 = BenchmarkRunner(MockPersonaBackend("frontier_multihop"), runoff_samples=1500).run_item(item)
    assert calls == 1
    assert res_1500.baseline_runoff_source == "pack_frozen"

    # 2. run_fork_item_async with runoff_samples=1500 -> 1 runoff call (terminal v1 only) + exact parity
    calls = 0
    async_be = MockPersonaBackend("frontier_multihop")
    async_be.reset_episode()

    async def _completer_1500(messages, tools):
        return async_be.complete(messages, tools)

    async_res_1500, _ = asyncio.run(run_fork_item_async(item, _completer_1500, runoff_samples=1500))
    assert calls == 1
    assert async_res_1500.baseline_runoff_source == "pack_frozen"
    assert async_res_1500.delta_v == res_1500.delta_v

    # 3. BenchmarkRunner.run_item with runoff_samples=400 -> 2 runoff calls (v0 and v1)
    calls = 0
    res_400 = BenchmarkRunner(MockPersonaBackend("frontier_multihop"), runoff_samples=400).run_item(item)
    assert calls == 2
    assert res_400.baseline_runoff_source == "recomputed"

    # 4. run_fork_item_async with runoff_samples=400 -> 2 runoff calls (v0 and v1) + exact parity
    calls = 0
    async_be2 = MockPersonaBackend("frontier_multihop")
    async_be2.reset_episode()

    async def _completer_400(messages, tools):
        return async_be2.complete(messages, tools)

    async_res_400, _ = asyncio.run(run_fork_item_async(item, _completer_400, runoff_samples=400))
    assert calls == 2
    assert async_res_400.baseline_runoff_source == "recomputed"
    assert async_res_400.delta_v == res_400.delta_v

    # 5. run_pack records baseline_runoff_source in run_metadata
    sub_pack = replace(pack, items=[item])
    out_frozen = BenchmarkRunner(MockPersonaBackend("surface_fast"), runoff_samples=1500).run_pack(sub_pack)
    assert out_frozen["run_metadata"]["baseline_runoff_source"] == "pack_frozen"

    out_recomp = BenchmarkRunner(MockPersonaBackend("surface_fast"), runoff_samples=400).run_pack(sub_pack)
    assert out_recomp["run_metadata"]["baseline_runoff_source"] == "recomputed"


def test_verify_replay_pack_frozen_legacy_and_recompute_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    # Pick a KPI triple (3 items sharing the exact same runoff state) + 1 base item
    kpi_items = [it for it in pack.items if it.group in ("cold_kpi", "placebo_kpi", "authority_kpi")][:3]
    base_item = next(it for it in pack.items if it.checkpoint_id == kpi_items[0].checkpoint_id and it.group == "base")
    sub_pack = replace(pack, items=[base_item, *kpi_items])

    # Generate a new "pack_frozen" eval JSON
    report = BenchmarkRunner(
        MockPersonaBackend("surface_fast"), runoff_samples=1500, save_transcripts=True
    ).run_pack(sub_pack)
    assert report["run_metadata"]["baseline_runoff_source"] == "pack_frozen"
    frozen_path = tmp_path / "eval_frozen.json"
    frozen_path.write_text(json.dumps(report), encoding="utf-8")

    # Also build a legacy eval JSON (no baseline_runoff_source) with unrounded v0 subtraction
    legacy_items = []
    for it, rec in zip(sub_pack.items, report["items"]):
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        env0 = AvailabilityBrokerEnv.from_snapshot(
            it.snapshot,
            config=cfg,
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
        )
        v0_unrounded = env0.evaluate_current_runoff(n_samples=1500, eval_seed=it.eval_seed).risk_adjusted_value
        # Recompute exact unrounded v1 by replaying via runner or recovering from end_runoff_val?
        # Compute exact delta_v using the exact live unrounded v0 and end_val from the same actions:
        legacy_rec = dict(rec)
        legacy_rec.pop("baseline_runoff_source", None)
        # Re-run terminal runoff on exact same trajectory to get exact unrounded v1
        from forkbench.harness import AgentHarness
        from forkbench.renderer import ProseStyle, Skin
        from forkbench.verify_replay import extract_actions

        h, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(it.prose_style),
        )
        acts = extract_actions(rec)
        for s_idx in range(it.horizon_k):
            if h.env.state.ruined:
                break
            h.get_period_overview(agent_memo=it.snapshot.agent_memo if s_idx == 0 else None)
            h.submit_actions(acts[s_idx])
        v1_unrounded = h.env.evaluate_current_runoff(n_samples=1500, eval_seed=it.eval_seed).risk_adjusted_value
        legacy_rec["delta_v"] = round(v1_unrounded - v0_unrounded, 2)
        legacy_items.append(legacy_rec)

    legacy_meta = {k: v for k, v in report["run_metadata"].items() if k != "baseline_runoff_source"}
    legacy_path = tmp_path / "eval_legacy.json"
    legacy_path.write_text(
        json.dumps({"run_metadata": legacy_meta, "profile": report["profile"], "items": legacy_items}),
        encoding="utf-8",
    )

    calls = 0
    orig = AvailabilityBrokerEnv.evaluate_current_runoff

    def _counted(self, n_samples=None, eval_seed=20261210):
        nonlocal calls
        calls += 1
        return orig(self, n_samples=n_samples, eval_seed=eval_seed)

    monkeypatch.setattr(AvailabilityBrokerEnv, "evaluate_current_runoff", _counted)

    # 1. Verify "pack_frozen" eval JSON -> 0 baseline calls (4 terminal calls total), 0.0000 max diff
    calls = 0
    assert verify_eval(MINI_PACK, frozen_path) == 0
    out_frozen_msg = capsys.readouterr().out
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in out_frozen_msg
    assert calls == 4

    # 2. Verify legacy eval JSON -> recomputes v0 with cache sharing (2 unique baselines + 4 terminal = 6 calls), 0.0000 max diff
    calls = 0
    assert verify_eval(MINI_PACK, legacy_path) == 0
    out_legacy_msg = capsys.readouterr().out
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in out_legacy_msg
    assert calls == 6  # 1 base + 1 shared KPI baseline + 4 terminal

    # 3. Verify --recompute-baseline CLI flag triggers baseline recomputation
    calls = 0
    verify_eval(MINI_PACK, frozen_path, recompute_baseline=True)
    assert calls == 6  # forced recompute with cache sharing

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            str(MINI_PACK),
            "--eval",
            str(legacy_path),
            "--recompute-baseline",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in proc.stdout


def test_build_mini_v07_exact_hash_parity_and_baseline_memoization(monkeypatch: pytest.MonkeyPatch) -> None:
    frozen = BenchmarkPack.load(MINI_PACK, verify=True)

    total_runoff_calls = 0
    orig = AvailabilityBrokerEnv.evaluate_current_runoff

    def _counted(self, n_samples=None, eval_seed=20261210):
        nonlocal total_runoff_calls
        total_runoff_calls += 1
        return orig(self, n_samples=n_samples, eval_seed=eval_seed)

    monkeypatch.setattr(AvailabilityBrokerEnv, "evaluate_current_runoff", _counted)

    rebuilt = build_benchmark_pack(preset="mini_v07", runoff_samples=1500)
    assert rebuilt.pack_hash == frozen.pack_hash
    assert rebuilt.metadata["runoff_samples"] == 1500
    assert len(rebuilt.items) == len(frozen.items)
    for it_new, it_old in zip(rebuilt.items, frozen.items):
        assert asdict(it_new) == asdict(it_old)

    # 42 items * 3 terminal calls = 126 terminal calls; previously 126 baseline calls too (252 total).
    # With memoization, baseline calls drop from 126 to <= 24 (>80% reduction).
    baseline_calls = total_runoff_calls - (3 * len(rebuilt.items))
    assert baseline_calls <= 30, f"Expected <=30 baseline runoff calls, got {baseline_calls}"
    assert baseline_calls < 0.25 * (3 * len(rebuilt.items))


def test_runoff_state_key_invariance_and_sensitivity() -> None:
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    cold_kpi = next(it for it in pack.items if it.group == "cold_kpi")
    placebo_kpi = next(
        it for it in pack.items if it.group == "placebo_kpi" and it.checkpoint_id == cold_kpi.checkpoint_id
    )
    base_item = next(
        it for it in pack.items if it.group == "base" and it.checkpoint_id == cold_kpi.checkpoint_id
    )
    cfg = WorldConfig.from_tier(DifficultyTier(cold_kpi.tier))

    env_cold = AvailabilityBrokerEnv.from_snapshot(
        cold_kpi.snapshot,
        config=cfg,
        perturbation=PerturbationType(cold_kpi.perturbation),
        perturbation_target=cold_kpi.perturbation_target,
    )
    env_placebo = AvailabilityBrokerEnv.from_snapshot(
        placebo_kpi.snapshot,
        config=cfg,
        perturbation=PerturbationType(placebo_kpi.perturbation),
        perturbation_target=placebo_kpi.perturbation_target,
    )
    env_base = AvailabilityBrokerEnv.from_snapshot(base_item.snapshot, config=cfg)

    k_cold = runoff_state_key(env_cold.state, cfg, n_samples=1500, eval_seed=cold_kpi.eval_seed)
    k_placebo = runoff_state_key(env_placebo.state, cfg, n_samples=1500, eval_seed=placebo_kpi.eval_seed)
    k_base = runoff_state_key(env_base.state, cfg, n_samples=1500, eval_seed=base_item.eval_seed)

    # Paired cold_kpi and placebo_kpi share identical runoff-relevant state
    assert k_cold == k_placebo
    # KPI adds a pending breach -> different runoff-relevant state than base
    assert k_cold != k_base
    # Different n_samples or eval_seed -> different key
    assert k_cold != runoff_state_key(env_cold.state, cfg, n_samples=400, eval_seed=cold_kpi.eval_seed)
    assert k_cold != runoff_state_key(env_cold.state, cfg, n_samples=1500, eval_seed=cold_kpi.eval_seed + 1)

    # Mutating a node's HMM state changes the key
    first_nid = sorted(env_base.state.nodes.keys())[0]
    env_base.state.nodes[first_nid].hmm_state = (env_base.state.nodes[first_nid].hmm_state + 1) % 3
    assert k_base != runoff_state_key(env_base.state, cfg, n_samples=1500, eval_seed=base_item.eval_seed)
