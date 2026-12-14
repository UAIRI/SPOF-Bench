"""Unit tests for the Unified Decision Model protocol & adapter (`forkbench.decision_model`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.decision_model import (
    DecisionModelBackend,
    MockDecisionClient,
    _analytic_contract_ev,
    _build_verbatim_raw_notebook,
    _parse_candidate_surface,
)
from forkbench.harness import AgentHarness
from forkbench.renderer import ProseStyle, Skin
from forkbench.runner import BenchmarkRunner
from forkbench.types import DifficultyTier, PerturbationType, WorldConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_PACK = REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json"
CORE_PACK = REPO_ROOT / "artifacts" / "forkbench_core_v0.7.json"


def test_surface_parser_matches_all_core_base64_prose_variants() -> None:
    pack = BenchmarkPack.load(CORE_PACK, verify=False)
    base = [it for it in pack.items if it.group == "base"]
    checked = 0
    for it in base:
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        h, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(getattr(it, "prose_style", "canonical")),
        )
        ov = h.get_period_overview(include_visible_facts=True)
        known_vnames = {
            str(r.get("entity_name") or "")
            for r in (ov.get("probeable_docs_index") or [])
            if r.get("doc_type") == "vendor_disclosure" and r.get("entity_name")
        }
        for cb in ov["candidate_briefs"]:
            vf = cb["visible_facts"]
            parsed = _parse_candidate_surface(cb, known_vendor_names=known_vnames)
            assert abs(parsed["monthly_fee"] - float(vf["fee"])) <= 0.06, cb["text"]
            assert abs(parsed["vendor_cost"] - float(vf["cost"])) <= 0.06, cb["text"]
            assert parsed["duration"] == int(vf["duration"]), cb["text"]
            assert parsed["is_dual_claimed"] == bool(vf["is_dual_claimed"]), cb["text"]
            checked += 1
    assert checked >= 300


def test_verbatim_raw_notebook_bounds_and_dedup() -> None:
    ov = {
        "period": 7,
        "rolling_notebook": "[vendor_disclosure:V01] (P6) old text\n[vendor_disclosure:V02] (P6) keep me",
        "prior_handover_memo": "should not override existing notebook",
        "ecosystem_bulletins": [{"doc_id": "bulletin:7:U01", "text": "Util crossed 85%."}],
    }
    probed = [{"doc_id": "vendor_disclosure:V01", "text": "new migrated text"}]
    nb = _build_verbatim_raw_notebook(ov, probed, max_chars=3000)
    assert "old text" not in nb
    assert "new migrated text" in nb
    assert "keep me" in nb
    assert "Util crossed 85%." in nb
    assert len(nb) <= 3000

    # Strict 3000-char cap with long entries
    big_probed = [{"doc_id": f"vendor_disclosure:V{i:02d}", "text": "x" * 500} for i in range(12)]
    nb_capped = _build_verbatim_raw_notebook({"period": 8, "rolling_notebook": "", "ecosystem_bulletins": []}, big_probed, max_chars=3000)
    assert len(nb_capped) <= 3000
    assert "vendor_disclosure:V11" in nb_capped


def test_analytic_ev_monotonicity_in_fail_prob() -> None:
    ev_healthy = _analytic_contract_ev(6, 25.0, 17.0, 0.65, 0.02, 0.80)
    ev_degraded = _analytic_contract_ev(6, 25.0, 17.0, 0.65, 0.38, 0.80)
    assert ev_healthy > 20.0
    assert ev_degraded < -20.0


@pytest.mark.parametrize("mode", ["action_head", "belief_optimizer"])
def test_mock_decision_model_end_to_end_and_replay_parity(tmp_path: Path, mode: str) -> None:
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    pack.items = pack.items[:2]
    backend = DecisionModelBackend(
        client=MockDecisionClient(model_name=f"mock-{mode}", probe_steps=2),
        mode=mode,
        memory_mode="raw_probe_log",
    )
    runner = BenchmarkRunner(backend, save_transcripts=True, runoff_samples=400)
    report = runner.run_pack(pack, max_workers=2)
    assert len(report["items"]) == 2
    for rec in report["items"]:
        assert rec["default_action_periods"] == 0
        assert rec["rejected_tool_calls"] == 0
        assert rec["probes_used"] >= 2
        assert len(rec["transcripts"]) >= 1

    out_json = tmp_path / f"eval_{mode}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            str(MINI_PACK),
            "--eval",
            str(out_json),
            "--allow-subset",
            "--expected-runoff-samples",
            "400",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Replay verification failed:\n{proc.stdout}\n{proc.stderr}"
    assert "[PASS]" in proc.stdout
