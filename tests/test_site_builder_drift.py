"""Regression tests for scripts/build_site_data.py and CI drift verification (--check)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = REPO_ROOT / "scripts" / "build_site_data.py"


def _load_builder_module():
    spec = importlib.util.spec_from_file_location("build_site_data", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy_check_workspace(tmp_path: Path) -> Path:
    rel_files = [
        "site/data/benchmark_data.json",
        "site/data/replays_data.json",
        "site/data/play_challenge.json",
        "site/index.html",
        "site/replays.html",
        "docs/protocol.md",
        "README.md",
        "results/leaderboard_v0.7.json",
    ]
    for rel in rel_files:
        src = REPO_ROOT / rel
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return tmp_path


def test_build_site_data_check_passes_on_repo() -> None:
    res = subprocess.run(
        [sys.executable, str(BUILDER_PATH), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"--check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "[OK] Zero drift verified" in res.stdout


def test_all_verified_models_and_unified_mitigate_active() -> None:
    bd = json.loads((REPO_ROOT / "site/data/benchmark_data.json").read_text(encoding="utf-8"))
    models = bd["v07_models"]
    keys = [m["key"] for m in models]

    assert len(models) == 11
    assert "clef-2-dm" in keys
    assert sum(1 for m in models if m.get("is_decision_model")) == 5
    assert sum(1 for m in models if not m.get("is_decision_model")) == 6

    for m in models:
        all_split = m["splits"]["all"]
        assert m["mitigate_active"] == all_split["mitigate_active"], (
            f"{m['key']} top-level mitigate_active != splits.all.mitigate_active"
        )
        assert m["early_exits"] == all_split["early_exits"], (
            f"{m['key']} top-level early_exits != splits.all.early_exits"
        )


def test_replays_data_completeness_size_and_ground_truth() -> None:
    rd_path = REPO_ROOT / "site/data/replays_data.json"
    assert rd_path.stat().st_size < 3_000_000

    rd = json.loads(rd_path.read_text(encoding="utf-8"))
    replays = rd["replays"]
    assert len(replays) >= 4

    for rep in replays:
        assert len(rep["models"]) == 11, f"{rep['item_id']} missing models"
        assert "clef-2-dm" in rep["models"]
        assert rep["round_context"], f"{rep['item_id']} missing round_context"
        for pkey, ctx in rep["round_context"].items():
            assert "bulletins" in ctx
            assert "probed_docs" in ctx
            assert "contracts" in ctx and len(ctx["contracts"]) > 0
            for ct in ctx["contracts"]:
                assert "apparent_cut" in ct
                assert "true_cut" in ct
                assert "upstream_state" in ct

    game51 = next(r for r in replays if r["item_id"] == "CORE_V07_051_D3_BASE")
    assert "+$121.75k" in game51["headline"]
    assert "-$517.32k" in game51["headline"]


def test_play_challenge_includes_decision_models_and_delta_v() -> None:
    pc = json.loads((REPO_ROOT / "site/data/play_challenge.json").read_text(encoding="utf-8"))
    benchmarks = pc["model_benchmarks"]
    assert len(benchmarks) == 11
    assert sum(1 for b in benchmarks if b.get("is_decision_model")) == 5
    assert any(b["key"] == "clef-2-dm" for b in benchmarks)

    for cand in pc["candidates"]:
        dv_map = cand["delta_v_by_decision"]
        assert set(dv_map.keys()) == {"accept", "accept_with_redundancy", "reject"}
        assert dv_map["reject"] == 0.0

    for bm in benchmarks:
        assert isinstance(bm["round_delta_v"], (int, float))
        assert isinstance(bm["offer_delta_v"], dict)
        assert len(bm["offer_delta_v"]) == len(pc["candidates"])


@pytest.mark.parametrize(
    "mutation",
    ["readme_model_count", "readme_game51_score", "index_ranking", "mitigate_active_mismatch"],
)
def test_drift_check_fails_on_stale_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    ws = _copy_check_workspace(tmp_path)
    monkeypatch.chdir(ws)
    builder = _load_builder_module()

    assert builder.verify_site_artifacts() == 0

    if mutation == "readme_model_count":
        p = ws / "README.md"
        orig = p.read_text(encoding="utf-8")
        mut = orig.replace("11 Verified Models", "9 Verified Models")
        assert mut != orig
        p.write_text(mut, encoding="utf-8")
    elif mutation == "readme_game51_score":
        p = ws / "README.md"
        orig = p.read_text(encoding="utf-8")
        mut = orig.replace("+$121.8k", "+$114.6k")
        assert mut != orig
        p.write_text(mut, encoding="utf-8")
    elif mutation == "index_ranking":
        p = ws / "site/index.html"
        orig = p.read_text(encoding="utf-8")
        mut = orig.replace("Gemini 4 Neon (Med)", "Stale Model Name")
        assert mut != orig
        p.write_text(mut, encoding="utf-8")
    elif mutation == "mitigate_active_mismatch":
        p = ws / "site/data/benchmark_data.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["v07_models"][0]["mitigate_active"] += 5
        p.write_text(json.dumps(data), encoding="utf-8")

    assert builder.verify_site_artifacts() == 1


def test_site_js_preserves_safe_color_xss_hardening() -> None:
    """Ensure PR #4 safeColor XSS hardening is preserved in replays.js and play.js."""
    for rel in ("site/assets/replays.js", "site/assets/play.js"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "safeColor" in src, f"{rel} must import and use safeColor"
        assert "${m.color}" not in src, f"Raw m.color interpolation found in {rel}"
        assert "${tg.m.color}" not in src, f"Raw tg.m.color interpolation found in {rel}"


def test_replays_js_handles_uppercase_upstream_state() -> None:
    """Ensure replays.js normalizes upstream_state case-insensitively (OUTAGE/WATCH/HEALTHY)."""
    src = (REPO_ROOT / "site/assets/replays.js").read_text(encoding="utf-8")
    assert 'String(ct.upstream_state || "").toLowerCase()' in src
    assert 'String(a.upstream_state || "").toLowerCase()' in src
    assert 'ct.upstream_state === "outage"' not in src
    assert 'ct.upstream_state === "watch"' not in src

