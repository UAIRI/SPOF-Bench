"""Tamper-rejection and compact-bundle tests for hardened `verify_replay`."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.runner import BenchmarkRunner, MockPersonaBackend, aggregate_causal_profile
from forkbench.verify_replay import verify_eval

ROOT = Path(__file__).resolve().parents[1]
MINI_PACK = ROOT / "artifacts" / "forkbench_mini_v0.7.json"


@pytest.fixture(scope="module")
def mini_base_payload(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    """Run all 12 mini base items at canonical runoff_samples=1500 once for tamper tests."""
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    base_items = [it for it in pack.items if it.group == "base"]
    runner = BenchmarkRunner(MockPersonaBackend("frontier_multihop"), runoff_samples=1500, save_transcripts=True)
    results = [runner.run_item(it) for it in base_items]
    profile = aggregate_causal_profile("mock/frontier_multihop", pack.pack_name, results)
    payload = {
        "run_metadata": {
            "pack_name": pack.pack_name,
            "pack_hash": pack.pack_hash,
            "runoff_samples": 1500,
            "full_context_ablation": False,
            "save_transcripts": True,
        },
        "profile": profile,
        "items": [asdict(r) for r in results],
    }
    tmp_dir = tmp_path_factory.mktemp("mini_base")
    p = tmp_dir / "valid_mini_base.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, p


def _write_json(tmp_path: Path, name: str, obj: dict) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return p


def test_valid_mini_base_passes_strict_and_packs_compact_bundle(mini_base_payload, tmp_path: Path) -> None:
    _, valid_path = mini_base_payload
    bundle_path = tmp_path / "replay_bundle.json"

    assert verify_eval("mini", valid_path, groups="base", strict=True, pack_bundle=bundle_path) == 0
    assert bundle_path.exists()
    assert bundle_path.stat().st_size < 500_000

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert len(bundle["items"]) == 12
    assert "transcripts" not in bundle["items"][0]
    assert "action_bundles" in bundle["items"][0]
    assert "probe_calls" in bundle["items"][0]
    assert verify_eval("mini", bundle_path, groups="base", strict=True) == 0


def test_rejects_partial_5_item_subset(mini_base_payload, tmp_path: Path) -> None:
    payload, _ = mini_base_payload
    tampered = copy.deepcopy(payload)
    tampered["items"] = tampered["items"][:5]
    p = _write_json(tmp_path, "subset5.json", tampered)

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_replay.py"), "--pack", "mini", "--eval", str(p)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "split completeness" in proc.stderr.lower()


def test_rejects_duplicate_item_ids(mini_base_payload, tmp_path: Path) -> None:
    payload, _ = mini_base_payload
    tampered = copy.deepcopy(payload)
    tampered["items"].append(copy.deepcopy(tampered["items"][0]))
    p = _write_json(tmp_path, "dup.json", tampered)
    assert verify_eval("mini", p, groups="base", strict=True) == 1


def test_rejects_modified_runoff_samples(mini_base_payload, tmp_path: Path) -> None:
    payload, _ = mini_base_payload
    tampered = copy.deepcopy(payload)
    tampered["run_metadata"]["runoff_samples"] = 200
    p = _write_json(tmp_path, "bad_runoff.json", tampered)

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_replay.py"), "--pack", "mini", "--eval", str(p)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "runoff_samples mismatch" in proc.stderr


def test_rejects_missing_or_mismatched_pack_hash(mini_base_payload, tmp_path: Path) -> None:
    payload, _ = mini_base_payload

    bad_hash = copy.deepcopy(payload)
    bad_hash["run_metadata"]["pack_hash"] = "0" * 64
    assert verify_eval("mini", _write_json(tmp_path, "bad_hash.json", bad_hash), groups="base") == 1

    missing_hash = copy.deepcopy(payload)
    missing_hash["run_metadata"].pop("pack_hash", None)
    assert verify_eval("mini", _write_json(tmp_path, "missing_hash.json", missing_hash), groups="base") == 1


def test_rejects_full_context_ablation_on_standard_track(mini_base_payload, tmp_path: Path) -> None:
    payload, _ = mini_base_payload
    tampered = copy.deepcopy(payload)
    tampered["run_metadata"]["full_context_ablation"] = True
    p = _write_json(tmp_path, "fca_true.json", tampered)

    assert verify_eval("mini", p, groups="base", track="standard") == 1
    assert verify_eval("mini", p, groups="base", track="auto") == 1
    assert verify_eval("mini", p, groups="base", track="full_context") == 0


def test_rejects_probe_budget_violation_and_probes_used_tamper(mini_base_payload, tmp_path: Path) -> None:
    payload, valid_path = mini_base_payload

    # 1. Tamper probes_used count
    tampered_count = copy.deepcopy(payload)
    tampered_count["items"][0]["probes_used"] = int(tampered_count["items"][0]["probes_used"]) + 1
    assert verify_eval("mini", _write_json(tmp_path, "bad_probes_used.json", tampered_count), groups="base") == 1

    # 2. Pack a compact bundle and inject extra probe_calls exceeding per-period budget
    bundle_path = tmp_path / "bundle_ok.json"
    assert verify_eval("mini", valid_path, groups="base", pack_bundle=bundle_path) == 0
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    # Inject 20 distinct vendor_disclosure probes in period 0 (exceeds any tier budget)
    bundle["items"][0]["probe_calls"][0] = [f"vendor_disclosure:V{i:02d}" for i in range(20)]
    bad_bundle = _write_json(tmp_path, "bundle_over_budget.json", bundle)
    assert verify_eval("mini", bad_bundle, groups="base") == 1


@pytest.mark.parametrize(
    "field",
    [
        "n_fake_dual_seen",
        "n_fake_dual_plain_accepted",
        "n_true_dual_accepted",
        "n_active_degraded_opp",
        "n_active_degraded_handled",
        "masked_actions_count",
    ],
)
def test_rejects_tampered_secondary_metrics(mini_base_payload, tmp_path: Path, field: str) -> None:
    payload, _ = mini_base_payload
    tampered = copy.deepcopy(payload)
    tampered["items"][0][field] = int(tampered["items"][0].get(field, 0)) + 1
    p = _write_json(tmp_path, f"tamper_{field}.json", tampered)
    assert verify_eval("mini", p, groups="base", strict=True) == 1


def test_rejects_tampered_profile_headline_metric(mini_base_payload, tmp_path: Path) -> None:
    payload, _ = mini_base_payload
    tampered = copy.deepcopy(payload)
    tampered["profile"]["axis1_base_delta_v"] = float(tampered["profile"]["axis1_base_delta_v"]) + 25.0
    p = _write_json(tmp_path, "tamper_profile.json", tampered)
    assert verify_eval("mini", p, groups="base", strict=True) == 1
