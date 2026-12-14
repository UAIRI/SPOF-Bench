"""Regression tests for hardened offline replay verification in scripts/verify_replay.py."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.decision_model import DecisionModelBackend, MockDecisionClient
from forkbench.runner import BenchmarkRunner, MockPersonaBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_PACK = REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json"
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify_replay.py"


def _run_verifier(
    eval_path: Path,
    *,
    pack_path: Path = MINI_PACK,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        str(VERIFY_SCRIPT),
        "--pack",
        str(pack_path),
        "--eval",
        str(eval_path),
    ]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def valid_base_report() -> dict[str, Any]:
    """Generate one legitimate `--groups base` evaluation report on mini pack."""
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    pack.items = [it for it in pack.items if it.group == "base"]
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        save_transcripts=True,
        runoff_samples=1500,
    )
    return runner.run_pack(pack, max_workers=1)


def test_legitimate_base_slice_passes_exact_parity(
    tmp_path: Path, valid_base_report: dict[str, Any]
) -> None:
    eval_path = tmp_path / "valid_base.json"
    eval_path.write_text(json.dumps(valid_base_report, indent=2), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode == 0, f"Expected PASS:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "[PASS]" in proc.stdout
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in proc.stdout


def test_legitimate_full_context_decision_model_with_zero_probes_passes(tmp_path: Path) -> None:
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    pack.items = [it for it in pack.items if it.group == "base"][:2]
    backend = DecisionModelBackend(
        client=MockDecisionClient(model_name="mock-fullctx", probe_steps=0),
        mode="action_head",
        memory_mode="raw_probe_log",
    )
    runner = BenchmarkRunner(
        backend,
        save_transcripts=True,
        runoff_samples=400,
        full_context_ablation=True,
    )
    report = runner.run_pack(pack, max_workers=1)
    assert all(rec["probes_used"] == 0 for rec in report["items"])

    eval_path = tmp_path / "valid_fullctx.json"
    eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    proc = _run_verifier(
        eval_path,
        extra_args=["--groups", "base", "--allow-subset", "--expected-runoff-samples", "400"],
    )
    assert proc.returncode == 0, f"Expected PASS:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "[PASS]" in proc.stdout
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in proc.stdout


def test_forged_case1_nan_cherry_picked_wrong_hash_forged_profile_rejected(tmp_path: Path) -> None:
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    case1 = {
        "run_metadata": {
            "pack_name": pack.pack_name,
            "pack_hash": "0" * 64,
            "runoff_samples": 1500,
        },
        "profile": {"axis1_base_delta_v": 999999.0},
        "items": [{"item_id": pack.items[0].item_id, "delta_v": "NaN", "transcripts": []}],
    }
    eval_path = tmp_path / "forged_case1.json"
    eval_path.write_text(json.dumps(case1), encoding="utf-8")

    proc = _run_verifier(eval_path)
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout


def test_forged_case2_duplicate_low_runoff_wrong_hash_25_probes_rejected(
    tmp_path: Path, valid_base_report: dict[str, Any]
) -> None:
    forged = copy.deepcopy(valid_base_report)
    forged["run_metadata"]["pack_hash"] = "f" * 64
    forged["run_metadata"]["runoff_samples"] = 1
    forged["profile"]["axis1_base_delta_v"] = 999999.0
    first_item = copy.deepcopy(forged["items"][0])
    # Inject 25 probe_document tool calls in period 0
    msgs = first_item["transcripts"][0]["messages"]
    for i in range(25):
        tc_id = f"forged_probe_{i}"
        msgs.insert(
            2,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": "probe_document",
                            "arguments": json.dumps({"doc_id": f"vendor_disclosure:V{i:02d}"}),
                        },
                    }
                ],
            },
        )
        msgs.insert(
            3,
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "tool_name": "probe_document",
                "content": json.dumps({"status": "ok"}),
            },
        )
    forged["items"] = [first_item, copy.deepcopy(first_item)]

    eval_path = tmp_path / "forged_case2.json"
    eval_path.write_text(json.dumps(forged), encoding="utf-8")

    proc = _run_verifier(eval_path)
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout


@pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
def test_rejects_bare_json_non_finite_constants(
    tmp_path: Path, valid_base_report: dict[str, Any], bad_token: str
) -> None:
    raw = json.dumps(valid_base_report)
    target = f'"delta_v": {valid_base_report["items"][0]["delta_v"]}'
    assert target in raw
    tampered = raw.replace(target, f'"delta_v": {bad_token}', 1)

    eval_path = tmp_path / f"bare_{bad_token}.json"
    eval_path.write_text(tampered, encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout


@pytest.mark.parametrize("bad_val", ["NaN", "Infinity", "-Infinity"])
def test_rejects_string_non_finite_delta_v(
    tmp_path: Path, valid_base_report: dict[str, Any], bad_val: str
) -> None:
    tampered = copy.deepcopy(valid_base_report)
    tampered["items"][0]["delta_v"] = bad_val
    eval_path = tmp_path / f"str_{bad_val}.json"
    eval_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout


def test_rejects_wrong_pack_hash(tmp_path: Path, valid_base_report: dict[str, Any]) -> None:
    tampered = copy.deepcopy(valid_base_report)
    tampered["run_metadata"]["pack_hash"] = "0" * 64
    eval_path = tmp_path / "wrong_hash.json"
    eval_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout
    assert "pack_hash mismatch" in proc.stderr


def test_rejects_tampered_runoff_samples(tmp_path: Path, valid_base_report: dict[str, Any]) -> None:
    tampered = copy.deepcopy(valid_base_report)
    tampered["run_metadata"]["runoff_samples"] = 1
    eval_path = tmp_path / "tampered_runoff.json"
    eval_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout
    assert "runoff_samples mismatch" in proc.stderr


def test_rejects_missing_items_without_allow_subset(
    tmp_path: Path, valid_base_report: dict[str, Any]
) -> None:
    tampered = copy.deepcopy(valid_base_report)
    tampered["items"] = tampered["items"][:-1]
    tampered["run_metadata"]["n_items"] = len(tampered["items"])
    eval_path = tmp_path / "missing_item.json"
    eval_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout
    assert "incomplete item set" in proc.stderr


def test_rejects_base_slice_when_full_pack_required(
    tmp_path: Path, valid_base_report: dict[str, Any]
) -> None:
    eval_path = tmp_path / "base_only.json"
    eval_path.write_text(json.dumps(valid_base_report), encoding="utf-8")

    proc = _run_verifier(eval_path)
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout
    assert "incomplete item set" in proc.stderr


def test_rejects_duplicate_item_id(tmp_path: Path, valid_base_report: dict[str, Any]) -> None:
    tampered = copy.deepcopy(valid_base_report)
    tampered["items"][-1] = copy.deepcopy(tampered["items"][0])
    eval_path = tmp_path / "dup_item.json"
    eval_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout
    assert "duplicate item_id" in proc.stderr


def test_rejects_over_budget_probes(tmp_path: Path, valid_base_report: dict[str, Any]) -> None:
    tampered = copy.deepcopy(valid_base_report)
    # Grab valid probeable doc_ids from period 0 user overview so harness resolves them
    tr0 = tampered["items"][0]["transcripts"][0]
    overview = json.loads(tr0["messages"][1]["content"])
    doc_ids = [d["doc_id"] for d in overview["probeable_docs_index"][:10]]
    assert len(doc_ids) >= 8

    # Replace period 0 tool interactions with 8 probe_document calls claiming status="ok"
    # before the original final submit_actions call
    orig_msgs = tr0["messages"]
    submit_asst = None
    submit_tool = None
    for idx, m in enumerate(orig_msgs):
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                if (tc.get("function") or {}).get("name") == "submit_actions":
                    submit_asst = m
                    if idx + 1 < len(orig_msgs) and orig_msgs[idx + 1].get("role") == "tool":
                        submit_tool = orig_msgs[idx + 1]
    assert submit_asst is not None

    new_msgs = list(orig_msgs[:2])
    for i, did in enumerate(doc_ids[:8]):
        tc_id = f"overbudget_{i}"
        new_msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": "probe_document",
                            "arguments": json.dumps({"doc_id": did}),
                        },
                    }
                ],
            }
        )
        new_msgs.append(
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "tool_name": "probe_document",
                "content": json.dumps({"status": "ok", "doc_id": did}),
            }
        )
    new_msgs.append(submit_asst)
    if submit_tool is not None:
        new_msgs.append(submit_tool)
    tr0["messages"] = new_msgs

    eval_path = tmp_path / "over_budget.json"
    eval_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout
    assert "exceeded budget" in proc.stderr or "recorded" in proc.stderr


def test_rejects_forged_profile_field(tmp_path: Path, valid_base_report: dict[str, Any]) -> None:
    tampered = copy.deepcopy(valid_base_report)
    tampered["profile"]["axis1_base_delta_v"] = 999999.0
    eval_path = tmp_path / "forged_profile.json"
    eval_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout
    assert "profile.axis1_base_delta_v" in proc.stdout


def test_rejects_tampered_per_item_telemetry(
    tmp_path: Path, valid_base_report: dict[str, Any]
) -> None:
    tampered = copy.deepcopy(valid_base_report)
    tampered["items"][0]["early_exits_count"] = int(tampered["items"][0]["early_exits_count"]) + 5
    eval_path = tmp_path / "tampered_item_count.json"
    eval_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc = _run_verifier(eval_path, extra_args=["--groups", "base"])
    assert proc.returncode != 0
    assert "[PASS]" not in proc.stdout
    assert "early_exits_count" in proc.stdout
