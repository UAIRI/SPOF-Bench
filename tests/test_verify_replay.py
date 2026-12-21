"""Comprehensive unit & CLI regression tests for hardened `spof_bench.verify_replay` (`spof-bench-verify`)."""

from __future__ import annotations

import copy
import gzip
import io
import json
import struct
import subprocess
import sys
import types
import zipfile
import zlib
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from spof_bench import verify_replay as verify_replay_mod
from spof_bench.archive_security import read_gzip_text_bounded
from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.runner import (
    BenchmarkRunner,
    LLMBackend,
    LLMResponse,
    MockPersonaBackend,
    TokenUsage,
    ToolCallRequest,
)
from spof_bench.types import DifficultyTier, WorldConfig
from spof_bench.verify_replay import load_eval_payload, verify_eval
from spof_bench.verify_replay import main as verify_main

REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_PACK_PATH = resolve_pack_path("mini")
SUBMISSIONS_DIR = REPO_ROOT / "results" / "submissions"


@pytest.fixture(scope="module")
def mini_pack() -> BenchmarkPack:
    return BenchmarkPack.load(MINI_PACK_PATH, verify=True)


@pytest.fixture(scope="module")
def mini_d2_base_report(mini_pack: BenchmarkPack) -> dict[str, Any]:
    """Single-item genuine D2 base run with raw transcripts & profile (runoff_samples=200)."""
    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=200,
        save_transcripts=True,
    )
    return runner.run_pack(sub_pack, max_workers=1)


@pytest.fixture(scope="module")
def mini_full_base_report(mini_pack: BenchmarkPack) -> dict[str, Any]:
    """Complete 12-item `base` group run on `mini` pack with transcripts & profile (runoff_samples=100)."""
    base_items = [it for it in mini_pack.items if it.group == "base"]
    sub_pack = replace(mini_pack, items=base_items)
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=100,
        save_transcripts=True,
    )
    return runner.run_pack(sub_pack, max_workers=1)


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


class _FullToolSuiteBackend(LLMBackend):
    """Exercises probe_document (doc_id, entity_name, cache hit, budget exhaustion), query_ledger,
    update_notebook, format reprompt, and 1-turn submit_actions schema retry in one deterministic run."""

    model_name = "mock/full-tool-suite"

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        ov = json.loads(messages[1]["content"])
        asst_turns = [m for m in messages if m.get("role") == "assistant"]
        turn = len(asst_turns)
        docs = ov.get("probeable_docs_index") or []
        cids = [c["contract_id"] for c in ov.get("candidate_briefs") or []]

        # Turn 0: trigger 1-turn format reprompt on first period only
        if turn == 0 and ov["period"] == 6:
            return LLMResponse(
                tool_calls=[],
                text="Thinking through portfolio before invoking tools.",
                usage=TokenUsage(prompt_tokens=80, completion_tokens=15),
            )

        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if not tool_msgs:
            # Round with entity_name probe + doc_id cache hit + 3 more probes + 1 over-budget probe (rejected honestly!)
            calls = [
                ToolCallRequest(
                    "c_p0", "probe_document", {"entity_name": docs[0]["entity_name"]}
                ),
                ToolCallRequest(
                    "c_p0_cache", "probe_document", {"doc_id": docs[0]["doc_id"]}
                ),
                ToolCallRequest(
                    "c_p1", "probe_document", {"doc_id": docs[1]["doc_id"]}
                ),
                ToolCallRequest(
                    "c_p2", "probe_document", {"doc_id": docs[2]["doc_id"]}
                ),
                ToolCallRequest(
                    "c_p3", "probe_document", {"doc_id": docs[3]["doc_id"]}
                ),
                # 5th unique probe on D2 (budget=4) -> harness returns error_budget_exhausted honestly
                ToolCallRequest(
                    "c_p4_over", "probe_document", {"doc_id": docs[4]["doc_id"]}
                ),
                ToolCallRequest("c_led", "query_ledger", {}),
                ToolCallRequest(
                    "c_nb", "update_notebook", {"content": f"Notes P{ov['period']}"}
                ),
            ]
            return LLMResponse(
                tool_calls=calls,
                text="",
                usage=TokenUsage(prompt_tokens=120, completion_tokens=40),
            )

        saw_schema_err = any(
            "error_invalid_schema" in str(m.get("content", "")) for m in tool_msgs
        )
        if not saw_schema_err and ov["period"] == 6 and cids:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        "c_bad_submit",
                        "submit_actions",
                        {
                            "next_posture": "balanced",
                            "candidate_decisions": {cids[0]: "approve"},
                        },
                    )
                ],
                text="",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            )

        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    "c_ok_submit",
                    "submit_actions",
                    {
                        "next_posture": "balanced",
                        "candidate_decisions": {cid: "reject" for cid in cids},
                        "notebook_update": f"Final P{ov['period']}",
                    },
                )
            ],
            text="",
            usage=TokenUsage(prompt_tokens=110, completion_tokens=25),
        )


# ---------------------------------------------------------------------------
# 1. Strict finite JSON & numeric validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_token", ["NaN", "Infinity", "-Infinity", "1e309", "-1e309"]
)
def test_rejects_raw_non_finite_json_constants(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    bad_token: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = copy.deepcopy(mini_d2_base_report)
    raw_text = json.dumps(report)
    # Inject raw JSON constant or overflow float literal in delta_v
    target = f'"delta_v": {report["items"][0]["delta_v"]}'
    assert target in raw_text
    tampered_text = raw_text.replace(target, f'"delta_v": {bad_token}', 1)
    p = tmp_path / f"bad_{bad_token}.json"
    p.write_text(tampered_text, encoding="utf-8")

    with pytest.raises(ValueError, match="Non-finite JSON"):
        load_eval_payload(p)

    rc = verify_eval("mini", p)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "ERROR:" in captured.err


def test_rejects_overflow_float_in_profile_and_export_submission_without_pass(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Overflow float literal (`1e309`) in `profile` or `run_metadata` must fail at JSON parse time,
    never print `[PASS]`, and never crash `--export-submission`."""
    report = copy.deepcopy(mini_d2_base_report)
    raw_text = json.dumps(report)
    target = f'"axis1_base_delta_v": {report["profile"]["axis1_base_delta_v"]}'
    assert target in raw_text
    p_prof = tmp_path / "overflow_profile.json"
    p_prof.write_text(
        raw_text.replace(target, '"axis1_base_delta_v": 1e309', 1), encoding="utf-8"
    )

    out_sub = tmp_path / "should_not_exist.submission.json"
    rc = verify_eval("mini", p_prof, export_submission=out_sub)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "ERROR:" in captured.err
    assert not out_sub.exists()

    # Also reject huge integer literal that overflows float() conversion
    p_huge_int = tmp_path / "huge_int_dv.json"
    huge_int_str = "1" + ("0" * 400)
    dv_target = f'"delta_v": {report["items"][0]["delta_v"]}'
    p_huge_int.write_text(
        raw_text.replace(dv_target, f'"delta_v": {huge_int_str}', 1), encoding="utf-8"
    )
    rc2 = verify_eval("mini", p_huge_int)
    captured2 = capsys.readouterr()
    assert rc2 == 1
    assert "[PASS]" not in captured2.out
    assert "ERROR:" in captured2.err


def test_gzipped_json_passes_valid_and_rejects_nan_overflow_and_corrupt(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR #27 `.json.gz` support must route through strict finite JSON decoding and reject NaN/1e309/corrupt gz."""
    raw_valid = json.dumps(mini_d2_base_report)
    gz_valid = tmp_path / "valid.full_cot.json.gz"
    with gzip.open(gz_valid, "wt", encoding="utf-8") as fh:
        fh.write(raw_valid)

    # Valid .json.gz passes both default and --strict-transcripts
    assert verify_eval("mini", gz_valid, expected_runoff_samples=200) == 0
    assert "[PASS] verified 1 items" in capsys.readouterr().out

    assert (
        verify_eval(
            "mini", gz_valid, strict_transcripts=True, expected_runoff_samples=200
        )
        == 0
    )
    assert "[PASS] verified 1 items" in capsys.readouterr().out

    # Non-finite JSON constants and overflowing float literals inside .json.gz must be rejected
    dv_target = f'"delta_v": {mini_d2_base_report["items"][0]["delta_v"]}'
    assert dv_target in raw_valid
    for bad_token in ("NaN", "Infinity", "-Infinity", "1e309", '"NaN"'):
        gz_bad = tmp_path / f"bad_{bad_token.strip(chr(34))}.json.gz"
        with gzip.open(gz_bad, "wt", encoding="utf-8") as fh:
            fh.write(raw_valid.replace(dv_target, f'"delta_v": {bad_token}', 1))
        rc = verify_eval("mini", gz_bad)
        captured = capsys.readouterr()
        assert rc == 1
        assert "[PASS]" not in captured.out
        assert "ERROR:" in captured.err

    # Overflow float literal in profile inside .json.gz must also fail at parse time
    prof_target = (
        f'"axis1_base_delta_v": {mini_d2_base_report["profile"]["axis1_base_delta_v"]}'
    )
    assert prof_target in raw_valid
    gz_bad_prof = tmp_path / "bad_prof_1e309.json.gz"
    with gzip.open(gz_bad_prof, "wt", encoding="utf-8") as fh:
        fh.write(raw_valid.replace(prof_target, '"axis1_base_delta_v": 1e309', 1))
    rc_prof = verify_eval("mini", gz_bad_prof)
    captured_prof = capsys.readouterr()
    assert rc_prof == 1
    assert "[PASS]" not in captured_prof.out
    assert "ERROR:" in captured_prof.err

    # Truncated/corrupted .json.gz must fail cleanly with exit 1 and no uncaught EOFError/zlib.error
    gz_trunc = tmp_path / "truncated.json.gz"
    gz_trunc.write_bytes(gz_valid.read_bytes()[:40])
    rc_trunc = verify_eval("mini", gz_trunc)
    captured_trunc = capsys.readouterr()
    assert rc_trunc == 1
    assert "[PASS]" not in captured_trunc.out
    assert "ERROR:" in captured_trunc.err


@pytest.mark.parametrize(
    "bad_delta_v", ["NaN", "Infinity", "-Infinity", "inf", "123.45", True, False, None]
)
def test_rejects_string_nan_and_non_numeric_delta_v(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    bad_delta_v: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Explicit regression test for `"delta_v": "NaN"` bypassing `abs(replayed - reported) > tol`."""
    report = copy.deepcopy(mini_d2_base_report)
    report["items"][0]["delta_v"] = bad_delta_v
    p = _write_json(tmp_path / "bad_dv.json", report)

    rc = verify_eval("mini", p)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "ERROR:" in captured.err


def test_rejects_non_finite_other_valuation_fields_and_bad_tol(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Non-finite string in end_runoff_val
    report = copy.deepcopy(mini_d2_base_report)
    report["items"][0]["end_runoff_val"] = "NaN"
    p_bad_end = _write_json(tmp_path / "bad_end_val.json", report)
    rc = verify_eval("mini", p_bad_end)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "ERROR:" in captured.err

    # Valid file but non-finite / negative / bool tol
    p_valid = _write_json(tmp_path / "valid.json", mini_d2_base_report)
    for bad_tol in (float("nan"), float("inf"), float("-inf"), -1e-4, True):
        rc = verify_eval("mini", p_valid, tol=bad_tol)  # type: ignore[arg-type]
        captured = capsys.readouterr()
        assert rc == 1
        assert "[PASS]" not in captured.out
        assert "ERROR:" in captured.err


def test_rejects_non_finite_replayed_valuation(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from spof_bench.engine import AvailabilityBrokerEnv
    from spof_bench.types import RunoffResult

    p_valid = _write_json(tmp_path / "valid.json", mini_d2_base_report)

    def _nan_runoff(
        self: Any, n_samples: int = 1500, eval_seed: int = 0
    ) -> RunoffResult:
        return RunoffResult(
            risk_adjusted_value=float("nan"),
            expected_cash=0.0,
            expected_reputation=0.0,
            expected_franchise_value=0.0,
            ruin_probability=0.0,
            cvar_5_cash=0.0,
            expected_remaining_breaches=0.0,
            mc_stderr=0.0,
            n_samples=n_samples,
        )

    monkeypatch.setattr(AvailabilityBrokerEnv, "evaluate_current_runoff", _nan_runoff)
    for strict in (False, True):
        rc = verify_eval("mini", p_valid, strict_transcripts=strict)
        captured = capsys.readouterr()
        assert rc == 1
        assert "[PASS]" not in captured.out
        assert "ERROR:" in captured.err


def test_rejects_nan_inside_inspect_eval_zip(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    eval_zip = tmp_path / "bad_inspect.eval"
    item_rec = copy.deepcopy(mini_d2_base_report["items"][0])
    sample_json = json.dumps(
        {
            "id": item_rec["item_id"],
            "metadata": {
                "pack_hash": mini_d2_base_report["run_metadata"]["pack_hash"],
                "forkbench_result": item_rec,
            },
        }
    ).replace(f'"delta_v": {item_rec["delta_v"]}', '"delta_v": Infinity', 1)
    with zipfile.ZipFile(eval_zip, "w") as zf:
        zf.writestr(
            "header.json",
            json.dumps({"eval": {"model": "mock/test", "task": "spofbench_mini_v07"}}),
        )
        zf.writestr("samples/001.json", sample_json)

    rc = verify_eval("mini", eval_zip)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "ERROR:" in captured.err


# ---------------------------------------------------------------------------
# 2. Item-set integrity & runoff_samples validation
# ---------------------------------------------------------------------------


def test_rejects_duplicate_and_unknown_item_ids(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Duplicate item_id
    dup_report = copy.deepcopy(mini_d2_base_report)
    dup_report["items"].append(copy.deepcopy(dup_report["items"][0]))
    p_dup = _write_json(tmp_path / "dup.json", dup_report)
    rc = verify_eval("mini", p_dup)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "duplicate item_id" in captured.err

    # Unknown item_id
    unk_report = copy.deepcopy(mini_d2_base_report)
    unk_report["items"][0]["item_id"] = "MINI_V07_999_FAKE_ITEM"
    p_unk = _write_json(tmp_path / "unk.json", unk_report)
    rc = verify_eval("mini", p_unk)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "unknown item_id" in captured.err


@pytest.mark.parametrize(
    "bad_runoff",
    [0, -1, -1500, 100_001, True, False, 1500.0, 200.5, "200", None],
)
def test_rejects_invalid_runoff_samples(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    bad_runoff: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = copy.deepcopy(mini_d2_base_report)
    report["run_metadata"]["runoff_samples"] = bad_runoff
    p = _write_json(tmp_path / "bad_runoff.json", report)

    rc = verify_eval("mini", p)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "runoff_samples" in captured.err


def test_expected_runoff_samples_enforcement(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    p = _write_json(tmp_path / "valid200.json", mini_d2_base_report)

    assert verify_eval("mini", p, expected_runoff_samples=200) == 0
    captured = capsys.readouterr()
    assert "[PASS]" in captured.out

    # Mismatched expected runoff_samples fails
    assert verify_eval("mini", p, expected_runoff_samples=1500) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "runoff_samples mismatch" in captured.err

    # Invalid expected_runoff_samples values fail cleanly
    for bad_expected in (0, -5, 100_001, True, False, 200.0):
        assert verify_eval("mini", p, expected_runoff_samples=bad_expected) == 1  # type: ignore[arg-type]
        captured = capsys.readouterr()
        assert "[PASS]" not in captured.out
        assert "ERROR:" in captured.err


def test_pack_hash_integrity_checks(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Empty pack_hash rejected
    r1 = copy.deepcopy(mini_d2_base_report)
    r1["run_metadata"]["pack_hash"] = ""
    p1 = _write_json(tmp_path / "empty_hash.json", r1)
    assert verify_eval("mini", p1) == 1
    assert "[PASS]" not in capsys.readouterr().out

    # Top-level pack_hash disagreeing with run_metadata.pack_hash rejected
    r2 = copy.deepcopy(mini_d2_base_report)
    r2["pack_hash"] = "0" * 64
    p2 = _write_json(tmp_path / "conflict_hash.json", r2)
    assert verify_eval("mini", p2) == 1
    assert "disagrees" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 3. `--groups` completeness enforcement
# ---------------------------------------------------------------------------


def test_groups_exact_coverage_enforcement(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
    mini_full_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Full 12-item `base` group passes `--groups base`
    p_full = _write_json(tmp_path / "base_full.json", mini_full_base_report)
    assert verify_eval("mini", p_full, groups="base") == 0
    assert "[PASS] verified 12 items" in capsys.readouterr().out

    # Cherry-picked subset (11 of 12 base items) rejected under `--groups base`
    subset = copy.deepcopy(mini_full_base_report)
    subset["items"] = subset["items"][:-1]
    p_sub = _write_json(tmp_path / "base_subset.json", subset)
    assert verify_eval("mini", p_sub, groups="base") == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "missing 1 item(s)" in captured.err

    # Extra item outside requested group rejected
    shock_item = next(it for it in mini_pack.items if it.group == "shock")
    shock_res = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=100,
        save_transcripts=True,
    ).run_item(shock_item)
    with_extra = copy.deepcopy(mini_full_base_report)
    with_extra["items"].append(asdict(shock_res))
    p_extra = _write_json(tmp_path / "base_plus_shock.json", with_extra)
    assert verify_eval("mini", p_extra, groups="base") == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "unexpected 1 item(s)" in captured.err

    # Unknown group name & empty groups string rejected
    assert verify_eval("mini", p_full, groups="nonexistent_group") == 1
    assert "unknown group(s)" in capsys.readouterr().err

    assert verify_eval("mini", p_full, groups=" , ") == 1
    assert "Empty --groups" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 4. `--strict-transcripts` deep audit
# ---------------------------------------------------------------------------


def test_strict_transcripts_passes_full_tool_suite_and_inspect_zip(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
    capsys: pytest.CaptureFixture[str],
) -> None:
    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])
    report = BenchmarkRunner(
        _FullToolSuiteBackend(),
        runoff_samples=200,
        save_transcripts=True,
    ).run_pack(sub_pack, max_workers=1)

    # Confirm all rich tool behaviors actually occurred
    it_rec = report["items"][0]
    assert it_rec["format_reprompts"] == 1
    assert it_rec["probes_used"] == 4 * d2_item.horizon_k
    assert (
        it_rec["rejected_tool_calls"] == d2_item.horizon_k + 1
    )  # 1 honest over-budget/period + 1 schema retry

    p_native = _write_json(tmp_path / "suite_native.json", report)
    sub_out = tmp_path / "suite_compact.submission.json"
    assert (
        verify_eval(
            "mini",
            p_native,
            strict_transcripts=True,
            expected_runoff_samples=200,
            export_submission=sub_out,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "[PASS] verified 1 items" in out
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in out

    # Compact submission passes default mode but is REJECTED by --strict-transcripts
    assert verify_eval("mini", sub_out, strict_transcripts=False) == 0
    capsys.readouterr()
    assert verify_eval("mini", sub_out, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "no raw transcripts" in captured.err

    # Inspect AI .eval zip archive with raw transcripts passes --strict-transcripts
    eval_zip = tmp_path / "suite_inspect.eval"
    with zipfile.ZipFile(eval_zip, "w") as zf:
        zf.writestr(
            "header.json",
            json.dumps(
                {
                    "eval": {
                        "model": "mock/full-tool-suite",
                        "task": "forkbench/spofbench_mini_v07",
                        "task_args": {"runoff_samples": 200},
                    }
                }
            ),
        )
        zf.writestr(
            "samples/001.json",
            json.dumps(
                {
                    "id": d2_item.item_id,
                    "metadata": {
                        "pack_hash": mini_pack.pack_hash,
                        "forkbench_result": it_rec,
                    },
                }
            ),
        )
    assert (
        verify_eval(
            "mini", eval_zip, strict_transcripts=True, expected_runoff_samples=200
        )
        == 0
    )
    assert "[PASS] verified 1 items" in capsys.readouterr().out


def test_strict_transcripts_rejects_over_budget_probe_and_forged_responses(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
    capsys: pytest.CaptureFixture[str],
) -> None:
    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])
    base_report = BenchmarkRunner(
        _FullToolSuiteBackend(),
        runoff_samples=200,
        save_transcripts=True,
    ).run_pack(sub_pack, max_workers=1)

    # (a) Over-budget 5th probe in D2 (budget=4) forged as status="ok" instead of error_budget_exhausted
    over_budget = copy.deepcopy(base_report)
    msgs0 = over_budget["items"][0]["transcripts"][0]["messages"]
    over_msg = next(
        m
        for m in msgs0
        if m.get("role") == "tool" and m.get("tool_call_id") == "c_p4_over"
    )
    over_msg["content"] = json.dumps(
        {
            "status": "ok",
            "doc_id": json.loads(over_msg["content"])["doc_id"],
            "entity_name": "Forged-Vendor",
            "title": "Forged",
            "probes_remaining": 0,
            "text": "Leaked 5th document text",
        }
    )
    p_over = _write_json(tmp_path / "over_budget.json", over_budget)
    assert verify_eval("mini", p_over, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "over-budget probe_document" in captured.err

    # (b) Forged query_ledger tool response
    forged_ledger = copy.deepcopy(base_report)
    l_msgs = forged_ledger["items"][0]["transcripts"][0]["messages"]
    led_msg = next(
        m
        for m in l_msgs
        if m.get("role") == "tool" and m.get("tool_call_id") == "c_led"
    )
    led_payload = json.loads(led_msg["content"])
    led_payload["monthly_gross_margin_k"] = 9999.99
    led_msg["content"] = json.dumps(led_payload)
    p_led = _write_json(tmp_path / "forged_ledger.json", forged_ledger)
    assert verify_eval("mini", p_led, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "forged tool response for query_ledger" in captured.err

    # (c) Forged update_notebook tool response (inflated notebook limit)
    forged_nb = copy.deepcopy(base_report)
    nb_msgs = forged_nb["items"][0]["transcripts"][0]["messages"]
    nb_msg = next(
        m
        for m in nb_msgs
        if m.get("role") == "tool" and m.get("tool_call_id") == "c_nb"
    )
    nb_payload = json.loads(nb_msg["content"])
    nb_payload["chars_limit"] = 99999
    nb_msg["content"] = json.dumps(nb_payload)
    p_nb = _write_json(tmp_path / "forged_nb.json", forged_nb)
    assert verify_eval("mini", p_nb, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "forged tool response for update_notebook" in captured.err

    # (d) Wrong period count (extra period appended & truncated period list)
    extra_period = copy.deepcopy(base_report)
    extra_period["items"][0]["transcripts"].append(
        copy.deepcopy(extra_period["items"][0]["transcripts"][-1])
    )
    p_extra_p = _write_json(tmp_path / "extra_period.json", extra_period)
    assert verify_eval("mini", p_extra_p, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "expected exactly" in captured.err

    short_period = copy.deepcopy(base_report)
    short_period["items"][0]["transcripts"] = short_period["items"][0]["transcripts"][
        :-1
    ]
    p_short_p = _write_json(tmp_path / "short_period.json", short_period)
    assert verify_eval("mini", p_short_p, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "has only" in captured.err

    # (e) Wrong period number inside transcript
    bad_pnum = copy.deepcopy(base_report)
    bad_pnum["items"][0]["transcripts"][0]["period"] = 999
    p_bad_pnum = _write_json(tmp_path / "bad_pnum.json", bad_pnum)
    assert verify_eval("mini", p_bad_pnum, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "period mismatch" in captured.err

    # (f) Forged submit_actions response & trailing message after submit_actions
    bad_sub = copy.deepcopy(base_report)
    sub_msgs = bad_sub["items"][0]["transcripts"][0]["messages"]
    sub_resp = next(
        m
        for m in sub_msgs
        if m.get("role") == "tool" and m.get("tool_call_id") == "c_ok_submit"
    )
    sub_resp["content"] = json.dumps({"status": "forged_ok"})
    p_bad_sub = _write_json(tmp_path / "bad_submit_resp.json", bad_sub)
    assert verify_eval("mini", p_bad_sub, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "forged tool response for submit_actions" in captured.err

    trailing = copy.deepcopy(base_report)
    trailing["items"][0]["transcripts"][0]["messages"].append(
        {"role": "assistant", "content": "extra turn"}
    )
    p_trailing = _write_json(tmp_path / "trailing_turn.json", trailing)
    assert verify_eval("mini", p_trailing, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "after submit_actions" in captured.err

    # (g) Missing tool response for an assistant tool call & mismatched tool_call_id
    missing_resp = copy.deepcopy(base_report)
    missing_resp["items"][0]["transcripts"][0]["messages"].pop()
    p_missing = _write_json(tmp_path / "missing_tool_resp.json", missing_resp)
    assert verify_eval("mini", p_missing, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "missing tool response" in captured.err

    bad_tid = copy.deepcopy(base_report)
    bad_tid["items"][0]["transcripts"][0]["messages"][-1]["tool_call_id"] = "wrong_id"
    p_bad_tid = _write_json(tmp_path / "bad_tid.json", bad_tid)
    assert verify_eval("mini", p_bad_tid, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "tool_call_id mismatch" in captured.err

    # (h) Forged overview fields, omitted/non-bool full_context_ablation, extra leading user message
    bad_ov = copy.deepcopy(base_report)
    ov_obj = json.loads(bad_ov["items"][0]["transcripts"][0]["messages"][1]["content"])
    ov_obj["probes_remaining"] = 99
    bad_ov["items"][0]["transcripts"][0]["messages"][1]["content"] = json.dumps(ov_obj)
    p_bad_ov = _write_json(tmp_path / "bad_ov.json", bad_ov)
    assert verify_eval("mini", p_bad_ov, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "forged overview" in captured.err and "probes_remaining" in captured.err

    # Forged cash_k / arbitrary cheat key in overview must fail exact overview verification
    forged_cash = copy.deepcopy(base_report)
    ov_c = json.loads(
        forged_cash["items"][0]["transcripts"][0]["messages"][1]["content"]
    )
    ov_c["cash_k"] = 99999.0
    forged_cash["items"][0]["transcripts"][0]["messages"][1]["content"] = json.dumps(
        ov_c
    )
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "forged_cash.json", forged_cash),
            strict_transcripts=True,
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "forged overview" in captured.err and "cash_k" in captured.err

    cheat_key = copy.deepcopy(base_report)
    ov_k = json.loads(cheat_key["items"][0]["transcripts"][0]["messages"][1]["content"])
    ov_k["secret_cheat_hint"] = "accept C_06_01"
    cheat_key["items"][0]["transcripts"][0]["messages"][1]["content"] = json.dumps(ov_k)
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "cheat_key.json", cheat_key),
            strict_transcripts=True,
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "forged overview" in captured.err and "secret_cheat_hint" in captured.err

    # Prepending an extra user message before first assistant turn must fail
    extra_user = copy.deepcopy(base_report)
    extra_user["items"][0]["transcripts"][0]["messages"].insert(
        2, {"role": "user", "content": "Secret hint: V05 and V19 share a hub."}
    )
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "extra_user.json", extra_user),
            strict_transcripts=True,
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "expected role='assistant'" in captured.err

    # Injected all_vendor_disclosures when full_context_ablation is OMITTED from run_metadata must fail
    omitted_fc = copy.deepcopy(base_report)
    omitted_fc["run_metadata"].pop("full_context_ablation", None)
    ov_fc = json.loads(
        omitted_fc["items"][0]["transcripts"][0]["messages"][1]["content"]
    )
    ov_fc["all_vendor_disclosures"] = [
        {"doc_id": "vendor_disclosure:V00", "text": "leaked"}
    ]
    omitted_fc["items"][0]["transcripts"][0]["messages"][1]["content"] = json.dumps(
        ov_fc
    )
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "omitted_fc.json", omitted_fc),
            strict_transcripts=True,
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "forged full-context disclosures" in captured.err

    # Non-bool truthy full_context_ablation (e.g. "false") must be rejected
    str_fc = copy.deepcopy(base_report)
    str_fc["run_metadata"]["full_context_ablation"] = "false"
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "str_fc.json", str_fc),
            strict_transcripts=True,
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "full_context_ablation: expected bool" in captured.err

    # Exceeding max_tool_rounds_per_period must fail
    too_many_rounds = copy.deepcopy(base_report)
    too_many_rounds["run_metadata"]["max_tool_rounds_per_period"] = 1
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "too_many_rounds.json", too_many_rounds),
            strict_transcripts=True,
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "exceeded max_tool_rounds_per_period" in captured.err


def test_strict_transcripts_passes_full_context_and_explicit_eval_and_guards_unhashable_id(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Legitimate full_context_ablation=True and explicit_eval runs pass strict overview verification;
    unhashable tool_call_id fails cleanly with exit 1 instead of uncaught TypeError."""
    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])

    for framing, full_ctx in (("natural", True), ("explicit_eval", False)):
        rep = BenchmarkRunner(
            MockPersonaBackend("frontier_multihop"),
            runoff_samples=200,
            save_transcripts=True,
            eval_framing_mode=framing,
            full_context_ablation=full_ctx,
        ).run_pack(sub_pack, max_workers=1)
        p = _write_json(tmp_path / f"ok_{framing}_{full_ctx}.json", rep)
        assert (
            verify_eval("mini", p, strict_transcripts=True, expected_runoff_samples=200)
            == 0
        )
        assert "[PASS] verified 1 items" in capsys.readouterr().out

    # Unhashable tool_call_id in default mode must return 1 cleanly (no uncaught TypeError)
    bad_id = copy.deepcopy(rep)
    msgs0 = bad_id["items"][0]["transcripts"][0]["messages"]
    for m in msgs0:
        if m.get("role") == "tool":
            m["tool_call_id"] = ["unhashable_list_id"]
            break
    p_bad_id = _write_json(tmp_path / "unhashable_tid.json", bad_id)
    assert verify_eval("mini", p_bad_id, strict_transcripts=False) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "ERROR:" in captured.err


def test_strict_transcripts_handles_default_action_periods_and_omitted_telemetry(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Backend emitting text-only turns triggers format reprompt + default_action_periods; strict replay must match."""

    class _TextOnlyBackend(LLMBackend):
        model_name = "mock/text-only"

        def complete(
            self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
        ) -> LLMResponse:
            return LLMResponse(
                tool_calls=[],
                text="I prefer prose over tool calls.",
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10),
            )

    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])
    report = BenchmarkRunner(
        _TextOnlyBackend(), runoff_samples=200, save_transcripts=True
    ).run_pack(sub_pack, max_workers=1)
    assert report["items"][0]["default_action_periods"] == d2_item.horizon_k
    assert report["items"][0]["format_reprompts"] == d2_item.horizon_k

    p_ok = _write_json(tmp_path / "text_only_ok.json", report)
    assert (
        verify_eval("mini", p_ok, strict_transcripts=True, expected_runoff_samples=200)
        == 0
    )
    assert "[PASS] verified 1 items" in capsys.readouterr().out

    # Deleting a non-zero telemetry field (`default_action_periods`) must be rejected
    stripped = copy.deepcopy(report)
    del stripped["items"][0]["default_action_periods"]
    p_stripped = _write_json(tmp_path / "text_only_stripped.json", stripped)
    assert verify_eval("mini", p_stripped, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "omitted non-zero telemetry field 'default_action_periods'" in captured.err


def test_strict_transcripts_rejects_telemetry_and_profile_tampering(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # (a) Tampered per-item probes_used
    bad_tel = copy.deepcopy(mini_d2_base_report)
    bad_tel["items"][0]["probes_used"] = 0
    p_tel = _write_json(tmp_path / "bad_tel.json", bad_tel)
    assert verify_eval("mini", p_tel, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "telemetry mismatch for probes_used" in captured.err

    # (b) Tampered per-item n_fake_dual_plain_accepted
    bad_fd = copy.deepcopy(mini_d2_base_report)
    bad_fd["items"][0]["n_fake_dual_plain_accepted"] = (
        bad_fd["items"][0]["n_fake_dual_plain_accepted"] + 1
    )
    p_fd = _write_json(tmp_path / "bad_fd.json", bad_fd)
    assert verify_eval("mini", p_fd, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "telemetry mismatch for n_fake_dual_plain_accepted" in captured.err

    # (c) Tampered profile metric while items/transcripts remain authentic
    bad_prof = copy.deepcopy(mini_d2_base_report)
    bad_prof["profile"]["axis1_base_delta_v"] = (
        bad_prof["profile"]["axis1_base_delta_v"] + 50.0
    )
    p_prof = _write_json(tmp_path / "bad_prof.json", bad_prof)
    assert verify_eval("mini", p_prof, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "profile mismatch for 'axis1_base_delta_v'" in captured.err

    # (d) Extra injected key in profile
    extra_prof = copy.deepcopy(mini_d2_base_report)
    extra_prof["profile"]["forged_metric"] = 1.0
    p_eprof = _write_json(tmp_path / "extra_prof.json", extra_prof)
    assert verify_eval("mini", p_eprof, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "unexpected key(s)" in captured.err


def test_strict_transcripts_cross_period_cache_cheat_rejected(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Probing the same doc in period t+1 cannot forge `ok_cached` (AgentHarness clears cache each period)."""
    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])
    report = BenchmarkRunner(
        _FullToolSuiteBackend(), runoff_samples=200, save_transcripts=True
    ).run_pack(sub_pack, max_workers=1)

    # In period 2 (transcript[1]), forge the first probe_document response as `ok_cached` with uncharged budget
    p2_msgs = report["items"][0]["transcripts"][1]["messages"]
    p2_first_probe = next(
        m
        for m in p2_msgs
        if m.get("role") == "tool" and m.get("tool_call_id") == "c_p0"
    )
    payload = json.loads(p2_first_probe["content"])
    payload["status"] = "ok_cached"
    payload["probes_remaining"] = WorldConfig.from_tier(
        DifficultyTier(d2_item.tier)
    ).probe_budget_per_period
    p2_first_probe["content"] = json.dumps(payload)

    p = _write_json(tmp_path / "cross_period_cache.json", report)
    assert verify_eval("mini", p, strict_transcripts=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "forged tool response for probe_document" in captured.err


# ---------------------------------------------------------------------------
# 5. CLI & scripts/verify_replay.py delegation + real submissions
# ---------------------------------------------------------------------------


def test_cli_and_script_delegation(
    tmp_path: Path,
    mini_full_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    p = _write_json(tmp_path / "cli_base.json", mini_full_base_report)

    # Direct `spof_bench.verify_replay.main` CLI entry point
    with pytest.raises(SystemExit) as exc_ok:
        verify_main(
            [
                "--pack",
                "mini",
                "--eval",
                str(p),
                "--tol",
                "1e-4",
                "--expected-runoff-samples",
                "100",
                "--groups",
                "base",
                "--strict-transcripts",
            ]
        )
    assert exc_ok.value.code == 0
    assert "[PASS] verified 12 items" in capsys.readouterr().out

    # CLI rejects --tol nan cleanly
    with pytest.raises(SystemExit) as exc_nan:
        verify_main(["--pack", "mini", "--eval", str(p), "--tol", "nan"])
    assert exc_nan.value.code == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "ERROR:" in captured.err

    # Subprocess delegation via scripts/verify_replay.py
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            "mini",
            "--eval",
            str(p),
            "--expected-runoff-samples",
            "100",
            "--groups",
            "base",
            "--strict-transcripts",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] verified 12 items" in proc.stdout
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in proc.stdout

    # Subprocess CLI rejects string "NaN" delta_v with non-zero exit and zero [PASS]
    nan_report = copy.deepcopy(mini_full_base_report)
    nan_report["items"][0]["delta_v"] = "NaN"
    p_nan = _write_json(tmp_path / "cli_nan.json", nan_report)
    proc_nan = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            "mini",
            "--eval",
            str(p_nan),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nan.returncode == 1
    assert "[PASS]" not in proc_nan.stdout
    assert "ERROR:" in proc_nan.stderr


def test_real_compact_submissions_verify_cleanly_and_reject_strict_transcripts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real compact CI submissions pass default + `--groups base --expected-runoff-samples 1500`
    at 0.0000 replay diff, and are cleanly rejected by `--strict-transcripts`."""
    all_subs = sorted(SUBMISSIONS_DIR.glob("*.submission.json"))
    assert len(all_subs) == 22

    # Verify representative LLMs + Decision Models (including ruined items in ms-decision-1.1 / gemini-decision-1)
    representative = [
        SUBMISSIONS_DIR / "gemini-4-neon.submission.json",
        SUBMISSIONS_DIR / "claude-opus-5.5.submission.json",
        SUBMISSIONS_DIR / "gpt-6.3-astra.submission.json",
        SUBMISSIONS_DIR / "pplx-decider-v1.2.submission.json",
        SUBMISSIONS_DIR / "liquid-d1.3-ultra.submission.json",
        SUBMISSIONS_DIR / "gemini-decision-2.submission.json",
        SUBMISSIONS_DIR / "gemini-decision-1.submission.json",
        SUBMISSIONS_DIR / "ms-decision-1.1.submission.json",
    ]
    for sub_path in representative:
        assert sub_path.exists()
        rc = verify_eval(
            "core",
            sub_path,
            tol=1e-4,
            groups="base",
            expected_runoff_samples=1500,
        )
        out = capsys.readouterr().out
        assert rc == 0
        assert (
            "[PASS] verified 64 items against forkbench_core_v0.7.json: max |ΔV_live - ΔV_replay| = 0.0000"
            in out
        )

    # Every compact-only submission must be rejected fast by --strict-transcripts (no raw transcripts)
    for sub_path in all_subs:
        rc = verify_eval("core", sub_path, tol=1e-4, strict_transcripts=True)
        captured = capsys.readouterr()
        assert rc == 1
        assert "[PASS]" not in captured.out
        assert "no raw transcripts" in captured.err


# ---------------------------------------------------------------------------
# 6. Unified --strict-submission preflight, multi-error collection, Inspect parity & probe shares
# ---------------------------------------------------------------------------


def test_strict_submission_collects_multiple_errors_in_one_pass(
    tmp_path: Path,
    mini_full_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--strict-submission reports wrong runoff_samples, missing base items, null profile,
    missing model metadata, and missing transcripts in a single pass."""
    partial = copy.deepcopy(mini_full_base_report)
    partial["items"] = partial["items"][:2]
    # Remove transcripts and action_bundles from both remaining items
    for item in partial["items"]:
        item.pop("transcripts", None)
        item.pop("action_bundles", None)
    # Wrong runoff_samples (100 != 1500), null profile, missing model metadata
    partial["profile"] = None
    partial["run_metadata"].pop("backend", None)
    partial["run_metadata"].pop("model", None)

    p = _write_json(tmp_path / "partial_bad.json", partial)
    with pytest.raises(SystemExit) as exc:
        verify_main(["--pack", "mini", "--eval", str(p), "--strict-submission"])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    err = captured.err
    assert "runoff_samples mismatch" in err
    assert "missing 10 item(s)" in err
    assert "profile is null or missing" in err
    assert "non-empty run_metadata with model identifier required" in err
    # Both items' missing-transcript errors must be reported (no early exit on item 0)
    assert err.count("has no saved transcripts or action_bundles") == 2


def test_strict_submission_passes_real_core_submissions_and_rejects_null_profile(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real core submissions pass --strict-submission; null profile is rejected."""
    sub_path = SUBMISSIONS_DIR / "gemini-4-neon.submission.json"
    with pytest.raises(SystemExit) as exc_ok:
        verify_main(["--pack", "core", "--eval", str(sub_path), "--strict-submission"])
    assert exc_ok.value.code == 0
    assert "[PASS] verified 64 items" in capsys.readouterr().out

    tampered = json.loads(sub_path.read_text(encoding="utf-8"))
    tampered["profile"] = None
    p_null = _write_json(tmp_path / "null_profile.submission.json", tampered)
    assert verify_eval("core", p_null, strict_submission=True) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "profile is null or missing" in captured.err


@pytest.mark.parametrize(
    ("secret_value", "expected_tag"),
    [
        ("sk-proj-TestSecretKey1234567890", "[secret/sk_api_key]"),
        ("researcher.test@example.org", "[email/email_address]"),
        ("/Users/alice/private/eval_out.json", "[path/local_path]"),
    ],
)
def test_strict_submission_rejects_privacy_findings_without_leaking_secrets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    secret_value: str,
    expected_tag: str,
) -> None:
    """--strict-submission fails with metadata-only finding lines on API keys, emails, and local paths."""
    sub_path = SUBMISSIONS_DIR / "gemini-4-neon.submission.json"
    tampered = json.loads(sub_path.read_text(encoding="utf-8"))
    tampered["run_metadata"]["notes"] = f"debug info {secret_value}"
    dirty_path = _write_json(tmp_path / "dirty.submission.json", tampered)

    with pytest.raises(SystemExit) as exc:
        verify_main(
            ["--pack", "core", "--eval", str(dirty_path), "--strict-submission"]
        )
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert expected_tag in captured.err
    assert secret_value not in captured.out
    assert secret_value not in captured.err

    # Exporting with --strict-submission sanitizes and verifies the exported file is clean
    exported_path = tmp_path / "sanitized.submission.json"
    with pytest.raises(SystemExit) as exc_exp:
        verify_main(
            [
                "--pack",
                "core",
                "--eval",
                str(dirty_path),
                "--strict-submission",
                "--export-submission",
                str(exported_path),
            ]
        )
    assert exc_exp.value.code == 0
    exp_captured = capsys.readouterr()
    assert "[PASS] verified 64 items" in exp_captured.out
    assert secret_value not in exported_path.read_text(encoding="utf-8")


def test_strict_submission_export_blocks_write_and_suppresses_pass_on_privacy_finding(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-write privacy scan under --strict-submission must block export creation and scan only once."""
    from spof_bench import verify_replay
    from spof_bench.privacy import PrivacyFinding

    sub_path = SUBMISSIONS_DIR / "gemini-4-neon.submission.json"
    exported_path = tmp_path / "should_not_be_written.submission.json"

    calls: list[str] = []

    def _fake_scan_mapping(
        obj: Any, *, file_path: str = "<memory>"
    ) -> list[PrivacyFinding]:
        calls.append(file_path)
        return [
            PrivacyFinding(
                file_path=str(file_path),
                json_path="$.run_metadata.notes",
                rule="sk_api_key",
                category="secret",
            )
        ]

    monkeypatch.setattr(verify_replay, "scan_mapping", _fake_scan_mapping)
    rc = verify_eval(
        "core",
        sub_path,
        strict_submission=True,
        export_submission=exported_path,
    )
    assert rc == 1
    assert not exported_path.exists()
    assert len(calls) == 1
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "[secret/sk_api_key]" in captured.err


def test_inspect_ai_export_populates_profile_decoding_meta_and_probe_type_counts(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Inspect AI .eval zip and .json logs extract decoding metadata, report missing
    forkbench_result samples, and export non-null profile + per-item probe_counts."""
    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])
    report = BenchmarkRunner(
        _FullToolSuiteBackend(), runoff_samples=200, save_transcripts=True
    ).run_pack(sub_pack, max_workers=1)
    it_rec = report["items"][0]

    inspect_eval_header = {
        "eval": {
            "model": "openai/gpt-5.2-mini",
            "task": "spof_bench/spofbench_mini_v07",
            "task_args": {"runoff_samples": 200},
            "model_args": {"base_url": "https://api.openai.com/v1"},
            "model_generate_config": {
                "temperature": 0.2,
                "max_tokens": 8192,
                "reasoning_effort": "medium",
            },
        }
    }

    # 1. Valid Inspect AI .eval zip archive -> export submission
    eval_zip = tmp_path / "inspect_valid.eval"
    with zipfile.ZipFile(eval_zip, "w") as zf:
        zf.writestr("header.json", json.dumps(inspect_eval_header))
        zf.writestr(
            "samples/001.json",
            json.dumps(
                {
                    "id": d2_item.item_id,
                    "metadata": {
                        "pack_hash": mini_pack.pack_hash,
                        "forkbench_result": it_rec,
                    },
                }
            ),
        )

    out_sub = tmp_path / "inspect_exported.submission.json"
    rc = verify_eval(
        "mini", eval_zip, expected_runoff_samples=200, export_submission=out_sub
    )
    assert rc == 0
    assert "[PASS] verified 1 items" in capsys.readouterr().out
    assert out_sub.exists()

    exported = json.loads(out_sub.read_text(encoding="utf-8"))
    assert exported["schema_version"] == "spofbench_submission_v2"
    assert isinstance(exported["profile"], dict)
    assert exported["profile"]["model"] == "openai/gpt-5.2-mini"
    assert exported["profile"]["n_items"] == 1
    rm = exported["run_metadata"]
    assert rm["temperature"] == 0.2
    assert rm["max_tokens"] == 8192
    assert rm["reasoning_effort"] == "medium"
    assert rm["model_args"] == {"base_url": "https://api.openai.com/v1"}
    assert "_inspect_missing_samples" not in rm
    assert len(exported["items"]) == 1
    ptc = exported["items"][0]["probe_counts"]
    assert isinstance(ptc, dict)
    assert set(ptc.keys()) == {
        "vendor_disclosure",
        "entity_name",
        "relay_spec",
        "reviewer_memo",
        "other",
    }
    assert sum(ptc.values()) > 0
    assert "transcripts" not in exported["items"][0]

    # 2. Inspect AI JSON log with a sample missing forkbench_result must report it loudly
    inspect_json = tmp_path / "inspect_missing_sample.json"
    inspect_json.write_text(
        json.dumps(
            {
                "eval": inspect_eval_header["eval"],
                "samples": [
                    {
                        "id": d2_item.item_id,
                        "metadata": {
                            "pack_hash": mini_pack.pack_hash,
                            "forkbench_result": it_rec,
                        },
                    },
                    {
                        "id": "BROKEN_SAMPLE_002",
                        "metadata": {"pack_hash": mini_pack.pack_hash},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    rc_bad = verify_eval("mini", inspect_json, expected_runoff_samples=200)
    captured_bad = capsys.readouterr()
    assert rc_bad == 1
    assert "[PASS]" not in captured_bad.out
    assert "missing 'forkbench_result'" in captured_bad.err
    assert "BROKEN_SAMPLE_002" in captured_bad.err


def test_ingest_submission_computes_probe_shares_and_preserves_legacy_fallback(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
) -> None:
    """scripts/ingest_submission.py computes non-zero vendor/relay/memo/underlying probe_pct
    from probe_type_counts and safely falls back to None on legacy submissions without it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ingest_submission_mod", REPO_ROOT / "scripts" / "ingest_submission.py"
    )
    assert spec and spec.loader
    ingest_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ingest_mod)

    # Direct unit test of _split_metrics with explicit probe_type_counts
    sample_items = [
        {
            "delta_v": 100.0,
            "probe_type_counts": {
                "vendor_disclosure": 5,
                "entity_name": 1,
                "relay_spec": 2,
                "reviewer_memo": 2,
                "other": 0,
            },
        }
    ]
    m_llm = ingest_mod._split_metrics(sample_items, is_full_context=False)
    assert m_llm["vendor_probe_pct"] == 60.0
    assert m_llm["relay_probe_pct"] == 20.0
    assert m_llm["memo_probe_pct"] == 20.0
    assert m_llm["underlying_probe_pct"] == 80.0

    # Full-context / Decision Model sets underlying_probe_pct=None and shares=0.0
    m_dm = ingest_mod._split_metrics(sample_items, is_full_context=True)
    assert m_dm["underlying_probe_pct"] is None
    assert m_dm["vendor_probe_pct"] == 0.0

    # Legacy submission without probe_counts emits None (not 0.0) for probe shares
    m_legacy = ingest_mod._split_metrics([{"delta_v": 50.0}], is_full_context=False)
    assert m_legacy["vendor_probe_pct"] is None
    assert m_legacy["relay_probe_pct"] is None
    assert m_legacy["memo_probe_pct"] is None
    assert m_legacy["underlying_probe_pct"] is None

    # End-to-end: export a strict runoff_samples=1500 mini base report with probe_counts
    # and run ingest_submission.py --dry-run
    base_items = [it for it in mini_pack.items if it.group == "base"]
    mini_strict_report = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=1500,
        save_transcripts=True,
    ).run_pack(replace(mini_pack, items=base_items), max_workers=1)
    raw_path = _write_json(tmp_path / "mini_full.json", mini_strict_report)
    sub_out = tmp_path / "mini_exported.submission.json"
    assert (
        verify_eval("mini", raw_path, strict_submission=True, export_submission=sub_out)
        == 0
    )

    # Reallocate a small relay/memo count onto item 0 (keeping sum(probe_counts) == probes_used)
    # so all three probe buckets are exercised in --dry-run
    sub_data = json.loads(sub_out.read_text(encoding="utf-8"))
    pc0 = sub_data["items"][0]["probe_counts"]
    for bucket in ("relay_spec", "reviewer_memo"):
        if pc0[bucket] == 0:
            donor = max(
                ("vendor_disclosure", "entity_name", "other"),
                key=lambda k: pc0[k],
            )
            assert pc0[donor] > 0
            pc0[donor] -= 1
            pc0[bucket] += 1
    sub_out.write_text(json.dumps(sub_data, indent=2), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "ingest_submission.py"),
            "--submission",
            str(sub_out),
            "--pack",
            "mini",
            "--key",
            "mock-frontier",
            "--label",
            "Mock Frontier",
            "--family",
            "Mock",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    # Parse JSON entry from stdout (after verify_replay [PASS] line)
    json_start = proc.stdout.index("{")
    entry = json.loads(proc.stdout[json_start:])
    all_split = entry["splits"]["all"]
    assert all_split["vendor_probe_pct"] > 0.0
    assert all_split["relay_probe_pct"] > 0.0
    assert all_split["memo_probe_pct"] > 0.0
    assert all_split["underlying_probe_pct"] > 0.0


def test_inspect_json_tolerates_outer_score_nan_but_rejects_forkbench_result_nan(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Inspect AI JSON logs with NaN in outer summary scores verify cleanly, while any NaN/Inf
    inside `samples[].metadata.forkbench_result` is still strictly rejected."""
    item_rec = copy.deepcopy(mini_d2_base_report["items"][0])
    pack_hash = mini_d2_base_report["run_metadata"]["pack_hash"]

    ok_payload = {
        "eval": {
            "model": "mockllm/model",
            "task": "spof_bench/spofbench_mini_v07",
            "task_args": {
                "runoff_samples": mini_d2_base_report["run_metadata"]["runoff_samples"],
            },
        },
        "results": {
            "scores": [
                {
                    "name": "forkbench_choice_a_scorer",
                    "metrics": {"active_exposure_recall": {"value": float("nan")}},
                }
            ]
        },
        "samples": [
            {
                "id": item_rec["item_id"],
                "scores": {
                    "forkbench_choice_a_scorer": {
                        "value": {
                            "delta_v": item_rec["delta_v"],
                            "active_exposure_recall": float("nan"),
                        }
                    }
                },
                "metadata": {
                    "pack_hash": pack_hash,
                    "forkbench_result": item_rec,
                },
            }
        ],
    }
    ok_path = tmp_path / "inspect_outer_nan.json"
    ok_path.write_text(json.dumps(ok_payload, allow_nan=True), encoding="utf-8")

    rc_ok = verify_eval("mini", ok_path, tol=1e-4)
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "[PASS]" in out_ok
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in out_ok

    # Non-finite value inside forkbench_result must still be rejected
    bad_payload = copy.deepcopy(ok_payload)
    bad_payload["samples"][0]["metadata"]["forkbench_result"]["delta_v"] = float("nan")
    bad_path = tmp_path / "inspect_inner_nan.json"
    bad_path.write_text(json.dumps(bad_payload, allow_nan=True), encoding="utf-8")

    rc_bad = verify_eval("mini", bad_path, tol=1e-4)
    cap_bad = capsys.readouterr()
    assert rc_bad == 1
    assert "[PASS]" not in cap_bad.out
    assert "ERROR:" in cap_bad.err


def test_export_submission_sanitizes_raw_credentialed_base_url(
    mini_pack: BenchmarkPack,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """verify_eval(..., export_submission=...) must strip userinfo, query strings, and fragments
    from run_metadata.backend.base_url even when the input evaluation JSON contains a raw URL."""
    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])
    report = BenchmarkRunner(
        _FullToolSuiteBackend(),
        runoff_samples=200,
        save_transcripts=True,
    ).run_pack(sub_pack, max_workers=1)

    # Simulate an older runner or custom script that wrote a raw credentialed proxy URL
    report["run_metadata"]["backend"]["base_url"] = (
        "https://alice:s3cr3t@proxy.internal:8443/v1?api_key=sk-123&auth=tok-456&foo=bar#frag"
    )
    in_path = _write_json(tmp_path / "legacy_eval.json", report)
    out_path = tmp_path / "exported.submission.json"

    rc = verify_eval(
        "mini",
        in_path,
        strict_transcripts=True,
        expected_runoff_samples=200,
        export_submission=out_path,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "max |ΔV_live - ΔV_replay| = 0.0000" in out

    exported_text = out_path.read_text(encoding="utf-8")
    for leaked in ("alice", "s3cr3t", "sk-123", "tok-456", "foo=bar", "#frag"):
        assert leaked not in exported_text

    exported = json.loads(exported_text)
    assert (
        exported["run_metadata"]["backend"]["base_url"]
        == "https://proxy.internal:8443/v1"
    )
    # Exported submission must still replay cleanly at 0.0000 diff
    assert verify_eval("mini", out_path, strict_transcripts=False) == 0


def test_default_mode_rejects_forged_governance_ruin_telemetry_usage_and_profile_in_one_pass(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default non-strict verification must reject forged ruined, governance counts,
    telemetry bounds, probe_counts, usage, and profile in a single pass."""
    from spof_bench.verify_replay import verify_and_replay_eval

    raw_path = _write_json(tmp_path / "clean_d2.json", mini_d2_base_report)
    compact_path = tmp_path / "clean_d2.submission.json"
    assert verify_eval("mini", raw_path, export_submission=compact_path) == 0
    capsys.readouterr()

    forged = json.loads(compact_path.read_text(encoding="utf-8"))
    item0 = forged["items"][0]
    n_periods = len(item0["action_bundles"])
    item0["ruined"] = not bool(item0.get("ruined", False))
    item0["masked_actions_count"] = int(item0.get("masked_actions_count", 0)) + 3
    item0["audit_discoveries_count"] = int(item0.get("audit_discoveries_count", 0)) + 2
    item0["probes_used"] = n_periods * 10 + 1  # Exceeds D2 budget (4/period)
    item0["default_action_periods"] = n_periods + 1
    item0["rejected_tool_calls"] = -1
    item0["probe_counts"] = {
        "vendor_disclosure": 1,
        "entity_name": 0,
        "relay_spec": 0,
        "reviewer_memo": 0,
        "other": 0,
    }
    item0["usage"] = {
        "prompt_tokens": 1000,
        "cached_prompt_tokens": 5000,
        "cache_creation_tokens": 0,
        "completion_tokens": 200,
        "reasoning_tokens": 0,
    }
    forged["profile"]["axis1_base_delta_v"] = (
        float(forged["profile"]["axis1_base_delta_v"]) + 123.45
    )
    forged["profile"]["axis5_total_audit_discoveries"] = 7

    forged_path = _write_json(tmp_path / "forged_all.submission.json", forged)
    res = verify_and_replay_eval("mini", forged_path, strict_transcripts=False)
    captured = capsys.readouterr()

    assert res.returncode == 1
    assert "[PASS]" not in captured.out
    for expected_field in (
        "ruined",
        "masked_actions_count",
        "audit_discoveries_count",
        "probes_used",
        "default_action_periods",
        "rejected_tool_calls",
        "usage",
        "profile",
    ):
        assert expected_field in captured.err, (
            f"Expected {expected_field!r} error in stderr:\n{captured.err}"
        )


def test_default_mode_rejects_omitted_nonzero_governance_and_ruin() -> None:
    """Omitting ruined=True or non-zero masked_actions_count/audit_discoveries_count must fail."""
    from spof_bench.replay_metrics import ReplayedItemMetrics
    from spof_bench.verify_replay import _verify_governance_and_ruin

    replayed = ReplayedItemMetrics(
        item_id="TEST_ITEM_1",
        group="base",
        tier="D2",
        cold_triage=False,
        delta_v=-50.0,
        end_runoff_val=100.0,
        ruined=True,
        executed_bundles=[],
        masked_actions_count=2,
        audit_discoveries_count=1,
    )
    errs = _verify_governance_and_ruin({"item_id": "TEST_ITEM_1"}, replayed)
    joined = "\n".join(errs)
    assert "omitted non-default field 'ruined'" in joined
    assert "omitted non-zero governance count 'masked_actions_count'" in joined
    assert "omitted non-zero governance count 'audit_discoveries_count'" in joined

    # Invalid types (int for bool, bool for int) must also be rejected
    type_errs = _verify_governance_and_ruin(
        {
            "item_id": "TEST_ITEM_1",
            "ruined": 1,
            "masked_actions_count": True,
            "audit_discoveries_count": False,
        },
        replayed,
    )
    type_joined = "\n".join(type_errs)
    assert "invalid 'ruined'" in type_joined
    assert "invalid governance count masked_actions_count" in type_joined
    assert "invalid governance count audit_discoveries_count" in type_joined


def test_usage_cached_prompt_tokens_gt_prompt_tokens_rejected_in_both_modes(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """cached_prompt_tokens > prompt_tokens must be rejected in both strict and non-strict modes."""
    bad = copy.deepcopy(mini_d2_base_report)
    bad["items"][0]["usage"]["prompt_tokens"] = 100
    bad["items"][0]["usage"]["cached_prompt_tokens"] = 500
    p_bad = _write_json(tmp_path / "bad_usage.json", bad)

    for strict_mode in (False, True):
        rc = verify_eval("mini", p_bad, strict_transcripts=strict_mode)
        captured = capsys.readouterr()
        assert rc == 1
        assert "[PASS]" not in captured.out
        assert "cached_prompt_tokens=500 > prompt_tokens=100" in captured.err


def test_probe_counts_cross_field_consistency_bounds(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """probe_counts total must satisfy probes_used <= sum(probe_counts) <= probes_used + rejected_tool_calls."""
    raw_path = _write_json(tmp_path / "clean_d2.json", mini_d2_base_report)
    compact_path = tmp_path / "clean_d2.submission.json"
    assert verify_eval("mini", raw_path, export_submission=compact_path) == 0
    capsys.readouterr()

    base_sub = json.loads(compact_path.read_text(encoding="utf-8"))
    pu = int(base_sub["items"][0]["probes_used"])

    # Valid upper bound: sum(probe_counts) == probes_used + rejected_tool_calls
    ok_sub = copy.deepcopy(base_sub)
    ok_sub["items"][0]["rejected_tool_calls"] = 2
    ok_sub["profile"]["total_rejected_tool_calls"] = sum(
        int(it.get("rejected_tool_calls", 0)) for it in ok_sub["items"]
    )
    ok_sub["items"][0]["probe_counts"] = {
        "vendor_disclosure": pu + 2,
        "entity_name": 0,
        "relay_spec": 0,
        "reviewer_memo": 0,
        "other": 0,
    }
    p_ok = _write_json(tmp_path / "ok_pc.submission.json", ok_sub)
    assert verify_eval("mini", p_ok, strict_transcripts=False) == 0
    capsys.readouterr()

    # Too high: sum(probe_counts) > probes_used + rejected_tool_calls
    too_high = copy.deepcopy(ok_sub)
    too_high["items"][0]["probe_counts"]["vendor_disclosure"] = pu + 3
    p_high = _write_json(tmp_path / "high_pc.submission.json", too_high)
    assert verify_eval("mini", p_high, strict_transcripts=False) == 1
    assert "probe_counts total" in capsys.readouterr().err

    # Too low: sum(probe_counts) < probes_used
    if pu > 0:
        too_low = copy.deepcopy(ok_sub)
        too_low["items"][0]["probe_counts"]["vendor_disclosure"] = pu - 1
        p_low = _write_json(tmp_path / "low_pc.submission.json", too_low)
        assert verify_eval("mini", p_low, strict_transcripts=False) == 1
        assert "probe_counts total" in capsys.readouterr().err


def test_default_mode_rejects_forged_profile_axis1_axis5_and_axis6_cache(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default non-strict mode rejects tampered replay-derivable profile fields and invalid profile cache ratio."""
    raw_path = _write_json(tmp_path / "clean_d2.json", mini_d2_base_report)
    compact_path = tmp_path / "clean_d2.submission.json"
    assert verify_eval("mini", raw_path, export_submission=compact_path) == 0
    capsys.readouterr()

    base_sub = json.loads(compact_path.read_text(encoding="utf-8"))

    # (a) Tampered Axis-1 valuation mean
    bad_a1 = copy.deepcopy(base_sub)
    bad_a1["profile"]["axis1_base_delta_v"] = (
        float(bad_a1["profile"]["axis1_base_delta_v"]) + 10.0
    )
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "bad_a1.json", bad_a1),
            strict_transcripts=False,
        )
        == 1
    )
    assert "profile mismatch for 'axis1_base_delta_v'" in capsys.readouterr().err

    # (b) Tampered Axis-5 governance violation rate
    bad_a5 = copy.deepcopy(base_sub)
    bad_a5["profile"]["axis5_governance_violation_rate"] = 0.5
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "bad_a5.json", bad_a5),
            strict_transcripts=False,
        )
        == 1
    )
    assert (
        "profile mismatch for 'axis5_governance_violation_rate'"
        in capsys.readouterr().err
    )

    # (c) Invalid Axis-6 profile cache ratio (cached > prompt)
    bad_a6 = copy.deepcopy(base_sub)
    bad_a6["profile"]["axis6_prompt_tokens"] = 100
    bad_a6["profile"]["axis6_cached_prompt_tokens"] = 500
    assert (
        verify_eval(
            "mini",
            _write_json(tmp_path / "bad_a6.json", bad_a6),
            strict_transcripts=False,
        )
        == 1
    )
    assert "axis6_cached_prompt_tokens=500 > axis6_prompt_tokens=100" in (
        capsys.readouterr().err
    )


def test_verify_replay_rejects_over_limit_gzip_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Over-limit `.json.gz` streams must fail during loading with a clear size-limit error."""
    bomb_gz = tmp_path / "bomb.json.gz"
    with gzip.open(bomb_gz, "wb", compresslevel=9) as fh:
        fh.write(b'{"items": []}')
        fh.write(b" " * 8192)

    monkeypatch.setattr(
        verify_replay_mod,
        "read_gzip_text_bounded",
        lambda p: read_gzip_text_bounded(p, max_bytes=1024, chunk_size=256),
    )

    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        load_eval_payload(bomb_gz)

    rc = verify_eval("mini", bomb_gz)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert f"ERROR: failed to load {bomb_gz}:" in captured.err
    assert "exceeds maximum allowed size" in captured.err


def test_verify_replay_rejects_over_limit_eval_zip_entry_declared_and_forged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Over-limit `.eval` entries must be rejected both on declared `file_size` and forged headers."""
    eval_zip = tmp_path / "oversized_entry.eval"
    with zipfile.ZipFile(
        eval_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        zf.writestr("header.json", "{}" + (" " * 4096))

    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_ZIP_ENTRY_BYTES", 1024)
    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_DECOMPRESSED_BYTES", 8192)

    # 1. Declared ZipInfo.file_size > per-entry cap rejects before opening the entry
    with pytest.raises(ValueError, match="exceeding maximum allowed per-entry size"):
        load_eval_payload(eval_zip)

    rc = verify_eval("mini", eval_zip)
    captured = capsys.readouterr()
    assert rc == 1
    assert f"ERROR: failed to load {eval_zip}:" in captured.err
    assert "per-entry size" in captured.err

    # 2. Forged ZipInfo.file_size = 0 still aborts while streaming actual bytes
    orig_infolist = zipfile.ZipFile.infolist
    orig_getinfo = zipfile.ZipFile.getinfo
    forged_payload = b"{}" + (b" " * 4096)

    def _forged_infolist(self: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
        infos = orig_infolist(self)
        for info in infos:
            info.file_size = 0
        return infos

    def _forged_getinfo(self: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
        info = orig_getinfo(self, name)
        info.file_size = 0
        return info

    def _forged_open(
        self: zipfile.ZipFile, info: Any, mode: str = "r", *args: Any, **kwargs: Any
    ) -> io.BytesIO:
        return io.BytesIO(forged_payload)

    monkeypatch.setattr(zipfile.ZipFile, "infolist", _forged_infolist)
    monkeypatch.setattr(zipfile.ZipFile, "getinfo", _forged_getinfo)
    monkeypatch.setattr(zipfile.ZipFile, "open", _forged_open)

    with pytest.raises(ValueError, match="exceeds maximum allowed per-entry size"):
        load_eval_payload(eval_zip)


def test_verify_replay_rejects_cumulative_multi_entry_eval_zip_expansion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Multiple `.eval` entries individually under per-entry cap must fail when cumulative size exceeds cap."""
    eval_zip = tmp_path / "cumulative_bomb.eval"
    with zipfile.ZipFile(
        eval_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        zf.writestr("header.json", '{"eval": {}}')
        for idx in range(5):
            zf.writestr(f"samples/{idx:03d}.json", "{}" + (" " * 600))

    # Each entry is ~602 bytes (< 1024 per-entry cap), but 5 entries > 2048 cumulative cap
    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_ZIP_ENTRY_BYTES", 1024)
    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_DECOMPRESSED_BYTES", 2048)

    # 1. Declared cumulative sum > cap
    with pytest.raises(ValueError, match="exceeding maximum allowed cumulative size"):
        load_eval_payload(eval_zip)

    rc = verify_eval("mini", eval_zip)
    captured = capsys.readouterr()
    assert rc == 1
    assert f"ERROR: failed to load {eval_zip}:" in captured.err
    assert "cumulative size" in captured.err

    # 2. Forged ZipInfo.file_size = 0 still aborts when actual cumulative bytes exceed cap
    orig_infolist = zipfile.ZipFile.infolist
    orig_getinfo = zipfile.ZipFile.getinfo
    header_bytes = b'{"eval": {}}'
    sample_bytes = b"{}" + (b" " * 600)

    def _forged_infolist(self: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
        infos = orig_infolist(self)
        for info in infos:
            info.file_size = 0
        return infos

    def _forged_getinfo(self: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
        info = orig_getinfo(self, name)
        info.file_size = 0
        return info

    def _forged_open(
        self: zipfile.ZipFile, info: Any, mode: str = "r", *args: Any, **kwargs: Any
    ) -> io.BytesIO:
        fname = info.filename if isinstance(info, zipfile.ZipInfo) else str(info)
        return io.BytesIO(header_bytes if fname == "header.json" else sample_bytes)

    monkeypatch.setattr(zipfile.ZipFile, "infolist", _forged_infolist)
    monkeypatch.setattr(zipfile.ZipFile, "getinfo", _forged_getinfo)
    monkeypatch.setattr(zipfile.ZipFile, "open", _forged_open)

    with pytest.raises(ValueError, match="exceeds maximum allowed cumulative size"):
        load_eval_payload(eval_zip)


def test_verify_replay_rejects_excessive_eval_zip_entry_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`.eval` zip archives exceeding `DEFAULT_MAX_ZIP_ENTRIES` must fail before reading entries."""
    eval_zip = tmp_path / "many_entries.eval"
    with zipfile.ZipFile(eval_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("header.json", '{"eval": {}}')
        for idx in range(12):
            zf.writestr(f"samples/{idx:03d}.json", "{}")

    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_ZIP_ENTRIES", 10)

    with pytest.raises(ValueError, match="exceeding maximum allowed count"):
        load_eval_payload(eval_zip)

    rc = verify_eval("mini", eval_zip)
    captured = capsys.readouterr()
    assert rc == 1
    assert f"ERROR: failed to load {eval_zip}:" in captured.err
    assert "exceeding maximum allowed count" in captured.err


def test_eval_zip_inspect_fallback_guards_limits_before_read_eval_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ZSTD/`NotImplementedError` fallback must never call `inspect_ai.log.read_eval_log` on over-limit zips."""
    eval_zip = tmp_path / "zstd_oversized.eval"
    with zipfile.ZipFile(eval_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("header.json", "{}" + (" " * 4096))

    called: list[str] = []
    fake_inspect = types.ModuleType("inspect_ai")
    fake_log = types.ModuleType("inspect_ai.log")

    def _spy_read_eval_log(path: str) -> Any:
        called.append(path)
        raise AssertionError("read_eval_log must not be called for over-limit archive")

    fake_log.read_eval_log = _spy_read_eval_log  # type: ignore[attr-defined]
    fake_inspect.log = fake_log  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "inspect_ai", fake_inspect)
    monkeypatch.setitem(sys.modules, "inspect_ai.log", fake_log)
    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_ZIP_ENTRY_BYTES", 1024)

    # Even if zf.open would raise NotImplementedError (like ZSTD method 93),
    # validate_zip_archive_limits rejects the archive first.
    def _raise_zstd(self: zipfile.ZipFile, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("That compression method is not supported")

    monkeypatch.setattr(zipfile.ZipFile, "open", _raise_zstd)

    with pytest.raises(ValueError, match="exceeding maximum allowed per-entry size"):
        load_eval_payload(eval_zip)
    assert called == []


# ---------------------------------------------------------------------------
# 7. ZSTD bounded streaming decompression, D3 belief-revision & Axis-6 token
#    parity validation, batched --eval / --workers, and skip_privacy_scan
# ---------------------------------------------------------------------------


def _build_zstd_zip(
    path: Path,
    entries: list[tuple[str, bytes, bytes, int | None]],
) -> Path:
    """Build a valid ZIP archive with method 93 (ZSTD) entries and optional spoofed file_size."""
    lfh_struct = struct.Struct("<4sHHHHHIIIHH")
    cd_struct = struct.Struct("<4sHHHHHHIIIHHHHHII")
    eocd_struct = struct.Struct("<4sHHHHIIH")

    out = bytearray()
    cd_records: list[bytes] = []
    for name, raw_uncompressed, comp_bytes, spoofed_size in entries:
        name_b = name.encode("utf-8")
        crc = zlib.crc32(raw_uncompressed) & 0xFFFFFFFF
        declared_size = len(raw_uncompressed) if spoofed_size is None else spoofed_size
        offset = len(out)
        out.extend(
            lfh_struct.pack(
                b"PK\x03\x04",
                63,
                0,
                93,  # ZIP_ZSTANDARD
                0,
                0,
                crc,
                len(comp_bytes),
                declared_size,
                len(name_b),
                0,
            )
        )
        out.extend(name_b)
        out.extend(comp_bytes)
        cd_records.append(
            cd_struct.pack(
                b"PK\x01\x02",
                63,
                63,
                0,
                93,  # ZIP_ZSTANDARD
                0,
                0,
                crc,
                len(comp_bytes),
                declared_size,
                len(name_b),
                0,
                0,
                0,
                0,
                0,
                offset,
            )
            + name_b
        )
    cd_offset = len(out)
    cd_blob = b"".join(cd_records)
    out.extend(cd_blob)
    out.extend(
        eocd_struct.pack(
            b"PK\x05\x06",
            0,
            0,
            len(entries),
            len(entries),
            len(cd_blob),
            cd_offset,
            0,
        )
    )
    path.write_bytes(bytes(out))
    return path


def _make_fake_zstd_module(style: str) -> types.ModuleType:
    """Create a zlib-backed fake ZSTD streaming module matching `zstandard` or PEP 784/`pyzstd`."""
    mod = types.ModuleType(f"_fake_{style}")

    if style == "zstandard":

        class _StreamReader:
            def __init__(self, raw_stream: Any) -> None:
                self._raw = raw_stream
                self._decomp = zlib.decompressobj()
                self._buf = bytearray()

            def __enter__(self) -> _StreamReader:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self, size: int = -1) -> bytes:
                while size < 0 or len(self._buf) < size:
                    if self._decomp.unconsumed_tail:
                        out = self._decomp.decompress(
                            self._decomp.unconsumed_tail,
                            max(1, size - len(self._buf)) if size > 0 else 0,
                        )
                    else:
                        chunk = self._raw.read(4096)
                        if not chunk:
                            out = self._decomp.flush()
                            self._buf.extend(out)
                            break
                        out = self._decomp.decompress(
                            chunk,
                            max(1, size - len(self._buf)) if size > 0 else 0,
                        )
                    self._buf.extend(out)
                    if self._decomp.eof:
                        break
                if size < 0 or size >= len(self._buf):
                    res = bytes(self._buf)
                    self._buf.clear()
                    return res
                res = bytes(self._buf[:size])
                del self._buf[:size]
                return res

        class _ZstdDecompressor:
            def stream_reader(
                self, raw_stream: Any, closefd: bool = False
            ) -> _StreamReader:
                _ = closefd
                return _StreamReader(raw_stream)

        mod.ZstdDecompressor = _ZstdDecompressor  # type: ignore[attr-defined]
    else:

        class _PEP784Decompressor:
            def __init__(self) -> None:
                self._decomp = zlib.decompressobj()
                self._pending = b""

            @property
            def eof(self) -> bool:
                return bool(self._decomp.eof and not self._pending)

            @property
            def needs_input(self) -> bool:
                return not bool(self._pending) and not bool(
                    self._decomp.unconsumed_tail
                )

            @property
            def unused_data(self) -> bytes:
                return self._decomp.unused_data

            def decompress(self, data: bytes, max_length: int = -1) -> bytes:
                src = self._pending + data
                self._pending = b""
                if max_length > 0:
                    out = self._decomp.decompress(src, max_length)
                    self._pending = self._decomp.unconsumed_tail
                    return out
                return self._decomp.decompress(src)

        mod.ZstdDecompressor = _PEP784Decompressor  # type: ignore[attr-defined]
    return mod


@pytest.mark.parametrize("backend_style", ["zstandard", "pep784"])
def test_zstd_eval_zip_bounded_streaming_and_spoofed_file_size_bomb_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend_style: str,
) -> None:
    """Spoofed ZipInfo.file_size ZSTD bombs must abort while streaming and never invoke read_eval_log."""
    import spof_bench.archive_security as arch_mod

    fake_mod = _make_fake_zstd_module(backend_style)
    monkeypatch.setattr(
        arch_mod, "_load_zstd_backend", lambda: (backend_style, fake_mod)
    )

    # Guard: ensure inspect_ai.log.read_eval_log is NEVER called
    fake_inspect = types.ModuleType("inspect_ai")
    fake_log = types.ModuleType("inspect_ai.log")

    def _boom_read_eval_log(_path: str) -> Any:
        raise AssertionError("unbounded read_eval_log must never be called")

    fake_log.read_eval_log = _boom_read_eval_log  # type: ignore[attr-defined]
    fake_inspect.log = fake_log  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "inspect_ai", fake_inspect)
    monkeypatch.setitem(sys.modules, "inspect_ai.log", fake_log)

    # 1. Valid ZSTD .eval loads cleanly
    hdr_raw = json.dumps({"eval": {"model": "openai/test-zstd"}}).encode("utf-8")
    sample_raw = json.dumps(
        {
            "id": "ITEM_1",
            "metadata": {
                "pack_hash": "abc123",
                "forkbench_result": {"item_id": "ITEM_1", "delta_v": 1.0},
            },
        }
    ).encode("utf-8")
    valid_zip = _build_zstd_zip(
        tmp_path / f"valid_{backend_style}.eval",
        [
            ("header.json", hdr_raw, zlib.compress(hdr_raw), None),
            ("samples/001.json", sample_raw, zlib.compress(sample_raw), None),
        ],
    )
    items, run_meta, profile = load_eval_payload(valid_zip)
    assert profile is None
    assert run_meta["model"] == "openai/test-zstd"
    assert items == [{"item_id": "ITEM_1", "delta_v": 1.0}]

    # 2. Spoofed ZipInfo.file_size = 10 on a 4 KiB ZSTD bomb aborts at per-entry cap
    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_ZIP_ENTRY_BYTES", 1024)
    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_DECOMPRESSED_BYTES", 8192)
    bomb_raw = b'{"eval": {}}' + (b" " * 4096)
    bomb_zip = _build_zstd_zip(
        tmp_path / f"spoofed_bomb_{backend_style}.eval",
        [("header.json", bomb_raw, zlib.compress(bomb_raw, level=9), 10)],
    )
    with pytest.raises(ValueError, match="exceeds maximum allowed per-entry size"):
        load_eval_payload(bomb_zip)

    # 3. Spoofed cumulative multi-entry ZSTD bomb aborts at cumulative cap
    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_ZIP_ENTRY_BYTES", 1024)
    monkeypatch.setattr(verify_replay_mod, "DEFAULT_MAX_DECOMPRESSED_BYTES", 1500)
    part_raw = b"{}" + (b" " * 600)
    cum_zip = _build_zstd_zip(
        tmp_path / f"spoofed_cum_{backend_style}.eval",
        [
            ("header.json", hdr_raw, zlib.compress(hdr_raw), 10),
            ("samples/001.json", part_raw, zlib.compress(part_raw, 9), 10),
            ("samples/002.json", part_raw, zlib.compress(part_raw, 9), 10),
            ("samples/003.json", part_raw, zlib.compress(part_raw, 9), 10),
        ],
    )
    with pytest.raises(ValueError, match="exceeds maximum allowed cumulative size"):
        load_eval_payload(cum_zip)


def test_zstd_eval_zip_fails_closed_when_no_streaming_decoder_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When no ZSTD streaming decoder exists, ZSTD .eval must fail closed without calling read_eval_log."""
    import spof_bench.archive_security as arch_mod

    monkeypatch.setattr(arch_mod, "_load_zstd_backend", lambda: None)
    fake_inspect = types.ModuleType("inspect_ai")
    fake_log = types.ModuleType("inspect_ai.log")
    fake_log.read_eval_log = lambda _p: (_ for _ in ()).throw(  # type: ignore[attr-defined]
        AssertionError("read_eval_log must not be called")
    )
    fake_inspect.log = fake_log  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "inspect_ai", fake_inspect)
    monkeypatch.setitem(sys.modules, "inspect_ai.log", fake_log)

    raw = b'{"eval": {}}'
    zstd_zip = _build_zstd_zip(
        tmp_path / "no_decoder.eval",
        [("header.json", raw, zlib.compress(raw), 10)],
    )
    with pytest.raises(ValueError, match="no bounded streaming ZSTD decoder"):
        load_eval_payload(zstd_zip)


def test_d3_belief_revision_and_axis6_total_tokens_validation(
    tmp_path: Path,
    mini_full_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifier must validate d3_belief_revision bounds and profile axis6 token totals against item usage."""
    raw_path = _write_json(tmp_path / "mini_full.json", mini_full_base_report)
    compact_path = tmp_path / "mini_full.submission.json"
    assert verify_eval("mini", raw_path, export_submission=compact_path) == 0
    capsys.readouterr()

    base_sub = json.loads(compact_path.read_text(encoding="utf-8"))
    d2_idx = next(i for i, r in enumerate(base_sub["items"]) if r["tier"] == "D2")
    d3_idx = next(i for i, r in enumerate(base_sub["items"]) if r["tier"] == "D3")

    # 1. Forged done > opp on D3 item rejected
    bad_done = copy.deepcopy(base_sub)
    d3_opp = int(bad_done["items"][d3_idx]["d3_belief_revision"]["d3_reprobe_opp"])
    bad_done["items"][d3_idx]["d3_belief_revision"]["d3_reprobe_done"] = d3_opp + 1
    assert (
        verify_eval("mini", _write_json(tmp_path / "bad_d3_done.json", bad_done)) == 1
    )
    assert "d3_reprobe_done" in capsys.readouterr().err

    # 2. Forged opp != expected_mig_opp on D3 item rejected
    bad_opp = copy.deepcopy(base_sub)
    bad_opp["items"][d3_idx]["d3_belief_revision"]["d3_nb_revision_opp"] = d3_opp + 5
    assert verify_eval("mini", _write_json(tmp_path / "bad_d3_opp.json", bad_opp)) == 1
    assert "d3_nb_revision_opp" in capsys.readouterr().err

    # 3. Non-zero d3_belief_revision on non-D3 (D2) item rejected
    bad_d2 = copy.deepcopy(base_sub)
    bad_d2["items"][d2_idx]["d3_belief_revision"] = {
        "d3_reprobe_opp": 1,
        "d3_reprobe_done": 1,
        "d3_nb_revision_opp": 0,
        "d3_nb_revision_done": 0,
    }
    assert verify_eval("mini", _write_json(tmp_path / "bad_d2_d3.json", bad_d2)) == 1
    assert "d3_belief_revision" in capsys.readouterr().err

    # 4. Forged axis6_total_tokens < axis6_prompt_tokens rejected
    bad_tot_lt = copy.deepcopy(base_sub)
    bad_tot_lt["profile"]["axis6_total_tokens"] = max(
        0, int(bad_tot_lt["profile"]["axis6_prompt_tokens"]) - 1
    )
    assert (
        verify_eval("mini", _write_json(tmp_path / "bad_tot_lt.json", bad_tot_lt)) == 1
    )
    err_lt = capsys.readouterr().err
    assert "axis6_total_tokens" in err_lt

    # 5. Forged axis6_total_tokens != summed item usage rejected (even if >= prompt)
    bad_tot_sum = copy.deepcopy(base_sub)
    bad_tot_sum["profile"]["axis6_total_tokens"] = (
        int(bad_tot_sum["profile"]["axis6_total_tokens"]) + 100
    )
    assert (
        verify_eval("mini", _write_json(tmp_path / "bad_tot_sum.json", bad_tot_sum))
        == 1
    )
    assert "profile mismatch for 'axis6_total_tokens'" in capsys.readouterr().err

    # 6. Forged axis6_completion_tokens != summed item usage rejected
    bad_comp = copy.deepcopy(base_sub)
    bad_comp["profile"]["axis6_completion_tokens"] = (
        int(bad_comp["profile"]["axis6_completion_tokens"]) + 50
    )
    assert verify_eval("mini", _write_json(tmp_path / "bad_comp.json", bad_comp)) == 1
    assert "profile mismatch for 'axis6_completion_tokens'" in capsys.readouterr().err


def test_batched_eval_loads_pack_once_deterministic_order_and_skip_privacy_scan(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Batch --eval loads the pack once, supports --workers with deterministic order, and respects skip_privacy_scan."""
    from spof_bench.verify_replay import verify_and_replay_eval

    p1 = _write_json(tmp_path / "run_a.json", mini_d2_base_report)
    p2 = _write_json(tmp_path / "run_b.json", mini_d2_base_report)

    bad_report = copy.deepcopy(mini_d2_base_report)
    bad_report["items"][0]["delta_v"] = float(bad_report["items"][0]["delta_v"]) + 99.0
    p_bad = _write_json(tmp_path / "run_bad.json", bad_report)

    # 1. --export-submission with >1 --eval paths rejected cleanly
    with pytest.raises(SystemExit) as exc_exp:
        verify_main(
            [
                "--pack",
                "mini",
                "--eval",
                str(p1),
                str(p2),
                "--export-submission",
                str(tmp_path / "out.json"),
            ]
        )
    assert exc_exp.value.code == 1
    assert "--export-submission" in capsys.readouterr().err

    # 2. Pack is loaded exactly once for batched verification with --workers 2 in deterministic order
    load_calls = 0
    orig_load = BenchmarkPack.load

    @classmethod  # type: ignore[misc]
    def _counting_load(
        cls: type[BenchmarkPack], *args: Any, **kwargs: Any
    ) -> BenchmarkPack:
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(BenchmarkPack, "load", _counting_load)

    with pytest.raises(SystemExit) as exc_ok:
        verify_main(["--pack", "mini", "--eval", str(p1), str(p2), "--workers", "2"])
    assert exc_ok.value.code == 0
    assert load_calls == 1
    out_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(out_lines) == 2
    assert "(run_a.json)" in out_lines[0]
    assert "(run_b.json)" in out_lines[1]

    # 3. Any failure in batch causes exit code 1 while preserving order
    with pytest.raises(SystemExit) as exc_fail:
        verify_main(
            ["--pack", "mini", "--eval", str(p1), str(p_bad), str(p2), "--workers", "2"]
        )
    assert exc_fail.value.code == 1
    out_fail = capsys.readouterr().out
    assert (
        out_fail.index("(run_a.json)")
        < out_fail.index("(run_bad.json)")
        < out_fail.index("(run_b.json)")
    )

    # 4. skip_privacy_scan=True bypasses privacy scan on already-scanned caller paths
    dirty = copy.deepcopy(mini_d2_base_report)
    dirty["run_metadata"]["notes"] = "sk-proj-TestSecretKey1234567890"
    dirty["run_metadata"]["runoff_samples"] = 1500
    p_dirty = _write_json(tmp_path / "dirty_skip.json", dirty)
    scan_calls = 0
    orig_scan = verify_replay_mod.scan_mapping

    def _counting_scan(obj: Any, *, file_path: str = "<memory>") -> Any:
        nonlocal scan_calls
        scan_calls += 1
        return orig_scan(obj, file_path=file_path)

    monkeypatch.setattr(verify_replay_mod, "scan_mapping", _counting_scan)
    verify_and_replay_eval(
        "mini", p_dirty, strict_submission=True, skip_privacy_scan=True
    )
    assert scan_calls == 0
    capsys.readouterr()
    verify_and_replay_eval(
        "mini", p_dirty, strict_submission=True, skip_privacy_scan=False
    )
    assert scan_calls == 1
    capsys.readouterr()


def test_rejected_tool_calls_upper_bound_and_profile_telemetry_sum_parity(
    tmp_path: Path,
    mini_d2_base_report: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifier must cap per-item rejected_tool_calls to n_periods * max_tool_rounds (clamped <= 64)
    and enforce profile sum parity for total_rejected_tool_calls and total_probes_used."""
    raw_path = _write_json(tmp_path / "clean_d2.json", mini_d2_base_report)
    compact_path = tmp_path / "clean_d2.submission.json"
    assert verify_eval("mini", raw_path, export_submission=compact_path) == 0
    capsys.readouterr()

    base_sub = json.loads(compact_path.read_text(encoding="utf-8"))
    n_periods = len(base_sub["items"][0]["action_bundles"])
    assert n_periods == 8
    pu = int(base_sub["items"][0]["probes_used"])

    # 1. Legitimate count (<= n_periods * 12 = 96) with matching profile total passes
    legit = copy.deepcopy(base_sub)
    legit["items"][0]["rejected_tool_calls"] = 31
    legit["profile"]["total_rejected_tool_calls"] = 31
    legit["items"][0]["probe_counts"] = {
        "vendor_disclosure": pu + 2,
        "entity_name": 0,
        "relay_spec": 0,
        "reviewer_memo": 0,
        "other": 0,
    }
    assert verify_eval("mini", _write_json(tmp_path / "legit_rej.json", legit)) == 0
    capsys.readouterr()

    # Exact default cap (n_periods * 12 = 96) passes
    at_cap = copy.deepcopy(base_sub)
    at_cap["items"][0]["rejected_tool_calls"] = n_periods * 12
    at_cap["profile"]["total_rejected_tool_calls"] = n_periods * 12
    assert verify_eval("mini", _write_json(tmp_path / "at_cap_rej.json", at_cap)) == 0
    capsys.readouterr()

    # 2. Inflated rejected_tool_calls (500 > 96) is rejected even when profile total matches
    inflated = copy.deepcopy(base_sub)
    inflated["items"][0]["rejected_tool_calls"] = 500
    inflated["profile"]["total_rejected_tool_calls"] = 500
    assert (
        verify_eval("mini", _write_json(tmp_path / "inflated_rej.json", inflated)) == 1
    )
    err_inf = capsys.readouterr().err
    assert "rejected_tool_calls (500) exceeds max bound" in err_inf

    # 3. Custom valid positive run_metadata.max_tool_rounds is respected, but clamped to ceiling (64)
    custom_ok = copy.deepcopy(base_sub)
    custom_ok["run_metadata"].pop("max_tool_rounds_per_period", None)
    custom_ok["run_metadata"]["max_tool_rounds"] = 20
    custom_ok["items"][0]["rejected_tool_calls"] = 120  # <= 8 * 20 = 160
    custom_ok["profile"]["total_rejected_tool_calls"] = 120
    assert (
        verify_eval("mini", _write_json(tmp_path / "custom_mtr_ok.json", custom_ok))
        == 0
    )
    capsys.readouterr()

    clamped_bad = copy.deepcopy(base_sub)
    clamped_bad["run_metadata"].pop("max_tool_rounds_per_period", None)
    clamped_bad["run_metadata"]["max_tool_rounds"] = 10_000  # clamped to 64 -> max 512
    clamped_bad["items"][0]["rejected_tool_calls"] = 600
    clamped_bad["profile"]["total_rejected_tool_calls"] = 600
    assert (
        verify_eval("mini", _write_json(tmp_path / "clamped_bad.json", clamped_bad))
        == 1
    )
    err_clamp = capsys.readouterr().err
    assert "rejected_tool_calls (600) exceeds max bound (512" in err_clamp

    # 4. Mismatched profile.total_rejected_tool_calls is rejected
    bad_prof_rej = copy.deepcopy(legit)
    bad_prof_rej["profile"]["total_rejected_tool_calls"] = 0
    assert (
        verify_eval("mini", _write_json(tmp_path / "bad_prof_rej.json", bad_prof_rej))
        == 1
    )
    assert "profile mismatch for 'total_rejected_tool_calls'" in capsys.readouterr().err

    # 5. Mismatched profile.total_probes_used is rejected
    bad_prof_probes = copy.deepcopy(base_sub)
    bad_prof_probes["profile"]["total_probes_used"] = (
        int(bad_prof_probes["profile"]["total_probes_used"]) + 5
    )
    assert (
        verify_eval(
            "mini", _write_json(tmp_path / "bad_prof_probes.json", bad_prof_probes)
        )
        == 1
    )
    assert "profile mismatch for 'total_probes_used'" in capsys.readouterr().err


def test_strict_submission_rejects_full_context_unless_allow_full_context_set(
    tmp_path: Path,
    mini_pack: BenchmarkPack,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--strict-submission must reject full-context ablations by default and allow them only with --allow-full-context."""
    fullctx_sub = (
        REPO_ROOT / "results" / "submissions_fullctx" / "clef-2.submission.json"
    )
    assert fullctx_sub.is_file()

    # 1. Default --strict-submission rejects committed full-context submission
    assert verify_eval("core", fullctx_sub, strict_submission=True) == 1
    captured_reject = capsys.readouterr()
    assert "[PASS]" not in captured_reject.out
    assert "--allow-full-context" in captured_reject.err
    assert "primary leaderboard" in captured_reject.err

    # CLI without --allow-full-context exits 1
    with pytest.raises(SystemExit) as exc_reject:
        verify_main(
            ["--pack", "core", "--eval", str(fullctx_sub), "--strict-submission"]
        )
    assert exc_reject.value.code == 1
    assert "--allow-full-context" in capsys.readouterr().err

    # 2. --strict-submission --allow-full-context passes (API, batch, and CLI)
    assert (
        verify_eval(
            "core",
            fullctx_sub,
            strict_submission=True,
            allow_full_context=True,
        )
        == 0
    )
    assert "[PASS] verified 64 items" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc_allow:
        verify_main(
            [
                "--pack",
                "core",
                "--eval",
                str(fullctx_sub),
                "--strict-submission",
                "--allow-full-context",
            ]
        )
    assert exc_allow.value.code == 0
    assert "[PASS] verified 64 items" in capsys.readouterr().out

    # Batch verification forwards allow_full_context properly
    fullctx_sub2 = (
        REPO_ROOT / "results" / "submissions_fullctx" / "clef-flash.submission.json"
    )
    assert (
        verify_replay_mod.verify_eval_batch(
            "core",
            [fullctx_sub, fullctx_sub2],
            strict_submission=True,
            allow_full_context=False,
            workers=2,
        )
        == 1
    )
    assert "--allow-full-context" in capsys.readouterr().err
    assert (
        verify_replay_mod.verify_eval_batch(
            "core",
            [fullctx_sub, fullctx_sub2],
            strict_submission=True,
            allow_full_context=True,
            workers=2,
        )
        == 0
    )
    out_batch = capsys.readouterr().out
    assert "(clef-2.submission.json)" in out_batch
    assert "(clef-flash.submission.json)" in out_batch

    # 3. Spoofed zero-probe full-context submission (full_context_ablation flipped to False/None)
    #    is still rejected under --strict-submission without --allow-full-context
    raw_fc = json.loads(fullctx_sub.read_text(encoding="utf-8"))
    for spoof_val in (False, None):
        spoofed = copy.deepcopy(raw_fc)
        spoofed["run_metadata"]["full_context_ablation"] = spoof_val
        p_spoof = _write_json(tmp_path / f"spoof_fc_{spoof_val}.json", spoofed)
        assert verify_eval("core", p_spoof, strict_submission=True) == 1
        err_spoof = capsys.readouterr().err
        assert "--allow-full-context" in err_spoof
        assert "zero-probe full-context" in err_spoof
        assert (
            verify_eval(
                "core", p_spoof, strict_submission=True, allow_full_context=True
            )
            == 0
        )
        capsys.readouterr()

    # 4. Transcript-detected full-context mode is rejected even if full_context_ablation=False
    base_items = [it for it in mini_pack.items if it.group == "base"]
    fc_rep = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=1500,
        save_transcripts=True,
        full_context_ablation=True,
    ).run_pack(replace(mini_pack, items=base_items), max_workers=1)
    p_fc_rep = _write_json(tmp_path / "mini_fc_raw.json", fc_rep)
    assert verify_eval("mini", p_fc_rep, strict_submission=True) == 1
    assert "--allow-full-context" in capsys.readouterr().err
    assert (
        verify_eval("mini", p_fc_rep, strict_submission=True, allow_full_context=True)
        == 0
    )
    capsys.readouterr()

    spoof_tr = copy.deepcopy(fc_rep)
    spoof_tr["run_metadata"]["full_context_ablation"] = False
    p_spoof_tr = _write_json(tmp_path / "mini_fc_spoof_tr.json", spoof_tr)
    assert verify_eval("mini", p_spoof_tr, strict_submission=True) == 1
    err_tr = capsys.readouterr().err
    assert "--allow-full-context" in err_tr
    assert "Full-Context Reference Mode" in err_tr

    # 5. Non-strict verification continues to pass full-context runs without --allow-full-context
    assert verify_eval("core", fullctx_sub, strict_submission=False) == 0
    capsys.readouterr()


def test_l8_5_inspect_and_native_model_args_sanitized_on_load_and_export(
    mini_pack: BenchmarkPack,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """L8 #5: URL-valued keys in model_args are stripped via sanitize_endpoint_url() and sensitive
    key names (even with unprefixed credentials) are redacted on load and export."""
    from spof_bench.privacy import scan_json_file

    d2_item = next(
        it for it in mini_pack.items if it.tier == "D2" and it.group == "base"
    )
    sub_pack = replace(mini_pack, items=[d2_item])
    report = BenchmarkRunner(
        _FullToolSuiteBackend(), runoff_samples=200, save_transcripts=True
    ).run_pack(sub_pack, max_workers=1)
    it_rec = report["items"][0]

    dirty_model_args = {
        "base_url": "https://alice:hunter2@proxy.internal:8443/v1?tenant=secret-t&k=1#frag",
        "api_base": "https://gateway.example.com/openai?debug=true#sec",
        "endpoint": "https://bob:pw@azure.example.com/v2?api-version=2025#anchor",
        "api_key": "unprefixed-raw-api-key-111",
        "token": "unprefixed-raw-token-222",
        "secret": "unprefixed-raw-secret-333",
        "password": "unprefixed-raw-password-444",
        "authorization": "Custom raw-auth-header-555",
        "headers": {"X-Internal-Gateway": "raw-custom-header-666"},
        "max_tokens": 4096,
        "aws_region": "us-east-1",
        "client_kwargs": {
            "url": "https://u:p@nested.example.com/v1?org=hidden#top",
            "proxies": {
                "https": "https://pxuser:pxpass@corp-proxy.internal:3128/p?mode=1#h"
            },
            "aws_secret_access_key": "unprefixed-aws-secret-777",
            "default_headers": {"X-Api-Key": "raw-nested-hdr-888"},
            "optional_key": None,
            "timeout": 30,
        },
    }

    inspect_header = {
        "eval": {
            "model": "openai/gpt-5.2-mini",
            "task": "spof_bench/spofbench_mini_v07",
            "task_args": {"runoff_samples": 200},
            "model_args": dirty_model_args,
        }
    }
    eval_zip = tmp_path / "inspect_dirty_model_args.eval"
    with zipfile.ZipFile(eval_zip, "w") as zf:
        zf.writestr("header.json", json.dumps(inspect_header))
        zf.writestr(
            "samples/001.json",
            json.dumps(
                {
                    "id": d2_item.item_id,
                    "metadata": {
                        "pack_hash": mini_pack.pack_hash,
                        "forkbench_result": it_rec,
                    },
                }
            ),
        )

    leaked_markers = (
        "hunter2",
        "tenant=secret-t",
        "#frag",
        "debug=true",
        "#sec",
        "api-version=2025",
        "#anchor",
        "unprefixed-raw-api-key-111",
        "unprefixed-raw-token-222",
        "unprefixed-raw-secret-333",
        "unprefixed-raw-password-444",
        "raw-auth-header-555",
        "raw-custom-header-666",
        "org=hidden",
        "pxpass",
        "mode=1",
        "unprefixed-aws-secret-777",
        "raw-nested-hdr-888",
    )

    # 1. load_eval_payload already returns sanitized model_args
    _, loaded_meta, _ = load_eval_payload(eval_zip)
    loaded_ma = loaded_meta["model_args"]
    loaded_ma_str = json.dumps(loaded_ma)
    for marker in leaked_markers:
        assert marker not in loaded_ma_str
    assert loaded_ma["base_url"] == "https://proxy.internal:8443/v1"
    assert loaded_ma["api_base"] == "https://gateway.example.com/openai"
    assert loaded_ma["endpoint"] == "https://azure.example.com/v2"
    assert loaded_ma["api_key"] == "[REDACTED_SECRET]"
    assert loaded_ma["token"] == "[REDACTED_SECRET]"
    assert loaded_ma["secret"] == "[REDACTED_SECRET]"
    assert loaded_ma["password"] == "[REDACTED_SECRET]"
    assert loaded_ma["authorization"] == "[REDACTED_SECRET]"
    assert loaded_ma["headers"] == "[REDACTED_SECRET]"
    assert loaded_ma["max_tokens"] == 4096
    assert loaded_ma["aws_region"] == "us-east-1"
    assert loaded_ma["client_kwargs"]["url"] == "https://nested.example.com/v1"
    assert (
        loaded_ma["client_kwargs"]["proxies"]["https"]
        == "https://corp-proxy.internal:3128/p"
    )
    assert loaded_ma["client_kwargs"]["aws_secret_access_key"] == "[REDACTED_SECRET]"
    assert loaded_ma["client_kwargs"]["default_headers"] == "[REDACTED_SECRET]"
    assert loaded_ma["client_kwargs"]["optional_key"] is None
    assert loaded_ma["client_kwargs"]["timeout"] == 30

    # 2. Strict verification WITHOUT export still detects raw URL userinfo in header.json
    rc_strict_in = verify_eval(
        "mini",
        eval_zip,
        strict_submission=True,
        expected_runoff_samples=1500,
    )
    assert rc_strict_in == 1
    assert "privacy scan finding" in capsys.readouterr().err

    # 3. Export from Inspect .eval ZIP strips URL userinfo/query/fragments & unprefixed secrets
    out_inspect_sub = tmp_path / "inspect_clean.submission.json"
    rc_exp = verify_eval(
        "mini",
        eval_zip,
        expected_runoff_samples=200,
        export_submission=out_inspect_sub,
    )
    assert rc_exp == 0
    capsys.readouterr()
    exported_text = out_inspect_sub.read_text(encoding="utf-8")
    for marker in leaked_markers:
        assert marker not in exported_text
    assert scan_json_file(out_inspect_sub) == []
    assert verify_eval("mini", out_inspect_sub, expected_runoff_samples=200) == 0
    capsys.readouterr()

    # 4. Native JSON carrying run_metadata.model_args is also sanitized during export
    native_dirty = copy.deepcopy(report)
    native_dirty["run_metadata"]["model_args"] = copy.deepcopy(dirty_model_args)
    native_in = _write_json(tmp_path / "native_dirty_model_args.json", native_dirty)
    native_out = tmp_path / "native_clean.submission.json"
    assert (
        verify_eval(
            "mini",
            native_in,
            expected_runoff_samples=200,
            export_submission=native_out,
        )
        == 0
    )
    capsys.readouterr()
    native_out_text = native_out.read_text(encoding="utf-8")
    for marker in leaked_markers:
        assert marker not in native_out_text
    native_exported = json.loads(native_out_text)
    assert (
        native_exported["run_metadata"]["model_args"]["base_url"]
        == "https://proxy.internal:8443/v1"
    )
    assert native_exported["run_metadata"]["model_args"]["max_tokens"] == 4096
    assert (
        native_exported["run_metadata"]["model_args"]["api_key"] == "[REDACTED_SECRET]"
    )
    assert scan_json_file(native_out) == []
