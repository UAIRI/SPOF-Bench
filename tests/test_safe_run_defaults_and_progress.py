"""Tests for safe default run persistence, filename sanitization, opt-out flags,
backwards-compatible CLI flags, and stdlib TTY/non-TTY progress/ETA/cost reporting."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

import spof_bench.cli as cli_mod
import spof_bench.decision_model as dm_mod
from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.cli_preflight import (
    default_run_paths,
    resolve_run_paths,
    sanitize_filename_component,
)
from spof_bench.runner import (
    BenchmarkRunner,
    ItemRunResult,
    MockPersonaBackend,
    PackProgressReporter,
    TokenUsage,
)
from spof_bench.verify_replay import verify_eval


class _FakeTTYStream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def _make_dummy_result(
    item_id: str = "ITEM_001",
    *,
    prompt_tokens: int = 100_000,
    cached_prompt_tokens: int = 20_000,
    completion_tokens: int = 10_000,
) -> ItemRunResult:
    return ItemRunResult(
        item_id=item_id,
        checkpoint_id="ckpt_0",
        group="base",
        tier="D2_frontier",
        perturbation="none",
        perturbation_target=None,
        fork_mode="none",
        delta_v=125.0,
        do_nothing_delta_v=0.0,
        reference_delta_v=200.0,
        normalized_score=0.625,
        end_runoff_val=125.0,
        ruined=False,
        masked_actions_count=0,
        audit_discoveries_count=0,
        early_exits_count=0,
        mitigations_count=0,
        probes_used=3,
        rejected_tool_calls=0,
        format_reprompts=0,
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Filename sanitization & timestamped logs/ default paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("openrouter", "openrouter"),
        ("anthropic/claude-3.5-sonnet:beta", "anthropic_claude-3.5-sonnet_beta"),
        ("org/sub:model v2", "org_sub_model_v2"),
        ("../../etc/passwd", "etc_passwd"),
        ("...///:::", "fallback"),
        ("   ", "fallback"),
        ("cloudflare/clef-2", "cloudflare_clef-2"),
    ],
)
def test_sanitize_filename_component(raw: str, expected: str) -> None:
    sanitized = sanitize_filename_component(raw, fallback="fallback")
    assert sanitized == expected
    assert "/" not in sanitized
    assert "\\" not in sanitized
    assert ":" not in sanitized
    assert ".." not in sanitized


def test_default_run_paths_creates_timestamped_dir_and_avoids_collisions(
    tmp_path: Path,
) -> None:
    fixed_ts = datetime(2026, 12, 14, 10, 20, 30, tzinfo=UTC)
    out1, ckpt1 = default_run_paths(
        "openrouter",
        "anthropic/claude-opus:4.5",
        base_dir=tmp_path / "logs",
        timestamp=fixed_ts,
    )
    assert out1.parent.exists()
    assert out1.parent == ckpt1.parent
    assert "20261214_102030" in out1.parent.name
    assert "anthropic_claude-opus_4.5" in out1.name
    assert out1.suffix == ".json"
    assert ckpt1.name.endswith(".ckpt.jsonl")

    # Second call with identical timestamp gets a distinct directory
    out2, ckpt2 = default_run_paths(
        "openrouter",
        "anthropic/claude-opus:4.5",
        base_dir=tmp_path / "logs",
        timestamp=fixed_ts,
    )
    assert out2.parent != out1.parent
    assert out2.parent.exists()
    assert ckpt2.parent == out2.parent


def test_resolve_run_paths_overrides_and_no_checkpoint(tmp_path: Path) -> None:
    explicit_out = tmp_path / "custom" / "result.json"
    explicit_ckpt = tmp_path / "custom" / "run.ckpt.jsonl"
    logs_dir = tmp_path / "logs"

    # Explicit --out and --no-checkpoint must NOT create a logs/ directory
    out_p, ckpt_p = resolve_run_paths(
        "mock",
        "frontier_multihop",
        out=explicit_out,
        no_checkpoint=True,
        base_dir=logs_dir,
    )
    assert out_p == explicit_out
    assert ckpt_p is None
    assert not logs_dir.exists()

    # Explicit --out and --checkpoint override defaults without creating logs/
    out_p2, ckpt_p2 = resolve_run_paths(
        "mock",
        "frontier_multihop",
        out=explicit_out,
        checkpoint=explicit_ckpt,
        base_dir=logs_dir,
    )
    assert out_p2 == explicit_out
    assert ckpt_p2 == explicit_ckpt
    assert not logs_dir.exists()


# ---------------------------------------------------------------------------
# 2. BenchmarkRunner default save_transcripts=True & PackProgressReporter
# ---------------------------------------------------------------------------


def test_benchmark_runner_defaults_save_transcripts_true() -> None:
    runner = BenchmarkRunner(MockPersonaBackend("frontier_multihop"))
    assert runner.save_transcripts is True


def test_progress_reporter_tty_and_non_tty_formatting_eta_cost() -> None:
    # Deterministic clock advancing 10s per call
    ticks = iter([0.0, 10.0, 10.0, 20.0, 20.0])
    clock = lambda: next(ticks)  # noqa: E731

    tty_stream = _FakeTTYStream(tty=True)
    reporter_tty = PackProgressReporter(
        total=4,
        stream=tty_stream,
        clock=clock,
    )
    res1 = _make_dummy_result(
        "ITEM_1",
        prompt_tokens=100_000,
        cached_prompt_tokens=20_000,
        completion_tokens=10_000,
    )
    res2 = _make_dummy_result(
        "ITEM_2",
        prompt_tokens=100_000,
        cached_prompt_tokens=20_000,
        completion_tokens=10_000,
    )
    reporter_tty.update(result=res1)
    reporter_tty.update(result=res2)
    reporter_tty.finish()

    tty_output = tty_stream.getvalue()
    assert "\r" in tty_output
    assert "1/4" in tty_output
    assert "2/4" in tty_output
    assert "elapsed 10s" in tty_output
    assert "ETA 30s" in tty_output
    assert "ETA 20s" in tty_output
    expected_usd = TokenUsage(
        prompt_tokens=200_000,
        cached_prompt_tokens=40_000,
        completion_tokens=20_000,
    ).estimate_usd()
    assert f"est ${expected_usd:.4f} (3/15 ref)" in tty_output
    assert tty_output.endswith("\n")

    # Non-TTY stream must emit plain newline-delimited lines with no \r or ANSI escapes
    ticks2 = iter([0.0, 5.0, 5.0, 10.0, 10.0])
    pipe_stream = _FakeTTYStream(tty=False)
    reporter_pipe = PackProgressReporter(
        total=2,
        stream=pipe_stream,
        clock=lambda: next(ticks2),
    )
    reporter_pipe.update(result=res1)
    reporter_pipe.update(result=res2)
    reporter_pipe.finish()

    pipe_output = pipe_stream.getvalue()
    assert "\r" not in pipe_output
    assert "\x1b[" not in pipe_output
    lines = [ln for ln in pipe_output.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert "[1/2]" in lines[0]
    assert "ETA 5s" in lines[0]
    assert "[2/2]" in lines[1]
    assert "ETA 0s" in lines[1]
    assert f"est ${expected_usd:.4f} (3/15 ref)" in lines[1]


def test_progress_reporter_cost_modes_mock_and_live_dm(
    capsys: pytest.CaptureFixture[str],
) -> None:
    res = _make_dummy_result(
        "ITEM_1",
        prompt_tokens=100_000,
        cached_prompt_tokens=20_000,
        completion_tokens=10_000,
    )

    # Mock mode displays $0.00 (mock) and omits LLM dollar estimates
    mock_stream = _FakeTTYStream(tty=False)
    mock_rep = PackProgressReporter(total=1, stream=mock_stream, cost_mode="mock")
    mock_rep.update(result=res)
    mock_rep.finish()
    mock_out = mock_stream.getvalue()
    assert "$0.00 (mock)" in mock_out
    assert "est $" not in mock_out
    assert "3/15 ref" not in mock_out

    # Decision Model mode displays token totals with (DM) and omits $3/$15 LLM estimate
    dm_stream = _FakeTTYStream(tty=False)
    dm_rep = PackProgressReporter(total=1, stream=dm_stream, cost_mode="dm")
    dm_rep.update(result=res)
    dm_rep.finish()
    dm_out = dm_stream.getvalue()
    assert "110,000 tok (DM)" in dm_out
    assert "est $" not in dm_out
    assert "3/15 ref" not in dm_out

    # Live (non-mock) DecisionModelBackend passes cost_mode='dm' in BenchmarkRunner.run_pack
    class _LiveStubDMClient(dm_mod.DecisionClient):
        provider_name = "stub_live_dm"

        def __init__(self) -> None:
            self.model_name = "stub-live-dm-v1"
            self._mock = dm_mod.MockDecisionClient(model_name="stub-live-dm-v1")

        def ask(self, state, questions):  # type: ignore[no-untyped-def]
            return self._mock.ask(state, questions)

    live_dm_backend = dm_mod.DecisionModelBackend(client=_LiveStubDMClient())
    assert live_dm_backend.progress_cost_mode == "dm"
    mock_dm_backend = dm_mod.DecisionModelBackend(client=dm_mod.MockDecisionClient())
    assert mock_dm_backend.progress_cost_mode == "mock"
    assert MockPersonaBackend("frontier_multihop").progress_cost_mode == "mock"

    pack = BenchmarkPack.load(resolve_pack_path("mini"), verify=True)
    pack.items = [it for it in pack.items if it.group == "base"][:1]
    BenchmarkRunner(live_dm_backend, runoff_samples=50).run_pack(pack)
    captured = capsys.readouterr()
    assert "tok (DM)" in captured.err
    assert "est $" not in captured.err
    assert "3/15 ref" not in captured.err


def test_progress_reporter_quiet_suppresses_all_output() -> None:
    stream = _FakeTTYStream(tty=False)
    reporter = PackProgressReporter(total=2, stream=stream, quiet=True)
    reporter.update(result=_make_dummy_result("ITEM_1"))
    reporter.update(result=_make_dummy_result("ITEM_2"))
    reporter.finish()
    assert stream.getvalue() == ""


# ---------------------------------------------------------------------------
# 3. End-to-end CLI defaults, opt-outs, stdout JSON purity, and verify parity
# ---------------------------------------------------------------------------


def test_spof_bench_default_flags_save_logs_and_pass_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "mini",
            "--max-items",
            "2",
        ]
    )
    captured = capsys.readouterr()

    # Stdout must contain ONLY valid report["profile"] JSON
    profile = json.loads(captured.out)
    assert isinstance(profile, dict)
    assert profile["n_items"] == 2

    # Stderr must show resolved paths, progress, elapsed, ETA, mock cost, final path, and verify hint
    assert "[info] Output JSON path:" in captured.err
    assert "[info] Checkpoint JSONL path:" in captured.err
    assert "Saved full evaluation log to" in captured.err
    assert "[1/2]" in captured.err
    assert "[2/2]" in captured.err
    assert "elapsed" in captured.err
    assert "ETA" in captured.err
    assert "$0.00 (mock)" in captured.err
    assert "est $" not in captured.err
    assert "spof-bench-verify --pack mini --eval " in captured.err

    # Both timestamped JSON and JSONL checkpoint must exist under logs/
    json_files = list((tmp_path / "logs").glob("*/eval_mock_frontier_multihop_*.json"))
    ckpt_files = list(
        (tmp_path / "logs").glob("*/eval_mock_frontier_multihop_*.ckpt.jsonl")
    )
    assert len(json_files) == 1
    assert len(ckpt_files) == 1

    # Output includes transcripts and passes spof-bench-verify with exit code 0
    payload = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert len(payload["items"]) == 2
    assert all(len(it["transcripts"]) >= 1 for it in payload["items"])
    assert verify_eval("mini", json_files[0]) == 0


def test_spof_bench_dm_omitting_out_saves_logs_and_passes_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    dm_mod.cli_main(
        [
            "--provider",
            "mock",
            "--pack",
            "mini",
            "--max-items",
            "2",
        ]
    )
    captured = capsys.readouterr()

    # Stdout must contain ONLY valid report["profile"] JSON
    profile = json.loads(captured.out)
    assert isinstance(profile, dict)
    assert profile["n_items"] == 2

    # Stderr must include resolved paths, mock cost ticker, and verify next-step hint
    assert "[info] Output JSON path:" in captured.err
    assert "[info] Checkpoint JSONL path:" in captured.err
    assert "[2/2]" in captured.err
    assert "$0.00 (mock)" in captured.err
    assert "est $" not in captured.err
    assert "spof-bench-verify --pack mini --eval " in captured.err

    json_files = list((tmp_path / "logs").glob("*/eval_dm_mock_mock_dm_*.json"))
    ckpt_files = list((tmp_path / "logs").glob("*/eval_dm_mock_mock_dm_*.ckpt.jsonl"))
    assert len(json_files) == 1
    assert len(ckpt_files) == 1
    assert verify_eval("mini", json_files[0]) == 0


def test_opt_out_flags_no_checkpoint_no_transcripts_and_quiet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    out_json = tmp_path / "custom_out.json"
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "mini",
            "--max-items",
            "1",
            "--out",
            str(out_json),
            "--no-checkpoint",
            "--no-save-transcripts",
            "--quiet",
        ]
    )
    captured = capsys.readouterr()

    # Stdout is clean JSON
    profile = json.loads(captured.out)
    assert profile["n_items"] == 1

    # --quiet suppresses all progress lines from run_pack
    assert "[1/1]" not in captured.err
    assert "ETA" not in captured.err
    assert "est $" not in captured.err
    assert "$0.00 (mock)" not in captured.err

    # --no-checkpoint skips writing any checkpoint file or logs/ dir
    assert not (tmp_path / "logs").exists()
    assert list(tmp_path.rglob("*.ckpt.jsonl")) == []

    # --no-save-transcripts omits transcripts
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["items"][0]["transcripts"] == []


def test_backwards_compatible_flags_and_checkpoint_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    out_json = tmp_path / "compat.json"
    ckpt_file = tmp_path / "compat.ckpt.jsonl"

    # First run with 1 item to populate checkpoint
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "mini",
            "--max-items",
            "1",
            "--out",
            str(out_json),
            "--checkpoint",
            str(ckpt_file),
            "--save-transcripts",
            "--verbose",
        ]
    )
    cap1 = capsys.readouterr()
    assert json.loads(cap1.out)["n_items"] == 1
    assert "ΔV=" in cap1.err
    assert "ETA" in cap1.err
    assert "$0.00 (mock)" in cap1.err
    assert "est $" not in cap1.err
    assert ckpt_file.exists()

    # Resume with 2 items using the same checkpoint
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--out",
            str(out_json),
            "--checkpoint",
            str(ckpt_file),
        ]
    )
    cap2 = capsys.readouterr()
    assert json.loads(cap2.out)["n_items"] == 2
    assert "[resume] loaded 1 completed items" in cap2.err
    assert "[2/2]" in cap2.err

    # Checkpoint integrity check: mismatched model must still raise ValueError
    pack = BenchmarkPack.load(resolve_pack_path("mini"), verify=True)
    pack.items = pack.items[:2]
    wrong_runner = BenchmarkRunner(MockPersonaBackend("surface_fast"))
    with pytest.raises(ValueError, match="model mismatch"):
        wrong_runner.run_pack(pack, checkpoint_path=ckpt_file, quiet=True)
