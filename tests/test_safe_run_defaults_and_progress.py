"""Tests for safe default run persistence, filename sanitization, opt-out flags,
backwards-compatible CLI flags, and stdlib TTY/non-TTY progress/ETA/cost reporting."""

from __future__ import annotations

import io
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import spof_bench.cli as cli_mod
import spof_bench.decision_model as dm_mod
from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.cli_preflight import (
    default_run_paths,
    resolve_run_paths,
    sanitize_filename_component,
)
from spof_bench.decision_model import DecisionModelBackend, MockDecisionClient
from spof_bench.runner import (
    AnthropicBackend,
    BenchmarkRunner,
    GeminiBackend,
    ItemRunResult,
    LLMBackend,
    LLMResponse,
    MockPersonaBackend,
    OpenAICompatibleBackend,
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

    # Explicit --checkpoint without --out derives sibling .json in checkpoint.parent
    # (stripping .ckpt.jsonl, not producing run.ckpt.json) without creating logs/
    out_p3, ckpt_p3 = resolve_run_paths(
        "mock",
        "frontier_multihop",
        checkpoint=explicit_ckpt,
        base_dir=logs_dir,
    )
    assert ckpt_p3 == explicit_ckpt
    assert out_p3 == explicit_ckpt.parent / "run.json"
    assert not logs_dir.exists()


def test_resolve_run_paths_resume_finds_newest_checkpoint_and_reuses_sibling(
    tmp_path: Path,
) -> None:
    logs_dir = tmp_path / "logs"

    # Missing checkpoint must raise FileNotFoundError with a clear message
    with pytest.raises(FileNotFoundError, match="--resume requested, but no matching"):
        resolve_run_paths(
            "mock",
            "frontier_multihop",
            resume=True,
            base_dir=logs_dir,
        )

    t1 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 14, 11, 0, 0, tzinfo=UTC)
    out1, ckpt1 = default_run_paths(
        "mock", "frontier_multihop", base_dir=logs_dir, timestamp=t1
    )
    out2, ckpt2 = default_run_paths(
        "mock", "frontier_multihop", base_dir=logs_dir, timestamp=t2
    )
    # Create an unrelated model checkpoint that is even newer to ensure filtering works
    _, other_ckpt = default_run_paths(
        "mock",
        "surface_fast",
        base_dir=logs_dir,
        timestamp=datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC),
    )
    ckpt1.write_text('{"item_id": "A"}\n', encoding="utf-8")
    ckpt2.write_text('{"item_id": "B"}\n', encoding="utf-8")
    other_ckpt.write_text('{"item_id": "C"}\n', encoding="utf-8")
    os.utime(ckpt1, (1_700_000_100, 1_700_000_100))
    os.utime(ckpt2, (1_700_000_200, 1_700_000_200))
    os.utime(other_ckpt, (1_700_000_300, 1_700_000_300))

    resumed_out, resumed_ckpt = resolve_run_paths(
        "mock",
        "frontier_multihop",
        resume=True,
        base_dir=logs_dir,
    )
    assert resumed_ckpt == ckpt2
    assert resumed_out == out2

    # Explicit --out overrides sibling output while still resuming newest checkpoint
    custom_out = tmp_path / "override.json"
    resumed_out2, resumed_ckpt2 = resolve_run_paths(
        "mock",
        "frontier_multihop",
        out=custom_out,
        resume=True,
        base_dir=logs_dir,
    )
    assert resumed_ckpt2 == ckpt2
    assert resumed_out2 == custom_out

    # Programmatic conflict check
    with pytest.raises(ValueError, match="Cannot combine resume=True"):
        resolve_run_paths(
            "mock",
            "frontier_multihop",
            resume=True,
            no_checkpoint=True,
            base_dir=logs_dir,
        )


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


def test_progress_reporter_cost_modes_mock_local_and_live_dm(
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

    # Local self-hosted server mode displays token totals with (local) and omits fake USD
    local_stream = _FakeTTYStream(tty=False)
    local_rep = PackProgressReporter(total=1, stream=local_stream, cost_mode="local")
    local_rep.update(result=res)
    local_rep.finish()
    local_out = local_stream.getvalue()
    assert "110,000 tok (local)" in local_out
    assert "est $" not in local_out
    assert "3/15 ref" not in local_out

    # Invalid cost_mode must raise ValueError
    with pytest.raises(ValueError, match="Unsupported cost_mode"):
        PackProgressReporter(total=1, cost_mode="bogus")

    # Backend progress_cost_mode policy across cloud, local, mock, and live DM
    assert MockPersonaBackend("frontier_multihop").progress_cost_mode == "mock"
    assert (
        DecisionModelBackend(client=MockDecisionClient("mock-dm")).progress_cost_mode
        == "mock"
    )
    assert (
        OpenAICompatibleBackend(
            model_name="local-qwen",
            base_url="http://localhost:8000/v1",
            allow_empty_api_key=True,
        ).progress_cost_mode
        == "local"
    )
    assert (
        OpenAICompatibleBackend(
            model_name="local-ollama",
            base_url="http://127.0.0.1:11434/v1",
            allow_empty_api_key=True,
        ).progress_cost_mode
        == "local"
    )
    assert (
        OpenAICompatibleBackend(
            model_name="gpt-4o",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        ).progress_cost_mode
        == "llm_ref"
    )
    assert (
        OpenAICompatibleBackend(
            model_name="anthropic/claude-sonnet-4",
            api_key="sk-or-test",
            base_url="https://openrouter.ai/api/v1",
        ).progress_cost_mode
        == "llm_ref"
    )
    assert (
        AnthropicBackend(
            model_name="claude-sonnet-4-6", api_key="sk-ant-test"
        ).progress_cost_mode
        == "llm_ref"
    )
    assert (
        GeminiBackend(
            model_name="gemini-2.5-pro", api_key="gem-test"
        ).progress_cost_mode
        == "llm_ref"
    )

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

    pack = BenchmarkPack.load(resolve_pack_path("mini"), verify=True)
    pack.items = [it for it in pack.items if it.group == "base"][:1]
    BenchmarkRunner(live_dm_backend, runoff_samples=50).run_pack(pack)
    captured = capsys.readouterr()
    assert "tok (DM)" in captured.err
    assert "est $" not in captured.err
    assert "3/15 ref" not in captured.err

    # Cloud LLM backend keeps est $... (3/15 ref)
    class _CloudStubBackend(LLMBackend):
        model_name = "cloud/test-model"

        def __init__(self) -> None:
            self._delegate = MockPersonaBackend("frontier_multihop")

        def reset_episode(self) -> None:
            self._delegate.reset_episode()

        def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
        ) -> LLMResponse:
            return self._delegate.complete(messages, tools)

    cloud_backend = _CloudStubBackend()
    assert cloud_backend.progress_cost_mode == "llm_ref"
    BenchmarkRunner(cloud_backend, runoff_samples=50).run_pack(pack, max_workers=1)
    cloud_cap = capsys.readouterr()
    assert "[1/1]" in cloud_cap.err
    assert "est $" in cloud_cap.err
    assert "(3/15 ref)" in cloud_cap.err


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

    # --quiet suppresses all non-error stderr lines (banners, progress, saved-log, next-step)
    assert captured.err == ""

    # --no-checkpoint skips writing any checkpoint file or logs/ dir
    assert not (tmp_path / "logs").exists()
    assert list(tmp_path.rglob("*.ckpt.jsonl")) == []

    # --no-save-transcripts omits transcripts
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["items"][0]["transcripts"] == []


def test_decision_model_quiet_emits_zero_stderr_and_valid_json_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    out_json = tmp_path / "dm_quiet.json"
    dm_mod.cli_main(
        [
            "--provider",
            "mock",
            "--pack",
            "mini",
            "--max-items",
            "1",
            "--out",
            str(out_json),
            "--no-checkpoint",
            "--quiet",
        ]
    )
    captured = capsys.readouterr()
    profile = json.loads(captured.out)
    assert profile["n_items"] == 1
    assert captured.err == ""
    assert out_json.exists()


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


def test_cli_resume_reuses_latest_logs_directory_without_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    # Missing checkpoint under --resume must exit cleanly via CLI error boundary
    with pytest.raises(SystemExit) as missing_exc:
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
                "--resume",
            ]
        )
    assert missing_exc.value.code == 1
    missing_err = capsys.readouterr().err
    assert "ERROR:" in missing_err
    assert "--resume requested" in missing_err

    # First run creates a single timestamped directory under logs/ with 1 item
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
        ]
    )
    cap1 = capsys.readouterr()
    assert json.loads(cap1.out)["n_items"] == 1
    run_dirs_before = list((tmp_path / "logs").iterdir())
    assert len(run_dirs_before) == 1

    # --resume continues into the same directory and sibling JSON without creating a second logs/ dir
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
            "--resume",
        ]
    )
    cap2 = capsys.readouterr()
    assert json.loads(cap2.out)["n_items"] == 2
    assert "[resume] loaded 1 completed items" in cap2.err
    run_dirs_after = list((tmp_path / "logs").iterdir())
    assert run_dirs_after == run_dirs_before

    json_files = list(run_dirs_after[0].glob("eval_mock_frontier_multihop_*.json"))
    assert len(json_files) == 1
    payload = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert len(payload["items"]) == 2
    assert verify_eval("mini", json_files[0]) == 0


def test_spof_bench_dm_resume_and_continue_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    # 1. Verify --resume works end-to-end on spof-bench-dm without duplicating logs/
    dm_mod.cli_main(
        [
            "--provider",
            "mock",
            "--pack",
            "mini",
            "--max-items",
            "1",
        ]
    )
    cap1 = capsys.readouterr()
    assert json.loads(cap1.out)["n_items"] == 1
    run_dirs_before = list((tmp_path / "logs").iterdir())
    assert len(run_dirs_before) == 1

    dm_mod.cli_main(
        [
            "--provider",
            "mock",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--resume",
        ]
    )
    cap2 = capsys.readouterr()
    assert json.loads(cap2.out)["n_items"] == 2
    assert "[resume] loaded 1 completed items" in cap2.err
    assert list((tmp_path / "logs").iterdir()) == run_dirs_before

    # 2. Verify --continue-on-error on spof-bench-dm records item failures without aborting
    orig_run_item = BenchmarkRunner.run_item
    seen = 0

    def _flaky_run_item(self: BenchmarkRunner, item: Any) -> ItemRunResult:
        nonlocal seen
        seen += 1
        if seen == 1:
            raise RuntimeError("transient dm failure")
        return orig_run_item(self, item)

    monkeypatch.setattr(BenchmarkRunner, "run_item", _flaky_run_item)
    out_json = tmp_path / "dm_continue.json"
    with pytest.raises(SystemExit) as exc_info:
        dm_mod.cli_main(
            [
                "--provider",
                "mock",
                "--pack",
                "mini",
                "--max-items",
                "2",
                "--workers",
                "1",
                "--continue-on-error",
                "--no-checkpoint",
                "--out",
                str(out_json),
            ]
        )
    assert exc_info.value.code == 1
    cap3 = capsys.readouterr()
    profile = json.loads(cap3.out)
    assert profile["n_items"] == 1
    assert "[error]" in cap3.err
    assert "failed=1" in cap3.err
    assert "100.0%" not in cap3.err
    assert "ERROR:" in cap3.err
    assert "--resume" in cap3.err
    assert "Next step: spof-bench-verify" not in cap3.err
    assert "est $" not in cap3.err
    assert "$0.00 (mock)" in cap3.err
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(report["items"]) == 1
    assert len(report["failed_items"]) == 1
    assert report["failed_items"][0]["error_type"] == "RuntimeError"


def test_progress_reporter_failure_percentage_redaction_and_actual_free_budget_costs() -> (
    None
):
    pack = BenchmarkPack.load(resolve_pack_path("mini"), verify=True)
    it1, it2 = pack.items[0], pack.items[1]
    res2 = _make_dummy_result(
        it2.item_id,
        prompt_tokens=100_000,
        cached_prompt_tokens=20_000,
        completion_tokens=10_000,
    )

    # 1. Partial failure never displays misleading 100.0% and redacts secrets + local paths
    err_stream = _FakeTTYStream(tty=False)
    rep = PackProgressReporter(total=2, stream=err_stream, cost_mode="llm_ref")
    rep.record_error(
        item=it1,
        error=RuntimeError(
            "HTTP 401 sk-or-v1-secretkey999999999999 at /Users/alice/private/eval.json"
        ),
    )
    rep.update(item=it2, result=res2)
    rep.finish()
    err_out = err_stream.getvalue()
    assert "sk-or-v1-secretkey999999999999" not in err_out
    assert "/Users/alice/private/eval.json" not in err_out
    assert "failed=1" in err_out
    assert "ok=1" in err_out
    assert "50.0%" in err_out
    assert "100.0%" not in err_out

    # 2. Provider-reported actual billed USD overrides $3/$15 estimate
    billed_stream = _FakeTTYStream(tty=False)
    billed_rep = PackProgressReporter(
        total=1, stream=billed_stream, cost_mode="llm_ref"
    )
    billed_rep.update(item=it2, result=res2, actual_cost_usd=0.0042)
    billed_rep.finish()
    billed_out = billed_stream.getvalue()
    assert "billed $0.0042" in billed_out
    assert "3/15 ref" not in billed_out

    # 3. Free mode (--max-price 0 or :free OpenRouter model) displays $0.00 (free)
    free_be = OpenAICompatibleBackend(
        model_name="meta-llama/llama-4:free",
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        is_openrouter=True,
    )
    assert free_be.progress_cost_mode == "free"
    max_price_zero_be = OpenAICompatibleBackend(
        model_name="deepseek/deepseek-v4",
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        max_price=0.0,
        is_openrouter=True,
    )
    assert max_price_zero_be.progress_cost_mode == "free"
    budget_be = OpenAICompatibleBackend(
        model_name="deepseek/deepseek-v4",
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        max_price=0.5,
        is_openrouter=True,
    )
    assert budget_be.progress_cost_mode == "budget"

    free_stream = _FakeTTYStream(tty=False)
    free_rep = PackProgressReporter(total=1, stream=free_stream, cost_mode="free")
    free_rep.update(item=it2, result=res2)
    free_rep.finish()
    assert "$0.00 (free)" in free_stream.getvalue()
    assert "3/15 ref" not in free_stream.getvalue()

    budget_stream = _FakeTTYStream(tty=False)
    budget_rep = PackProgressReporter(total=1, stream=budget_stream, cost_mode="budget")
    budget_rep.update(item=it2, result=res2)
    budget_rep.finish()
    assert "110,000 tok (budget)" in budget_stream.getvalue()
    assert "3/15 ref" not in budget_stream.getvalue()


def test_checkpoint_filtered_subset_resume_and_singledoc_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Resuming a larger checkpoint on a smaller filtered subset never overflows completed/total."""
    from dataclasses import replace

    pack = BenchmarkPack.load(resolve_pack_path("mini"), verify=True)
    base_items = [it for it in pack.items if it.group == "base"]
    ckpt = tmp_path / "subset.ckpt.jsonl"

    # Run 3 base items into checkpoint
    pack3 = replace(pack, items=base_items[:3])
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"), runoff_samples=100
    )
    runner.run_pack(pack3, checkpoint_path=ckpt)
    capsys.readouterr()

    # Resume on a 2-item subset containing 1 completed + 1 new item
    pack_sub = replace(pack, items=[base_items[0], base_items[3]])
    runner.run_pack(pack_sub, checkpoint_path=ckpt)
    err = capsys.readouterr().err
    assert "[2/2]" in err
    assert "3/2" not in err
    assert "4/2" not in err
    assert (
        "loaded 1 completed items for current pack selection (3 total in checkpoint)"
        in err
    )

    # Small-LLM singledoc checkpoint validation, tail repair, and filtered progress
    sdoc_ckpt = tmp_path / "sdoc.ckpt.jsonl"
    out1 = tmp_path / "sdoc1.json"
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--baseline-mode",
            "small_llm_singledoc",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--checkpoint",
            str(sdoc_ckpt),
            "--out",
            str(out1),
            "--quiet",
        ]
    )
    capsys.readouterr()

    # Append truncated trailing line and resume with smaller subset (--max-items 1)
    with sdoc_ckpt.open("a", encoding="utf-8") as fh:
        fh.write('{"item_id": "TRUNCATED_SDOC')
    out2 = tmp_path / "sdoc2.json"
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--baseline-mode",
            "small_llm_singledoc",
            "--pack",
            "mini",
            "--max-items",
            "1",
            "--checkpoint",
            str(sdoc_ckpt),
            "--out",
            str(out2),
        ]
    )
    sdoc_err = capsys.readouterr().err
    assert "[resume warning] skipping truncated trailing checkpoint line" in sdoc_err
    assert (
        "loaded 1 items for current pack selection (2 total in checkpoint)" in sdoc_err
    )
    # Truncated tail was atomically repaired
    assert all(
        json.loads(ln)["_ckpt_baseline_mode"] == "small_llm_singledoc"
        for ln in sdoc_ckpt.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    )

    # Model mismatch in singledoc checkpoint fails cleanly
    with pytest.raises(SystemExit) as mismatch_exc:
        cli_mod.main(
            [
                "--provider",
                "mock",
                "--model",
                "surface_fast",
                "--baseline-mode",
                "small_llm_singledoc",
                "--pack",
                "mini",
                "--max-items",
                "1",
                "--checkpoint",
                str(sdoc_ckpt),
                "--out",
                str(tmp_path / "sdoc_mismatch.json"),
            ]
        )
    assert mismatch_exc.value.code == 1
    assert "model mismatch" in capsys.readouterr().err
