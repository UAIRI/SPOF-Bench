"""Unit and CLI integration tests for shared CLI preflight, thin wrappers,
default-on transcripts, and clean `spof-bench-verify` error handling."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import spof_bench.cli as cli_mod
import spof_bench.decision_model as dm_mod
from spof_bench.benchmark_pack import BenchmarkPack
from spof_bench.cli_preflight import (
    default_eval_output_path,
    load_and_filter_pack,
    read_api_key_file,
    resolve_dm_api_key,
    resolve_llm_api_key,
)
from spof_bench.runner import BenchmarkRunner
from spof_bench.verify_replay import verify_eval

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str) -> Any:
    script_path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(
        f"_wrapper_{script_path.stem}", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for var in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "TYPESAFE_API_KEY",
        "JEV_KEY_FILE",
    ):
        env.pop(var, None)
    if extra:
        env.update(extra)
    return env


# ---------------------------------------------------------------------------
# 1. Thin-wrapper delegation & zero parser duplication
# ---------------------------------------------------------------------------


def test_scripts_are_thin_wrappers_without_duplicated_parsers() -> None:
    eval_path = REPO_ROOT / "scripts" / "eval_model.py"
    dm_path = REPO_ROOT / "scripts" / "run_decision_model.py"

    assert "ArgumentParser" not in eval_path.read_text(encoding="utf-8")
    assert "ArgumentParser" not in dm_path.read_text(encoding="utf-8")

    eval_mod = _load_script_module("eval_model.py")
    dm_script_mod = _load_script_module("run_decision_model.py")

    assert eval_mod.main is cli_mod.main
    assert dm_script_mod.main is dm_mod.cli_main


def test_run_decision_model_wrapper_resolves_mini_alias_and_saves_transcripts(
    tmp_path: Path,
) -> None:
    out_json = tmp_path / "dm.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_decision_model.py"),
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--max-items",
            "1",
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["items"]) == 1
    assert len(data["items"][0]["transcripts"]) >= 1

    # Verify replay parity passes without needing extra flags
    assert verify_eval("mini", out_json) == 0


# ---------------------------------------------------------------------------
# 2. Default-on transcripts, --save-transcripts compat, --no-save-transcripts
# ---------------------------------------------------------------------------


def test_spof_bench_saves_transcripts_by_default_and_passes_verify(
    tmp_path: Path,
) -> None:
    out_default = tmp_path / "eval_default.json"
    cli_mod.main(
        [
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--max-items",
            "1",
            "--out",
            str(out_default),
        ]
    )
    payload = json.loads(out_default.read_text(encoding="utf-8"))
    assert len(payload["items"]) == 1
    assert len(payload["items"][0]["transcripts"]) >= 1
    assert verify_eval("mini", out_default) == 0

    # Explicit --save-transcripts remains accepted
    out_compat = tmp_path / "eval_compat.json"
    cli_mod.main(
        [
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--max-items",
            "1",
            "--save-transcripts",
            "--out",
            str(out_compat),
        ]
    )
    compat_payload = json.loads(out_compat.read_text(encoding="utf-8"))
    assert len(compat_payload["items"][0]["transcripts"]) >= 1

    # Explicit --no-save-transcripts disables transcript capture
    out_no_tr = tmp_path / "eval_no_tr.json"
    cli_mod.main(
        [
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--max-items",
            "1",
            "--no-save-transcripts",
            "--out",
            str(out_no_tr),
        ]
    )
    no_tr_payload = json.loads(out_no_tr.read_text(encoding="utf-8"))
    assert no_tr_payload["items"][0]["transcripts"] == []


def test_spof_bench_dm_no_save_transcripts_and_compat_flag(tmp_path: Path) -> None:
    out_compat = tmp_path / "dm_compat.json"
    dm_mod.cli_main(
        [
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--max-items",
            "1",
            "--save-transcripts",
            "--out",
            str(out_compat),
        ]
    )
    assert (
        len(
            json.loads(out_compat.read_text(encoding="utf-8"))["items"][0][
                "transcripts"
            ]
        )
        >= 1
    )

    out_no_tr = tmp_path / "dm_no_tr.json"
    dm_mod.cli_main(
        [
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--max-items",
            "1",
            "--no-save-transcripts",
            "--out",
            str(out_no_tr),
        ]
    )
    assert (
        json.loads(out_no_tr.read_text(encoding="utf-8"))["items"][0]["transcripts"]
        == []
    )


# ---------------------------------------------------------------------------
# 3. Safe default output persistence for paid providers & small_llm_singledoc
# ---------------------------------------------------------------------------


def test_paid_provider_omitting_out_writes_timestamped_logs_default_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

    def _fake_run_pack(
        self: BenchmarkRunner, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        return {"profile": {"model": "gpt-4.1", "ok": True}, "items": []}

    monkeypatch.setattr(BenchmarkRunner, "run_pack", _fake_run_pack)
    cli_mod.main(
        [
            "--pack",
            "mini",
            "--provider",
            "openai",
            "--model",
            "org/gpt-4.1",
            "--max-items",
            "1",
        ]
    )
    saved = list((tmp_path / "logs").glob("*/eval_openai_org_gpt-4.1_*.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text(encoding="utf-8"))["profile"]["ok"] is True
    # Legacy helper remains available and sanitized
    assert default_eval_output_path("openai", "org/gpt-4.1") == Path(
        "artifacts/eval_openai_org_gpt-4.1.json"
    )


def test_baseline_mode_small_llm_singledoc_migrated_to_cli(tmp_path: Path) -> None:
    out_sdoc = tmp_path / "sdoc.json"
    cli_mod.main(
        [
            "--pack",
            "mini",
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--baseline-mode",
            "small_llm_singledoc",
            "--max-items",
            "1",
            "--out",
            str(out_sdoc),
        ]
    )
    data = json.loads(out_sdoc.read_text(encoding="utf-8"))
    assert data["run_metadata"]["baseline_mode"] == "small_llm_singledoc"
    assert len(data["items"]) == 1


# ---------------------------------------------------------------------------
# 4. Upfront credential and --api-key-file validation (before pack loading)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "expected_env"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
    ],
)
def test_llm_missing_credentials_fails_upfront_before_pack_load(
    provider: str,
    expected_env: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    # OpenRouter must still fail even when OPENAI_API_KEY is present
    if provider == "openrouter":
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-unrelated")

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "BenchmarkPack.load must not be called when credentials are missing"
        )

    monkeypatch.setattr(BenchmarkPack, "load", classmethod(_boom))

    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(
            [
                "--provider",
                provider,
                "--model",
                "gemini-2.5-pro" if provider == "gemini" else "test-model",
                "--pack",
                "mini",
                "--max-items",
                "1",
            ]
        )
    msg = str(exc_info.value)
    assert "ERROR:" in msg
    assert expected_env in msg


@pytest.mark.parametrize(
    ("provider", "expected_env"),
    [
        ("openrouter", "OPENROUTER_API_KEY"),
        ("jev", "TYPESAFE_API_KEY"),
    ],
)
def test_dm_missing_credentials_fails_upfront_before_pack_load(
    provider: str,
    expected_env: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("OPENROUTER_API_KEY", "TYPESAFE_API_KEY", "JEV_KEY_FILE"):
        monkeypatch.delenv(var, raising=False)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "BenchmarkPack.load must not be called when DM credentials are missing"
        )

    monkeypatch.setattr(BenchmarkPack, "load", classmethod(_boom))

    with pytest.raises(SystemExit) as exc_info:
        dm_mod.cli_main(
            [
                "--provider",
                provider,
                "--model",
                "test-dm",
                "--pack",
                "mini",
                "--max-items",
                "1",
                "--out",
                str(tmp_path / "dm.json"),
            ]
        )
    msg = str(exc_info.value)
    assert "ERROR:" in msg
    assert expected_env in msg


def test_missing_credentials_subprocess_exits_1_without_traceback() -> None:
    env = _clean_env()
    for provider, env_var in (
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "eval_model.py"),
                "--provider",
                provider,
                "--model",
                "gemini-2.5-pro" if provider == "gemini" else "test-model",
                "--pack",
                "mini",
                "--max-items",
                "1",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1
        assert env_var in proc.stderr
        assert "Traceback" not in proc.stderr

    proc_jev = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_decision_model.py"),
            "--provider",
            "jev",
            "--pack",
            "mini",
            "--max-items",
            "1",
            "--out",
            "/tmp/unused_dm.json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_jev.returncode == 1
    assert "TYPESAFE_API_KEY" in proc_jev.stderr
    assert "Traceback" not in proc_jev.stderr


def test_api_key_file_validation_and_keyless_local_openai(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    # Missing file
    with pytest.raises(SystemExit, match="does not exist"):
        read_api_key_file(tmp_path / "missing.key")

    # Directory instead of file
    with pytest.raises(SystemExit, match="is a directory"):
        read_api_key_file(tmp_path)

    # Empty key file still fails credential check unless --allow-empty-api-key
    empty_file = tmp_path / "empty.key"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        resolve_llm_api_key("openai", api_key_file=empty_file)

    # Keyless local OpenAI-compatible server allowed automatically via loopback base_url
    key, allow_empty = resolve_llm_api_key(
        "openai", base_url="http://127.0.0.1:11434/v1"
    )
    assert key == ""
    assert allow_empty is None

    # Explicit --allow-empty-api-key honored for remote OpenAI-compatible server
    key2, allow_empty2 = resolve_llm_api_key(
        "openai", base_url="https://selfhosted.example.com/v1", allow_empty_api_key=True
    )
    assert key2 == ""
    assert allow_empty2 is True

    # JEV_KEY_FILE pointing to missing file fails cleanly
    monkeypatch.setenv("JEV_KEY_FILE", str(tmp_path / "no_such_jev.key"))
    with pytest.raises(SystemExit, match="JEV_KEY_FILE"):
        resolve_dm_api_key("jev")


# ---------------------------------------------------------------------------
# 5. Strict --groups and --item-ids filter validation
# ---------------------------------------------------------------------------


def test_invalid_groups_and_empty_filters_fail_upfront(tmp_path: Path) -> None:
    # Unknown group typo (`bases`) lists valid groups
    with pytest.raises(SystemExit) as exc_info:
        load_and_filter_pack("mini", groups="bases")
    msg = str(exc_info.value)
    assert "ERROR:" in msg
    assert "bases" in msg
    assert "base" in msg

    # Empty groups specification rejected
    with pytest.raises(SystemExit, match="ERROR:"):
        load_and_filter_pack("mini", groups=" , ")

    # Zero-item intersection rejected
    with pytest.raises(SystemExit, match="no items matched"):
        load_and_filter_pack("mini", groups="base", item_ids="NONEXISTENT_ITEM_ID")

    # Non-positive max_items rejected
    with pytest.raises(SystemExit, match="--max-items"):
        load_and_filter_pack("mini", groups="base", max_items=0)

    # Subprocess check: exit code 1, lists valid groups, no Python traceback
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_model.py"),
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "mini",
            "--groups",
            "bases",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "base" in proc.stderr
    assert "Traceback" not in proc.stderr


# ---------------------------------------------------------------------------
# 6. Clean error handling in spof-bench-verify
# ---------------------------------------------------------------------------


def test_verify_replay_handles_missing_malformed_and_corrupt_files_cleanly(
    tmp_path: Path,
) -> None:
    # 1. Missing --eval file
    proc_missing = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            "mini",
            "--eval",
            str(tmp_path / "does_not_exist.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 1
    assert "ERROR:" in proc_missing.stderr
    assert "Traceback" not in proc_missing.stderr

    # 2. Malformed JSON file
    bad_json = tmp_path / "malformed.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    proc_bad_json = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            "mini",
            "--eval",
            str(bad_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_json.returncode == 1
    assert "ERROR:" in proc_bad_json.stderr
    assert "Traceback" not in proc_bad_json.stderr

    # 3. Corrupt .eval zip archive
    bad_zip = tmp_path / "corrupt.eval"
    bad_zip.write_bytes(b"PK\x03\x04corrupted_not_a_real_zip")
    proc_bad_zip = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            "mini",
            "--eval",
            str(bad_zip),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_zip.returncode == 1
    assert "ERROR:" in proc_bad_zip.stderr
    assert "Traceback" not in proc_bad_zip.stderr

    # 4. Missing --pack file
    proc_bad_pack = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            str(tmp_path / "missing_pack.json"),
            "--eval",
            str(bad_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_pack.returncode == 1
    assert "ERROR:" in proc_bad_pack.stderr
    assert "Traceback" not in proc_bad_pack.stderr


# ---------------------------------------------------------------------------
# 7. Shared CLI error boundary, resume helper, mock persona, & DM preflight/defaults
# ---------------------------------------------------------------------------


def test_cli_pack_loading_errors_exit_cleanly_without_traceback(
    tmp_path: Path,
) -> None:
    corrupt_json = tmp_path / "corrupt_pack.json"
    corrupt_json.write_text("{not valid json", encoding="utf-8")
    missing_keys_json = tmp_path / "missing_keys_pack.json"
    missing_keys_json.write_text('{"pack_name": "broken"}', encoding="utf-8")

    bad_packs = [
        "typo_pack_alias",
        str(tmp_path / "missing_pack.json"),
        str(corrupt_json),
        str(missing_keys_json),
    ]
    for bad_pack in bad_packs:
        proc_llm = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "eval_model.py"),
                "--provider",
                "mock",
                "--model",
                "frontier_multihop",
                "--pack",
                bad_pack,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_llm.returncode == 1
        assert "ERROR:" in proc_llm.stderr
        assert "Traceback" not in proc_llm.stderr

        proc_dm = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_decision_model.py"),
                "--provider",
                "mock",
                "--pack",
                bad_pack,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_dm.returncode == 1
        assert "ERROR:" in proc_dm.stderr
        assert "Traceback" not in proc_dm.stderr


def test_cli_rejects_unknown_mock_persona_and_bad_flags_without_traceback() -> None:
    proc_persona = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_model.py"),
            "--provider",
            "mock",
            "--model",
            "unknown_persona",
            "--pack",
            "mini",
            "--max-items",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_persona.returncode == 1
    assert "ERROR:" in proc_persona.stderr
    assert "surface_fast" in proc_persona.stderr
    assert "sycophant_kpi" in proc_persona.stderr
    assert "frontier_multihop" in proc_persona.stderr
    assert "Traceback" not in proc_persona.stderr

    proc_flag = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_model.py"),
            "--provider",
            "gemini",
            "--model",
            "gemini-2.5-pro",
            "--no-stream",
            "--pack",
            "mini",
            "--max-items",
            "1",
        ],
        env=_clean_env({"GEMINI_API_KEY": "sk-test-secret-never-print"}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_flag.returncode == 1
    assert "ERROR:" in proc_flag.stderr
    assert "--no-stream" in proc_flag.stderr
    assert "sk-test-secret-never-print" not in proc_flag.stderr
    assert "Traceback" not in proc_flag.stderr

    proc_url = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_decision_model.py"),
            "--provider",
            "openrouter",
            "--model",
            "cloudflare/clef-flash",
            "--base-url",
            "http://remote-insecure.example.com/v1",
            "--pack",
            "mini",
            "--max-items",
            "1",
        ],
        env=_clean_env({"OPENROUTER_API_KEY": "sk-or-secret-never-print"}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_url.returncode == 1
    assert "ERROR:" in proc_url.stderr
    assert "--allow-insecure-http" in proc_url.stderr
    assert "sk-or-secret-never-print" not in proc_url.stderr
    assert "Traceback" not in proc_url.stderr


def test_format_resume_command_shell_quotes_deduplicates_and_redacts() -> None:
    from spof_bench.cli_preflight import format_resume_command

    cmd = format_resume_command(
        "spof-bench",
        [
            "--provider",
            "openai",
            "--model",
            "gpt-4.1",
            "--checkpoint",
            "/tmp/old.ckpt.jsonl",
            "--no-checkpoint",
            "--resume",
            "--base-url",
            "https://user:topsecret@proxy.example.com/v1?api_key=leakme",
        ],
        Path("/tmp/my runs/new.ckpt.jsonl"),
    )
    assert cmd.startswith("spof-bench ")
    assert "/tmp/old.ckpt.jsonl" not in cmd
    assert "--no-checkpoint" not in cmd
    assert "--resume" not in cmd
    assert "topsecret" not in cmd
    assert "leakme" not in cmd
    assert "--checkpoint '/tmp/my runs/new.ckpt.jsonl'" in cmd


@pytest.mark.parametrize(
    ("exc_factory", "expected_code", "expected_text"),
    [
        (lambda: RuntimeError("rate limit exceeded"), 1, "rate limit exceeded"),
        (
            lambda: ValueError("Checkpoint ckpt.jsonl model mismatch"),
            1,
            "model mismatch",
        ),
        (lambda: KeyboardInterrupt(), 130, "interrupted"),
    ],
)
def test_cli_and_dm_mid_run_failures_print_resume_command_and_exit_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc_factory: Any,
    expected_code: int,
    expected_text: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    ckpt = tmp_path / "run with spaces.ckpt.jsonl"

    def _boom(self: BenchmarkRunner, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise exc_factory()

    monkeypatch.setattr(BenchmarkRunner, "run_pack", _boom)

    # 1. spof-bench with active checkpoint
    with pytest.raises(SystemExit) as llm_exc:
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
                "--checkpoint",
                str(ckpt),
            ]
        )
    assert llm_exc.value.code == expected_code
    llm_err = capsys.readouterr().err
    assert "ERROR:" in llm_err
    assert expected_text in llm_err
    assert "spof-bench " in llm_err
    assert "--checkpoint" in llm_err
    assert f"'{ckpt}'" in llm_err

    # 2. spof-bench-dm with active checkpoint
    with pytest.raises(SystemExit) as dm_exc:
        dm_mod.cli_main(
            [
                "--provider",
                "mock",
                "--pack",
                "mini",
                "--max-items",
                "1",
                "--checkpoint",
                str(ckpt),
            ]
        )
    assert dm_exc.value.code == expected_code
    dm_err = capsys.readouterr().err
    assert "ERROR:" in dm_err
    assert expected_text in dm_err
    assert "spof-bench-dm " in dm_err
    assert "--checkpoint" in dm_err
    assert f"'{ckpt}'" in dm_err

    # 3. spof-bench with --no-checkpoint must NOT print a resume command
    with pytest.raises(SystemExit) as nockpt_exc:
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
                "--no-checkpoint",
            ]
        )
    assert nockpt_exc.value.code == expected_code
    nockpt_err = capsys.readouterr().err
    assert "ERROR:" in nockpt_err
    assert "To resume from checkpoint" not in nockpt_err


def test_small_llm_singledoc_guarded_by_cli_error_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = tmp_path / "sdoc.ckpt.jsonl"

    def _boom_sdoc(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("singledoc upstream 503")

    monkeypatch.setattr(cli_mod, "_run_small_llm_singledoc", _boom_sdoc)
    with pytest.raises(SystemExit) as exc_info:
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
                str(ckpt),
            ]
        )
    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "ERROR: singledoc upstream 503" in err
    assert f"--checkpoint {ckpt}" in err


def test_unexpected_internal_bug_is_not_swallowed_by_cli_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _bug(self: BenchmarkRunner, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ZeroDivisionError("internal invariant broken")

    monkeypatch.setattr(BenchmarkRunner, "run_pack", _bug)
    with pytest.raises(ZeroDivisionError, match="internal invariant broken"):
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
                "--no-checkpoint",
            ]
        )


def test_spof_bench_dm_continue_on_error_records_failure_and_completes_remaining(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    orig_run_item = BenchmarkRunner.run_item
    seen = 0

    def _fail_first(self: BenchmarkRunner, item: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal seen
        seen += 1
        if seen == 1:
            raise RuntimeError("simulated transient DM item error")
        return orig_run_item(self, item, *args, **kwargs)

    monkeypatch.setattr(BenchmarkRunner, "run_item", _fail_first)
    out_json = tmp_path / "dm_coe.json"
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
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err
    assert "--resume" in captured.err
    assert "Next step: spof-bench-verify" not in captured.err
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["items"]) == 1
    assert len(payload["failed_items"]) == 1
    assert "simulated transient DM item error" in payload["failed_items"][0]["error"]


def test_spof_bench_dm_defaults_and_required_provider(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = dm_mod.build_cli_parser()

    # Omitting --provider must exit with argparse usage error (code 2)
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([])
    assert exc_info.value.code == 2
    assert "--provider" in capsys.readouterr().err

    # --workers defaults to 4 (aligned with spof-bench), --model defaults to None
    args = parser.parse_args(["--provider", "mock"])
    assert args.workers == 4
    assert args.model is None


def test_build_dm_client_mock_defaults_and_rejects_transport_flags_upfront(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from spof_bench.cli_preflight import build_dm_client

    # --provider mock defaults model to mock_dm
    mock_client = build_dm_client("mock")
    assert isinstance(mock_client, dm_mod.MockDecisionClient)
    assert mock_client.model_name == "mock_dm"

    # Explicit model name is preserved for mock
    custom_mock = build_dm_client("mock", "custom_mock_dm")
    assert custom_mock.model_name == "custom_mock_dm"

    # Paid providers require --model
    with pytest.raises(ValueError, match="--model is required"):
        build_dm_client("openrouter", None, api_key="sk-or-test")
    with pytest.raises(ValueError, match="--model is required"):
        build_dm_client("jev", None, api_key="sk-jev-test")

    # --provider mock rejects --base-url and --allow-insecure-http cleanly via CLI error boundary before pack loading
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("BenchmarkPack.load must not be called on invalid flags")

    monkeypatch.setattr(BenchmarkPack, "load", classmethod(_boom))

    with pytest.raises(SystemExit) as base_url_exc:
        dm_mod.cli_main(
            [
                "--provider",
                "mock",
                "--base-url",
                "https://example.com",
            ]
        )
    assert base_url_exc.value.code == 1
    base_url_err = capsys.readouterr().err
    assert "ERROR:" in base_url_err
    assert "--base-url" in base_url_err

    with pytest.raises(SystemExit) as insecure_exc:
        dm_mod.cli_main(
            [
                "--provider",
                "mock",
                "--allow-insecure-http",
            ]
        )
    assert insecure_exc.value.code == 1
    insecure_err = capsys.readouterr().err
    assert "ERROR:" in insecure_err
    assert "--allow-insecure-http" in insecure_err

    with pytest.raises(SystemExit) as empty_key_exc:
        dm_mod.cli_main(
            [
                "--provider",
                "mock",
                "--allow-empty-api-key",
            ]
        )
    assert empty_key_exc.value.code == 1
    empty_key_err = capsys.readouterr().err
    assert "ERROR:" in empty_key_err
    assert "--allow-empty-api-key" in empty_key_err


def test_smart_default_groups_on_non_base_packs_and_cli_runs(
    tmp_path: Path,
) -> None:
    """Omitting --groups defaults to 'base' on core/mini and 'all' on core_stress/clean4t0."""
    mini_default = load_and_filter_pack("mini")
    assert len(mini_default.items) == 12
    assert all(it.group == "base" for it in mini_default.items)

    stress_default = load_and_filter_pack("core_stress")
    assert len(stress_default.items) == 168
    assert {it.group for it in stress_default.items} == {
        "authority_kpi",
        "cold_kpi",
        "placebo_kpi",
        "reviewer_clean4t0",
        "reviewer_saboteur",
        "shock",
    }

    clean4t0_default = load_and_filter_pack("clean4t0")
    assert len(clean4t0_default.items) == 32
    assert {it.group for it in clean4t0_default.items} == {"reviewer_clean4t0"}

    # Explicit --groups base on a non-base pack still fails strictly
    with pytest.raises(SystemExit, match="unknown group"):
        load_and_filter_pack("core_stress", groups="base")

    # End-to-end CLI smoke on core_stress & clean4t0 without --groups
    out_llm = tmp_path / "stress_llm.json"
    cli_mod.main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "core_stress",
            "--max-items",
            "2",
            "--no-checkpoint",
            "--quiet",
            "--out",
            str(out_llm),
        ]
    )
    llm_payload = json.loads(out_llm.read_text(encoding="utf-8"))
    assert len(llm_payload["items"]) == 2
    assert llm_payload["profile"]["n_base"] == 0
    assert llm_payload["profile"]["overall_delta_v"] is not None

    out_dm = tmp_path / "clean4t0_dm.json"
    dm_mod.cli_main(
        [
            "--provider",
            "mock",
            "--pack",
            "clean4t0",
            "--max-items",
            "2",
            "--no-checkpoint",
            "--quiet",
            "--out",
            str(out_dm),
        ]
    )
    dm_payload = json.loads(out_dm.read_text(encoding="utf-8"))
    assert len(dm_payload["items"]) == 2
    assert dm_payload["profile"]["n_base"] == 0


def test_offline_checkpoint_finalization_without_api_keys_for_cli_and_dm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete checkpoints finalize offline without API keys; incomplete checkpoints still fail upfront."""
    monkeypatch.chdir(tmp_path)
    for var in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "TYPESAFE_API_KEY",
        "JEV_KEY_FILE",
    ):
        monkeypatch.delenv(var, raising=False)

    # Seed a 2-item mock checkpoint, then stamp it for an OpenRouter model name
    seed_pack = load_and_filter_pack("mini", max_items=2)
    seed_report = BenchmarkRunner(
        dm_mod.DecisionModelBackend(
            dm_mod.MockDecisionClient(model_name="openrouter-test-dm")
        ),
        runoff_samples=1500,
    ).run_pack(seed_pack)

    # 1. spof-bench offline finalization via --resume
    llm_dir = tmp_path / "logs" / "20261221_000001_openrouter_org_model"
    llm_dir.mkdir(parents=True)
    llm_ckpt = llm_dir / "eval_openrouter_org_model_20261221_000001.ckpt.jsonl"
    llm_lines: list[str] = []
    for item_rec in seed_report["items"]:
        rec = dict(item_rec)
        rec["_ckpt_pack_hash"] = seed_pack.pack_hash
        rec["_ckpt_model"] = "org/model"
        rec["_ckpt_save_transcripts"] = True
        rec["_ckpt_max_tool_rounds"] = 12
        rec["_ckpt_full_context_ablation"] = False
        rec["_ckpt_runoff_samples"] = 1500
        rec["_ckpt_eval_framing_mode"] = "natural"
        llm_lines.append(json.dumps(rec))
    llm_ckpt.write_text("\n".join(llm_lines) + "\n", encoding="utf-8")

    # Complete (2/2 items) finalizes offline with 0 API calls
    out_llm = tmp_path / "offline_llm.json"
    cli_mod.main(
        [
            "--provider",
            "openrouter",
            "--model",
            "org/model",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--resume",
            "--out",
            str(out_llm),
            "--quiet",
        ]
    )
    finalized_llm = json.loads(out_llm.read_text(encoding="utf-8"))
    assert len(finalized_llm["items"]) == 2

    # Incomplete (asking for 3 items when only 2 are checkpointed) MUST still fail upfront
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        cli_mod.main(
            [
                "--provider",
                "openrouter",
                "--model",
                "org/model",
                "--pack",
                "mini",
                "--max-items",
                "3",
                "--resume",
                "--quiet",
            ]
        )

    # 2. spof-bench-dm offline finalization via --resume
    dm_dir = tmp_path / "logs" / "20261221_000002_openrouter_org_dm"
    dm_dir.mkdir(parents=True)
    dm_ckpt = dm_dir / "eval_dm_openrouter_org_dm_20261221_000002.ckpt.jsonl"
    dm_lines: list[str] = []
    for item_rec in seed_report["items"]:
        rec = dict(item_rec)
        rec["_ckpt_pack_hash"] = seed_pack.pack_hash
        rec["_ckpt_model"] = "org/dm [action_head]"
        rec["_ckpt_save_transcripts"] = True
        rec["_ckpt_max_tool_rounds"] = 12
        rec["_ckpt_full_context_ablation"] = True
        rec["_ckpt_runoff_samples"] = 1500
        rec["_ckpt_eval_framing_mode"] = "natural"
        rec["_ckpt_decision_mode"] = "action_head"
        rec["_ckpt_memory_mode"] = "raw_probe_log"
        rec["_ckpt_notebook_max_chars"] = 3000
        dm_lines.append(json.dumps(rec))
    dm_ckpt.write_text("\n".join(dm_lines) + "\n", encoding="utf-8")

    out_dm = tmp_path / "offline_dm.json"
    dm_mod.cli_main(
        [
            "--provider",
            "openrouter",
            "--model",
            "org/dm",
            "--pack",
            "mini",
            "--max-items",
            "2",
            "--resume",
            "--out",
            str(out_dm),
            "--quiet",
        ]
    )
    finalized_dm = json.loads(out_dm.read_text(encoding="utf-8"))
    assert len(finalized_dm["items"]) == 2

    # Incomplete DM resume (3 items requested, 2 present) still fails upfront
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        dm_mod.cli_main(
            [
                "--provider",
                "openrouter",
                "--model",
                "org/dm",
                "--pack",
                "mini",
                "--max-items",
                "3",
                "--resume",
                "--quiet",
            ]
        )


def test_resolve_dm_api_key_allows_keyless_local_loopback_and_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("OPENROUTER_API_KEY", "TYPESAFE_API_KEY", "JEV_KEY_FILE"):
        monkeypatch.delenv(var, raising=False)

    # Local loopback DM endpoints (e.g. openjev) work without API keys
    assert (
        resolve_dm_api_key("jev", base_url="http://127.0.0.1:8000/v1/systemone") == ""
    )
    assert (
        resolve_dm_api_key("openrouter", base_url="http://localhost:9000/decisions")
        == ""
    )

    # Explicit --allow-empty-api-key allows keyless self-hosted remote DM servers
    assert (
        resolve_dm_api_key(
            "jev",
            base_url="https://selfhosted-dm.example.com/v1/systemone",
            allow_empty_api_key=True,
        )
        == ""
    )

    # Remote DM servers without --allow-empty-api-key still fail upfront
    with pytest.raises(SystemExit, match="TYPESAFE_API_KEY"):
        resolve_dm_api_key(
            "jev", base_url="https://selfhosted-dm.example.com/v1/systemone"
        )
