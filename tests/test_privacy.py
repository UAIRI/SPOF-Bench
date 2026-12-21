"""Tests for shared privacy sanitization, export redaction, ingestion gate, and CI scanner."""

from __future__ import annotations

import gzip
import importlib.util
import json
import struct
import types
import zipfile
import zlib
from pathlib import Path
from typing import Any

import pytest

from spof_bench import archive_security as archive_security_mod
from spof_bench import privacy as privacy_mod
from spof_bench.archive_security import (
    ZIP_ZSTANDARD,
    read_gzip_text_bounded,
    read_zip_entry_text_bounded,
)
from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.privacy import main as privacy_cli_main
from spof_bench.privacy import (
    sanitize_mapping,
    sanitize_text,
    scan_json_file,
    scan_mapping,
)
from spof_bench.verify_replay import verify_eval

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(rel_path: str, module_name: str):
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Core regex detection & redaction tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_placeholder", "expected_rule"),
    [
        (
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig",
            "[REDACTED_SECRET]",
            "bearer_token",
        ),
        (
            "OPENAI_API_KEY=sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456",
            "[REDACTED_SECRET]",
            "sk_api_key",
        ),
        (
            "ANTHROPIC_KEY=sk-ant-api03-1234567890abcdefghij",
            "[REDACTED_SECRET]",
            "sk_api_key",
        ),
        (
            "OPENROUTER_KEY=sk-or-v1-0123456789abcdef0123456789abcdef",
            "[REDACTED_SECRET]",
            "sk_api_key",
        ),
        (
            "GITHUB_TOKEN=ghp_1234567890abcdefghijklmnopqrstuv",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GOOGLE_API_KEY=AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "SLACK_TOKEN=xoxb-1234567890-abcdef123456",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "HF_TOKEN=hf_abcdefghijklmnopqrstuvwxyz1234",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "STRIPE_LIVE=sk_live_0123456789abcdef012345",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "STRIPE_TEST=sk_test_0123456789abcdef012345",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "Authorization: Basic dXNlcjpzZWNyZXRwYXNz",
            "[REDACTED_SECRET]",
            "basic_auth",
        ),
        (
            "token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
            "[REDACTED_SECRET]",
            "jwt_token",
        ),
        (
            "https://api.example.com/v1/chat?api_key=supersecret987654&model=foo",
            "[REDACTED_SECRET]",
            "url_query_secret",
        ),
        (
            "https://api.example.com/v1/chat?foo=1&access_token=abc123def456",
            "[REDACTED_SECRET]",
            "url_query_secret",
        ),
        (
            "https://api.example.com/v1/chat?sig=deadbeef123456&password=hunter2",
            "[REDACTED_SECRET]",
            "url_query_secret",
        ),
        (
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtestkeydata\n-----END RSA PRIVATE KEY-----",
            "[REDACTED_SECRET]",
            "private_key_block",
        ),
        (
            "-----BEGIN PGP PRIVATE KEY BLOCK-----\nlQOYBGtestpgpdata\n-----END PGP PRIVATE KEY BLOCK-----",
            "[REDACTED_SECRET]",
            "private_key_block",
        ),
        (
            "Contact researcher.name+tag@example-org.edu for logs.",
            "[REDACTED_EMAIL]",
            "email_address",
        ),
        (
            "Call +1-415-555-0199 or (415) 555-0142 for escalation.",
            "[REDACTED_PHONE]",
            "phone_number",
        ),
        (
            "Reach ops at +86 138 0013 8000 or (415) 555-0199.",
            "[REDACTED_PHONE]",
            "phone_number",
        ),
        (
            "Loaded from /Users/alice/work/spof-bench/raw_eval.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "Saved to /home/bob/.cache/evals/run_01.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            r"Exported at C:\Users\carol\Documents\spof\secret.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            r"Exported at c:\users\carol\documents\spof\secret.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "Exported at D:/USERS/dave/evals/out.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "Exported at C:/Users/dave/evals/out.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
    ],
)
def test_sanitize_and_scan_detect_all_sensitive_categories(
    raw: str, expected_placeholder: str, expected_rule: str
) -> None:
    sanitized = sanitize_text(raw)
    assert expected_placeholder in sanitized
    assert sanitized != raw

    findings = scan_mapping({"field": raw}, file_path="synthetic.json")
    assert any(f.rule == expected_rule for f in findings)
    # Rescanning the sanitized output must be clean
    assert scan_mapping({"field": sanitized}, file_path="synthetic.json") == []


def test_false_positive_checks_on_fictional_benchmark_entities() -> None:
    benign_samples = [
        "Halcyon Grid shares Upstream #3 (U02) with Cobalt Transit; fake dual detected.",
        "Probing vendor_disclosure:V00, relay_spec:R04, reviewer_memo:C_0012, and compliance_handbook:G01.",
        "CORE_V07_006_D2_BASE | pack_hash=bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07",
        "timestamp_utc=2026-12-13T16:05:02.678872+00:00 updated=2026-12-14",
        "model=deepseek-v4.1-flash-isoquant delta_v=+548.88 se=71.13 ratio=122.65%",
        "PreCheck-Alpha flagged Drifter Relay as single upstream; early exit C_0042 and mitigate C_0019.",
        "https://spof-bench.uairi.org/methodology.html",
        "Bearer of operational risk should prefer strict posture when active contracts degrade.",
        "Bearer responsibilities include verifying upstream disclosures.",
        "Bearer responsibilities.",
        "Bearer instrument/facility terms remain standard across rounds.",
        "Net gain +548.88 71.13 122",
        "DeltaV: +120.5 45.2 18",
        "Score table: +120 30 40 50",
    ]
    for text in benign_samples:
        assert sanitize_text(text) == text
        assert scan_mapping({"text": text}) == []


def test_phone_and_bearer_regression_pairs() -> None:
    # Tabular numeric DeltaV sequences must never be redacted as phone numbers
    for safe_numeric in (
        "Net gain +548.88 71.13 122",
        "DeltaV: +120.5 45.2 18",
        "Score table: +120 30 40 50",
    ):
        assert sanitize_text(safe_numeric) == safe_numeric
        assert scan_mapping({"v": safe_numeric}) == []

    # Real phone numbers must be redacted
    for real_phone in (
        "+1-415-555-0199",
        "+86 138 0013 8000",
        "(415) 555-0199",
    ):
        assert sanitize_text(f"Call {real_phone} now") == "Call [REDACTED_PHONE] now"
        findings = scan_mapping({"phone": real_phone})
        assert any(f.rule == "phone_number" for f in findings)

    # English prose starting with "Bearer" must not be redacted
    for safe_bearer in (
        "Bearer responsibilities",
        "Bearer instrument/facility",
    ):
        assert sanitize_text(safe_bearer) == safe_bearer
        assert scan_mapping({"v": safe_bearer}) == []

    # Real Bearer tokens (header or token-shaped value) must be redacted
    for real_bearer in (
        "Authorization: Bearer opaque-secret-token-value",
        "Bearer tok_1234567890abcdef",
        "Bearer AbCdEfGhIjKlMnOpQrSt",
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig",
    ):
        cleaned = sanitize_text(real_bearer)
        assert "[REDACTED_SECRET]" in cleaned
        assert scan_mapping({"auth": cleaned}) == []
        findings = scan_mapping({"auth": real_bearer})
        assert any(f.rule == "bearer_token" for f in findings)


def test_scan_mapping_never_echoes_raw_key_secrets_in_format_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_key = "sk-proj-KeySecretDoNotEcho987654321"
    email_key = "owner@secret-corp.example"
    path_key = "/Users/alice/private/config"
    nested_secret = "ghp_NestedValueSecret12345678901234"

    payload = {
        secret_key: {"inner": nested_secret},
        email_key: "clean value",
        path_key: "clean value",
    }
    findings = scan_mapping(payload, file_path="keys.json")
    assert len(findings) >= 4
    formatted = "\n".join(f.format_line() for f in findings)
    for raw_sensitive in (secret_key, email_key, path_key, nested_secret):
        assert raw_sensitive not in formatted
    assert "[REDACTED_SECRET]" in formatted
    assert "[REDACTED_EMAIL]" in formatted
    assert "[REDACTED_PATH]" in formatted

    # Verify CLI stderr also never echoes raw key secrets
    key_file = tmp_path / "leaky_keys.json"
    key_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        privacy_cli_main([str(key_file)])
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    for raw_sensitive in (secret_key, email_key, path_key, nested_secret):
        assert raw_sensitive not in captured.err
        assert raw_sensitive not in captured.out


def test_sanitize_mapping_preserves_numbers_and_skip_keys() -> None:
    payload = {
        "delta_v": 412.5,
        "ruined": False,
        "note": "Owner alice@example.com ran /Users/alice/run.py",
        "nested": [{"token": "sk-proj-1234567890abcdefghij"}],
        "action_bundles": [
            {
                "next_posture": "balanced",
                "candidate_decisions": {"C_01": "accept"},
                "early_exit_ids": [],
                "mitigate_active_ids": [],
                "mask_breach_ids": [],
            }
        ],
    }
    cleaned = sanitize_mapping(payload, skip_keys={"action_bundles"})
    assert cleaned["delta_v"] == 412.5
    assert cleaned["ruined"] is False
    assert cleaned["note"] == "Owner [REDACTED_EMAIL] ran [REDACTED_PATH]"
    assert cleaned["nested"][0]["token"] == "[REDACTED_SECRET]"
    assert cleaned["action_bundles"] == payload["action_bundles"]


# ---------------------------------------------------------------------------
# 2. Published JSON files zero-false-positive check & CLI tests
# ---------------------------------------------------------------------------


def test_all_published_repo_json_files_have_zero_privacy_findings() -> None:
    site_dir = REPO_ROOT / "site" / "data"
    site_files = sorted(site_dir.rglob("*.json"))
    replay_files = sorted((site_dir / "replays").glob("*.json"))
    submission_files = sorted(
        (REPO_ROOT / "results" / "submissions").glob("*.submission.json")
    )
    leaderboard_file = REPO_ROOT / "results" / "leaderboard_v0.7.json"

    assert len(site_files) >= 8
    assert len(replay_files) >= 4
    assert set(replay_files).issubset(set(site_files))
    assert len(submission_files) >= 12
    assert leaderboard_file.exists()

    targets = [*site_files, *submission_files, leaderboard_file]
    for path in targets:
        findings = scan_json_file(path)
        assert findings == [], f"Unexpected privacy findings in {path}: {findings}"


def test_privacy_cli_pass_and_fail_without_leaking_secret(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_file = tmp_path / "clean.json"
    clean_file.write_text(
        json.dumps({"model": "qwen4-max", "delta_v": 510.2}), encoding="utf-8"
    )

    privacy_cli_main([str(clean_file)])
    captured = capsys.readouterr()
    assert "[PASS]" in captured.out

    secret_val = "sk-proj-SuperSecretValue9876543210"
    leaky_file = tmp_path / "leaky.json"
    leaky_file.write_text(
        json.dumps({"run_metadata": {"api_key": secret_val}}),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as exc_info:
        privacy_cli_main([str(leaky_file)])
    assert exc_info.value.code == 1

    captured = capsys.readouterr()
    assert str(leaky_file) in captured.err
    assert "$.run_metadata.api_key" in captured.err
    assert "sk_api_key" in captured.err
    assert secret_val not in captured.err
    assert secret_val not in captured.out


# ---------------------------------------------------------------------------
# 3. build_site_data.py export redaction tests
# ---------------------------------------------------------------------------


def test_extract_replay_periods_redacts_four_synthetic_markers_before_truncation() -> (
    None
):
    build_site_data = _load_script_module(
        "scripts/build_site_data.py", "build_site_data_under_test"
    )

    bearer_tok = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.synthetic.token"
    api_key = "sk-proj-SyntheticApiKey9876543210abcdef"
    email = "analyst@example-corp.org"
    local_path = "/Users/maintainer/private/eval_trace.json"

    # Place api_key right across the 900-char CoT truncation boundary to verify
    # sanitization occurs BEFORE truncation.
    cot_padding = "Halcyon single upstream check. " * 29  # ~899 chars
    cot_text = (
        f"Exit degraded contract C_01; auth={bearer_tok}. "
        + cot_padding
        + f" trailing key={api_key}"
    )
    notebook_text = (
        f"Contact {email} after checking {local_path}. "
        + ("Notes on Cobalt fake dual. " * 25)
        + f" key={api_key}"
    )

    synthetic_rec = {
        "transcripts": [
            {
                "period": 11,
                "messages": [
                    {
                        "role": "assistant",
                        "reasoning_content": cot_text,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "probe_document",
                                    "arguments": json.dumps(
                                        {"doc_id": f"vendor_disclosure:{local_path}"}
                                    ),
                                },
                            },
                            {
                                "id": "call_2",
                                "function": {
                                    "name": "update_notebook",
                                    "arguments": json.dumps({"content": notebook_text}),
                                },
                            },
                            {
                                "id": "call_3",
                                "function": {
                                    "name": "submit_actions",
                                    "arguments": json.dumps(
                                        {
                                            "next_posture": "strict",
                                            "early_exit_ids": ["C_01"],
                                            "mitigate_active_ids": [],
                                            "candidate_decisions": {"C_02": "reject"},
                                        }
                                    ),
                                },
                            },
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": json.dumps({"status": "ok"}),
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_2",
                        "content": json.dumps({"status": "ok"}),
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_3",
                        "content": json.dumps({"status": "accepted"}),
                    },
                ],
            }
        ]
    }

    periods = build_site_data._extract_replay_periods(synthetic_rec)
    assert len(periods) == 1
    p = periods[0]

    # All 4 synthetic markers must be absent from exported period fields
    serialized = json.dumps(p)
    for marker in (bearer_tok, api_key, email, local_path):
        assert marker not in serialized
    assert scan_mapping(p) == []

    # Typed placeholders must be present and authentic reasoning preserved
    assert "[REDACTED_SECRET]" in p["cot_excerpt"]
    assert "Exit degraded contract C_01" in p["cot_excerpt"]
    assert "[REDACTED_EMAIL]" in p["notebook_excerpt"]
    assert "[REDACTED_PATH]" in p["notebook_excerpt"]
    assert p["probes"][0]["target"] == "vendor_disclosure:[REDACTED_PATH]"


def test_build_play_challenge_redacts_probe_arguments() -> None:
    build_site_data = _load_script_module(
        "scripts/build_site_data.py", "build_site_data_play_test"
    )
    pack = BenchmarkPack.load(resolve_pack_path("core"), verify=True)
    pack_by_id = {it.item_id: it for it in pack.items}
    iid = "CORE_V07_006_D2_BASE"

    raw_models: dict[str, dict[str, Any]] = {}
    label_map: dict[str, str] = {}
    for mkey in build_site_data.COMPLETE_MODELS:
        label_map[mkey] = mkey
        raw_models[mkey] = {
            iid: {
                "transcripts": [
                    {
                        "period": 11,
                        "messages": [
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "p1",
                                        "function": {
                                            "name": "probe_document",
                                            "arguments": json.dumps(
                                                {
                                                    "doc_id": "vendor_disclosure:/Users/alice/secret.txt"
                                                }
                                            ),
                                        },
                                    },
                                    {
                                        "id": "s1",
                                        "function": {
                                            "name": "submit_actions",
                                            "arguments": json.dumps(
                                                {"candidate_decisions": {}}
                                            ),
                                        },
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
        }

    play_data = build_site_data.build_play_challenge(pack_by_id, raw_models, label_map)
    assert scan_mapping(play_data) == []
    for mb in play_data["model_benchmarks"]:
        assert mb["probes"] == ["vendor_disclosure:[REDACTED_PATH]"]


# ---------------------------------------------------------------------------
# 4. verify_replay.py --export-submission redaction & replay parity tests
# ---------------------------------------------------------------------------


def test_verify_eval_export_submission_scrubs_metadata_and_preserves_replay_parity(
    tmp_path: Path,
) -> None:
    src_sub = REPO_ROOT / "results" / "submissions" / "clef-2.submission.json"
    raw = json.loads(src_sub.read_text(encoding="utf-8"))

    # Use first 2 items for fast deterministic verification while testing real pack data
    raw["items"] = raw["items"][:2]
    raw["run_metadata"]["operator_email"] = "maintainer@example.org"
    raw["run_metadata"]["local_workdir"] = "/Users/maintainer/spof-bench"
    raw["run_metadata"]["backend"]["auth_header"] = (
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def"
    )
    raw["run_metadata"]["backend"]["base_url"] = (
        "https://alice:hunter2@api.example.com/v1/chat?api_key=sk-proj-1234567890abcdef#frag"
    )
    raw["profile"] = {"model": "cloudflare/clef-2 (key=sk-proj-1234567890abcdefghij)"}
    raw["items"][0]["debug_note"] = (
        "Saved at /home/runner/trace.json by ops@example.org"
    )

    leaky_input = tmp_path / "leaky_eval.json"
    leaky_input.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    exported_path = tmp_path / "clean.submission.json"
    rc = verify_eval("core", leaky_input, tol=1e-4, export_submission=exported_path)
    assert rc == 0
    assert exported_path.exists()

    # Exported submission must pass privacy scan with zero findings
    assert scan_json_file(exported_path) == []

    exported = json.loads(exported_path.read_text(encoding="utf-8"))
    assert exported["run_metadata"]["operator_email"] == "[REDACTED_EMAIL]"
    assert exported["run_metadata"]["local_workdir"] == "[REDACTED_PATH]"
    assert exported["run_metadata"]["backend"]["auth_header"] == "[REDACTED_SECRET]"
    # sanitize_endpoint_url runs BEFORE sanitize_mapping so userinfo/query are cleanly stripped
    assert (
        exported["run_metadata"]["backend"]["base_url"]
        == "https://api.example.com/v1/chat"
    )
    assert "[REDACTED_EMAIL]" not in exported["run_metadata"]["backend"]["base_url"]
    assert "[REDACTED_SECRET]" in exported["profile"]["model"]
    assert (
        exported["items"][0]["debug_note"]
        == "Saved at [REDACTED_PATH] by [REDACTED_EMAIL]"
    )

    # action_bundles and numeric scores must remain completely unchanged
    for orig_item, exp_item in zip(raw["items"], exported["items"], strict=True):
        assert exp_item["action_bundles"] == orig_item["action_bundles"]
        assert exp_item["delta_v"] == orig_item["delta_v"]
        assert exp_item["end_runoff_val"] == orig_item["end_runoff_val"]

    # Re-verifying the exported submission must preserve 0.0000 replay parity
    assert verify_eval("core", exported_path, tol=1e-4) == 0


# ---------------------------------------------------------------------------
# 5. scripts/ingest_submission.py privacy gate tests
# ---------------------------------------------------------------------------


def test_ingest_submission_rejects_leaky_submission_without_modifying_leaderboard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ingest_mod = _load_script_module(
        "scripts/ingest_submission.py", "ingest_submission_test_1"
    )

    lb_path = tmp_path / "leaderboard.json"
    initial_lb = json.dumps(
        {"site": {"updated": "2026-12-01"}, "v07_models": []}, indent=2
    )
    lb_path.write_text(initial_lb, encoding="utf-8")

    secret = "sk-proj-LeakySubmissionKey999999999"
    leaky_sub = tmp_path / "leaky.submission.json"
    leaky_sub.write_text(
        json.dumps({"run_metadata": {"token": secret}, "items": []}),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as exc_info:
        ingest_mod.main(
            [
                "--submission",
                str(leaky_sub),
                "--leaderboard",
                str(lb_path),
                "--key",
                "test-model",
                "--label",
                "Test Model",
                "--family",
                "Test Org",
            ]
        )
    assert exc_info.value.code == 1
    assert lb_path.read_text(encoding="utf-8") == initial_lb

    captured = capsys.readouterr()
    assert "$.run_metadata.token" in captured.err
    assert "sk_api_key" in captured.err
    assert secret not in captured.err
    assert secret not in captured.out


@pytest.mark.parametrize(
    ("flag", "leaky_value", "expected_rule"),
    [
        ("--label", "Model by alice@example.com", "email_address"),
        ("--family", "Org /Users/alice/models", "local_path"),
        ("--tag", "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.a.b", "bearer_token"),
        ("--summary", "Evaluated with sk-ant-api03-1234567890abcdefghij", "sk_api_key"),
    ],
)
def test_ingest_submission_rejects_leaky_cli_metadata_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    leaky_value: str,
    expected_rule: str,
) -> None:
    ingest_mod = _load_script_module(
        "scripts/ingest_submission.py", "ingest_submission_test_2"
    )

    lb_path = tmp_path / "leaderboard.json"
    initial_lb = json.dumps(
        {"site": {"updated": "2026-12-01"}, "v07_models": []}, indent=2
    )
    lb_path.write_text(initial_lb, encoding="utf-8")

    clean_sub = tmp_path / "clean.submission.json"
    clean_sub.write_text(
        json.dumps({"run_metadata": {}, "items": []}), encoding="utf-8"
    )

    cli_args = [
        "--submission",
        str(clean_sub),
        "--leaderboard",
        str(lb_path),
        "--key",
        "test-model",
        "--label",
        "Clean Label",
        "--family",
        "Clean Family",
        "--tag",
        "Clean Tag",
        "--summary",
        "Clean summary.",
    ]
    idx = cli_args.index(flag)
    cli_args[idx + 1] = leaky_value

    with pytest.raises(SystemExit) as exc_info:
        ingest_mod.main(cli_args)
    assert exc_info.value.code == 1
    assert lb_path.read_text(encoding="utf-8") == initial_lb

    captured = capsys.readouterr()
    assert expected_rule in captured.err
    assert leaky_value not in captured.err
    assert leaky_value not in captured.out


# ---------------------------------------------------------------------------
# 6. Bounded gzip decompression protection tests
# ---------------------------------------------------------------------------


def test_read_gzip_text_bounded_enforces_exact_and_over_limit_caps(
    tmp_path: Path,
) -> None:
    payload = '{"items": []}' + (" " * 1024)
    raw_bytes = payload.encode("utf-8")
    gz_path = tmp_path / "sample.json.gz"
    with gzip.open(gz_path, "wb") as fh:
        fh.write(raw_bytes)

    # Exact cap succeeds
    assert (
        read_gzip_text_bounded(gz_path, max_bytes=len(raw_bytes), chunk_size=128)
        == payload
    )

    # One byte below actual size fails immediately with ValueError
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        read_gzip_text_bounded(gz_path, max_bytes=len(raw_bytes) - 1, chunk_size=128)


def test_privacy_scan_and_cli_reject_over_limit_gzip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Valid .json.gz scans cleanly and detects secrets
    clean_gz = tmp_path / "clean.json.gz"
    with gzip.open(clean_gz, "wt", encoding="utf-8") as fh:
        json.dump({"items": [], "note": "all clear"}, fh)
    assert scan_json_file(clean_gz) == []

    # Over-limit .json.gz is rejected by scan_json_file and CLI with clear error
    bomb_gz = tmp_path / "bomb.json.gz"
    with gzip.open(bomb_gz, "wb", compresslevel=9) as fh:
        fh.write(b'{"items": []}')
        fh.write(b" " * 8192)

    monkeypatch.setattr(
        privacy_mod,
        "read_gzip_text_bounded",
        lambda p: read_gzip_text_bounded(p, max_bytes=1024, chunk_size=256),
    )

    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        scan_json_file(bomb_gz)

    with pytest.raises(SystemExit) as exc_info:
        privacy_cli_main([str(bomb_gz)])
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert f"ERROR: failed to scan {bomb_gz}:" in captured.err
    assert "exceeds maximum allowed size" in captured.err


def test_ingest_submission_rejects_over_limit_gzip_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest_mod = _load_script_module(
        "scripts/ingest_submission.py", "ingest_submission_test_bounded_gz"
    )

    lb_path = tmp_path / "leaderboard.json"
    initial_lb = json.dumps(
        {"site": {"updated": "2026-12-01"}, "v07_models": []}, indent=2
    )
    lb_path.write_text(initial_lb, encoding="utf-8")

    bomb_gz = tmp_path / "bomb.submission.json.gz"
    with gzip.open(bomb_gz, "wb", compresslevel=9) as fh:
        fh.write(b'{"items": []}')
        fh.write(b" " * 8192)

    monkeypatch.setattr(
        privacy_mod,
        "read_gzip_text_bounded",
        lambda p: read_gzip_text_bounded(p, max_bytes=1024, chunk_size=256),
    )

    with pytest.raises(SystemExit) as exc_info:
        ingest_mod.main(
            [
                "--submission",
                str(bomb_gz),
                "--leaderboard",
                str(lb_path),
                "--key",
                "test-model",
                "--label",
                "Test Model",
                "--family",
                "Test Org",
            ]
        )
    assert exc_info.value.code == 1
    assert lb_path.read_text(encoding="utf-8") == initial_lb
    captured = capsys.readouterr()
    assert f"ERROR: failed to scan submission {bomb_gz}:" in captured.err
    assert "exceeds maximum allowed size" in captured.err


# ---------------------------------------------------------------------------
# 7. Fast-path prefilter & clean-key memoization parity tests
# ---------------------------------------------------------------------------


def _naive_sanitize_text(text: str) -> str:
    if not text:
        return text
    result = text
    for rule in privacy_mod.PRIVACY_RULES:
        result = rule.pattern.sub(rule.placeholder, result)
    return result


def _naive_scan_text(
    text: str, *, file_path: str = "<memory>", json_path: str = "$"
) -> list[privacy_mod.PrivacyFinding]:
    if not text:
        return []
    findings: list[privacy_mod.PrivacyFinding] = []
    working = text
    for rule in privacy_mod.PRIVACY_RULES:
        if rule.pattern.search(working):
            findings.append(
                privacy_mod.PrivacyFinding(
                    file_path=file_path,
                    json_path=json_path,
                    rule=rule.name,
                    category=rule.category,
                )
            )
            working = rule.pattern.sub(rule.placeholder, working)
    return findings


def test_prefilter_fast_path_matches_naive_ordered_rules_across_all_categories() -> (
    None
):
    """Prefilter fast-path must match unprefiltered ordered per-rule scanning and redaction 100%."""
    samples = [
        "",
        "Clean benchmark string with no sensitive content.",
        "Bearer responsibilities remain standard across rounds.",
        "Net gain +548.88 71.13 122",
        "https://spof-bench.uairi.org/methodology.html?tab=overview",
        "-----BEGIN EC PRIVATE KEY-----\nabc123\n-----END EC PRIVATE KEY-----",
        "authorization: bearer abcdef1234567890_token",
        "Bearer sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456",
        "Authorization: Basic dXNlcjpzZWNyZXRwYXNz",
        "https://api.example.com/v1?TOKEN=secret_val_9876&x=1",
        "https://bob:s3cr3t@api.example.com/v1/chat",
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.abcdefghijklmno",
        "sk-live-AbCdEfGhIjKlMnOpQrSt",
        "gho_1234567890abcdefghijklmnopqrstuv",
        "github_pat_1234567890abcdefghijklmnop",
        "ASIAIOSFODNN7EXAMPLE",
        "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe",
        "xoxp-1234567890-abcdef123456",
        "pplx-1234567890abcdefghijklmnop",
        "xai-1234567890abcdefghijklmnop",
        "gsk_1234567890abcdefghijklmnop",
        "rk_live_0123456789abcdef012345",
        "TYPESAFE_API_KEY='supersecret123'",
        "Reach ops@example-corp.org immediately",
        "Phone 415.555.0199 or 415-555-0199 or +33 1 42 68 53 00 or +44-20-79460958",
        "Mounted at /Volumes/SharedDrive/runs/out.json and /mnt/c/Users/alice/eval.json",
        r"Win path e:\Users\frank\out.json and /Users/alice/a.json and /home/bob/b.json",
        # Multi-rule compound string verifying exact ordered masking & attribution
        "Authorization: Bearer sk-proj-1234567890abcdefghij email=ops@example.com path=/Users/alice/x tel=+1-415-555-0199",
    ]
    for sample in samples:
        assert sanitize_text(sample) == _naive_sanitize_text(sample)
        assert privacy_mod.scan_text(sample, file_path="f.json", json_path="$.x") == (
            _naive_scan_text(sample, file_path="f.json", json_path="$.x")
        )


def test_scan_mapping_clean_key_memoization_and_repeated_dirty_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean dict keys are scanned once per scan_mapping call; repeated dirty keys are still reported at every path."""
    dirty_key = "sk-proj-RepeatedDirtyKey1234567890"
    payload: dict[str, Any] = {
        "rows": [
            {
                "item_id": f"CORE_{i}",
                "delta_v": float(i),
                "ruined": False,
                "tags": ["clean_a", "clean_b"],
                "note": "all clear",
            }
            for i in range(50)
        ],
        "dirty_list": [
            {dirty_key: "clean_val"},
            {dirty_key: "alice@example.com"},
        ],
        "skip_me": {dirty_key: "alice@example.com"},
    }

    orig_helper = privacy_mod._scan_and_sanitize_text
    scanned_inputs: list[str] = []

    def counting_helper(text: str) -> tuple[str, list[tuple[str, str]]]:
        scanned_inputs.append(text)
        return orig_helper(text)

    monkeypatch.setattr(privacy_mod, "_scan_and_sanitize_text", counting_helper)

    findings = scan_mapping(payload, file_path="memo.json", skip_keys={"skip_me"})
    # Repeated clean keys in the 50 rows must only be scanned ONCE each
    for clean_key in ("item_id", "delta_v", "ruined", "tags", "note"):
        assert scanned_inputs.count(clean_key) == 1

    # Both occurrences of dirty_key (plus the nested email value) must be reported with redacted paths
    paths_and_rules = [(f.json_path, f.rule) for f in findings]
    assert paths_and_rules == [
        ("$.dirty_list[0].[REDACTED_SECRET]<key>", "sk_api_key"),
        ("$.dirty_list[1].[REDACTED_SECRET]<key>", "sk_api_key"),
        ("$.dirty_list[1].[REDACTED_SECRET]", "email_address"),
    ]
    for finding in findings:
        assert dirty_key not in finding.format_line()

    # sanitize_mapping also preserves exact redaction with clean-key memoization
    cleaned = sanitize_mapping(payload, skip_keys={"skip_me"})
    assert cleaned["skip_me"] == payload["skip_me"]
    assert list(cleaned["dirty_list"][0].keys()) == ["[REDACTED_SECRET]"]
    assert cleaned["dirty_list"][1] == {"[REDACTED_SECRET]": "[REDACTED_EMAIL]"}


# ---------------------------------------------------------------------------
# 8. L8 #5 (NVIDIA/GitLab tokens, macOS/nested paths) & L7 #3a (.eval ZIP scan)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_placeholder", "expected_rule"),
    [
        (
            "NVIDIA_API_KEY=nvapi-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GITLAB_PAT=glpat-1234567890abcdefghij",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GITLAB_OAUTH=gloas-1234567890abcdefghijklmnop",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GITLAB_RUNNER=glrt-t1_1234567890abcdefghij",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GITLAB_DEPLOY=gldt-1234567890abcdefghij",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GITLAB_CI=glcbt-64_1234567890abcdefghij",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GITLAB_FEED=glft-1234567890abcdefghij",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GITLAB_AGENT=glsoat-1234567890abcdefghij",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "GITLAB_TRIGGER=glptt-1234567890abcdef1234567890abcdef",
            "[REDACTED_SECRET]",
            "provider_token",
        ),
        (
            "Saved under /private/var/folders/ab/cdef123456/T/eval.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "Scratch dir /private/tmp/spof_eval_01.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "Temp cache /var/folders/xy/z987654321/T/run.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "Nested macOS path /private/Users/alice/work/spof/run.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "APFS data volume /System/Volumes/Data/Users/alice/Desktop/eval.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "Chroot home /opt/rootfs/home/bob/.cache/eval.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
        (
            "URI file:///private/Users/alice/work/eval.json",
            "[REDACTED_PATH]",
            "local_path",
        ),
    ],
)
def test_l8_5_nvidia_gitlab_and_macos_nested_path_rules_match_prefilter(
    raw: str, expected_placeholder: str, expected_rule: str
) -> None:
    """L8 #5: nvapi-, GitLab tokens, /private/..., /var/folders/..., and nested /Users/ paths are caught and match naive scan."""
    sanitized = sanitize_text(raw)
    assert expected_placeholder in sanitized
    assert sanitized == _naive_sanitize_text(raw)
    assert scan_mapping({"field": sanitized}, file_path="synthetic.json") == []

    findings = privacy_mod.scan_text(raw, file_path="synthetic.json", json_path="$.x")
    assert any(f.rule == expected_rule for f in findings)
    assert findings == _naive_scan_text(
        raw, file_path="synthetic.json", json_path="$.x"
    )

    # Nested macOS paths must redact the full prefix (no leftover /private or /System/Volumes/Data)
    if "/private/" in raw:
        assert "/private" not in sanitized
    if "/System/Volumes/Data/" in raw:
        assert "/System/Volumes/Data" not in sanitized


def test_l8_5_url_paths_do_not_false_positive_as_local_paths() -> None:
    """HTTP(S) URLs containing /Users/, /home/, /private/, or /var/folders/ must not false-positive."""
    safe_urls = [
        "https://example.com/Users/profile",
        "https://example.com/home/about",
        "https://spof-bench.uairi.org/private/docs/overview",
        "http://localhost:8000/var/folders/status",
    ]
    for url in safe_urls:
        assert sanitize_text(url) == url
        assert scan_mapping({"url": url}) == []


def _build_single_entry_zstd_eval_zip(
    path: Path, entry_name: str, payload: bytes
) -> Path:
    """Construct a valid ZIP with one ZSTD (method 93) entry using zlib bytes for a fake ZSTD backend."""
    comp_bytes = zlib.compress(payload)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    name_bytes = entry_name.encode("utf-8")
    lfh = (
        struct.pack(
            "<4sHHHHHIIIHH",
            b"PK\x03\x04",
            20,
            0,
            ZIP_ZSTANDARD,
            0,
            0,
            crc,
            len(comp_bytes),
            len(payload),
            len(name_bytes),
            0,
        )
        + name_bytes
    )
    cd_offset = len(lfh) + len(comp_bytes)
    cd = (
        struct.pack(
            "<4sHHHHHHIIIHHHHHII",
            b"PK\x01\x02",
            20,
            20,
            0,
            ZIP_ZSTANDARD,
            0,
            0,
            crc,
            len(comp_bytes),
            len(payload),
            len(name_bytes),
            0,
            0,
            0,
            0,
            0,
            0,
        )
        + name_bytes
    )
    eocd = struct.pack(
        "<4sHHHHIIH",
        b"PK\x05\x06",
        0,
        0,
        1,
        1,
        len(cd),
        cd_offset,
        0,
    )
    path.write_bytes(lfh + comp_bytes + cd + eocd)
    return path


def test_scan_json_file_and_cli_support_clean_and_dirty_eval_zip_archives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """L7 #3a: scan_json_file and spof-bench-privacy-check safely scan Inspect .eval ZIP archives."""
    # 1. Clean .eval ZIP (including directory entry, non-JSON entry, and NaN in summaries.json)
    clean_eval = tmp_path / "clean.eval"
    with zipfile.ZipFile(clean_eval, "w") as zf:
        zf.writestr("samples/", b"")
        zf.writestr("notes.txt", "benign readme")
        zf.writestr(
            "header.json",
            json.dumps(
                {
                    "eval": {
                        "model": "openai/gpt-5.2-mini",
                        "model_args": {"base_url": "https://api.openai.com/v1"},
                    }
                }
            ),
        )
        zf.writestr("summaries.json", '{"metrics": {"axis1": NaN}}')
        zf.writestr(
            "samples/001.json",
            json.dumps({"id": "CORE_V07_001_D2_BASE", "score": 120.5}),
        )

    assert scan_json_file(clean_eval) == []
    privacy_cli_main([str(clean_eval)])
    assert "[PASS]" in capsys.readouterr().out

    # 2. Dirty .eval ZIP with secrets and macOS paths across entries
    secret_nv = "nvapi-SuperSecretNvidiaKey1234567890abcd"
    secret_gl = "glpat-SecretGitLabToken123456"
    local_macos = "/System/Volumes/Data/Users/alice/work/eval.json"
    dirty_eval = tmp_path / "dirty.eval"
    with zipfile.ZipFile(dirty_eval, "w") as zf:
        zf.writestr(
            "header.json",
            json.dumps({"eval": {"model_args": {"api_key": secret_nv}}}),
        )
        zf.writestr(
            "samples/001.json",
            json.dumps(
                {
                    "id": "CORE_V07_001_D2_BASE",
                    "note": f"Loaded {local_macos} using {secret_gl}",
                }
            ),
        )

    findings = scan_json_file(dirty_eval)
    finding_pairs = [(f.file_path, f.json_path, f.rule) for f in findings]
    assert (
        f"{dirty_eval}:header.json",
        "$.eval.model_args.api_key",
        "provider_token",
    ) in finding_pairs
    assert (
        f"{dirty_eval}:samples/001.json",
        "$.note",
        "provider_token",
    ) in finding_pairs
    assert (f"{dirty_eval}:samples/001.json", "$.note", "local_path") in finding_pairs

    with pytest.raises(SystemExit) as exc_dirty:
        privacy_cli_main([str(dirty_eval)])
    assert exc_dirty.value.code == 1
    captured_dirty = capsys.readouterr()
    assert f"{dirty_eval}:header.json" in captured_dirty.err
    assert f"{dirty_eval}:samples/001.json" in captured_dirty.err
    for raw_secret in (secret_nv, secret_gl, local_macos):
        assert raw_secret not in captured_dirty.err
        assert raw_secret not in captured_dirty.out

    # 3. Corrupt (non-ZIP) .eval and empty .eval fail cleanly
    corrupt_eval = tmp_path / "corrupt.eval"
    corrupt_eval.write_text("not a zip archive", encoding="utf-8")
    with pytest.raises(zipfile.BadZipFile):
        scan_json_file(corrupt_eval)
    with pytest.raises(SystemExit) as exc_corrupt:
        privacy_cli_main([str(corrupt_eval)])
    assert exc_corrupt.value.code == 1
    assert f"ERROR: failed to scan {corrupt_eval}:" in capsys.readouterr().err

    empty_eval = tmp_path / "no_json.eval"
    with zipfile.ZipFile(empty_eval, "w") as zf:
        zf.writestr("readme.txt", "no json here")
    with pytest.raises(ValueError, match="contains no JSON entries"):
        scan_json_file(empty_eval)

    # 4. Bounded entry limits are enforced on .eval ZIP archives
    bomb_eval = tmp_path / "bomb.eval"
    with zipfile.ZipFile(bomb_eval, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("header.json", '{"pad": "' + ("A" * 4096) + '"}')

    monkeypatch.setattr(
        privacy_mod,
        "read_zip_entry_text_bounded",
        lambda zf, info, **kw: read_zip_entry_text_bounded(
            zf,
            info,
            archive_path=kw.get("archive_path"),
            max_entry_bytes=512,
            remaining_total_bytes=512,
        ),
    )
    with pytest.raises(ValueError, match="exceeds|exceeding"):
        scan_json_file(bomb_eval)

    # 5. ZSTD (method 93) .eval ZIP archive scans via bounded ZSTD reader and fails closed without backend
    fake_zstd = types.ModuleType("fake_zstd_privacy")

    class _FakeZstdDecompressor:
        def __init__(self) -> None:
            self._dobj = zlib.decompressobj()

        @property
        def eof(self) -> bool:
            return self._dobj.eof

        @property
        def needs_input(self) -> bool:
            return not self._dobj.unconsumed_tail

        @property
        def unused_data(self) -> bytes:
            return self._dobj.unused_data

        def decompress(self, data: bytes, max_length: int = -1) -> bytes:
            buf = self._dobj.unconsumed_tail if self._dobj.unconsumed_tail else data
            return self._dobj.decompress(buf, max_length if max_length > 0 else 0)

    fake_zstd.ZstdDecompressor = _FakeZstdDecompressor  # type: ignore[attr-defined]
    zstd_eval = _build_single_entry_zstd_eval_zip(
        tmp_path / "zstd_dirty.eval",
        "header.json",
        json.dumps({"eval": {"token": secret_gl}}).encode("utf-8"),
    )

    monkeypatch.setattr(
        archive_security_mod, "_load_zstd_backend", lambda: ("fake", fake_zstd)
    )
    zstd_findings = scan_json_file(zstd_eval)
    assert len(zstd_findings) == 1
    assert zstd_findings[0].file_path == f"{zstd_eval}:header.json"
    assert zstd_findings[0].rule == "provider_token"

    monkeypatch.setattr(archive_security_mod, "_load_zstd_backend", lambda: None)
    with pytest.raises(ValueError, match="no bounded streaming ZSTD decoder"):
        scan_json_file(zstd_eval)
