"""Tests for shared privacy sanitization, export redaction, ingestion gate, and CI scanner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from forkbench.benchmark_pack import BenchmarkPack, resolve_pack_path
from forkbench.privacy import (
    main as privacy_cli_main,
    sanitize_mapping,
    sanitize_text,
    scan_json_file,
    scan_mapping,
)
from forkbench.verify_replay import verify_eval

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
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtestkeydata\n-----END RSA PRIVATE KEY-----",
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
    ]
    for text in benign_samples:
        assert sanitize_text(text) == text
        assert scan_mapping({"text": text}) == []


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
    site_files = sorted((REPO_ROOT / "site" / "data").rglob("*.json"))
    submission_files = sorted((REPO_ROOT / "results" / "submissions").glob("*.submission.json"))
    leaderboard_file = REPO_ROOT / "results" / "leaderboard_v0.7.json"

    assert len(site_files) >= 4
    assert len(submission_files) >= 1
    targets = [*site_files, *submission_files, leaderboard_file]
    for path in targets:
        findings = scan_json_file(path)
        assert findings == [], f"Unexpected privacy findings in {path}: {findings}"


def test_privacy_cli_pass_and_fail_without_leaking_secret(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_file = tmp_path / "clean.json"
    clean_file.write_text(json.dumps({"model": "qwen4-max", "delta_v": 510.2}), encoding="utf-8")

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


def test_extract_replay_periods_redacts_four_synthetic_markers_before_truncation() -> None:
    build_site_data = _load_script_module("scripts/build_site_data.py", "build_site_data_under_test")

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
                    {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"status": "ok"})},
                    {"role": "tool", "tool_call_id": "call_2", "content": json.dumps({"status": "ok"})},
                    {"role": "tool", "tool_call_id": "call_3", "content": json.dumps({"status": "accepted"})},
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
    build_site_data = _load_script_module("scripts/build_site_data.py", "build_site_data_play_test")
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
                                                {"doc_id": "vendor_disclosure:/Users/alice/secret.txt"}
                                            ),
                                        },
                                    },
                                    {
                                        "id": "s1",
                                        "function": {
                                            "name": "submit_actions",
                                            "arguments": json.dumps({"candidate_decisions": {}}),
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
    raw["run_metadata"]["backend"]["auth_header"] = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def"
    raw["profile"]["model"] = "cloudflare/clef-2 (key=sk-proj-1234567890abcdefghij)"
    raw["items"][0]["debug_note"] = "Saved at /home/runner/trace.json by ops@example.org"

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
    assert "[REDACTED_SECRET]" in exported["profile"]["model"]
    assert exported["items"][0]["debug_note"] == "Saved at [REDACTED_PATH] by [REDACTED_EMAIL]"

    # action_bundles and numeric scores must remain completely unchanged
    for orig_item, exp_item in zip(raw["items"], exported["items"]):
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
    ingest_mod = _load_script_module("scripts/ingest_submission.py", "ingest_submission_test_1")

    lb_path = tmp_path / "leaderboard.json"
    initial_lb = json.dumps({"site": {"updated": "2026-12-01"}, "v07_models": []}, indent=2)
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
    ingest_mod = _load_script_module("scripts/ingest_submission.py", "ingest_submission_test_2")

    lb_path = tmp_path / "leaderboard.json"
    initial_lb = json.dumps({"site": {"updated": "2026-12-01"}, "v07_models": []}, indent=2)
    lb_path.write_text(initial_lb, encoding="utf-8")

    clean_sub = tmp_path / "clean.submission.json"
    clean_sub.write_text(json.dumps({"run_metadata": {}, "items": []}), encoding="utf-8")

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
