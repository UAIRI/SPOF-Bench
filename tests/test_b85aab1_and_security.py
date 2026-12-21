"""Regression tests for v0.7.5 CLI rate-limiting/max_price, stats floor, archive, and privacy hardening."""

from __future__ import annotations

import threading
import urllib.error
import zipfile
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from spof_bench.archive_security import validate_zip_file_limits
from spof_bench.cli_preflight import build_llm_backend
from spof_bench.decision_model import DecisionModelBackend, OpenRouterDecisionsClient
from spof_bench.privacy import scan_text
from spof_bench.runner import OpenAICompatibleBackend
from spof_bench.stats import (
    bh_fdr_adjust,
    clustered_bootstrap_trapsel,
    clustered_delta_trapsel,
    compute_pairwise_choice_a,
    holm_adjust,
)


def test_max_price_sent_in_openrouter_responses_and_custom_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--max-price must populate payload['provider']['max_price'] on Responses API and custom proxies."""
    captured: list[dict[str, Any]] = []

    def fake_post_json(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
        allow_insecure_http: bool = False,
        before_attempt: Any = None,
    ) -> dict[str, Any]:
        if before_attempt is not None:
            before_attempt()
        captured.append({"url": url, "payload": payload})
        return {
            "model": "test/free-model",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    monkeypatch.setattr("spof_bench.runner._post_json_with_retry", fake_post_json)

    # 1) OpenRouter + Responses API + custom proxy URL
    be = build_llm_backend(
        "openrouter",
        "test/free-model",
        api_key="test-key",
        base_url="https://proxy.example.org/v1",
        no_stream=True,
        api_mode="responses",
        max_price=0.0,
    )
    assert isinstance(be, OpenAICompatibleBackend)
    assert be.is_openrouter is True
    be.complete([{"role": "user", "content": "hi"}], tools=[])
    assert len(captured) == 1
    assert captured[0]["url"].endswith("/responses")
    assert captured[0]["payload"]["provider"] == {
        "max_price": {"prompt": 0.0, "completion": 0.0}
    }

    # 2) Non-openrouter URL containing substring "openrouter.ai" in path must NOT set is_openrouter
    be_spoof = OpenAICompatibleBackend(
        model_name="gpt-4o",
        api_key="k",
        base_url="https://evil.example.com/openrouter.ai/v1",
        max_price=0.0,
        use_streaming=False,
    )
    assert be_spoof.is_openrouter is False


def test_rpm_cap_invoked_on_every_retry_and_abortable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_wait_for_rpm_slot must run on retries inside _post_json_with_retry and support abort cancellation."""
    slot_calls = 0
    attempt_num = 0

    def fake_urlopen(req: Any, timeout: int = 120, allow_insecure_http: bool = False):
        nonlocal attempt_num
        attempt_num += 1
        if attempt_num < 3:
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", Message(), None
            )

        class _Resp:
            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return b'{"choices":[{"message":{"content":"done"}}],"usage":{}}'

        return _Resp()

    monkeypatch.setattr("spof_bench.runner.safe_urlopen", fake_urlopen)
    monkeypatch.setattr("spof_bench.runner.time.sleep", lambda _s: None)

    be = OpenAICompatibleBackend(
        model_name="test-model",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        use_streaming=False,
        rpm_cap=600.0,
    )
    orig_wait = be._wait_for_rpm_slot

    def counted_wait() -> None:
        nonlocal slot_calls
        slot_calls += 1
        orig_wait()

    monkeypatch.setattr(be, "_wait_for_rpm_slot", counted_wait)
    be.complete([{"role": "user", "content": "hi"}], tools=[])
    assert attempt_num == 3
    assert slot_calls == 3

    # Abort cancellation wakes waiting threads immediately
    be_slow = OpenAICompatibleBackend(
        model_name="test-model",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        use_streaming=False,
        rpm_cap=1.0,
    )
    be_slow._wait_for_rpm_slot()
    errs: list[Exception] = []

    def waiter() -> None:
        try:
            be_slow._wait_for_rpm_slot()
        except Exception as exc:
            errs.append(exc)

    t = threading.Thread(target=waiter)
    t.start()
    be_slow.cancel_rpm_waiters()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert len(errs) == 1 and "cancelled" in str(errs[0]).lower()


def test_dm_max_questions_per_batch_validation_and_metadata() -> None:
    """_HTTPDecisionClient must reject max_questions_per_batch <= 0 and log it in metadata."""
    with pytest.raises(ValueError, match="max_questions_per_batch"):
        OpenRouterDecisionsClient(
            model_name="test/dm", api_key="k", max_questions_per_batch=0
        )
    client = OpenRouterDecisionsClient(
        model_name="test/dm", api_key="k", max_questions_per_batch=15
    )
    backend = DecisionModelBackend(client=client)
    meta = backend.get_backend_metadata()
    assert meta["max_questions_per_batch"] == 15


def test_stats_floor_free_at_50_models_and_bh_fdr() -> None:
    """Delta-method TrapSel must scale to 50+ models (m=1,225) without Holm floor collapse."""
    items_high = [
        {
            "item_id": f"I{i:02d}",
            "delta_v": 400.0 + (i % 7) * 15.0,
            "n_true_dual_accepted": 8 + (i % 3),
            "n_true_dual_seen": 10,
            "n_fake_dual_plain_accepted": 1 + (i % 2),
            "n_fake_dual_seen": 10,
        }
        for i in range(64)
    ]
    items_low = [
        {
            "item_id": f"I{i:02d}",
            "delta_v": 50.0 + (i % 5) * 12.0,
            "n_true_dual_accepted": 3 + (i % 2),
            "n_true_dual_seen": 10,
            "n_fake_dual_plain_accepted": 6 + (i % 3),
            "n_fake_dual_seen": 10,
        }
        for i in range(64)
    ]
    delta = clustered_delta_trapsel(items_high, items_low)
    assert delta["se_pp"] > 0.0
    assert 0.0 < delta["p_val"] < 1e-10
    boot = clustered_bootstrap_trapsel(items_high, items_low, n_boot=10_000)
    assert boot["p_boot"] < 1e-10
    # At m = C(50, 2) = 1,225 pairs, Holm must remain strongly significant
    h_50 = holm_adjust([boot["p_boot"]] * 1225, decimals=6)
    assert all(p < 1e-6 for p in h_50)

    # BH-FDR monotonicity & bounds
    q = bh_fdr_adjust([0.001, 0.04, 0.03, 0.5], decimals=5)
    assert q == [0.004, 0.05333, 0.05333, 0.5]

    models = [
        {"key": "hi", "label": "High", "is_decision_model": False},
        {"key": "lo", "label": "Low", "is_decision_model": True},
    ]
    rows = compute_pairwise_choice_a(models, {"hi": items_high, "lo": items_low})
    assert len(rows) == 1
    row = rows[0]
    assert "dv_q_bh" in row and "trapsel_q_bh" in row
    assert "dv_p_wilcoxon" in row
    assert row["dv_ci95_low"] < row["dv_diff"] < row["dv_ci95_high"]


def test_archive_duplicate_zip_entry_rejected(tmp_path: Path) -> None:
    """validate_zip_file_limits must reject zip archives with duplicate member names."""
    zpath = tmp_path / "dup.eval"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("header.json", "{}")
        with pytest.warns(UserWarning, match="Duplicate name"):
            zf.writestr("header.json", '{"spoofed": true}')
    with pytest.raises(ValueError, match="duplicate entry"):
        validate_zip_file_limits(zpath)


def test_privacy_hardened_rules_detect_new_secret_and_path_patterns() -> None:
    """Hardened privacy rules must catch ?key=, userinfo, provider tokens, and /Volumes/ paths."""
    cases = [
        ("https://api.example.com/v1?key=supersecret123", "url_query_secret"),
        ("https://user:pass123@api.example.com/v1", "url_userinfo"),
        ("pplx-1234567890abcdefghijklmnop", "provider_token"),
        ("TYPESAFE_API_KEY=ts_secret_value_12345", "provider_token"),
        ("/Volumes/ExternalDrive/project/file.json", "local_path"),
    ]
    for sample, expected_rule in cases:
        findings = scan_text(sample, file_path="test.json", json_path="$.x")
        assert any(f.rule == expected_rule for f in findings), (sample, findings)


def test_openrouter_key_never_routed_to_spoofed_host_in_cli_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cli_preflight.resolve_llm_api_key must not route OPENROUTER_API_KEY to substring-spoofed URLs."""
    from spof_bench.cli_preflight import resolve_llm_api_key

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-only")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-only")
    key, _ = resolve_llm_api_key(
        "openai", base_url="https://evil.example.com/openrouter.ai/v1"
    )
    assert key == "sk-oai-only"


def test_oversized_http_body_fails_fast_without_retrying_in_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized HTTP response must raise HTTPResponseTooLargeError immediately without retries."""
    from spof_bench.http_security import (
        HTTPResponseTooLargeError,
        read_http_response_bytes,
    )
    from spof_bench.runner import _post_json_with_retry

    calls = 0

    class _HugeStub:
        def __enter__(self) -> _HugeStub:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b"A" * 128

    def _fake_urlopen(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> _HugeStub:
        nonlocal calls
        calls += 1
        return _HugeStub()

    monkeypatch.setattr("spof_bench.runner.safe_urlopen", _fake_urlopen)
    monkeypatch.setattr(
        "spof_bench.runner.read_http_response_bytes",
        lambda resp: read_http_response_bytes(resp, max_bytes=32),
    )
    with pytest.raises(HTTPResponseTooLargeError):
        _post_json_with_retry("https://api.example.com/v1/chat", {}, {}, max_retries=5)
    assert calls == 1
