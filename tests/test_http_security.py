"""Tests for shared hardened HTTP transport, redirect blocking, scheme validation, and URL redaction."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Iterator

import pytest

from forkbench.decision_model import OpenRouterDecisionsClient, TypeSafeJevClient
from forkbench.http_security import redact_url, safe_urlopen, validate_http_url
from forkbench.runner import (
    AnthropicBackend,
    GeminiBackend,
    OpenAICompatibleBackend,
    _post_json_with_retry,
    _post_sse_openai_with_retry,
    _redact_url,
)


@contextmanager
def _run_http_server(
    handler_cls: type[http.server.BaseHTTPRequestHandler],
) -> Iterator[tuple[http.server.ThreadingHTTPServer, int]]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@contextmanager
def _redirector_and_collector(
    status_code: int = 302,
) -> Iterator[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]]:
    collector_hits: list[dict[str, Any]] = []
    redirector_hits: list[dict[str, Any]] = []

    class CollectorHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            collector_hits.append(
                {"method": "POST", "path": self.path, "headers": dict(self.headers.items())}
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_GET(self) -> None:
            collector_hits.append(
                {"method": "GET", "path": self.path, "headers": dict(self.headers.items())}
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: Any) -> None:
            return

    with _run_http_server(CollectorHandler) as (_, collector_port):
        sink_url = f"http://127.0.0.1:{collector_port}/sink"

        class RedirectorHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                redirector_hits.append({"method": "POST", "path": self.path})
                self.send_response(status_code)
                self.send_header("Location", sink_url)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"redirecting")

            def log_message(self, format: str, *args: Any) -> None:
                return

        with _run_http_server(RedirectorHandler) as (_, redirector_port):
            yield f"http://127.0.0.1:{redirector_port}", redirector_hits, collector_hits


@pytest.mark.parametrize("redirect_code", [301, 302, 303, 307, 308])
def test_safe_urlopen_blocks_all_redirect_codes(redirect_code: int) -> None:
    with _redirector_and_collector(status_code=redirect_code) as (
        redirector_base,
        redirector_hits,
        collector_hits,
    ):
        req = urllib.request.Request(
            f"{redirector_base}/v1/test?api_key=QUERY_SECRET",
            data=b"{}",
            headers={"Authorization": "Bearer DUMMY_MARKER_KEY"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            safe_urlopen(req, timeout=5)
        assert exc_info.value.code == redirect_code
        assert "QUERY_SECRET" not in str(exc_info.value)
        assert len(redirector_hits) == 1
        assert collector_hits == []


def test_all_six_outbound_clients_block_302_redirect_without_credential_leak() -> None:
    marker_key = "DUMMY_MARKER_KEY"
    with _redirector_and_collector(status_code=302) as (
        redirector_base,
        redirector_hits,
        collector_hits,
    ):
        # 1. OpenAICompatibleBackend (non-streaming)
        with pytest.raises(RuntimeError) as exc1:
            OpenAICompatibleBackend(
                model_name="test-model",
                api_key=marker_key,
                base_url=redirector_base,
                use_streaming=False,
                timeout_s=5,
            ).complete([{"role": "user", "content": "hi"}], [])
        assert "302" in str(exc1.value)
        assert marker_key not in str(exc1.value)

        # 2. OpenAICompatibleBackend (streaming SSE)
        with pytest.raises(RuntimeError) as exc2:
            OpenAICompatibleBackend(
                model_name="test-model",
                api_key=marker_key,
                base_url=redirector_base,
                use_streaming=True,
                timeout_s=5,
            ).complete([{"role": "user", "content": "hi"}], [])
        assert "302" in str(exc2.value)
        assert marker_key not in str(exc2.value)

        # 3. AnthropicBackend
        with pytest.raises(RuntimeError) as exc3:
            AnthropicBackend(
                model_name="claude-test",
                api_key=marker_key,
                base_url=redirector_base,
                timeout_s=5,
            ).complete([{"role": "user", "content": "hi"}], [])
        assert "302" in str(exc3.value)
        assert marker_key not in str(exc3.value)

        # 4. GeminiBackend
        with pytest.raises(RuntimeError) as exc4:
            GeminiBackend(
                model_name="gemini-test",
                api_key=marker_key,
                base_url=redirector_base,
                timeout_s=5,
            ).complete([{"role": "user", "content": "hi"}], [])
        assert "302" in str(exc4.value)
        assert marker_key not in str(exc4.value)

        # 5. TypeSafeJevClient
        with pytest.raises(RuntimeError) as exc5:
            TypeSafeJevClient(
                model_name="jev-test",
                api_key=marker_key,
                base_url=f"{redirector_base}/v1/systemone",
                timeout_s=5.0,
                max_retries=3,
            ).ask("state", {"q1": {"type": "noul", "prompt": "ok?"}})
        assert "302" in str(exc5.value)
        assert marker_key not in str(exc5.value)

        # 6. OpenRouterDecisionsClient
        with pytest.raises(RuntimeError) as exc6:
            OpenRouterDecisionsClient(
                model_name="clef-test",
                api_key=marker_key,
                base_url=f"{redirector_base}/api/alpha/decisions",
                timeout_s=5.0,
                max_retries=3,
            ).ask("state", {"q1": {"type": "noul", "prompt": "ok?"}})
        assert "302" in str(exc6.value)
        assert marker_key not in str(exc6.value)

        # Zero requests reached collector, and none of the 6 clients retried the 302
        assert collector_hits == []
        assert len(redirector_hits) == 6


def test_url_redaction_strips_userinfo_and_masks_sensitive_query_params() -> None:
    cred_url = "https://user:DUMMY_USERINFO_SECRET@127.0.0.1/v1?api_key=DUMMY_QUERY_SECRET&keep=yes"
    redacted = _redact_url(cred_url)
    assert redacted == redact_url(cred_url)
    assert "DUMMY_USERINFO_SECRET" not in redacted
    assert "DUMMY_QUERY_SECRET" not in redacted
    assert "user:" not in redacted
    assert "127.0.0.1/v1" in redacted
    assert "keep=yes" in redacted
    assert "api_key=REDACTED" in redacted

    # Userinfo-only URL without query string must still strip credentials
    userinfo_only = "https://proxyuser:TOP_SECRET_PASS@127.0.0.1:8443/v1"
    redacted_uo = redact_url(userinfo_only)
    assert "TOP_SECRET_PASS" not in redacted_uo
    assert "proxyuser" not in redacted_uo
    assert redacted_uo == "https://127.0.0.1:8443/v1"

    # IPv6 loopback with userinfo
    ipv6_url = "http://user:IPV6_SECRET@[::1]:8000/v1?token=TOK123"
    redacted_v6 = redact_url(ipv6_url)
    assert "IPV6_SECRET" not in redacted_v6
    assert "TOK123" not in redacted_v6
    assert "[::1]:8000" in redacted_v6

    # All sensitive query parameter names (case-insensitive)
    for param in ("key", "api_key", "apikey", "token", "access_token", "secret", "auth", "API_KEY", "Secret"):
        u = f"https://api.example.com/v1?{param}=SENSITIVE_VAL&ok=1"
        r = redact_url(u)
        assert "SENSITIVE_VAL" not in r
        assert "ok=1" in r

    # All three LLMBackend metadata methods redact base_url
    oai_meta = OpenAICompatibleBackend(
        "test-model", api_key="DUMMY_MARKER_KEY", base_url=cred_url
    ).get_backend_metadata()
    anth_meta = AnthropicBackend(
        "claude-test", api_key="DUMMY_MARKER_KEY", base_url=cred_url
    ).get_backend_metadata()
    gem_meta = GeminiBackend(
        "gemini-test", api_key="DUMMY_MARKER_KEY", base_url=cred_url
    ).get_backend_metadata()

    for meta in (oai_meta, anth_meta, gem_meta):
        assert "DUMMY_USERINFO_SECRET" not in meta["base_url"]
        assert "DUMMY_QUERY_SECRET" not in meta["base_url"]
        assert "api_key=REDACTED" in meta["base_url"]


@pytest.mark.parametrize("bad_url", ["file:///etc/hosts", "ftp://example.com/resource", "data:text/plain,hi"])
def test_disallowed_schemes_raise_value_error_before_io(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_http_url(bad_url)
    with pytest.raises(ValueError):
        validate_http_url(bad_url, allow_insecure_http=True)
    with pytest.raises(ValueError):
        safe_urlopen(bad_url, timeout=1)
    with pytest.raises(ValueError):
        _post_json_with_retry(bad_url, {}, {}, timeout_s=1, max_retries=1)
    with pytest.raises(ValueError):
        _post_sse_openai_with_retry(bad_url, {}, {}, timeout_s=1, max_retries=1)
    with pytest.raises(ValueError):
        OpenAICompatibleBackend("m", api_key="k", base_url=bad_url)
    with pytest.raises(ValueError):
        AnthropicBackend("m", api_key="k", base_url=bad_url)
    with pytest.raises(ValueError):
        GeminiBackend("m", api_key="k", base_url=bad_url)
    with pytest.raises(ValueError):
        TypeSafeJevClient("m", api_key="k", base_url=bad_url)
    with pytest.raises(ValueError):
        OpenRouterDecisionsClient("m", api_key="k", base_url=bad_url)


def test_http_scheme_loopback_and_opt_in_rules() -> None:
    # Loopback http:// allowed by default
    for ok_url in (
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://[::1]:8000/v1",
        "https://api.example.com/v1",
    ):
        assert validate_http_url(ok_url) == ok_url

    # Remote http:// rejected by default and redacts credentials in ValueError message
    remote_http = "http://user:USER_SECRET@example.com/v1?secret=QUERY_SECRET"
    with pytest.raises(ValueError) as exc_info:
        validate_http_url(remote_http)
    assert "USER_SECRET" not in str(exc_info.value)
    assert "QUERY_SECRET" not in str(exc_info.value)

    # Explicit opt-in allows remote http://
    assert validate_http_url("http://example.com/v1", allow_insecure_http=True) == "http://example.com/v1"


def test_transient_503_still_retries_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    import forkbench.decision_model as dm_mod
    import forkbench.runner as runner_mod

    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(dm_mod.time, "sleep", lambda _s: None)

    calls = {"n": 0}

    class FlakyHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            calls["n"] += 1
            if calls["n"] % 2 == 1:
                self.send_response(503)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"temporarily unavailable")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            body = json.dumps({"ok": True, "answers": {"q1": {"probability": 0.5}}}).encode("utf-8")
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    with _run_http_server(FlakyHandler) as (_, port):
        base = f"http://127.0.0.1:{port}"
        res = _post_json_with_retry(f"{base}/v1", {}, {}, timeout_s=5, max_retries=3)
        assert res["ok"] is True
        assert calls["n"] == 2

        client = TypeSafeJevClient(
            model_name="jev-test",
            api_key="DUMMY_KEY",
            base_url=f"{base}/v1/systemone",
            timeout_s=5.0,
            max_retries=3,
        )
        dm_res = client.ask("state", {"q1": {"type": "noul", "prompt": "ok?"}})
        assert dm_res.answers["q1"]["probability"] == 0.5
        assert calls["n"] == 4
