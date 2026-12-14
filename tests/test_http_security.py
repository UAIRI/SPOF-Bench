"""Tests for shared hardened HTTP transport, URL validation, and URL redaction."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from forkbench.decision_model import OpenRouterDecisionsClient, TypeSafeJevClient
from forkbench.http_security import is_local_host, redact_url, safe_urlopen, validate_url
from forkbench.runner import (
    AnthropicBackend,
    GeminiBackend,
    OpenAICompatibleBackend,
    _post_json_with_retry,
    _post_sse_openai_with_retry,
    _redact_url,
)


def _start_server(
    handler_cls: type[http.server.BaseHTTPRequestHandler],
) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, int]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, port


def test_redact_url_strips_userinfo_and_sensitive_query_params() -> None:
    cred_url = "https://user:DUMMY_USERINFO_SECRET@127.0.0.1/v1?api_key=DUMMY_QUERY_SECRET&keep=ok"
    for fn in (redact_url, _redact_url):
        redacted = fn(cred_url)
        assert "DUMMY_USERINFO_SECRET" not in redacted
        assert "DUMMY_QUERY_SECRET" not in redacted
        assert "user:" not in redacted
        assert "127.0.0.1/v1" in redacted
        assert "api_key=REDACTED" in redacted
        assert "keep=ok" in redacted

    # Username-only userinfo (e.g. token@host) must also be stripped
    token_host_url = "https://sk-secret-token@proxy.example.com:8443/v1"
    redacted_token_host = redact_url(token_host_url)
    assert "sk-secret-token" not in redacted_token_host
    assert redacted_token_host == "https://proxy.example.com:8443/v1"

    # IPv6 literal with userinfo and port preserved
    ipv6_url = "http://admin:s3cr3t@[::1]:8080/v1?Token=TOK_VAL&secret=SEC_VAL&auth=AUTH_VAL&foo=1"
    redacted_ipv6 = redact_url(ipv6_url)
    assert "admin" not in redacted_ipv6
    assert "s3cr3t" not in redacted_ipv6
    assert "TOK_VAL" not in redacted_ipv6
    assert "SEC_VAL" not in redacted_ipv6
    assert "AUTH_VAL" not in redacted_ipv6
    assert "[::1]:8080" in redacted_ipv6
    assert "foo=1" in redacted_ipv6

    # All 7 sensitive query param names (case-insensitive)
    all_params = (
        "https://api.example.com/v1"
        "?key=V1&api_key=V2&APIKEY=V3&token=V4&access_token=V5&Secret=V6&AUTH=V7&safe=yes"
    )
    redacted_all = redact_url(all_params)
    for secret_val in ("V1", "V2", "V3", "V4", "V5", "V6", "V7"):
        assert secret_val not in redacted_all
    assert "safe=yes" in redacted_all
    assert redacted_all.count("REDACTED") == 7

    # Clean URL unchanged
    clean = "https://api.openai.com/v1"
    assert redact_url(clean) == clean


def test_backend_metadata_redacts_base_url_credentials() -> None:
    cred_url = "https://user:DUMMY_USERINFO_SECRET@127.0.0.1/v1?api_key=DUMMY_QUERY_SECRET"

    backends = [
        OpenAICompatibleBackend("test-model", api_key="DUMMY_MARKER_KEY", base_url=cred_url),
        AnthropicBackend("test-model", api_key="DUMMY_MARKER_KEY", base_url=cred_url),
        GeminiBackend("test-model", api_key="DUMMY_MARKER_KEY", base_url=cred_url),
    ]
    for be in backends:
        meta = be.get_backend_metadata()
        assert "DUMMY_USERINFO_SECRET" not in meta["base_url"]
        assert "DUMMY_QUERY_SECRET" not in meta["base_url"]
        assert "user:" not in meta["base_url"]
        assert "127.0.0.1/v1" in meta["base_url"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/hosts",
        "ftp://example.com/resource",
        "data:text/plain;base64,SGVsbG8=",
        "gopher://127.0.0.1:70/",
        "https:///missing-host",
        "",
    ],
)
def test_non_http_and_malformed_schemes_rejected_with_value_error(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_url(bad_url)
    with pytest.raises(ValueError):
        validate_url(bad_url, allow_insecure_http=True)
    with pytest.raises(ValueError):
        safe_urlopen(bad_url)
    with pytest.raises(ValueError):
        _post_json_with_retry(bad_url, {}, {}, max_retries=1)
    with pytest.raises(ValueError):
        _post_sse_openai_with_retry(bad_url, {}, {}, max_retries=1)

    with pytest.raises(ValueError):
        OpenAICompatibleBackend("test-model", api_key="k", base_url=bad_url)
    with pytest.raises(ValueError):
        AnthropicBackend("test-model", api_key="k", base_url=bad_url)
    with pytest.raises(ValueError):
        GeminiBackend("test-model", api_key="k", base_url=bad_url)
    with pytest.raises(ValueError):
        TypeSafeJevClient("test-model", api_key="k", base_url=bad_url)
    with pytest.raises(ValueError):
        OpenRouterDecisionsClient("test-model", api_key="k", base_url=bad_url)


def test_http_scheme_allowed_only_for_local_hosts_or_explicit_opt_in() -> None:
    # Loopback, Docker-host, and mDNS *.local hosts allowed over http:// by default
    for local_http in (
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://[::1]:8000/v1",
        "http://0.0.0.0:8000/v1",
        "http://host.docker.internal:11434/v1",
        "http://HOST.DOCKER.INTERNAL:11434/v1",
        "http://ollama.local:11434/v1",
        "http://vllm.lan.local:8000/v1",
    ):
        assert validate_url(local_http) == local_http
        be = OpenAICompatibleBackend("local-model", base_url=local_http)
        assert be.allow_empty_api_key is True
        assert be.api_key == ""

    assert is_local_host("0.0.0.0")
    assert is_local_host("host.docker.internal")
    assert is_local_host("mybox.local")
    assert not is_local_host(".local")
    assert not is_local_host("example.com")

    # Remote hosts rejected over http:// by default (including deceptive prefixes/suffixes)
    for remote_http in (
        "http://example.com/v1",
        "http://127.0.0.1.evil.com/v1",
        "http://localhost.evil.com/v1",
        "http://0.0.0.0.evil.com/v1",
        "http://host.docker.internal.evil.com/v1",
        "http://ollama.local.evil.com/v1",
    ):
        with pytest.raises(ValueError):
            validate_url(remote_http)
        assert validate_url(remote_http, allow_insecure_http=True) == remote_http

    # Remote https:// allowed by default
    assert validate_url("https://api.openai.com/v1") == "https://api.openai.com/v1"


@pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
def test_safe_urlopen_blocks_all_redirect_status_codes(status_code: int) -> None:
    collector_hits: list[dict[str, str]] = []

    class _Collector(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            collector_hits.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self) -> None:
            self.do_GET()

        def log_message(self, format: str, *args: Any) -> None:
            return

    collector_srv, _, collector_port = _start_server(_Collector)

    class _Redirector(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(status_code)
            self.send_header("Location", f"http://127.0.0.1:{collector_port}/sink?token=LOC_SECRET")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    redirector_srv, _, redirector_port = _start_server(_Redirector)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{redirector_port}/v1",
            data=b"{}",
            headers={"Authorization": "Bearer DUMMY_MARKER_KEY"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            safe_urlopen(req, timeout=5)
        assert exc_info.value.code == status_code
        assert "LOC_SECRET" not in str(exc_info.value)
        assert collector_hits == []
    finally:
        redirector_srv.shutdown()
        redirector_srv.server_close()
        collector_srv.shutdown()
        collector_srv.server_close()


def test_all_six_outbound_clients_block_302_redirect_without_leaking_api_keys() -> None:
    collector_hits: list[dict[str, str]] = []
    redirector_hits: list[str] = []

    class _Collector(http.server.BaseHTTPRequestHandler):
        def _handle(self) -> None:
            collector_hits.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = _handle
        do_POST = _handle

        def log_message(self, format: str, *args: Any) -> None:
            return

    collector_srv, _, collector_port = _start_server(_Collector)

    class _Redirector(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            redirector_hits.append(self.path)
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{collector_port}/sink")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    redirector_srv, _, redirector_port = _start_server(_Redirector)
    redirector_base = f"http://127.0.0.1:{redirector_port}"
    marker_key = "DUMMY_MARKER_KEY"
    msgs = [{"role": "user", "content": "hi"}]
    qs = {"q1": {"type": "noul", "prompt": "ok?"}}

    try:
        # 1. OpenAICompatibleBackend (non-streaming)
        with pytest.raises(RuntimeError) as exc1:
            OpenAICompatibleBackend(
                model_name="test-model",
                api_key=marker_key,
                base_url=redirector_base,
                use_streaming=False,
                timeout_s=5,
            ).complete(msgs, [])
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
            ).complete(msgs, [])
        assert "302" in str(exc2.value)
        assert marker_key not in str(exc2.value)

        # 3. AnthropicBackend
        with pytest.raises(RuntimeError) as exc3:
            AnthropicBackend(
                model_name="claude-test",
                api_key=marker_key,
                base_url=redirector_base,
                timeout_s=5,
            ).complete(msgs, [])
        assert "302" in str(exc3.value)
        assert marker_key not in str(exc3.value)

        # 4. GeminiBackend
        with pytest.raises(RuntimeError) as exc4:
            GeminiBackend(
                model_name="gemini-test",
                api_key=marker_key,
                base_url=redirector_base,
                timeout_s=5,
            ).complete(msgs, [])
        assert "302" in str(exc4.value)
        assert marker_key not in str(exc4.value)

        # 5. TypeSafeJevClient
        with pytest.raises(RuntimeError) as exc5:
            TypeSafeJevClient(
                model_name="jev-test",
                api_key=marker_key,
                base_url=f"{redirector_base}/v1/systemone",
                timeout_s=5,
                max_retries=3,
            ).ask("state", qs)
        assert "302" in str(exc5.value)
        assert marker_key not in str(exc5.value)

        # 6. OpenRouterDecisionsClient
        with pytest.raises(RuntimeError) as exc6:
            OpenRouterDecisionsClient(
                model_name="or-decision-test",
                api_key=marker_key,
                base_url=f"{redirector_base}/api/alpha/decisions",
                timeout_s=5,
                max_retries=3,
            ).ask("state", qs)
        assert "302" in str(exc6.value)
        assert marker_key not in str(exc6.value)

        # Zero requests (and zero API key headers) reached collector
        assert collector_hits == []
        for hdrs in collector_hits:
            for key_hdr in ("authorization", "x-api-key", "x-goog-api-key"):
                assert marker_key not in hdrs.get(key_hdr, "")

        # Blocked 302 redirects must NOT be retried (exactly 1 hit per client = 6 total)
        assert len(redirector_hits) == 6
    finally:
        redirector_srv.shutdown()
        redirector_srv.server_close()
        collector_srv.shutdown()
        collector_srv.server_close()


def test_transient_503_still_retried_over_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    import forkbench.decision_model as dm_mod
    import forkbench.runner as runner_mod

    monkeypatch.setattr(runner_mod.time, "sleep", lambda _: None)
    monkeypatch.setattr(dm_mod.time, "sleep", lambda _: None)

    calls = {"n": 0}

    class _FlakyServer(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            calls["n"] += 1
            if calls["n"] in (1, 3):
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"temporary unavailable")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "answers": {"q1": {"probability": 0.5}}}).encode())

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv, _, port = _start_server(_FlakyServer)
    try:
        res = _post_json_with_retry(f"http://127.0.0.1:{port}/v1", {}, {}, timeout_s=5, max_retries=3)
        assert res["ok"] is True
        assert calls["n"] == 2

        dm_res = TypeSafeJevClient(
            model_name="jev-test",
            api_key="DUMMY_KEY",
            base_url=f"http://127.0.0.1:{port}/v1/systemone",
            timeout_s=5,
            max_retries=3,
        ).ask("state", {"q1": {"type": "noul", "prompt": "ok?"}})
        assert dm_res.answers["q1"]["probability"] == 0.5
        assert calls["n"] == 4
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_allow_insecure_http_flag_wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    import importlib.util
    import sys
    from pathlib import Path

    from forkbench import cli as cli_mod

    key_file = tmp_path / "key.txt"
    key_file.write_text("DUMMY_KEY", encoding="utf-8")
    remote_http = "http://remote-proxy.example.com:8000/v1"

    captured_backends: list[Any] = []

    class _DummyRunner:
        def __init__(self, backend: Any, **kwargs: Any) -> None:
            captured_backends.append(backend)

        def run_pack(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"profile": {"ok": True}, "items": []}

    monkeypatch.setattr(cli_mod, "BenchmarkRunner", _DummyRunner)

    # 1. forkbench.cli rejects remote http:// without --allow-insecure-http
    with pytest.raises(ValueError, match="allow-insecure-http"):
        cli_mod.main(
            [
                "--provider", "openai",
                "--model", "test-model",
                "--pack", "mini",
                "--max-items", "1",
                "--base-url", remote_http,
                "--api-key-file", str(key_file),
            ]
        )

    # 2. forkbench.cli accepts remote http:// with --allow-insecure-http across all HTTP providers
    for provider in ("openai", "openrouter", "anthropic", "gemini"):
        captured_backends.clear()
        cli_mod.main(
            [
                "--provider", provider,
                "--model", "test-model",
                "--pack", "mini",
                "--max-items", "1",
                "--base-url", remote_http,
                "--api-key-file", str(key_file),
                "--allow-insecure-http",
            ]
        )
        assert len(captured_backends) == 1
        assert captured_backends[0].allow_insecure_http is True
        assert captured_backends[0].base_url == remote_http

    # 3. scripts/eval_model.py wires --allow-insecure-http
    root = Path(__file__).resolve().parents[1]
    eval_spec = importlib.util.spec_from_file_location("eval_model_script", root / "scripts" / "eval_model.py")
    assert eval_spec and eval_spec.loader
    eval_mod = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(eval_mod)
    monkeypatch.setattr(eval_mod, "BenchmarkRunner", _DummyRunner)

    out_eval = tmp_path / "eval_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_model.py",
            "--provider", "openai",
            "--model", "test-model",
            "--pack", "mini",
            "--max-items", "1",
            "--base-url", remote_http,
            "--api-key-file", str(key_file),
            "--out", str(out_eval),
        ],
    )
    with pytest.raises(ValueError, match="allow-insecure-http"):
        eval_mod.main()

    captured_backends.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_model.py",
            "--provider", "openai",
            "--model", "test-model",
            "--pack", "mini",
            "--max-items", "1",
            "--base-url", remote_http,
            "--api-key-file", str(key_file),
            "--allow-insecure-http",
            "--out", str(out_eval),
        ],
    )
    eval_mod.main()
    assert len(captured_backends) == 1
    assert captured_backends[0].allow_insecure_http is True

    # 4. scripts/run_decision_model.py wires --allow-insecure-http for jev and openrouter
    dm_spec = importlib.util.spec_from_file_location("run_decision_model_script", root / "scripts" / "run_decision_model.py")
    assert dm_spec and dm_spec.loader
    dm_mod = importlib.util.module_from_spec(dm_spec)
    dm_spec.loader.exec_module(dm_mod)
    monkeypatch.setattr(dm_mod, "BenchmarkRunner", _DummyRunner)

    out_dm = tmp_path / "dm_out.json"
    with pytest.raises(ValueError, match="allow-insecure-http"):
        dm_mod.main(
            [
                "--provider", "jev",
                "--model", "jev-test",
                "--pack", str(root / "artifacts" / "forkbench_mini_v0.7.json"),
                "--max-items", "1",
                "--base-url", remote_http,
                "--api-key-file", str(key_file),
                "--out", str(out_dm),
            ]
        )

    for provider in ("jev", "openrouter"):
        captured_backends.clear()
        dm_mod.main(
            [
                "--provider", provider,
                "--model", "dm-test",
                "--pack", str(root / "artifacts" / "forkbench_mini_v0.7.json"),
                "--max-items", "1",
                "--base-url", remote_http,
                "--api-key-file", str(key_file),
                "--allow-insecure-http",
                "--out", str(out_dm),
            ]
        )
        assert len(captured_backends) == 1
        assert captured_backends[0].client.allow_insecure_http is True
        assert captured_backends[0].client.base_url == remote_http
