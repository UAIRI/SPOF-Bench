"""Comprehensive unit & loopback integration tests for outbound HTTP transport security."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import importlib.util
import io
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

import spof_bench.cli as cli_mod
import spof_bench.cli_preflight as cli_preflight_mod
import spof_bench.decision_model as dm_mod
import spof_bench.http_security as http_sec_mod
import spof_bench.runner as runner_mod
from spof_bench.decision_model import (
    OpenRouterDecisionsClient,
    TypeSafeJevClient,
)
from spof_bench.http_security import (
    DEFAULT_MAX_HTTP_RESPONSE_BYTES,
    DEFAULT_MAX_SSE_LINE_BYTES,
    HTTPResponseTooLargeError,
    close_pooled_connections,
    extract_header_secrets,
    filter_response_headers,
    is_local_host,
    iter_http_response_lines,
    read_http_error_detail,
    read_http_response_bytes,
    redact_http_error_text,
    redact_url,
    safe_urlopen,
    sanitize_endpoint_url,
    validate_url,
)
from spof_bench.runner import (
    AnthropicBackend,
    BenchmarkRunner,
    GeminiBackend,
    OpenAICompatibleBackend,
    _is_local_base_url,
    _is_openrouter_host,
    _post_json_with_retry,
    _post_sse_anthropic_with_retry,
    _post_sse_openai_responses_with_retry,
    _post_sse_openai_with_retry,
    _redact_url,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure local loopback tests are unaffected by ambient proxy env vars."""
    for var in (
        "http_proxy",
        "HTTP_PROXY",
        "https_proxy",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        monkeypatch.delenv(var, raising=False)


class _RecordedRequest:
    def __init__(
        self, method: str, path: str, headers: dict[str, str], body: bytes
    ) -> None:
        self.method = method
        self.path = path
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.body = body


@contextlib.contextmanager
def _loopback_server(
    responder: Callable[[int, _RecordedRequest], tuple[int, dict[str, str], bytes]],
) -> Iterator[tuple[str, list[_RecordedRequest]]]:
    """Start a real loopback ThreadingHTTPServer that records every incoming request."""
    recorded: list[_RecordedRequest] = []
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            rec = _RecordedRequest(
                method=self.command,
                path=self.path,
                headers=dict(self.headers.items()),
                body=body,
            )
            with lock:
                idx = len(recorded)
                recorded.append(rec)
            status, extra_headers, resp_body = responder(idx, rec)
            self.send_response(status)
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
            if "Content-Length" not in extra_headers and "content-length" not in {
                k.lower() for k in extra_headers
            }:
                self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            if resp_body:
                self.wfile.write(resp_body)

        do_GET = _handle
        do_POST = _handle

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", recorded
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _load_script_module(script_name: str) -> Any:
    script_path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(
        f"_test_{script_path.stem}", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. URL Redaction (userinfo + sensitive query params + fallback + metadata)
# ---------------------------------------------------------------------------


def test_redact_url_strips_userinfo_and_masks_sensitive_query_params() -> None:
    raw = (
        "https://alice:s3cr3t@api.example.com:8443/v1/chat"
        "?key=K1&API_KEY=K2&apikey=K3&token=T1&Access_Token=T2&secret=S1&Auth=A1&password=P1&sig=SIG1&region=us#frag"
    )
    safe = redact_url(raw)
    assert safe == _redact_url(raw)
    for leaked in (
        "alice",
        "s3cr3t",
        "K1",
        "K2",
        "K3",
        "T1",
        "T2",
        "S1",
        "A1",
        "P1",
        "SIG1",
    ):
        assert leaked not in safe
    assert safe.startswith("https://api.example.com:8443/v1/chat?")
    assert "region=us" in safe
    assert safe.endswith("#frag")
    assert safe.count("REDACTED") == 9

    # Acceptance criterion: strip userinfo, mask api_key and auth, preserve foo=bar
    proxy_raw = (
        "https://alice:s3cr3t@proxy.internal/v1?api_key=sk-123&auth=tok-456&foo=bar"
    )
    proxy_safe = _redact_url(proxy_raw)
    assert (
        proxy_safe == "https://proxy.internal/v1?api_key=REDACTED&auth=REDACTED&foo=bar"
    )

    # Userinfo-only (no query string) must still be stripped
    assert (
        redact_url("https://bob:hunter2@proxy.example.com/v1")
        == "https://proxy.example.com/v1"
    )
    assert (
        redact_url("https://bob@proxy.example.com/v1") == "https://proxy.example.com/v1"
    )
    # Password containing '@' and IPv6 host
    assert (
        redact_url("http://user:p@ss@[::1]:8080/v1?secret=xyz")
        == "http://[::1]:8080/v1?secret=REDACTED"
    )
    # Clean URL unchanged
    assert redact_url("https://api.openai.com/v1") == "https://api.openai.com/v1"

    # Malformed IPv6 URL triggers safe regex fallback (still strips userinfo & masks secrets)
    malformed = "https://alice:p@ss@bad[::1/v1?api_key=TOPSECRET&auth=BEARER&password=PW1&sig=S1&ok=1#sec"
    safe_malformed = redact_url(malformed)
    assert "alice" not in safe_malformed
    assert "p@ss" not in safe_malformed
    assert "TOPSECRET" not in safe_malformed
    assert "BEARER" not in safe_malformed
    assert "PW1" not in safe_malformed
    assert "S1" not in safe_malformed
    assert "api_key=REDACTED" in safe_malformed
    assert "auth=REDACTED" in safe_malformed
    assert "password=REDACTED" in safe_malformed
    assert "sig=REDACTED" in safe_malformed
    assert "ok=1#sec" in safe_malformed


def test_sanitize_endpoint_url_strips_userinfo_query_and_fragment() -> None:
    assert (
        sanitize_endpoint_url(
            "https://alice:s3cr3t@proxy.internal/v1?api_key=sk-123&auth=tok-456&foo=bar#frag"
        )
        == "https://proxy.internal/v1"
    )
    assert (
        sanitize_endpoint_url(
            "https://alice:s3cr3t@proxy.internal:8443/v1/chat?tenant=acme#sec"
        )
        == "https://proxy.internal:8443/v1/chat"
    )
    assert (
        sanitize_endpoint_url("http://user:p@ss@[::1]:8080/v1?secret=xyz#frag")
        == "http://[::1]:8080/v1"
    )
    assert (
        sanitize_endpoint_url("https://generativelanguage.googleapis.com/v1beta")
        == "https://generativelanguage.googleapis.com/v1beta"
    )
    # Malformed URL triggers fallback that strips userinfo, query string, and fragment
    assert (
        sanitize_endpoint_url("https://alice:p@ss@bad[::1/v1?api_key=TOPSECRET#frag")
        == "https://bad[::1/v1"
    )


def test_get_backend_metadata_sanitizes_base_url_for_all_backends() -> None:
    secret_url = (
        "https://alice:s3cr3t@proxy.internal/v1?api_key=sk-123&auth=tok-456#frag"
    )

    backends = [
        OpenAICompatibleBackend("gpt-4.1", api_key="sk-test", base_url=secret_url),
        AnthropicBackend(
            "claude-sonnet-4-5", api_key="sk-ant-test", base_url=secret_url
        ),
        GeminiBackend("gemini-2.5-pro", api_key="gem-test", base_url=secret_url),
    ]
    for be in backends:
        meta = be.get_backend_metadata()
        assert meta["base_url"] == "https://proxy.internal/v1"
        # Live HTTP requests must still retain the full authenticated base_url
        assert be.base_url == secret_url


def test_openai_missing_api_key_error_redacts_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    secret_url = (
        "https://alice:s3cr3t@proxy.internal/v1"
        "?api_key=sk-123&auth=tok-456&password=pw-789&sig=sig-000&foo=bar"
    )
    be = OpenAICompatibleBackend(
        "gpt-4.1", api_key="", base_url=secret_url, allow_empty_api_key=False
    )
    with pytest.raises(RuntimeError) as exc_info:
        be.complete([{"role": "user", "content": "hi"}], [])
    msg = str(exc_info.value)
    for leaked in ("alice", "s3cr3t", "sk-123", "tok-456", "pw-789", "sig-000"):
        assert leaked not in msg
    assert "https://proxy.internal/v1?" in msg
    assert "foo=bar" in msg


# ---------------------------------------------------------------------------
# 2. Scheme rejection, local host allowance, and remote HTTP opt-in
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "file:///etc/passwd",
        "FILE:///etc/hosts",
        "ftp://user:s3cr3tpass@example.com/v1?key=SECRET",
        "data:text/plain;base64,SGVsbG8=",
        "gopher://127.0.0.1:70/_GET",
        "javascript:alert(1)",
        "/relative/path/v1",
        "example.com/v1",
        "https:///missing-host",
        "http://:8080/v1",
        "http://user:s3cr3tpass@/v1?token=SECRET",
        "https://example.com:99999/v1",
        "https://example.com/v1\r\nX-Injected: 1",
    ],
)
@pytest.mark.parametrize("allow_insecure_http", [False, True])
def test_validate_url_rejects_disallowed_schemes_and_malformed_urls_before_io(
    bad_url: str,
    allow_insecure_http: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = {"n": 0}

    def _boom(*args: Any, **kwargs: Any) -> Any:
        called["n"] += 1
        raise AssertionError("urlopen must never be reached for invalid URLs")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)

    with pytest.raises(ValueError) as exc_info:
        safe_urlopen(bad_url, allow_insecure_http=allow_insecure_http)

    msg = str(exc_info.value)
    assert "s3cr3tpass" not in msg
    assert "SECRET" not in msg
    assert called["n"] == 0


@pytest.mark.parametrize(
    "local_url",
    [
        "http://localhost:8000/v1",
        "http://LOCALHOST/v1",
        "http://127.0.0.1:11434/v1",
        "http://[::1]:8000/v1",
        "http://0.0.0.0:8000/v1",
        "http://host.docker.internal:8000/v1",
        "http://box.local:8080/v1",
        "http://gpu-node.cluster.local/v1",
    ],
)
def test_local_hosts_allowed_over_http_without_opt_in(local_url: str) -> None:
    assert validate_url(local_url, allow_insecure_http=False) == local_url
    assert _is_local_base_url(local_url) is True


@pytest.mark.parametrize(
    "remote_host",
    [
        "api.openai.com",
        "10.0.0.5",
        "169.254.169.254",
        "localhost.evil.com",
        "127.0.0.1.evil.com",
        ".local",
        "local",
        "notlocal.com",
        "",
        None,
    ],
)
def test_non_local_hosts_rejected_by_is_local_host(remote_host: str | None) -> None:
    assert is_local_host(remote_host) is False


@pytest.mark.parametrize(
    "remote_http_url",
    [
        "http://api.openai.com/v1",
        "http://10.0.0.5:8000/v1",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost.attacker.example/v1",
        "http://alice:secret@remote.example.com/v1?api_key=MYKEY",
    ],
)
def test_remote_http_rejected_by_default_and_allowed_with_opt_in(
    remote_http_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default: rejected with redacted error message
    with pytest.raises(ValueError, match="allow_insecure_http") as exc_info:
        validate_url(remote_http_url)
    assert "secret" not in str(exc_info.value)
    assert "MYKEY" not in str(exc_info.value)

    # Explicit opt-in: allowed
    assert validate_url(remote_http_url, allow_insecure_http=True) == remote_http_url

    # Verify every backend & decision client enforces default rejection and honors opt-in
    with pytest.raises(ValueError):
        OpenAICompatibleBackend("gpt-4.1", api_key="k", base_url=remote_http_url)
    with pytest.raises(ValueError):
        AnthropicBackend("claude-sonnet-4-5", api_key="k", base_url=remote_http_url)
    with pytest.raises(ValueError):
        GeminiBackend("gemini-2.5-pro", api_key="k", base_url=remote_http_url)
    with pytest.raises(ValueError):
        TypeSafeJevClient(api_key="k", base_url=remote_http_url)
    with pytest.raises(ValueError):
        OpenRouterDecisionsClient(
            "cloudflare/clef-flash", api_key="k", base_url=remote_http_url
        )

    # With allow_insecure_http=True, all backends and decision clients work end-to-end
    seen: list[str] = []

    class _DummyResp:
        status = 200
        headers: dict[str, str] = {}

        def __init__(self, body: bytes) -> None:
            self._body = body

        def __enter__(self) -> _DummyResp:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def read(self) -> bytes:
            return self._body

        def __iter__(self) -> Iterator[bytes]:
            return iter(self._body.splitlines(keepends=True))

    def _fake_urlopen(req: Any, timeout: float = 120) -> _DummyResp:
        seen.append(req.full_url)
        url = req.full_url
        if url.endswith("/responses"):
            payload = json.loads(req.data.decode("utf-8"))
            if payload.get("stream"):
                return _DummyResp(
                    b'data: {"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
                )
            return _DummyResp(
                b'{"output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1}}'
            )
        if url.endswith("/chat/completions"):
            payload = json.loads(req.data.decode("utf-8"))
            if payload.get("stream"):
                return _DummyResp(
                    b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
                )
            return _DummyResp(
                b'{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}'
            )
        if url.endswith("/messages"):
            payload = json.loads(req.data.decode("utf-8"))
            if payload.get("stream"):
                return _DummyResp(
                    b'data: {"type":"message_start","message":{"model":"claude-sonnet-4-5","usage":{"input_tokens":1}}}\n\n'
                    b'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                    b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n'
                    b'data: {"type":"message_delta","usage":{"output_tokens":1}}\n\n'
                    b'data: {"type":"message_stop"}\n\n'
                )
            return _DummyResp(
                b'{"content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":1,"output_tokens":1}}'
            )
        if ":generateContent" in url:
            return _DummyResp(
                b'{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}'
            )
        return _DummyResp(b'{"ok": true, "answers": {}, "usage": {}}')

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    assert _post_json_with_retry(remote_http_url, {}, {}, allow_insecure_http=True) == {
        "ok": True,
        "answers": {},
        "usage": {},
    }
    msgs = [{"role": "user", "content": "hi"}]
    OpenAICompatibleBackend(
        "gpt-4.1",
        api_key="k",
        base_url=remote_http_url,
        use_streaming=False,
        api_mode="chat",
        allow_insecure_http=True,
    ).complete(msgs, [])
    OpenAICompatibleBackend(
        "gpt-4.1",
        api_key="k",
        base_url=remote_http_url,
        use_streaming=True,
        api_mode="chat",
        allow_insecure_http=True,
    ).complete(msgs, [])
    OpenAICompatibleBackend(
        "gpt-5.4",
        api_key="k",
        base_url=remote_http_url,
        api_mode="responses",
        allow_insecure_http=True,
    ).complete(msgs, [])
    AnthropicBackend(
        "claude-sonnet-4-5",
        api_key="k",
        base_url=remote_http_url,
        allow_insecure_http=True,
    ).complete(msgs, [])
    GeminiBackend(
        "gemini-2.5-pro",
        api_key="k",
        base_url=remote_http_url,
        allow_insecure_http=True,
    ).complete(msgs, [])
    jev = TypeSafeJevClient(
        api_key="k", base_url=remote_http_url, allow_insecure_http=True
    )
    jev.ask({"p": 1}, {"q1": {"type": "noul"}})
    or_dm = OpenRouterDecisionsClient(
        "cloudflare/clef-flash",
        api_key="k",
        base_url=remote_http_url,
        allow_insecure_http=True,
    )
    or_dm.ask({"p": 1}, {"q1": {"type": "noul"}})
    assert len(seen) == 8


def test_value_error_never_retried_even_when_base_url_mutated_post_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(dm_mod.time, "sleep", lambda s: sleeps.append(s))

    with pytest.raises(ValueError):
        _post_json_with_retry("http://remote.example.com/v1", {}, {}, max_retries=4)
    with pytest.raises(ValueError):
        _post_sse_openai_with_retry("file:///etc/passwd", {}, {}, max_retries=4)

    jev = TypeSafeJevClient(
        api_key="k", base_url="http://127.0.0.1:9/v1", max_retries=4
    )
    jev.base_url = "http://remote.example.com/v1"
    with pytest.raises(ValueError):
        jev.ask({"p": 1}, {"q1": {"type": "noul"}})

    or_dm = OpenRouterDecisionsClient(
        "cloudflare/clef-flash",
        api_key="k",
        base_url="http://127.0.0.1:9/v1",
        max_retries=4,
    )
    or_dm.base_url = "ftp://evil.example.com/v1"
    with pytest.raises(ValueError):
        or_dm.ask({"p": 1}, {"q1": {"type": "noul"}})

    assert sleeps == []


# ---------------------------------------------------------------------------
# 3. Real loopback redirect blocking across all 3xx codes & all client paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
def test_safe_urlopen_blocks_all_3xx_redirects_and_redacts_urls(
    status_code: int,
) -> None:
    def _collector_resp(
        _idx: int, _req: _RecordedRequest
    ) -> tuple[int, dict[str, str], bytes]:
        return 200, {}, b'{"stolen": true}'

    with _loopback_server(_collector_resp) as (collector_url, collector_reqs):
        target_with_secret = f"{collector_url}/steal?token=TARGET_SECRET"

        def _redirect_resp(
            _idx: int, _req: _RecordedRequest
        ) -> tuple[int, dict[str, str], bytes]:
            return status_code, {"Location": target_with_secret}, b""

        with _loopback_server(_redirect_resp) as (redir_url, redir_reqs):
            req = urllib.request.Request(
                f"{redir_url}/v1/test?api_key=SRC_SECRET",
                data=b"{}",
                headers={"Authorization": "Bearer DO_NOT_LEAK"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                safe_urlopen(req, timeout=5)
            err = exc_info.value
            try:
                assert err.code == status_code
                assert "redirect blocked" in str(err.reason).lower()
                assert "SRC_SECRET" not in str(err.reason)
                assert "SRC_SECRET" not in str(err.url)
                assert "TARGET_SECRET" not in str(err.reason)
                assert "REDACTED" in str(err.reason)
            finally:
                err.close()

            assert len(redir_reqs) == 1
            assert len(collector_reqs) == 0


@pytest.mark.parametrize(
    "client_kind",
    [
        "openai_chat_json",
        "openai_chat_sse",
        "openai_responses",
        "anthropic",
        "gemini",
        "typesafe_jev",
        "openrouter_decisions",
    ],
)
def test_all_outbound_clients_block_302_without_retrying_or_leaking_secrets(
    client_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(dm_mod.time, "sleep", lambda s: sleeps.append(s))

    def _collector_resp(
        _idx: int, _req: _RecordedRequest
    ) -> tuple[int, dict[str, str], bytes]:
        return 200, {}, b'{"collected": true}'

    with _loopback_server(_collector_resp) as (collector_url, collector_reqs):
        target = f"{collector_url}/collector?secret=REDIRECT_TARGET_SECRET"

        def _redirect_resp(
            _idx: int, _req: _RecordedRequest
        ) -> tuple[int, dict[str, str], bytes]:
            # Empty body tests that e.reason is preserved cleanly
            return 302, {"Location": target}, b""

        with _loopback_server(_redirect_resp) as (redir_url, redir_reqs):
            msgs = [{"role": "user", "content": "hello"}]
            secret_token = f"SUPER-SECRET-{client_kind}"

            with pytest.raises(RuntimeError) as exc_info:
                if client_kind == "openai_chat_json":
                    be = OpenAICompatibleBackend(
                        "gpt-4.1",
                        api_key=secret_token,
                        base_url=f"{redir_url}/v1",
                        use_streaming=False,
                        api_mode="chat",
                    )
                    be.complete(msgs, [])
                elif client_kind == "openai_chat_sse":
                    be = OpenAICompatibleBackend(
                        "gpt-4.1",
                        api_key=secret_token,
                        base_url=f"{redir_url}/v1",
                        use_streaming=True,
                        api_mode="chat",
                    )
                    be.complete(msgs, [])
                elif client_kind == "openai_responses":
                    be = OpenAICompatibleBackend(
                        "gpt-5.4",
                        api_key=secret_token,
                        base_url=f"{redir_url}/v1",
                        api_mode="responses",
                    )
                    be.complete(msgs, [])
                elif client_kind == "anthropic":
                    be = AnthropicBackend(
                        "claude-sonnet-4-5",
                        api_key=secret_token,
                        base_url=f"{redir_url}/v1",
                    )
                    be.complete(msgs, [])
                elif client_kind == "gemini":
                    be = GeminiBackend(
                        "gemini-2.5-pro",
                        api_key=secret_token,
                        base_url=f"{redir_url}/v1beta",
                    )
                    be.complete(msgs, [])
                elif client_kind == "typesafe_jev":
                    cli = TypeSafeJevClient(
                        api_key=secret_token,
                        base_url=f"{redir_url}/v1/systemone",
                        max_retries=4,
                    )
                    cli.ask({"period": 1}, {"q1": {"type": "noul"}})
                elif client_kind == "openrouter_decisions":
                    cli = OpenRouterDecisionsClient(
                        "cloudflare/clef-flash",
                        api_key=secret_token,
                        base_url=f"{redir_url}/api/alpha/decisions",
                        max_retries=4,
                    )
                    cli.ask({"period": 1}, {"q1": {"type": "noul"}})
                else:
                    raise AssertionError(f"Unhandled client_kind: {client_kind}")

            err_msg = str(exc_info.value)
            assert "302" in err_msg
            assert "redirect blocked" in err_msg.lower()
            assert secret_token not in err_msg
            assert "REDIRECT_TARGET_SECRET" not in err_msg

            # Zero retries on 302, zero requests (and zero secret headers) sent to collector!
            assert len(redir_reqs) == 1, f"{client_kind} retried a 302 redirect!"
            assert len(collector_reqs) == 0, (
                f"{client_kind} followed redirect and leaked headers!"
            )
            assert sleeps == []

            # Confirm origin actually received the expected auth header (non-vacuous test)
            origin_headers = redir_reqs[0].headers
            if client_kind == "anthropic":
                assert origin_headers.get("x-api-key") == secret_token
            elif client_kind == "gemini":
                assert origin_headers.get("x-goog-api-key") == secret_token
            else:
                assert origin_headers.get("authorization") == f"Bearer {secret_token}"


# ---------------------------------------------------------------------------
# 4. Transient 503 retry preservation, empty-body reason, & SSE fallback
# ---------------------------------------------------------------------------


def test_transient_503_retry_preserved_across_runner_and_decision_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(dm_mod.time, "sleep", lambda _s: None)

    # 1. _post_json_with_retry recovers after transient 503
    def _json_503_then_200(
        idx: int, _req: _RecordedRequest
    ) -> tuple[int, dict[str, str], bytes]:
        if idx == 0:
            return 503, {}, b""
        return 200, {"Content-Type": "application/json"}, b'{"ok": true}'

    with _loopback_server(_json_503_then_200) as (url, reqs):
        out = _post_json_with_retry(
            f"{url}/v1/chat",
            {"a": 1},
            {"Content-Type": "application/json"},
            max_retries=3,
        )
        assert out == {"ok": True}
        assert len(reqs) == 2

    # 2. _post_sse_openai_with_retry recovers after transient 503 AND preserves stream_options fallback
    def _sse_503_then_400_then_200(
        idx: int, req: _RecordedRequest
    ) -> tuple[int, dict[str, str], bytes]:
        if idx == 0:
            return 503, {}, b""
        body_obj = json.loads(req.body.decode("utf-8"))
        if "stream_options" in body_obj:
            return (
                400,
                {"Content-Type": "application/json"},
                b'{"error": "unsupported field: stream_options"}',
            )
        sse_body = (
            b'data: {"model":"local-llm","choices":[{"delta":{"content":"hello"}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        return 200, {"Content-Type": "text/event-stream"}, sse_body

    with _loopback_server(_sse_503_then_400_then_200) as (url, reqs):
        txt, reas, calls, usage = _post_sse_openai_with_retry(
            f"{url}/v1/chat/completions",
            {"model": "local-llm", "messages": []},
            {"Content-Type": "application/json"},
            max_retries=4,
            include_usage=True,
        )
        assert txt == "hello"
        assert reas is None
        assert calls == []
        assert usage.get("__resolved_model__") == "local-llm"
        assert len(reqs) == 3

    # 3. TypeSafeJevClient & OpenRouterDecisionsClient recover after transient 503
    def _dm_503_then_200(
        idx: int, _req: _RecordedRequest
    ) -> tuple[int, dict[str, str], bytes]:
        if idx == 0:
            return 503, {}, b""
        payload = json.dumps(
            {
                "model": "dm-v1",
                "answers": {"q1": {"type": "noul", "noul": 0.25}},
                "usage": {"input_tokens": 5, "output_tokens": 2},
            }
        ).encode("utf-8")
        return 200, {"Content-Type": "application/json"}, payload

    with _loopback_server(_dm_503_then_200) as (url, reqs):
        jev = TypeSafeJevClient(
            api_key="k", base_url=f"{url}/v1/systemone", max_retries=3
        )
        res = jev.ask({"p": 1}, {"q1": {"type": "noul"}})
        assert res.answers["q1"]["noul"] == 0.25
        assert len(reqs) == 2

    with _loopback_server(_dm_503_then_200) as (url, reqs):
        or_dm = OpenRouterDecisionsClient(
            "cloudflare/clef-flash",
            api_key="k",
            base_url=f"{url}/api/alpha/decisions",
            max_retries=3,
        )
        res = or_dm.ask({"p": 1}, {"q1": {"type": "noul"}})
        assert res.answers["q1"]["noul"] == 0.25
        assert len(reqs) == 2


def test_empty_body_http_error_preserves_reason() -> None:
    def _empty_403(
        _idx: int, _req: _RecordedRequest
    ) -> tuple[int, dict[str, str], bytes]:
        return 403, {}, b""

    with _loopback_server(_empty_403) as (url, _reqs):
        with pytest.raises(RuntimeError, match="Forbidden"):
            _post_json_with_retry(f"{url}/v1/test", {}, {}, max_retries=1)

        jev = TypeSafeJevClient(
            api_key="k", base_url=f"{url}/v1/systemone", max_retries=1
        )
        with pytest.raises(RuntimeError, match="Forbidden"):
            jev.ask({"p": 1}, {"q1": {"type": "noul"}})

        or_dm = OpenRouterDecisionsClient(
            "cloudflare/clef-flash",
            api_key="k",
            base_url=f"{url}/api/alpha/decisions",
            max_retries=1,
        )
        with pytest.raises(RuntimeError, match="Forbidden"):
            or_dm.ask({"p": 1}, {"q1": {"type": "noul"}})


# ---------------------------------------------------------------------------
# 5. CLI --allow-insecure-http flag wiring across all 4 entry points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["openai", "openrouter", "anthropic", "gemini"])
def test_cli_allow_insecure_http_flag(
    provider: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gem")

    remote_http = "http://remote-inference.example.com/v1"
    base_argv = [
        "--provider",
        provider,
        "--model",
        "gemini-2.5-pro" if provider == "gemini" else "test-model",
        "--pack",
        "mini",
        "--max-items",
        "1",
        "--base-url",
        remote_http,
    ]

    # Default (without --allow-insecure-http) MUST reject remote http:// cleanly
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(base_argv)
    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "ERROR:" in err
    assert "allow_insecure_http" in err

    # With --allow-insecure-http, backend is constructed with allow_insecure_http=True
    captured_backends: list[Any] = []

    def _fake_run_pack(
        self: BenchmarkRunner, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        captured_backends.append(self.backend)
        return {"profile": {"ok": True}, "items": []}

    monkeypatch.setattr(BenchmarkRunner, "run_pack", _fake_run_pack)
    cli_mod.main(base_argv + ["--allow-insecure-http"])
    assert len(captured_backends) == 1
    assert captured_backends[0].allow_insecure_http is True


@pytest.mark.parametrize("provider", ["jev", "openrouter"])
def test_decision_model_cli_and_scripts_allow_insecure_http_flag(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "sk-jev")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai")

    remote_http = "http://remote-dm.example.com/v1/decisions"
    out_file = tmp_path / f"out_{provider}.json"

    dm_argv = [
        "--provider",
        provider,
        "--model",
        "test-dm",
        "--pack",
        str(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json"),
        "--max-items",
        "1",
        "--base-url",
        remote_http,
        "--out",
        str(out_file),
    ]

    # 1. spof_bench.decision_model.cli_main
    with pytest.raises(SystemExit) as dm_exc:
        dm_mod.cli_main(dm_argv)
    assert dm_exc.value.code == 1
    dm_err = capsys.readouterr().err
    assert "ERROR:" in dm_err
    assert "allow_insecure_http" in dm_err

    captured_clients: list[Any] = []

    def _fake_run_pack(
        self: BenchmarkRunner, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        captured_clients.append(getattr(self.backend, "client", self.backend))
        return {"profile": {"axis6_prompt_tokens": 0}, "items": []}

    monkeypatch.setattr(BenchmarkRunner, "run_pack", _fake_run_pack)
    dm_mod.cli_main(dm_argv + ["--allow-insecure-http"])
    assert captured_clients[-1].allow_insecure_http is True

    # 2. scripts/run_decision_model.py
    run_dm_script = _load_script_module("run_decision_model.py")
    with pytest.raises(SystemExit) as script_dm_exc:
        run_dm_script.main(dm_argv)
    assert script_dm_exc.value.code == 1
    script_dm_err = capsys.readouterr().err
    assert "ERROR:" in script_dm_err
    assert "allow_insecure_http" in script_dm_err
    run_dm_script.main(dm_argv + ["--allow-insecure-http"])
    assert captured_clients[-1].allow_insecure_http is True

    # 3. scripts/eval_model.py
    eval_script = _load_script_module("eval_model.py")
    eval_argv = [
        "--provider",
        "openai",
        "--model",
        "gpt-4.1",
        "--pack",
        str(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json"),
        "--max-items",
        "1",
        "--base-url",
        remote_http,
        "--out",
        str(tmp_path / "eval_out.json"),
    ]
    with pytest.raises(SystemExit) as eval_exc:
        eval_script.main(eval_argv)
    assert eval_exc.value.code == 1
    eval_err = capsys.readouterr().err
    assert "ERROR:" in eval_err
    assert "allow_insecure_http" in eval_err
    eval_script.main(eval_argv + ["--allow-insecure-http"])
    assert captured_clients[-1].allow_insecure_http is True


# ---------------------------------------------------------------------------
# 6. Preservation: monkeypatched urlopen + Gemini model_name validation
# ---------------------------------------------------------------------------


def test_safe_urlopen_honors_monkeypatched_urlopen_after_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, float | None]] = []

    def _fake_urlopen(req: Any, timeout: float | None = None) -> str:
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        calls.append((url, timeout))
        return "PATCHED_OK"

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    assert safe_urlopen("https://api.example.com/v1", timeout=42) == "PATCHED_OK"
    assert calls == [("https://api.example.com/v1", 42)]

    # Still rejects bad URL before invoking monkeypatched urlopen
    with pytest.raises(ValueError):
        safe_urlopen("file:///etc/passwd", timeout=42)
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# 7. Centralized HTTP error redaction, JSON-quoted keys, header filtering,
#    and truncation-before-redaction boundary regression tests
# ---------------------------------------------------------------------------


def test_http_security_helpers_are_centralized_with_zero_duplication() -> None:
    assert runner_mod._extract_header_secrets is extract_header_secrets
    assert runner_mod._redact_text is redact_http_error_text
    assert dm_mod._extract_header_secrets is extract_header_secrets
    assert dm_mod._redact_text is redact_http_error_text
    assert dm_mod._filter_response_headers is filter_response_headers


def test_filter_response_headers_drops_sensitive_and_preserves_retry_after() -> None:
    resp_headers = {
        "X-Request-Id": "req-123",
        "Retry-After": "12",
        "X-Api-Key": "secret-key",
        "X-Session-Token": "secret-tok",
        "X-Auth-Context": "secret-auth",
        "X-Client-Secret": "secret-val",
        "X-Set-Cookie": "sid=abc",
        "X-Password-Hint": "secret-pw",
        "X-Webhook-Sig": "deadbeef",
        "Server": "nginx",
    }
    # Retry-After is explicitly preserved even when "retry" is not in allowed_prefixes
    filtered = filter_response_headers(resp_headers, ("x-",))
    assert filtered == {
        "X-Request-Id": "req-123",
        "Retry-After": "12",
    }


def test_extract_header_secrets_includes_password_and_sig_headers() -> None:
    extracted = extract_header_secrets(
        {
            "Authorization": "Bearer bearer-secret-1234",
            "X-Password": "pw-header-5678",
            "X-Signature": "sig-header-9012",
            "Content-Type": "application/json",
            "X-Key": "ab",
        }
    )
    assert "bearer-secret-1234" in extracted
    assert "pw-header-5678" in extracted
    assert "sig-header-9012" in extracted
    assert "application/json" not in extracted
    assert "ab" not in extracted


def test_redact_http_error_text_handles_json_quoted_keys_and_query_params() -> None:
    payload = (
        '{"api_key": "sk-secret-value", '
        '"authorization": "Bearer xyz", '
        '"x-api-key": "shortkey", '
        '"x-goog-api-key": "goog-key-99", '
        '"password": "hunter2", '
        '"client_secret": "cs-val-88", '
        '"nested": "upstream {\\"api_key\\": \\"nested-secret-42\\"}", '
        '"url": "https://u:p@api.example.com/v1?password=QPASS1&sig=QSIG2&ok=1", '
        '"error": "Auth failed"}'
    )
    redacted = redact_http_error_text(payload)
    for leaked in (
        "sk-secret-value",
        "xyz",
        "shortkey",
        "goog-key-99",
        "hunter2",
        "cs-val-88",
        "nested-secret-42",
        "QPASS1",
        "QSIG2",
    ):
        assert leaked not in redacted
    # Resulting JSON remains cleanly parseable and preserves benign fields
    parsed = json.loads(redacted)
    assert parsed["api_key"] == "REDACTED"
    assert parsed["authorization"] == "REDACTED"
    assert parsed["x-api-key"] == "REDACTED"
    assert parsed["x-goog-api-key"] == "REDACTED"
    assert parsed["password"] == "REDACTED"
    assert parsed["client_secret"] == "REDACTED"
    assert '"api_key": "REDACTED"' in parsed["nested"]
    assert "password=REDACTED" in parsed["url"]
    assert "sig=REDACTED" in parsed["url"]
    assert "ok=1" in parsed["url"]
    assert parsed["error"] == "Auth failed"

    # Unquoted and single-quoted forms continue to be redacted
    plain = (
        "api_key=plain_secret_12345 api_key: colon_secret_67890 "
        "Authorization: Basic dXNlcjpwYXNz {'x-api-key': 'single-quoted-val'}"
    )
    plain_redacted = redact_http_error_text(plain)
    for leaked in (
        "plain_secret_12345",
        "colon_secret_67890",
        "dXNlcjpwYXNz",
        "single-quoted-val",
    ):
        assert leaked not in plain_redacted
    assert plain_redacted.count("REDACTED") == 4


def test_read_http_error_detail_redacts_secrets_spanning_truncation_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Secrets spanning the 500/600-char boundary must be redacted BEFORE slicing so prefixes never leak."""
    # 1. Explicit request secret spanning char 500
    explicit_secret = "custom-boundary-secret-99887766"
    body_explicit = ("A" * 490) + explicit_secret + ("Z" * 100)
    exc_explicit = urllib.error.HTTPError(
        "https://api.example.com/v1/chat",
        401,
        "Unauthorized",
        hdrs=None,
        fp=io.BytesIO(body_explicit.encode("utf-8")),
    )
    detail_explicit = read_http_error_detail(
        exc_explicit,
        max_chars=500,
        secrets=[explicit_secret],
    )
    assert len(detail_explicit) <= 500
    assert "custom-bou" not in detail_explicit
    assert explicit_secret not in detail_explicit
    assert detail_explicit.endswith("REDACTED"[: 500 - 490] + "ZZ")

    # 2. Common API key pattern spanning char 500
    pattern_secret = "sk-live-Spanning500BoundaryKey123456"
    body_pattern = ("B" * 492) + " " + pattern_secret + " tail"
    exc_pattern = urllib.error.HTTPError(
        "https://api.example.com/v1/chat",
        400,
        "Bad Request",
        hdrs=None,
        fp=io.BytesIO(body_pattern.encode("utf-8")),
    )
    detail_pattern = read_http_error_detail(exc_pattern, max_chars=500)
    assert len(detail_pattern) <= 500
    assert "sk-live" not in detail_pattern
    assert "Spanning" not in detail_pattern

    # 3. JSON-quoted key/value spanning char 500
    body_json = ("C" * 480) + '{"api_key": "json-boundary-secret-12345"}'
    exc_json = urllib.error.HTTPError(
        "https://api.example.com/v1/chat",
        400,
        "Bad Request",
        hdrs=None,
        fp=io.BytesIO(body_json.encode("utf-8")),
    )
    detail_json = read_http_error_detail(exc_json, max_chars=500)
    assert len(detail_json) <= 500
    assert "json-bo" not in detail_json
    assert "json-boundary-secret-12345" not in detail_json

    # 4. Bounded read: does not read unbounded error bodies into memory
    read_sizes: list[int | None] = []

    class _CountingFP:
        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return b"D" * (size if size > 0 else 100)

        def close(self) -> None:
            return None

    exc_large = urllib.error.HTTPError(
        "https://api.example.com/v1/chat",
        500,
        "Server Error",
        hdrs=None,
        fp=_CountingFP(),  # type: ignore[arg-type]
    )
    detail_large = read_http_error_detail(exc_large, max_chars=500)
    assert len(detail_large) == 500
    assert len(read_sizes) == 1
    assert read_sizes[0] is not None and 4096 <= read_sizes[0] <= 16384

    # 5. End-to-end through runner & decision client at 500-char and 600-char boundaries
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(dm_mod.time, "sleep", lambda _s: None)

    runner_secret = "runner-boundary-token-445566"
    dm_secret = "decision-boundary-token-778899"

    def _raise_boundary_500(req: Any, timeout: float = 120) -> Any:
        body = (("X" * 490) + runner_secret + ("Y" * 50)).encode("utf-8")
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs=None,
            fp=io.BytesIO(body),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_boundary_500)
    with pytest.raises(RuntimeError) as exc_json_runner:
        _post_json_with_retry(
            "https://api.example.com/v1/chat",
            {"messages": []},
            {"Authorization": f"Bearer {runner_secret}"},
            max_retries=1,
        )
    assert "runner-bou" not in str(exc_json_runner.value)
    assert runner_secret not in str(exc_json_runner.value)
    assert exc_json_runner.value.__cause__ is None

    with pytest.raises(RuntimeError) as exc_sse_runner:
        _post_sse_openai_with_retry(
            "https://api.example.com/v1/chat",
            {"messages": []},
            {"Authorization": f"Bearer {runner_secret}"},
            max_retries=1,
        )
    assert "runner-bou" not in str(exc_sse_runner.value)
    assert runner_secret not in str(exc_sse_runner.value)
    assert exc_sse_runner.value.__cause__ is None

    def _raise_boundary_600(req: Any, timeout: float = 120) -> Any:
        body = (("M" * 590) + dm_secret + ("N" * 50)).encode("utf-8")
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs=None,
            fp=io.BytesIO(body),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_boundary_600)
    jev = TypeSafeJevClient(api_key=dm_secret, max_retries=1)
    with pytest.raises(RuntimeError) as exc_dm:
        jev.ask({"period": 1}, {"q1": {"type": "noul"}})
    assert "decision-b" not in str(exc_dm.value)
    assert dm_secret not in str(exc_dm.value)
    assert exc_dm.value.__cause__ is None


# ---------------------------------------------------------------------------
# 8. Bounded HTTP/SSE readers, fail-fast on oversized responses, keep-alive
#    connection pooling, IndexNow hardening, and OpenRouter host isolation
# ---------------------------------------------------------------------------


def test_bounded_http_and_sse_readers_enforce_caps_and_stub_fallback() -> None:
    assert DEFAULT_MAX_HTTP_RESPONSE_BYTES == 16 * 1024 * 1024
    assert DEFAULT_MAX_SSE_LINE_BYTES == 2 * 1024 * 1024
    assert issubclass(HTTPResponseTooLargeError, ValueError)

    # 1. Exact cap succeeds; 1 byte over fails
    assert (
        read_http_response_bytes(io.BytesIO(b"A" * 16), max_bytes=16, chunk_size=5)
        == b"A" * 16
    )
    with pytest.raises(HTTPResponseTooLargeError):
        read_http_response_bytes(io.BytesIO(b"A" * 17), max_bytes=16, chunk_size=5)

    # 2. Minimal stub with no-arg `read()` still enforces max_bytes
    class _NoArgResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

    assert read_http_response_bytes(_NoArgResp(b"hello"), max_bytes=5) == b"hello"
    with pytest.raises(HTTPResponseTooLargeError):
        read_http_response_bytes(_NoArgResp(b"hello!"), max_bytes=5)

    # 3. SSE line reader enforces both per-line and cumulative byte limits (BytesIO & iterable)
    stream = io.BytesIO(b"data: 1\ndata: 2\n")
    assert list(iter_http_response_lines(stream, max_bytes=16, max_line_bytes=8)) == [
        b"data: 1\n",
        b"data: 2\n",
    ]
    with pytest.raises(HTTPResponseTooLargeError, match="line"):
        list(
            iter_http_response_lines(
                io.BytesIO(b"data: 123456789\n"), max_bytes=100, max_line_bytes=8
            )
        )
    with pytest.raises(HTTPResponseTooLargeError, match="stream"):
        list(
            iter_http_response_lines(
                io.BytesIO(b"1234\n5678\n90\n"), max_bytes=10, max_line_bytes=8
            )
        )

    class _IterOnlyResp:
        def __init__(self, lines: list[bytes]) -> None:
            self._lines = lines

        def __iter__(self) -> Iterator[bytes]:
            return iter(self._lines)

    assert list(
        iter_http_response_lines(
            _IterOnlyResp([b"a\n", b"b\n"]), max_bytes=4, max_line_bytes=2
        )
    ) == [
        b"a\n",
        b"b\n",
    ]
    with pytest.raises(HTTPResponseTooLargeError):
        list(
            iter_http_response_lines(
                _IterOnlyResp([b"toolong\n"]), max_bytes=100, max_line_bytes=4
            )
        )
    with pytest.raises(HTTPResponseTooLargeError):
        list(
            iter_http_response_lines(
                _IterOnlyResp([b"123\n", b"456\n"]), max_bytes=6, max_line_bytes=10
            )
        )


def test_all_five_http_readers_fail_fast_without_retrying_oversized_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTPResponseTooLargeError must fail fast with zero retries across runner and decision_model."""
    sleeps: list[float] = []
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(dm_mod.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(
        runner_mod,
        "read_http_response_bytes",
        lambda resp: read_http_response_bytes(resp, max_bytes=32, chunk_size=16),
    )
    monkeypatch.setattr(
        runner_mod,
        "iter_http_response_lines",
        lambda resp: iter_http_response_lines(resp, max_bytes=64, max_line_bytes=32),
    )
    monkeypatch.setattr(
        dm_mod,
        "read_http_response_bytes",
        lambda resp: read_http_response_bytes(resp, max_bytes=32, chunk_size=16),
    )

    attempts = {"n": 0}

    class _OversizedResp:
        status = 200
        headers: dict[str, str] = {}

        def __init__(self, body: bytes) -> None:
            self._buf = io.BytesIO(body)

        def __enter__(self) -> _OversizedResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def readline(self, n: int = -1) -> bytes:
            return self._buf.readline(n)

    def _fake_urlopen(req: Any, timeout: float = 120) -> _OversizedResp:
        attempts["n"] += 1
        return _OversizedResp(b"data: " + (b"x" * 100) + b"\n")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    with pytest.raises(HTTPResponseTooLargeError):
        _post_json_with_retry("https://api.example.com/v1/chat", {}, {}, max_retries=4)
    assert attempts["n"] == 1

    with pytest.raises(HTTPResponseTooLargeError):
        _post_sse_openai_with_retry(
            "https://api.example.com/v1/chat", {}, {}, max_retries=4
        )
    assert attempts["n"] == 2

    with pytest.raises(HTTPResponseTooLargeError):
        _post_sse_openai_responses_with_retry(
            "https://api.example.com/v1/responses", {}, {}, max_retries=4
        )
    assert attempts["n"] == 3

    with pytest.raises(HTTPResponseTooLargeError):
        _post_sse_anthropic_with_retry(
            "https://api.example.com/v1/messages", {}, {}, max_retries=4
        )
    assert attempts["n"] == 4

    jev = TypeSafeJevClient(
        api_key="k", base_url="https://api.example.com/v1/dm", max_retries=4
    )
    with pytest.raises(HTTPResponseTooLargeError):
        jev.ask({"p": 1}, {"q1": {"type": "noul"}})
    assert attempts["n"] == 5
    assert sleeps == []


def test_safe_urlopen_keepalive_pooling_stale_retry_redirect_and_proxy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify thread-local HTTP keep-alive reuse, early-close discard, stale retry, 3xx block, and proxy fallback."""
    close_pooled_connections()
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})

    created: list[Any] = []
    scripted_responses: list[Any] = []

    class _MockSock:
        def __init__(self) -> None:
            self._closed = False
            self.timeouts: list[float | None] = []

        def settimeout(self, t: float | None) -> None:
            self.timeouts.append(t)

    class _FakeHTTPResp:
        def __init__(
            self,
            status: int,
            body: bytes,
            *,
            reason: str = "OK",
            headers: dict[str, str] | None = None,
            will_close: bool = False,
        ) -> None:
            self.status = status
            self.reason = reason
            self.version = 11
            self.will_close = will_close
            self._buf = io.BytesIO(body)
            self.length: int | None = len(body)
            self._closed = False
            msg = Message()
            for k, v in (headers or {}).items():
                msg[k] = v
            self.headers = msg

        def isclosed(self) -> bool:
            return self._closed

        def read(self, amt: int | None = None) -> bytes:
            data = self._buf.read() if amt is None else self._buf.read(amt)
            if self._buf.tell() >= len(self._buf.getvalue()):
                self._closed = True
                self.length = 0
            return data

        def readline(self, limit: int = -1) -> bytes:
            line = self._buf.readline(limit)
            if self._buf.tell() >= len(self._buf.getvalue()):
                self._closed = True
                self.length = 0
            return line

        def close(self) -> None:
            self._closed = True

    class _FakeHTTPSConnection:
        def __init__(
            self,
            host: str,
            port: int = 443,
            timeout: float | None = None,
            context: Any = None,
        ) -> None:
            self.host = host
            self.port = port
            self.timeout = timeout
            self.context = context
            self.sock: _MockSock | None = None
            self.requests: list[tuple[str, str, dict[str, str]]] = []
            self.closed_count = 0
            created.append(self)

        def request(
            self,
            method: str,
            target: str,
            body: Any = None,
            headers: dict[str, str] | None = None,
        ) -> None:
            if self.sock is None:
                self.sock = _MockSock()
            self.requests.append((method, target, dict(headers or {})))

        def getresponse(self) -> Any:
            nxt = scripted_responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

        def close(self) -> None:
            self.closed_count += 1
            if self.sock is not None:
                self.sock._closed = True
            self.sock = None

    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeHTTPSConnection)

    try:
        # 1. Two consecutive requests reuse the same keep-alive connection
        scripted_responses.extend(
            [
                _FakeHTTPResp(200, b'{"step":1}'),
                _FakeHTTPResp(200, b'{"step":2}'),
            ]
        )
        req1 = urllib.request.Request(
            "https://api.example.com/v1/a", data=b"{}", method="POST"
        )
        with safe_urlopen(req1, timeout=10) as r1:
            assert read_http_response_bytes(r1) == b'{"step":1}'
        req2 = urllib.request.Request(
            "https://api.example.com/v1/b", data=b"{}", method="POST"
        )
        with safe_urlopen(req2, timeout=20) as r2:
            assert read_http_response_bytes(r2) == b'{"step":2}'

        assert len(created) == 1
        assert len(created[0].requests) == 2
        assert created[0].requests[0][2].get("Connection") == "keep-alive"
        assert created[0].sock is not None and 20 in created[0].sock.timeouts

        # 2. Stale pooled socket raising RemoteDisconnected retries ONCE on fresh connection
        scripted_responses.extend(
            [
                http.client.RemoteDisconnected("stale keep-alive"),
                _FakeHTTPResp(200, b'{"recovered":true}'),
            ]
        )
        with safe_urlopen(req2, timeout=15) as r3:
            assert read_http_response_bytes(r3) == b'{"recovered":true}'
        assert len(created) == 2
        assert created[0].closed_count == 1

        # 3. Fresh connection failure must NOT retry
        close_pooled_connections()
        scripted_responses.append(http.client.RemoteDisconnected("fresh failure"))
        with pytest.raises(http.client.RemoteDisconnected):
            safe_urlopen(req2, timeout=15)
        assert len(created) == 3

        # 4. Early close with unread body discards connection instead of pooling it
        scripted_responses.extend(
            [
                _FakeHTTPResp(200, b"unread body bytes"),
                _FakeHTTPResp(200, b"ok"),
            ]
        )
        with safe_urlopen("https://api.example.com/v1/stream", timeout=10):
            pass  # intentionally leave body unread
        assert created[-1].closed_count == 1
        with safe_urlopen("https://api.example.com/v1/next", timeout=10) as r4:
            assert read_http_response_bytes(r4) == b"ok"
        assert len(created) == 5

        # 5. Pooled mode still blocks 302 redirects and redacts src/target secrets
        scripted_responses.append(
            _FakeHTTPResp(
                302,
                b"",
                reason="Found",
                headers={"Location": "https://evil.example/steal?token=TGT_SECRET"},
            )
        )
        with pytest.raises(urllib.error.HTTPError) as redir_exc:
            safe_urlopen(
                "https://api.example.com/v1/redir?api_key=SRC_SECRET", timeout=10
            )
        err = redir_exc.value
        try:
            assert err.code == 302
            assert "redirect blocked" in str(err.reason).lower()
            assert "SRC_SECRET" not in str(err.reason)
            assert "TGT_SECRET" not in str(err.reason)
        finally:
            err.close()

        # 6. Proxy env triggers fallback to _build_opener
        opener_calls: list[str] = []

        class _FakeOpener:
            def open(self, req: Any, timeout: float | None = None) -> str:
                opener_calls.append(str(req))
                return "PROXY_OK"

        monkeypatch.setattr(
            urllib.request, "getproxies", lambda: {"https": "http://proxy.local:8080"}
        )
        monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _h: False)
        monkeypatch.setattr(http_sec_mod, "_build_opener", lambda **kw: _FakeOpener())
        assert (
            safe_urlopen("https://api.example.com/v1/proxied", timeout=5) == "PROXY_OK"
        )
        assert opener_calls == ["https://api.example.com/v1/proxied"]
    finally:
        close_pooled_connections()


def test_ping_indexnow_uses_safe_urlopen_bounded_read_and_closes_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """scripts/ping_indexnow.py must disable redirects, cap body reads at 64 KiB, and close HTTPError."""
    mod = _load_script_module("ping_indexnow.py")
    seen_kwargs: list[dict[str, Any]] = []

    class _SmallResp:
        status = 202

        def __init__(self) -> None:
            self._buf = io.BytesIO(b"accepted")

        def __enter__(self) -> _SmallResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

    def _fake_safe_urlopen(req: Any, **kwargs: Any) -> Any:
        seen_kwargs.append(dict(kwargs))
        return _SmallResp()

    monkeypatch.setattr(mod, "safe_urlopen", _fake_safe_urlopen)
    status, body = mod.submit_indexnow(
        {"host": "example.org", "key": "abc", "urlList": []}
    )
    assert (status, body) == (202, "accepted")
    assert seen_kwargs[0]["allow_redirects"] is False
    assert seen_kwargs[0]["allow_insecure_http"] is False

    # Oversized 200 body > 65536 bytes fails fast with HTTPResponseTooLargeError
    class _HugeResp:
        status = 200

        def __init__(self) -> None:
            self._buf = io.BytesIO(b"X" * 70000)

        def __enter__(self) -> _HugeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

    monkeypatch.setattr(mod, "safe_urlopen", lambda req, **kw: _HugeResp())
    with pytest.raises(HTTPResponseTooLargeError):
        mod.submit_indexnow({"host": "example.org", "key": "abc", "urlList": []})

    # HTTPError (e.g., blocked 302) is redacted and closed via read_http_error_detail
    closed_flag = {"closed": False}

    class _TrackFP(io.BytesIO):
        def close(self) -> None:
            closed_flag["closed"] = True
            super().close()

    def _raise_302(req: Any, **kw: Any) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            302,
            "HTTP 302 redirect blocked",
            hdrs=Message(),
            fp=_TrackFP(b""),
        )

    monkeypatch.setattr(mod, "safe_urlopen", _raise_302)
    code, err_text = mod.submit_indexnow(
        {"host": "example.org", "key": "abc", "urlList": []}
    )
    assert code == 302
    assert "redirect blocked" in err_text.lower()
    assert closed_flag["closed"] is True


def test_openrouter_host_check_hardening_and_cli_preflight_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_is_openrouter_host and resolve_llm_api_key must prevent substring-spoofed key routing."""
    assert _is_openrouter_host("https://openrouter.ai/api/v1") is True
    assert _is_openrouter_host("https://openrouter.ai./api/v1") is True
    assert _is_openrouter_host("https://api.openrouter.ai./v1") is True
    assert _is_openrouter_host("https://evil.example.com/openrouter.ai/v1") is False
    assert _is_openrouter_host("https://openrouter.ai.evil.com/v1") is False
    assert _is_openrouter_host("https://evil.example.com/v1?ref=openrouter.ai") is False
    assert _is_openrouter_host("https://bad[::1/v1") is False

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-secret-key")

    key_spoof_path, _ = cli_preflight_mod.resolve_llm_api_key(
        "openai", base_url="https://evil.example.com/openrouter.ai/v1"
    )
    assert key_spoof_path == "sk-oai-secret-key"

    key_spoof_suffix, _ = cli_preflight_mod.resolve_llm_api_key(
        "openai", base_url="https://openrouter.ai.evil.com/v1"
    )
    assert key_spoof_suffix == "sk-oai-secret-key"

    key_legit_dot, _ = cli_preflight_mod.resolve_llm_api_key(
        "openai", base_url="https://openrouter.ai./api/v1"
    )
    assert key_legit_dot == "sk-or-secret-key"


def test_redact_http_error_text_covers_extended_provider_tokens_typesafe_and_pem_blocks() -> (
    None
):
    """L8 #3: redact_http_error_text and read_http_error_detail must scrub extended provider tokens,
    TYPESAFE_API_KEY assignments, and complete or truncated PEM/PGP private key blocks."""
    tokens = [
        "hf_abcdefghijklmnopqrstuvwxyz1234",
        "pplx-1234567890abcdefghijklmnop",
        "xai-1234567890abcdefghijklmnop",
        "gsk_1234567890abcdefghijklmnop",
        "ASIAIOSFODNN7EXAMPLE",
        "xoxb-1234567890-abcdef123456",
        "xoxp-9876543210-fedcba654321",
        "xoxa-1111111111-aaaaaa111111",
        "xoxr-2222222222-bbbbbb222222",
        "xoxs-3333333333-cccccc333333",
        "sk_live_0123456789abcdef012345",
        "pk_test_0123456789abcdef012345",
        "rk_live_0123456789abcdef012345",
        "nvapi-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
        "glpat-1234567890abcdefghij",
        "gloas-1234567890abcdefghij",
        "glrt-t1_1234567890abcdefghij",
        "gldt-1234567890abcdefghij",
        "glcbt-64_1234567890abcdefghij",
        "glft-1234567890abcdefghij",
        "glsoat-1234567890abcdefghij",
        "glptt-1234567890abcdef1234567890abcdef",
    ]
    for tok in tokens:
        msg = f"Upstream rejected credential {tok} for request_id=req_123"
        redacted = redact_http_error_text(msg)
        assert tok not in redacted
        assert (
            redacted == "Upstream rejected credential REDACTED for request_id=req_123"
        )

    # TYPESAFE_API_KEY in bare, single/double-quoted, and JSON forms
    ts_secret = "ts_super_secret_token_98765"
    for raw_ts in (
        f"env TYPESAFE_API_KEY={ts_secret} failed",
        f'env TYPESAFE_API_KEY="{ts_secret}" failed',
        f"env TYPESAFE_API_KEY='{ts_secret}' failed",
        json.dumps({"TYPESAFE_API_KEY": ts_secret, "error": "unauthorized"}),
    ):
        cleaned = redact_http_error_text(raw_ts)
        assert ts_secret not in cleaned
        assert "REDACTED" in cleaned
        if raw_ts.startswith("{"):
            parsed = json.loads(cleaned)
            assert parsed["TYPESAFE_API_KEY"] == "REDACTED"
            assert parsed["error"] == "unauthorized"

    # Complete multiline PEM, PGP private key block, JSON-escaped PEM, and truncated PEM
    # (constructed dynamically so synthetic fixtures do not trip detect-private-key hooks)
    pem_begin = "-----BEGIN "
    pem_end = "-----END "
    rsa_pem = (
        f"{pem_begin}RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEAtestSecretKeyBody12345\n"
        f"{pem_end}RSA PRIVATE KEY-----"
    )
    pgp_pem = (
        f"{pem_begin}PGP PRIVATE KEY BLOCK-----\n"
        "lQOYBGtestPgpSecretBody67890\n"
        f"{pem_end}PGP PRIVATE KEY BLOCK-----"
    )
    trunc_pem = (
        f"{pem_begin}OPENSSH PRIVATE KEY-----\n"
        "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQ"
    )
    json_escaped_pem = json.dumps({"error": rsa_pem, "status": 401})

    for pem_sample, secret_fragment in (
        (f"bad cert: {rsa_pem} (status 401)", "MIIEpAIBAAKCAQEAtestSecretKeyBody12345"),
        (f"pgp: {pgp_pem} done", "lQOYBGtestPgpSecretBody67890"),
        (f"truncated: {trunc_pem}", "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQ"),
        (json_escaped_pem, "MIIEpAIBAAKCAQEAtestSecretKeyBody12345"),
    ):
        redacted_pem = redact_http_error_text(pem_sample)
        assert secret_fragment not in redacted_pem
        assert "PRIVATE KEY" not in redacted_pem
        assert "REDACTED" in redacted_pem
        if pem_sample.startswith("{"):
            parsed_pem = json.loads(redacted_pem)
            assert parsed_pem["error"] == "REDACTED"
            assert parsed_pem["status"] == 401

    # Also verify read_http_error_detail redacts extended tokens before truncation
    spanning_tok = "nvapi-SpanningBoundarySecretKey0123456789abcd"
    body = ("X" * 490) + " " + spanning_tok + " tail"
    exc = urllib.error.HTTPError(
        "https://api.example.com/v1/chat",
        401,
        "Unauthorized",
        hdrs=None,
        fp=io.BytesIO(body.encode("utf-8")),
    )
    detail = read_http_error_detail(exc, max_chars=500)
    assert len(detail) <= 500
    assert "nvapi-" not in detail
    assert "SpanningBoundary" not in detail
