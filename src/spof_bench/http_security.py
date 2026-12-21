"""Outbound HTTP transport security helpers for SPOF-Bench (stdlib-only).

Provides:
  - `redact_url`: strip URL userinfo (`user:pass@`) and mask sensitive query parameters.
  - `sanitize_endpoint_url`: strip URL userinfo, query strings, and fragments for metadata/export.
  - `is_local_host`: identify loopback / local hosts permitted over plaintext HTTP by default.
  - `validate_url`: enforce HTTP(S)-only schemes, non-empty hostnames, and HTTPS-by-default
    for non-local hosts unless `allow_insecure_http=True`.
  - `HTTPResponseTooLargeError`, `read_http_response_bytes`, `iter_http_response_lines`:
    bounded HTTP response body and SSE line readers enforcing cumulative and per-line caps.
  - `_NoRedirectHandler` / `safe_urlopen`: disable automatic HTTP 3xx redirect following
    by default so secret headers (`Authorization`, `x-api-key`, `x-goog-api-key`) are never
    forwarded to redirect targets, reuse thread-local HTTP(S) keep-alive connections via
    `http.client`, fall back to `ProxyHandler` when proxies are configured, and still honor
    monkeypatched `urllib.request.urlopen`.
  - `extract_header_secrets`: extract credential values from sensitive outgoing request headers.
  - `redact_http_error_text`: scrub explicit request secrets, URL userinfo/query secrets,
    bearer tokens, JSON/plain sensitive key-value pairs, and common API key patterns.
  - `filter_response_headers`: keep allowlisted response header prefixes (plus `Retry-After`)
    while excluding sensitive header names.
  - `read_http_error_detail`: safely read a bounded buffer from `HTTPError`, redact secrets
    across the full bounded buffer BEFORE truncating to `max_chars`, and preserve `exc.reason`
    on empty bodies and 3xx without leaking sockets.
"""

from __future__ import annotations

import http.client
import re
import select
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_HTTP_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_MAX_SSE_LINE_BYTES = 2 * 1024 * 1024  # 2 MiB
_DEFAULT_HTTP_READ_CHUNK_BYTES = 65536
_POOL_MAX_CONNECTIONS_PER_THREAD = 16
_POOL_IDLE_TTL_SECONDS = 60.0
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})


class HTTPResponseTooLargeError(ValueError):
    """Raised when an HTTP response body or SSE line exceeds configured size limits."""


_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "secret",
        "auth",
        "password",
        "sig",
    }
)

_LOCAL_HOSTS = frozenset(
    {
        "localhost",
        "127.0.0.1",
        "::1",
        "0.0.0.0",
        "host.docker.internal",
    }
)

_SENSITIVE_HEADER_SUBSTRINGS = (
    "key",
    "token",
    "auth",
    "secret",
    "cookie",
    "password",
    "sig",
)
_MIN_SECRET_REDACT_LEN = 4
_DEFAULT_ERROR_BODY_READ_BYTES = 8192

_SENSITIVE_QUERY_KEY_PATTERN = "|".join(
    re.escape(k) for k in sorted(_SENSITIVE_QUERY_KEYS, key=len, reverse=True)
)
_USERINFO_FALLBACK_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/?#\s]+@")
_SENSITIVE_QUERY_FALLBACK_RE = re.compile(
    rf"([?&](?:{_SENSITIVE_QUERY_KEY_PATTERN})=)[^&#]*",
    re.IGNORECASE,
)

_TEXT_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/?#\s'\"<>]+@")
_TEXT_SENSITIVE_QUERY_RE = re.compile(
    r"([?&](?:" + _SENSITIVE_QUERY_KEY_PATTERN + r")=)[^&#\s'\"\)\]}<>]+",
    re.IGNORECASE,
)
_TEXT_BEARER_RE = re.compile(r"(\bBearer\s+)[^\s'\",;}\])]+", re.IGNORECASE)
_SENSITIVE_KV_KEY_PATTERN = (
    r"(?:typesafe[_-]?)?api[_-]?key|access[_-]?token|auth[_-]?token|"
    r"x[_-]api[_-]key|x[_-]goog[_-]api[_-]key|"
    r"(?:proxy-)?authorization|client[_-]?secret|password"
)
_TEXT_KEY_VALUE_RE = re.compile(
    rf"""(?P<prefix>(?:\\?["'])?\b(?:{_SENSITIVE_KV_KEY_PATTERN})\b(?:\\?["'])?\s*[:=]\s*)"""
    r"""(?:"""
    r"""(?P<edq>\\")(?:[^"\\\r\n]|\\\\.)+\\"|"""
    r"""(?P<dq>")(?:\\.|[^"\\\r\n])+"|"""
    r"""(?P<sq>')(?:\\.|[^'\\\r\n])+'|"""
    r"""(?P<scheme>(?:Basic|Bearer|Token|Digest|ApiKey)\s+)[^\s'",;}\])]+|"""
    r"""(?P<bare>[A-Za-z0-9._~+/=-]{8,})"""
    r""")""",
    re.IGNORECASE,
)
_TEXT_COMMON_KEY_RES = (
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
        r"(?:[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
        r"|(?:\s|\\n|[A-Za-z0-9+/=:-])*)"
    ),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bpplx-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[0-9A-Za-z]{16,}\b"),
    re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgl(?:pat|oas|rt|dt|cbt|ft|soat|ptt)-[A-Za-z0-9_.-]{16,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
)

# Captured at import time so `safe_urlopen` can detect and honor test monkeypatches
# targeting `urllib.request.urlopen`.
_STDLIB_URLOPEN = urllib.request.urlopen


def redact_url(url: str) -> str:
    """Strip URL userinfo (`user:pass@`) and mask sensitive query params before logging/raising."""
    if not isinstance(url, str):
        url = str(url)
    try:
        parts = urllib.parse.urlsplit(url)
        netloc = parts.netloc
        has_userinfo = "@" in netloc
        if has_userinfo:
            netloc = netloc.rsplit("@", 1)[1]

        if not parts.query:
            if not has_userinfo:
                return url
            return urllib.parse.urlunsplit(
                (parts.scheme, netloc, parts.path, "", parts.fragment)
            )

        pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        redacted_pairs = [
            (k, "REDACTED" if k.lower() in _SENSITIVE_QUERY_KEYS else v)
            for k, v in pairs
        ]
        new_query = urllib.parse.urlencode(redacted_pairs)
        return urllib.parse.urlunsplit(
            (parts.scheme, netloc, parts.path, new_query, parts.fragment)
        )
    except Exception:
        safe = _USERINFO_FALLBACK_RE.sub(r"\1", url)
        return _SENSITIVE_QUERY_FALLBACK_RE.sub(r"\1REDACTED", safe)


def sanitize_endpoint_url(url: str) -> str:
    """Return only `scheme://host[:port]/path`, stripping userinfo, query strings, and fragments."""
    if not isinstance(url, str):
        url = str(url)
    try:
        parts = urllib.parse.urlsplit(url)
        netloc = parts.netloc
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[1]
        return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        safe = _USERINFO_FALLBACK_RE.sub(r"\1", url)
        return re.split(r"[?#]", safe, maxsplit=1)[0]


def is_local_host(host: str | None) -> bool:
    """Return True if *host* identifies a local / loopback endpoint permitted over plain HTTP."""
    if not host or not isinstance(host, str):
        return False
    normalized = host.strip().lower()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if normalized.endswith("."):
        normalized = normalized[:-1]
    if not normalized:
        return False
    if normalized in _LOCAL_HOSTS:
        return True
    if (
        normalized.endswith(".local")
        and len(normalized) > len(".local")
        and not normalized.startswith(".")
    ):
        return True
    return False


def validate_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """Validate an outbound HTTP(S) URL before any network I/O.

    Rules:
      - Always rejects non-HTTP(S) schemes (`file://`, `ftp://`, `data:`, etc.),
        control characters, malformed ports, and missing hostnames with `ValueError`.
      - Allows `https://` for any host.
      - Allows `http://` without opt-in only for local hosts (`is_local_host`), or for
        any host when `allow_insecure_http=True`.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Invalid URL: expected a non-empty string.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError(
            f"Invalid URL containing control characters: {redact_url(url)!r}"
        )

    safe = redact_url(url)
    try:
        parts = urllib.parse.urlsplit(url)
        # Validate port syntax/range eagerly (urlsplit defers port parsing until accessed).
        _ = parts.port
    except ValueError as exc:
        raise ValueError(f"Malformed URL {safe!r}: {exc}") from exc

    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported URL scheme {parts.scheme!r} in {safe!r}; "
            f"only 'https' and 'http' are permitted."
        )

    hostname = parts.hostname
    if not hostname:
        raise ValueError(f"Invalid URL missing hostname: {safe!r}")

    if scheme == "http" and not is_local_host(hostname) and not allow_insecure_http:
        raise ValueError(
            f"Refusing insecure plaintext HTTP URL {safe!r} for non-local host {hostname!r}. "
            f"Use https:// or explicitly opt in with allow_insecure_http=True (--allow-insecure-http)."
        )

    return url


class _RedactingDefaultErrorHandler(urllib.request.HTTPDefaultErrorHandler):
    """Raise `HTTPError` with a redacted URL so secrets never leak via exception strings."""

    def http_error_default(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        hdrs: Any,
    ) -> Any:
        raise urllib.error.HTTPError(redact_url(req.full_url), code, msg, hdrs, fp)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP 301/302/303/307/308 redirects so auth headers are never forwarded."""

    def _reject_redirect(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        safe_src = redact_url(req.full_url)
        reason = _format_blocked_redirect_reason(safe_src, code, headers)
        raise urllib.error.HTTPError(safe_src, code, reason, headers, fp)

    http_error_301 = _reject_redirect
    http_error_302 = _reject_redirect
    http_error_303 = _reject_redirect
    http_error_307 = _reject_redirect
    http_error_308 = _reject_redirect

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        self._reject_redirect(req, fp, code, msg, headers)
        return None


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Optional opt-in redirect handler that still enforces URL validation on targets."""

    def __init__(self, *, allow_insecure_http: bool = False) -> None:
        self._allow_insecure_http = allow_insecure_http

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_url(newurl, allow_insecure_http=self._allow_insecure_http)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_opener(
    *,
    allow_redirects: bool = False,
    allow_insecure_http: bool = False,
    context: ssl.SSLContext | None = None,
) -> urllib.request.OpenerDirector:
    """Build an HTTP(S)-only opener without file/ftp/data handlers."""
    opener = urllib.request.OpenerDirector()
    redirect_handler: urllib.request.BaseHandler = (
        _ValidatingRedirectHandler(allow_insecure_http=allow_insecure_http)
        if allow_redirects
        else _NoRedirectHandler()
    )
    handlers: list[urllib.request.BaseHandler] = [
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        _RedactingDefaultErrorHandler(),
        redirect_handler,
        urllib.request.HTTPErrorProcessor(),
    ]
    if hasattr(urllib.request, "HTTPSHandler"):
        handlers.append(urllib.request.HTTPSHandler(context=context))
    for handler in handlers:
        opener.add_handler(handler)
    return opener


_PoolKey = tuple[str, str, int, int]


@dataclass
class _PooledConnEntry:
    conn: http.client.HTTPConnection
    last_used: float
    context: ssl.SSLContext | None


_POOL_LOCAL = threading.local()


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _to_bytes(chunk: Any) -> bytes:
    if isinstance(chunk, bytes):
        return chunk
    if isinstance(chunk, bytearray):
        return bytes(chunk)
    if isinstance(chunk, memoryview):
        return chunk.tobytes()
    if isinstance(chunk, str):
        return chunk.encode("utf-8")
    return bytes(chunk) if chunk else b""


def read_http_response_bytes(
    resp: Any,
    *,
    max_bytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
    chunk_size: int = _DEFAULT_HTTP_READ_CHUNK_BYTES,
) -> bytes:
    """Read an HTTP response body in bounded chunks, raising `HTTPResponseTooLargeError` on overflow.

    Preserves a `TypeError` fallback for minimal test stubs defining `def read(self) -> bytes:`
    while still enforcing `max_bytes`.
    """
    _validate_positive_int("max_bytes", max_bytes)
    _validate_positive_int("chunk_size", chunk_size)

    chunks: list[bytes] = []
    total = 0
    while True:
        to_read = min(chunk_size, max_bytes - total + 1)
        try:
            raw_chunk = resp.read(to_read)
        except TypeError:
            if chunks:
                break
            raw_all = _to_bytes(resp.read())
            if len(raw_all) > max_bytes:
                raise HTTPResponseTooLargeError(
                    f"HTTP response body exceeds maximum allowed size of {max_bytes} bytes"
                ) from None
            return raw_all
        if not raw_chunk:
            break
        chunk = _to_bytes(raw_chunk)
        total += len(chunk)
        if total > max_bytes:
            raise HTTPResponseTooLargeError(
                f"HTTP response body exceeds maximum allowed size of {max_bytes} bytes"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def iter_http_response_lines(
    resp: Any,
    *,
    max_bytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
    max_line_bytes: int = DEFAULT_MAX_SSE_LINE_BYTES,
) -> Iterator[bytes]:
    """Yield lines from an HTTP/SSE stream enforcing both per-line and cumulative byte limits."""
    _validate_positive_int("max_bytes", max_bytes)
    _validate_positive_int("max_line_bytes", max_line_bytes)

    total = 0
    readline_fn = getattr(resp, "readline", None)
    if callable(readline_fn):
        while True:
            remaining = max_bytes - total
            line_limit = min(max_line_bytes + 1, remaining + 1)
            try:
                raw_line = readline_fn(line_limit)
            except TypeError:
                raw_line = readline_fn()
            if not raw_line:
                break
            line = _to_bytes(raw_line)
            if len(line) > max_line_bytes:
                raise HTTPResponseTooLargeError(
                    f"HTTP SSE line exceeds maximum allowed size of {max_line_bytes} bytes"
                )
            total += len(line)
            if total > max_bytes:
                raise HTTPResponseTooLargeError(
                    f"HTTP response stream exceeds maximum allowed size of {max_bytes} bytes"
                )
            yield line
        return

    for raw_line in resp:
        line = _to_bytes(raw_line)
        if len(line) > max_line_bytes:
            raise HTTPResponseTooLargeError(
                f"HTTP SSE line exceeds maximum allowed size of {max_line_bytes} bytes"
            )
        total += len(line)
        if total > max_bytes:
            raise HTTPResponseTooLargeError(
                f"HTTP response stream exceeds maximum allowed size of {max_bytes} bytes"
            )
        yield line


def _get_thread_pool() -> dict[_PoolKey, _PooledConnEntry]:
    pool: dict[_PoolKey, _PooledConnEntry] | None = getattr(
        _POOL_LOCAL, "connections", None
    )
    if pool is None:
        pool = {}
        _POOL_LOCAL.connections = pool
    return pool


def close_pooled_connections() -> None:
    """Close and discard all cached keep-alive HTTP(S) connections for the current thread."""
    pool = _get_thread_pool()
    entries = list(pool.values())
    pool.clear()
    for entry in entries:
        try:
            entry.conn.close()
        except Exception:
            pass


def _is_connection_healthy(
    entry: _PooledConnEntry,
    *,
    now: float,
    context: ssl.SSLContext | None,
) -> bool:
    if entry.context is not context:
        return False
    if (now - entry.last_used) > _POOL_IDLE_TTL_SECONDS:
        return False
    sock = getattr(entry.conn, "sock", None)
    if sock is None:
        return False
    if isinstance(sock, socket.socket):
        try:
            fd = sock.fileno()
        except Exception:
            return False
        if fd < 0:
            return False
        try:
            readable, _, errored = select.select([sock], [], [sock], 0.0)
            if readable or errored:
                return False
        except (OSError, ValueError):
            return False
        return True
    return not bool(getattr(sock, "_closed", False))


def _checkout_connection(
    scheme: str,
    host: str,
    port: int,
    *,
    pool_key: _PoolKey,
    timeout: float | None,
    context: ssl.SSLContext | None,
) -> tuple[http.client.HTTPConnection, bool]:
    pool = _get_thread_pool()
    eff_timeout = socket.getdefaulttimeout() if timeout is None else timeout
    conn_ctx = context if scheme == "https" else None

    entry = pool.pop(pool_key, None)
    if entry is not None:
        if _is_connection_healthy(entry, now=time.monotonic(), context=conn_ctx):
            entry.conn.timeout = eff_timeout
            sock = getattr(entry.conn, "sock", None)
            if sock is not None and hasattr(sock, "settimeout"):
                try:
                    sock.settimeout(eff_timeout)
                    return entry.conn, True
                except OSError:
                    pass
            else:
                return entry.conn, True
        try:
            entry.conn.close()
        except Exception:
            pass

    if scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host,
            port=port,
            timeout=eff_timeout,
            context=context,
        )
    else:
        conn = http.client.HTTPConnection(
            host,
            port=port,
            timeout=eff_timeout,
        )
    return conn, False


def _checkin_connection(
    pool_key: _PoolKey,
    conn: http.client.HTTPConnection,
    *,
    context: ssl.SSLContext | None,
) -> None:
    pool = _get_thread_pool()
    old = pool.pop(pool_key, None)
    if old is not None and old.conn is not conn:
        try:
            old.conn.close()
        except Exception:
            pass
    while len(pool) >= _POOL_MAX_CONNECTIONS_PER_THREAD:
        oldest_key = next(iter(pool))
        evicted = pool.pop(oldest_key)
        try:
            evicted.conn.close()
        except Exception:
            pass
    pool[pool_key] = _PooledConnEntry(
        conn=conn,
        last_used=time.monotonic(),
        context=context,
    )


def _should_use_proxy(scheme: str, host: str) -> bool:
    proxies = urllib.request.getproxies()
    if not proxies:
        return False
    if scheme not in proxies and "all" not in proxies:
        return False
    try:
        if urllib.request.proxy_bypass(host):
            return False
    except Exception:
        pass
    return True


def _format_blocked_redirect_reason(safe_src: str, code: int, headers: Any) -> str:
    location = None
    if headers is not None:
        location = headers.get("Location") or headers.get("URI")
    if location:
        safe_target = redact_url(str(location))
        return (
            f"HTTP {code} redirect blocked ({safe_src} -> {safe_target}); "
            f"automatic redirects are disabled to prevent credential leakage"
        )
    return (
        f"HTTP {code} redirect blocked ({safe_src}); "
        f"automatic redirects are disabled to prevent credential leakage"
    )


class _PooledHTTPResponse:
    """`urllib`-compatible response wrapper returning clean keep-alive sockets to the thread pool."""

    def __init__(
        self,
        *,
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        pool_key: _PoolKey,
        context: ssl.SSLContext | None,
        url: str,
        client_wants_close: bool,
    ) -> None:
        self._conn = conn
        self._resp = resp
        self._pool_key = pool_key
        self._context = context
        self._client_wants_close = client_wants_close
        self._released = False
        self._discard = False

        self.status = int(resp.status)
        self.code = int(resp.status)
        self.reason = resp.reason
        self.headers = resp.headers
        self.msg = resp.headers
        self.version = resp.version
        self.url = url

    @property
    def closed(self) -> bool:
        return self._released

    def isclosed(self) -> bool:
        return self._released or self._resp.isclosed()

    def readable(self) -> bool:
        return True

    def geturl(self) -> str:
        return self.url

    def info(self) -> Any:
        return self.headers

    def getcode(self) -> int:
        return self.status

    def read(self, amt: int | None = None) -> bytes:
        try:
            return self._resp.read() if amt is None else self._resp.read(amt)
        except Exception:
            self._discard = True
            raise

    def readline(self, limit: int = -1) -> bytes:
        try:
            return self._resp.readline(limit)
        except Exception:
            self._discard = True
            raise

    def __iter__(self) -> Iterator[bytes]:
        while True:
            line = self.readline()
            if not line:
                break
            yield line

    def close(self) -> None:
        if self._released:
            return
        self._released = True
        reusable = (
            not self._discard
            and not self._client_wants_close
            and not bool(getattr(self._resp, "will_close", True))
        )
        if reusable and not self._resp.isclosed():
            if getattr(self._resp, "length", None) == 0:
                try:
                    self._resp.read()
                except Exception:
                    reusable = False
        if (
            reusable
            and self._resp.isclosed()
            and getattr(self._conn, "sock", None) is not None
        ):
            _checkin_connection(self._pool_key, self._conn, context=self._context)
            return
        try:
            self._resp.close()
        except Exception:
            pass
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> _PooledHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _pooled_urlopen(
    req_or_url: urllib.request.Request | str,
    raw_url: str,
    *,
    timeout: float | None,
    allow_insecure_http: bool,
    allow_redirects: bool,
    context: ssl.SSLContext | None,
) -> Any:
    parts = urllib.parse.urlsplit(raw_url)
    scheme = parts.scheme.lower()
    host = parts.hostname or ""
    port = parts.port or (443 if scheme == "https" else 80)

    body = req_or_url.data if isinstance(req_or_url, urllib.request.Request) else None
    non_bytes_body = body is not None and not isinstance(
        body, (bytes, bytearray, memoryview)
    )
    if allow_redirects or non_bytes_body or _should_use_proxy(scheme, host):
        opener = _build_opener(
            allow_redirects=allow_redirects,
            allow_insecure_http=allow_insecure_http,
            context=context,
        )
        if timeout is None:
            return opener.open(req_or_url)
        return opener.open(req_or_url, timeout=timeout)

    target = parts.path or "/"
    if parts.query:
        target = f"{target}?{parts.query}"

    if isinstance(req_or_url, urllib.request.Request):
        method = req_or_url.get_method().upper()
        send_headers = dict(req_or_url.header_items())
    else:
        method = "GET"
        send_headers = {}

    lower_to_key = {k.lower(): k for k in send_headers}
    conn_hdr_key = lower_to_key.get("connection")
    if conn_hdr_key is None:
        send_headers["Connection"] = "keep-alive"
        client_wants_close = False
    else:
        client_wants_close = "close" in str(send_headers[conn_hdr_key]).lower()
    if "user-agent" not in lower_to_key:
        urllib_ver = getattr(urllib.request, "__version__", "3")
        send_headers["User-Agent"] = f"Python-urllib/{urllib_ver}"

    conn_ctx = context if scheme == "https" else None
    pool_key: _PoolKey = (
        scheme,
        host.lower(),
        port,
        0 if conn_ctx is None else id(conn_ctx),
    )
    idempotent = method in ("GET", "HEAD", "OPTIONS", "PUT", "DELETE")

    conn: http.client.HTTPConnection | None = None
    resp: http.client.HTTPResponse | None = None
    for attempt in range(2):
        conn, reused = _checkout_connection(
            scheme,
            host,
            port,
            pool_key=pool_key,
            timeout=timeout,
            context=conn_ctx,
        )
        try:
            conn.request(method, target, body=body, headers=send_headers)
            resp = conn.getresponse()
            break
        except (
            http.client.RemoteDisconnected,
            http.client.CannotSendRequest,
            http.client.ResponseNotReady,
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
        ) as exc:
            try:
                conn.close()
            except Exception:
                pass
            if reused and attempt == 0:
                continue
            if isinstance(exc, http.client.HTTPException):
                raise
            raise urllib.error.URLError(exc) from exc
        except (http.client.BadStatusLine, EOFError) as exc:
            try:
                conn.close()
            except Exception:
                pass
            if reused and idempotent and attempt == 0:
                continue
            if isinstance(exc, http.client.HTTPException):
                raise
            raise urllib.error.URLError(exc) from exc
        except OSError as exc:
            try:
                conn.close()
            except Exception:
                pass
            raise urllib.error.URLError(exc) from exc
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            raise

    assert conn is not None and resp is not None
    safe_src = redact_url(raw_url)
    wrapped = _PooledHTTPResponse(
        conn=conn,
        resp=resp,
        pool_key=pool_key,
        context=conn_ctx,
        url=safe_src,
        client_wants_close=client_wants_close,
    )
    code = wrapped.status
    if 200 <= code < 300:
        return wrapped
    if code in _REDIRECT_STATUS_CODES:
        reason = _format_blocked_redirect_reason(safe_src, code, wrapped.headers)
        raise urllib.error.HTTPError(safe_src, code, reason, wrapped.headers, wrapped)  # type: ignore[arg-type]
    raise urllib.error.HTTPError(
        safe_src,
        code,
        wrapped.reason,
        wrapped.headers,
        wrapped,  # type: ignore[arg-type]
    )


def safe_urlopen(
    req_or_url: urllib.request.Request | str,
    timeout: float | None = None,
    *,
    allow_insecure_http: bool = False,
    allow_redirects: bool = False,
    context: ssl.SSLContext | None = None,
) -> Any:
    """Validate URL and open via a hardened HTTP(S)-only keep-alive client with redirects disabled.

    Honors monkeypatched `urllib.request.urlopen` (after URL validation) so unit tests
    stubbing `urllib.request.urlopen` continue to work seamlessly.
    """
    raw_url = (
        req_or_url.full_url
        if isinstance(req_or_url, urllib.request.Request)
        else str(req_or_url)
    )
    validate_url(raw_url, allow_insecure_http=allow_insecure_http)

    if urllib.request.urlopen is not _STDLIB_URLOPEN:
        if context is not None:
            if timeout is None:
                return urllib.request.urlopen(req_or_url, context=context)
            return urllib.request.urlopen(req_or_url, timeout=timeout, context=context)
        if timeout is None:
            return urllib.request.urlopen(req_or_url)
        return urllib.request.urlopen(req_or_url, timeout=timeout)

    return _pooled_urlopen(
        req_or_url,
        raw_url,
        timeout=timeout,
        allow_insecure_http=allow_insecure_http,
        allow_redirects=allow_redirects,
        context=context,
    )


def _replace_kv_secret(match: re.Match[str]) -> str:
    prefix = match.group("prefix")
    if match.group("edq"):
        return f'{prefix}\\"REDACTED\\"'
    if match.group("dq"):
        return f'{prefix}"REDACTED"'
    if match.group("sq"):
        return f"{prefix}'REDACTED'"
    if match.group("scheme"):
        return f"{prefix}{match.group('scheme')}REDACTED"
    return f"{prefix}REDACTED"


def extract_header_secrets(headers: dict[str, str] | None) -> list[str]:
    """Extract credential values from outgoing request headers for error redaction."""
    if not headers:
        return []
    secrets: list[str] = []
    for key, val in headers.items():
        if not isinstance(key, str) or not isinstance(val, str):
            continue
        kl = key.strip().lower()
        if not any(s in kl for s in _SENSITIVE_HEADER_SUBSTRINGS):
            continue
        raw = val.strip()
        if not raw:
            continue
        if kl in ("authorization", "proxy-authorization") and " " in raw:
            _, cred = raw.split(None, 1)
            cred = cred.strip()
            if len(cred) >= _MIN_SECRET_REDACT_LEN:
                secrets.append(cred)
            if len(raw) >= _MIN_SECRET_REDACT_LEN:
                secrets.append(raw)
        elif len(raw) >= _MIN_SECRET_REDACT_LEN:
            secrets.append(raw)
    return secrets


def redact_http_error_text(text: str, *, secrets: Iterable[str] = ()) -> str:
    """Scrub explicit request secrets, bearer tokens, query/JSON secrets, and common API keys."""
    out = text if isinstance(text, str) else str(text)
    if not out:
        return out

    clean_secrets = sorted(
        {
            s.strip()
            for s in secrets
            if isinstance(s, str) and len(s.strip()) >= _MIN_SECRET_REDACT_LEN
        },
        key=len,
        reverse=True,
    )
    for secret in clean_secrets:
        out = out.replace(secret, "REDACTED")

    out = _TEXT_URL_USERINFO_RE.sub(r"\1", out)
    out = _TEXT_SENSITIVE_QUERY_RE.sub(r"\1REDACTED", out)
    out = _TEXT_BEARER_RE.sub(r"\1REDACTED", out)
    out = _TEXT_KEY_VALUE_RE.sub(_replace_kv_secret, out)
    for pattern in _TEXT_COMMON_KEY_RES:
        out = pattern.sub("REDACTED", out)
    return out


def filter_response_headers(
    resp_headers: dict[str, str],
    allowed_prefixes: tuple[str, ...],
) -> dict[str, str]:
    """Keep allowlisted response header prefixes (plus Retry-After) while excluding sensitive headers."""
    filtered: dict[str, str] = {}
    for k, v in resp_headers.items():
        kl = k.lower()
        if kl == "retry-after":
            filtered[k] = v
            continue
        if not kl.startswith(allowed_prefixes):
            continue
        if any(s in kl for s in _SENSITIVE_HEADER_SUBSTRINGS):
            continue
        filtered[k] = v
    return filtered


# Private aliases for internal callers.
_extract_header_secrets = extract_header_secrets
_redact_text = redact_http_error_text
_filter_response_headers = filter_response_headers


def read_http_error_detail(
    exc: urllib.error.HTTPError,
    *,
    max_chars: int = 500,
    secrets: Iterable[str] = (),
    max_read_bytes: int = _DEFAULT_ERROR_BODY_READ_BYTES,
) -> str:
    """Read a bounded error buffer, redact secrets FIRST, and only then slice to `max_chars`.

    Preserves `exc.reason` on empty bodies and 3xx redirects without leaking sockets or
    secret prefixes spanning the `max_chars` truncation boundary.
    """
    read_limit = max(int(max_read_bytes), max(0, int(max_chars)) + 4096)
    try:
        try:
            raw_bytes = exc.read(read_limit)
        except TypeError:
            raw_bytes = exc.read()
        if isinstance(raw_bytes, (bytes, bytearray)):
            raw_body = bytes(raw_bytes[:read_limit]).decode("utf-8", errors="replace")
        elif isinstance(raw_bytes, str):
            raw_body = raw_bytes[:read_limit]
        else:
            raw_body = ""
    except Exception:
        raw_body = ""
    finally:
        try:
            exc.close()
        except Exception:
            pass

    redacted_body = redact_http_error_text(raw_body, secrets=secrets)
    err_body = redacted_body[:max_chars] if max_chars >= 0 else redacted_body
    reason = redact_http_error_text(str(exc.reason or "").strip(), secrets=secrets)
    body_clean = err_body.strip()
    if 300 <= exc.code < 400 and reason:
        return f"{reason} ({body_clean})" if body_clean else reason
    return err_body if body_clean else reason
