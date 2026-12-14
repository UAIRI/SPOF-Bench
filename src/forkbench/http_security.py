"""Outbound HTTP transport security helpers for SPOF-Bench (stdlib-only).

Provides:
  - `redact_url`: strip URL userinfo (`user:pass@`) and mask sensitive query parameters.
  - `sanitize_endpoint_url`: strip URL userinfo, query strings, and fragments for metadata/export.
  - `is_local_host`: identify loopback / local hosts permitted over plaintext HTTP by default.
  - `validate_url`: enforce HTTP(S)-only schemes, non-empty hostnames, and HTTPS-by-default
    for non-local hosts unless `allow_insecure_http=True`.
  - `_NoRedirectHandler` / `safe_urlopen`: disable automatic HTTP 3xx redirect following
    by default so secret headers (`Authorization`, `x-api-key`, `x-goog-api-key`) are never
    forwarded to redirect targets, while still honoring monkeypatched `urllib.request.urlopen`.
  - `read_http_error_detail`: safely extract error body / reason from `HTTPError` without
    losing `e.reason` on empty bodies or leaking sockets.
"""

from __future__ import annotations

import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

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

_USERINFO_FALLBACK_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/?#\s]+@")
_SENSITIVE_QUERY_FALLBACK_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token|secret|auth|password|sig)=)[^&#]*",
    re.IGNORECASE,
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
        raise ValueError(f"Invalid URL containing control characters: {redact_url(url)!r}")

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
        location = None
        if headers is not None:
            location = headers.get("Location") or headers.get("URI")
        if location:
            safe_target = redact_url(str(location))
            reason = (
                f"HTTP {code} redirect blocked ({safe_src} -> {safe_target}); "
                f"automatic redirects are disabled to prevent credential leakage"
            )
        else:
            reason = (
                f"HTTP {code} redirect blocked ({safe_src}); "
                f"automatic redirects are disabled to prevent credential leakage"
            )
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


def safe_urlopen(
    req_or_url: urllib.request.Request | str,
    timeout: float | None = None,
    *,
    allow_insecure_http: bool = False,
    allow_redirects: bool = False,
    context: ssl.SSLContext | None = None,
) -> Any:
    """Validate URL and open via a hardened HTTP(S)-only opener with redirects disabled.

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

    opener = _build_opener(
        allow_redirects=allow_redirects,
        allow_insecure_http=allow_insecure_http,
        context=context,
    )
    if timeout is None:
        return opener.open(req_or_url)
    return opener.open(req_or_url, timeout=timeout)


def read_http_error_detail(exc: urllib.error.HTTPError, *, max_chars: int = 500) -> str:
    """Safely read error body from an HTTPError, preserving `exc.reason` on empty bodies and 3xx."""
    try:
        err_body = exc.read().decode("utf-8", errors="replace")[:max_chars]
    except Exception:
        err_body = ""
    finally:
        try:
            exc.close()
        except Exception:
            pass

    reason = str(exc.reason or "").strip()
    body_clean = err_body.strip()
    if 300 <= exc.code < 400 and reason:
        return f"{reason} ({body_clean})" if body_clean else reason
    return err_body if body_clean else reason
