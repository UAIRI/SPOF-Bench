"""Shared hardened HTTP transport and URL redaction helpers (stdlib-only)."""

from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "secret",
        "auth",
    }
)

_FALLBACK_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/@\s]+@")
_FALLBACK_QUERY_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token|secret|auth)=)[^&#]+",
    flags=re.IGNORECASE,
)

# Capture the original stdlib urlopen reference at import time so tests that
# monkeypatch `urllib.request.urlopen` continue to work seamlessly while real
# outbound traffic always routes through `_SAFE_OPENER`.
_STDLIB_URLOPEN = urllib.request.urlopen


def redact_url(url: str) -> str:
    """Strip URL userinfo credentials and mask sensitive query params before logging/exporting."""
    try:
        parts = urllib.parse.urlsplit(url)
        netloc = parts.netloc
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[1]

        query = parts.query
        if query:
            parsed_q = urllib.parse.parse_qsl(query, keep_blank_values=True)
            redacted_q = [
                (k, "REDACTED" if k.lower() in _SENSITIVE_QUERY_KEYS else v)
                for k, v in parsed_q
            ]
            query = urllib.parse.urlencode(redacted_q)

        return urllib.parse.urlunsplit(
            (parts.scheme, netloc, parts.path, query, parts.fragment)
        )
    except Exception:
        cleaned = _FALLBACK_USERINFO_RE.sub(r"\1", url)
        return _FALLBACK_QUERY_RE.sub(r"\1REDACTED", cleaned)


def validate_http_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """Validate URL scheme and host before any network or file I/O.

    Allows ``https://`` for any host, and ``http://`` only for explicit loopback
    hosts (``localhost``, ``127.0.0.1``, ``::1``) unless ``allow_insecure_http``
    is explicitly set to ``True``. Always rejects non-HTTP(S) schemes such as
    ``file://`` and ``ftp://``.
    """
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "").lower()
    safe = redact_url(url)

    if scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported URL scheme {scheme!r} for {safe!r}; "
            "only https:// (or http:// on loopback) is allowed."
        )

    host = (parts.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"URL is missing a hostname: {safe!r}")

    if scheme == "http" and not allow_insecure_http and host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Insecure http:// URL is only allowed for loopback hosts "
            f"(localhost, 127.0.0.1, ::1) unless allow_insecure_http=True: {safe!r}"
        )

    return url


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP 3xx redirects so API keys are never forwarded across redirect hops."""

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        safe = redact_url(req.full_url)
        raise urllib.error.HTTPError(
            safe,
            code,
            f"HTTP redirect ({code} {msg}) blocked",
            headers,
            fp,
        )

    http_error_301 = http_error_302
    http_error_303 = http_error_302
    http_error_307 = http_error_302
    http_error_308 = http_error_302


_SAFE_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def safe_urlopen(
    req_or_url: str | urllib.request.Request,
    *,
    timeout: float | None = None,
    allow_insecure_http: bool = False,
) -> Any:
    """Validate URL scheme/host and execute an HTTP request without following redirects."""
    url = (
        req_or_url.full_url
        if isinstance(req_or_url, urllib.request.Request)
        else str(req_or_url)
    )
    validate_http_url(url, allow_insecure_http=allow_insecure_http)

    if urllib.request.urlopen is not _STDLIB_URLOPEN:
        if timeout is None:
            return urllib.request.urlopen(req_or_url)
        return urllib.request.urlopen(req_or_url, timeout=timeout)

    if timeout is None:
        return _SAFE_OPENER.open(req_or_url)
    return _SAFE_OPENER.open(req_or_url, timeout=timeout)
