"""Shared hardened HTTP transport and URL redaction helpers (stdlib-only).

Centralizes:
  1. URL credential redaction (strips userinfo and masks sensitive query parameters).
  2. URL scheme & host validation (requires ``https://`` for remote hosts; permits
     ``http://`` only for explicit loopback/local hosts unless opted in; always
     rejects non-HTTP schemes such as ``file://`` and ``ftp://``).
  3. Redirect-blocking ``urllib.request`` opener so API keys in request headers
     (``Authorization``, ``x-api-key``, ``x-goog-api-key``) are never forwarded to
     redirect targets.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
LOCAL_HOSTS: frozenset[str] = LOOPBACK_HOSTS | frozenset({"0.0.0.0", "host.docker.internal"})


def is_local_host(host: str) -> bool:
    """Return True if *host* is a loopback, Docker-host, or mDNS ``*.local`` address."""
    h = (host or "").strip().lower().rstrip(".")
    if not h:
        return False
    return h in LOCAL_HOSTS or (h.endswith(".local") and len(h) > len(".local"))

SENSITIVE_QUERY_PARAMS: frozenset[str] = frozenset(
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

_FALLBACK_USERINFO_RE = re.compile(r"(^[a-zA-Z][a-zA-Z0-9+.-]*://)[^/@\s]+@")
_FALLBACK_QUERY_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token|secret|auth)=)[^&#]+",
    flags=re.IGNORECASE,
)

# Capture the original stdlib urlopen at import time so unit tests that
# monkeypatch ``urllib.request.urlopen`` continue to be honored cleanly.
_STDLIB_URLOPEN = urllib.request.urlopen


def redact_url(url: str) -> str:
    """Strip URL userinfo and mask sensitive query parameters before logging/exporting."""
    try:
        parts = urllib.parse.urlsplit(url)
        has_userinfo = "@" in parts.netloc
        has_query = bool(parts.query)
        if not has_userinfo and not has_query:
            return url

        netloc = parts.netloc.rsplit("@", 1)[-1] if has_userinfo else parts.netloc

        if has_query:
            q = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
            redacted_q = [
                (k, "REDACTED" if k.lower() in SENSITIVE_QUERY_PARAMS else v)
                for k, v in q
            ]
            query = urllib.parse.urlencode(redacted_q)
        else:
            query = parts.query

        return urllib.parse.urlunsplit(
            (parts.scheme, netloc, parts.path, query, parts.fragment)
        )
    except Exception:
        sanitized = _FALLBACK_USERINFO_RE.sub(r"\1", url)
        return _FALLBACK_QUERY_RE.sub(r"\1REDACTED", sanitized)


def validate_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """Validate URL scheme and host before performing any network or file I/O.

    - Always rejects non-HTTP schemes (e.g. ``file://``, ``ftp://``, ``data:``).
    - Requires a non-empty hostname.
    - Allows ``https://`` for any host.
    - Allows ``http://`` only for explicit loopback/local hosts (``localhost``,
      ``127.0.0.1``, ``::1``, ``0.0.0.0``, ``host.docker.internal``, ``*.local``)
      unless ``allow_insecure_http=True``.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")

    safe_url = redact_url(url)
    try:
        parts = urllib.parse.urlsplit(url)
    except Exception as exc:
        raise ValueError(f"Malformed URL {safe_url!r}: {exc}") from exc

    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported URL scheme {scheme!r} for {safe_url}; "
            "only 'https' (or 'http' for local hosts) is allowed."
        )

    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError(f"URL is missing a hostname: {safe_url}")

    if scheme == "http" and not allow_insecure_http and not is_local_host(host):
        raise ValueError(
            f"Insecure 'http://' URL is not allowed for non-local host {host!r} "
            f"({safe_url}); use 'https://' or pass --allow-insecure-http / allow_insecure_http=True."
        )

    return url


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTPRedirectHandler that blocks all HTTP 3xx redirects by raising HTTPError."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        safe_url = redact_url(req.full_url)
        safe_target = redact_url(newurl)
        raise urllib.error.HTTPError(
            safe_url,
            code,
            f"Redirect blocked ({code} {msg}) -> {safe_target}",
            headers,
            fp,
        )

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        safe_url = redact_url(req.full_url)
        location = headers.get("Location") if headers else None
        detail = f"Redirect blocked ({code} {msg})"
        if location:
            detail = f"{detail} -> {redact_url(location)}"
        raise urllib.error.HTTPError(safe_url, code, detail, headers, fp)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def build_safe_opener(*, allow_redirects: bool = False) -> urllib.request.OpenerDirector:
    """Build a ``urllib.request.OpenerDirector`` that blocks redirects by default."""
    if allow_redirects:
        return urllib.request.build_opener()
    return urllib.request.build_opener(_NoRedirectHandler())


_NO_REDIRECT_OPENER = build_safe_opener(allow_redirects=False)
_ALLOW_REDIRECT_OPENER = build_safe_opener(allow_redirects=True)


def safe_urlopen(
    url_or_req: str | urllib.request.Request,
    timeout: float | None = None,
    *,
    allow_insecure_http: bool = False,
    allow_redirects: bool = False,
) -> Any:
    """Validate URL scheme/host and open with a redirect-blocking opener by default."""
    url = (
        url_or_req.full_url
        if isinstance(url_or_req, urllib.request.Request)
        else url_or_req
    )
    validate_url(url, allow_insecure_http=allow_insecure_http)

    if urllib.request.urlopen is not _STDLIB_URLOPEN:
        if timeout is None:
            return urllib.request.urlopen(url_or_req)
        return urllib.request.urlopen(url_or_req, timeout=timeout)

    opener = _ALLOW_REDIRECT_OPENER if allow_redirects else _NO_REDIRECT_OPENER
    if timeout is None:
        return opener.open(url_or_req)
    return opener.open(url_or_req, timeout=timeout)
