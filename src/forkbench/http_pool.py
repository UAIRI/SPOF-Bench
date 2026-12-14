"""Standard-library thread-local HTTP/1.1 keep-alive connection pool.

Provides zero-dependency persistent HTTP/HTTPS connection reuse per thread for both
buffered JSON requests and line-by-line Server-Sent Events (SSE) streams.
"""

from __future__ import annotations

import contextlib
import http.client
import socket
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator

_ORIG_URLOPEN = urllib.request.urlopen

STALE_CONNECTION_ERRORS: tuple[type[BaseException], ...] = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.IncompleteRead,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    ConnectionResetError,
    BrokenPipeError,
    ssl.SSLError,
)

PoolKey = tuple[str, str, int, float]


class _ThreadPoolState:
    """Per-thread connection registry with automatic socket cleanup on thread exit."""

    def __init__(self) -> None:
        self.conns: dict[PoolKey, http.client.HTTPConnection] = {}

    def close_all(self) -> None:
        conns = list(self.conns.values())
        self.conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close_all()


_tls = threading.local()


def _get_thread_state() -> _ThreadPoolState:
    state = getattr(_tls, "pool_state", None)
    if state is None:
        state = _ThreadPoolState()
        _tls.pool_state = state
    return state


def close_thread_connections() -> None:
    """Close and evict all cached keep-alive connections for the current thread."""
    state = getattr(_tls, "pool_state", None)
    if state is not None:
        state.close_all()


def get_header(headers: Any, name: str) -> str | None:
    """Case-insensitive header lookup supporting HTTPMessage and plain dicts."""
    if headers is None:
        return None
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
    target = name.lower()
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == target:
                return str(v)
    return None


@dataclass(frozen=True)
class PooledResponse:
    """Buffered HTTP response returned by `post_bytes`."""

    status: int
    headers: Any
    body: bytes


class PooledStreamResponse:
    """Streaming HTTP response yielded by `post_stream`."""

    def __init__(
        self,
        status: int,
        headers: Any,
        raw_resp: Any | None = None,
        error_body: bytes | None = None,
    ) -> None:
        self.status = status
        self.headers = headers
        self._raw_resp = raw_resp
        self._error_body = error_body
        self._eof = raw_resp is None

    @property
    def eof(self) -> bool:
        return self._eof

    def read_error_body(self) -> bytes:
        if self._error_body is not None:
            return self._error_body
        if self._raw_resp is None:
            return b""
        try:
            self._error_body = self._raw_resp.read()
            self._eof = True
            return self._error_body
        except Exception:
            return b""

    def iter_lines(self) -> Iterator[bytes]:
        if self._raw_resp is None:
            self._eof = True
            return
        if hasattr(self._raw_resp, "readline"):
            while True:
                line = self._raw_resp.readline()
                if not line:
                    self._eof = True
                    break
                yield line
        else:
            for line in self._raw_resp:
                yield line
            self._eof = True

    def __iter__(self) -> Iterator[bytes]:
        return self.iter_lines()


def _should_use_urlopen_fallback(url: str, scheme: str, host: str) -> bool:
    """Return True if urllib.request.urlopen is monkeypatched or an env proxy applies."""
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return True
    if scheme not in ("http", "https"):
        return True
    proxies = urllib.request.getproxies()
    if proxies and scheme in proxies and not urllib.request.proxy_bypass(host):
        return True
    return False


def _parse_url(url: str) -> tuple[str, str, int, str]:
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "http").lower()
    host = parts.hostname or ""
    port = parts.port if parts.port is not None else (443 if scheme == "https" else 80)
    target = parts.path or "/"
    if parts.query:
        target = f"{target}?{parts.query}"
    return scheme, host, port, target


def _prepare_headers(headers: dict[str, str]) -> dict[str, str]:
    out = dict(headers)
    if not any(k.lower() == "connection" for k in out):
        out["Connection"] = "keep-alive"
    return out


class _KeepAliveHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            try:
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


class _KeepAliveHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            try:
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


def _make_connection(scheme: str, host: str, port: int, timeout_s: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return _KeepAliveHTTPSConnection(
            host,
            port,
            timeout=timeout_s,
            context=ssl.create_default_context(),
        )
    return _KeepAliveHTTPConnection(host, port, timeout=timeout_s)


def _evict_connection(state: _ThreadPoolState, key: PoolKey, conn: http.client.HTTPConnection | None = None) -> None:
    cached = state.conns.pop(key, None)
    to_close = conn or cached
    if to_close is not None:
        try:
            to_close.close()
        except Exception:
            pass
    if cached is not None and cached is not to_close:
        try:
            cached.close()
        except Exception:
            pass


def _response_wants_close(resp: http.client.HTTPResponse) -> bool:
    if getattr(resp, "will_close", False):
        return True
    conn_hdr = (resp.getheader("Connection") or "").lower()
    if "close" in conn_hdr:
        return True
    return False


def _post_bytes_via_urlopen(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout_s: float,
) -> PooledResponse:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            status = int(getattr(resp, "status", 200))
            resp_headers = getattr(resp, "headers", None) or {}
            return PooledResponse(status=status, headers=resp_headers, body=raw)
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read()
        except Exception:
            err_body = b""
        return PooledResponse(status=int(e.code), headers=e.headers or {}, body=err_body)


@contextlib.contextmanager
def _post_stream_via_urlopen(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout_s: float,
) -> Iterator[PooledStreamResponse]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            resp_headers = getattr(resp, "headers", None) or {}
            yield PooledStreamResponse(status=status, headers=resp_headers, raw_resp=resp)
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read()
        except Exception:
            err_body = b""
        yield PooledStreamResponse(status=int(e.code), headers=e.headers or {}, raw_resp=None, error_body=err_body)


def post_bytes(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout_s: float = 120.0,
) -> PooledResponse:
    """Send an HTTP POST request using the thread-local keep-alive pool and return buffered bytes."""
    scheme, host, port, target = _parse_url(url)
    if _should_use_urlopen_fallback(url, scheme, host):
        return _post_bytes_via_urlopen(url, body, headers, timeout_s)

    req_headers = _prepare_headers(headers)
    key: PoolKey = (scheme, host, port, float(timeout_s))
    state = _get_thread_state()

    for reconnect_try in range(2):
        conn = state.conns.get(key)
        reused = conn is not None
        if conn is None:
            conn = _make_connection(scheme, host, port, float(timeout_s))
            state.conns[key] = conn

        try:
            conn.request("POST", target, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = int(resp.status)
            resp_headers = resp.headers
            should_close = status >= 400 or _response_wants_close(resp) or not resp.isclosed()
            if should_close:
                _evict_connection(state, key, conn)
            return PooledResponse(status=status, headers=resp_headers, body=raw)
        except STALE_CONNECTION_ERRORS:
            _evict_connection(state, key, conn)
            if reused and reconnect_try == 0:
                continue
            raise
        except Exception:
            _evict_connection(state, key, conn)
            raise

    raise RuntimeError("Unreachable state in post_bytes")


@contextlib.contextmanager
def post_stream(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout_s: float = 180.0,
) -> Iterator[PooledStreamResponse]:
    """Send an HTTP POST request using the thread-local keep-alive pool and yield a streaming response."""
    scheme, host, port, target = _parse_url(url)
    if _should_use_urlopen_fallback(url, scheme, host):
        with _post_stream_via_urlopen(url, body, headers, timeout_s) as stream_resp:
            yield stream_resp
        return

    req_headers = _prepare_headers(headers)
    key: PoolKey = (scheme, host, port, float(timeout_s))
    state = _get_thread_state()

    conn: http.client.HTTPConnection | None = None
    resp: http.client.HTTPResponse | None = None

    for reconnect_try in range(2):
        conn = state.conns.get(key)
        reused = conn is not None
        if conn is None:
            conn = _make_connection(scheme, host, port, float(timeout_s))
            state.conns[key] = conn
        try:
            conn.request("POST", target, body=body, headers=req_headers)
            resp = conn.getresponse()
            break
        except STALE_CONNECTION_ERRORS:
            _evict_connection(state, key, conn)
            conn = None
            resp = None
            if reused and reconnect_try == 0:
                continue
            raise
        except Exception:
            _evict_connection(state, key, conn)
            raise

    assert conn is not None and resp is not None
    status = int(resp.status)
    resp_headers = resp.headers
    wants_close = _response_wants_close(resp)

    if status >= 400:
        try:
            err_body = resp.read()
        except Exception:
            err_body = b""
        finally:
            _evict_connection(state, key, conn)
        yield PooledStreamResponse(status=status, headers=resp_headers, raw_resp=None, error_body=err_body)
        return

    stream_resp = PooledStreamResponse(status=status, headers=resp_headers, raw_resp=resp)
    errored = False
    try:
        yield stream_resp
    except BaseException:
        errored = True
        raise
    finally:
        if errored or wants_close:
            _evict_connection(state, key, conn)
        else:
            if not resp.isclosed():
                try:
                    resp.read()
                except Exception:
                    _evict_connection(state, key, conn)
            if not resp.isclosed():
                _evict_connection(state, key, conn)
