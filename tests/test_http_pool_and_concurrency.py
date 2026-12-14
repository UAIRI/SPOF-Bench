"""Tests for stdlib thread-local HTTP keep-alive pooling and bounded concurrency."""

from __future__ import annotations

import http.server
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.decision_model import OpenRouterDecisionsClient, TypeSafeJevClient
from forkbench.harness import AgentHarness
from forkbench.http_pool import close_thread_connections
from forkbench.renderer import ProseStyle
from forkbench.runner import (
    BenchmarkRunner,
    LLMBackend,
    LLMResponse,
    MockPersonaBackend,
    TokenUsage,
    ToolCallRequest,
    _post_json_with_retry,
    _post_sse_openai_with_retry,
)
from forkbench.text_baselines import SmallLLMSingleDocAgent, _fallback_parse_paraphrased_surface
from forkbench.types import DifficultyTier, PerturbationType, WorldConfig


class _TrackingHTTPServer(http.server.ThreadingHTTPServer):
    """Loopback HTTP/1.1 server that counts accepted TCP connections and tracks requests."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, handler_cls: type[http.server.BaseHTTPRequestHandler]):
        self.lock = threading.Lock()
        self.tcp_connections = 0
        self.request_count = 0
        self.connection_headers: list[str] = []
        self.active_sockets: list[socket.socket] = []
        self.force_close_after_first = False
        self.reply_connection_close = False
        self.response_sequence: list[tuple[int, dict[str, str], bytes]] = []
        self.artificial_delay_s = 0.0
        super().__init__(("127.0.0.1", 0), handler_cls)

    def get_request(self) -> tuple[socket.socket, Any]:
        conn, addr = super().get_request()
        with self.lock:
            self.tcp_connections += 1
            self.active_sockets.append(conn)
        return conn, addr

    def close_all_client_sockets(self) -> None:
        with self.lock:
            socks = list(self.active_sockets)
            self.active_sockets.clear()
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                s.close()
            except Exception:
                pass


class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        srv: _TrackingHTTPServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b""
        payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}

        with srv.lock:
            srv.request_count += 1
            req_num = srv.request_count
            srv.connection_headers.append(self.headers.get("Connection", ""))
            seq_item = srv.response_sequence.pop(0) if srv.response_sequence else None
            delay_s = srv.artificial_delay_s
            reply_close = srv.reply_connection_close
            force_close_after_first = srv.force_close_after_first

        if delay_s > 0:
            time.sleep(delay_s)

        if seq_item is not None:
            status, extra_hdrs, resp_body = seq_item
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            for k, v in extra_hdrs.items():
                self.send_header(k, v)
            if status >= 400 or reply_close:
                self.send_header("Connection", "close")
                self.close_connection = True
            else:
                self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(resp_body)
            self.wfile.flush()
            return

        if self.path.startswith("/sse"):
            chunks = [
                'data: {"model":"mock-sse-v1","choices":[{"delta":{"content":"hello "}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"world"}}],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n',
                "data: [DONE]\n\n",
            ]
            body = "".join(chunks).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            if reply_close:
                self.send_header("Connection", "close")
                self.close_connection = True
            else:
                self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        elif self.path.startswith("/jev"):
            qs = payload.get("questions") or {}
            answers = {k: {"choice": "accept", "confidence": 0.9} for k in qs}
            body = json.dumps(
                {
                    "model": f"jev-mock-{req_num}",
                    "answers": answers,
                    "usage": {"input_tokens": 10, "output_tokens": 4},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", f"req-{req_num}")
            if reply_close:
                self.send_header("Connection", "close")
                self.close_connection = True
            else:
                self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        elif self.path.startswith("/openrouter"):
            qs = payload.get("questions") or {}
            answers = {k: {"choice": "keep", "confidence": 0.8} for k in qs}
            body = json.dumps(
                {
                    "model": payload.get("model", "or-mock"),
                    "answers": answers,
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.001},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", f"or-{req_num}")
            if reply_close:
                self.send_header("Connection", "close")
                self.close_connection = True
            else:
                self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        else:
            body = json.dumps({"ok": True, "req_num": req_num}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if reply_close:
                self.send_header("Connection", "close")
                self.close_connection = True
            else:
                self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        if force_close_after_first and req_num == 1:
            # Server abruptly closes the keep-alive socket after sending keep-alive header
            self.close_connection = True


@pytest.fixture()
def loopback_server():
    close_thread_connections()
    srv = _TrackingHTTPServer(_KeepAliveHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address
    base_url = f"http://{host}:{port}"
    try:
        yield srv, base_url
    finally:
        close_thread_connections()
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5.0)


def test_keepalive_reuses_single_tcp_connection_across_all_clients(loopback_server) -> None:
    srv, base_url = loopback_server

    # 1. _post_json_with_retry: 10 sequential calls -> 1 TCP connection
    close_thread_connections()
    for i in range(10):
        res = _post_json_with_retry(f"{base_url}/json", {"i": i}, {"Content-Type": "application/json"}, timeout_s=10)
        assert res["ok"] is True
    assert srv.tcp_connections == 1
    assert srv.request_count == 10
    assert all(h.lower() == "keep-alive" for h in srv.connection_headers)

    # 2. _post_sse_openai_with_retry: 10 sequential calls -> 1 TCP connection (new timeout key)
    close_thread_connections()
    srv.tcp_connections = 0
    srv.request_count = 0
    srv.connection_headers.clear()
    for i in range(10):
        text, reas, calls, usage = _post_sse_openai_with_retry(
            f"{base_url}/sse",
            {"model": "m", "messages": [{"role": "user", "content": str(i)}]},
            {"Content-Type": "application/json"},
            timeout_s=15,
        )
        assert text == "hello world"
        assert reas is None
        assert calls == []
        assert usage["__resolved_model__"] == "mock-sse-v1"
    assert srv.tcp_connections == 1
    assert srv.request_count == 10
    assert all(h.lower() == "keep-alive" for h in srv.connection_headers)

    # 3. TypeSafeJevClient._single_call: 10 sequential calls -> 1 TCP connection
    close_thread_connections()
    srv.tcp_connections = 0
    srv.request_count = 0
    srv.connection_headers.clear()
    jev = TypeSafeJevClient(model_name="jev-test", api_key="k", base_url=f"{base_url}/jev", timeout_s=10.0)
    for i in range(10):
        out = jev._single_call("state", {f"q{i}": {"type": "choice"}})
        assert f"q{i}" in out.answers
    assert srv.tcp_connections == 1
    assert srv.request_count == 10
    assert all(h.lower() == "keep-alive" for h in srv.connection_headers)

    # 4. OpenRouterDecisionsClient._single_call: 10 sequential calls -> 1 TCP connection
    close_thread_connections()
    srv.tcp_connections = 0
    srv.request_count = 0
    srv.connection_headers.clear()
    or_client = OpenRouterDecisionsClient(
        model_name="cloudflare/clef-2",
        api_key="k",
        base_url=f"{base_url}/openrouter",
        timeout_s=10.0,
    )
    for i in range(10):
        out = or_client._single_call("state", {f"cand:{i}": {"type": "choice"}})
        assert f"cand:{i}" in out.answers
    assert srv.tcp_connections == 1
    assert srv.request_count == 10
    assert all(h.lower() == "keep-alive" for h in srv.connection_headers)

    # 5. close_thread_connections() forces a new TCP connection on next request
    close_thread_connections()
    or_client._single_call("state", {"cand:99": {"type": "choice"}})
    assert srv.tcp_connections == 2


def test_keepalive_thread_isolation_and_connection_close_eviction(loopback_server) -> None:
    srv, base_url = loopback_server

    # 4 threads x 4 requests each -> at most 4 TCP connections (1 per thread)
    def _worker(tid: int) -> int:
        try:
            for j in range(4):
                res = _post_json_with_retry(
                    f"{base_url}/json",
                    {"tid": tid, "j": j},
                    {"Content-Type": "application/json"},
                    timeout_s=10,
                )
                assert res["ok"] is True
            return tid
        finally:
            close_thread_connections()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_worker, i) for i in range(4)]
        assert [f.result() for f in futs] == [0, 1, 2, 3]
    assert srv.request_count == 16
    assert 1 <= srv.tcp_connections <= 4

    # Server sending Connection: close must evict socket and open a fresh TCP connection each time
    srv.tcp_connections = 0
    srv.request_count = 0
    srv.reply_connection_close = True
    for i in range(3):
        res = _post_json_with_retry(f"{base_url}/json", {"i": i}, {"Content-Type": "application/json"}, timeout_s=10)
        assert res["ok"] is True
    assert srv.tcp_connections == 3


def test_stale_keepalive_socket_transparent_reconnect(loopback_server) -> None:
    srv, base_url = loopback_server
    srv.force_close_after_first = True

    # Request 1 caches socket; server closes it right after sending response
    res1 = _post_json_with_retry(
        f"{base_url}/json",
        {"step": 1},
        {"Content-Type": "application/json"},
        timeout_s=10,
        max_retries=1,
    )
    assert res1["ok"] is True
    assert srv.tcp_connections == 1
    # Give server thread a brief moment to close the socket
    time.sleep(0.05)

    # Request 2 with max_retries=1 MUST transparently reconnect and succeed
    res2 = _post_json_with_retry(
        f"{base_url}/json",
        {"step": 2},
        {"Content-Type": "application/json"},
        timeout_s=10,
        max_retries=1,
    )
    assert res2["ok"] is True
    assert srv.tcp_connections == 2

    # Same stale-socket check for SSE streaming with max_retries=1
    close_thread_connections()
    srv.tcp_connections = 0
    srv.request_count = 0
    text1, _, _, _ = _post_sse_openai_with_retry(
        f"{base_url}/sse",
        {"model": "m", "messages": []},
        {"Content-Type": "application/json"},
        timeout_s=10,
        max_retries=1,
    )
    assert text1 == "hello world"
    assert srv.tcp_connections == 1
    time.sleep(0.05)
    text2, _, _, _ = _post_sse_openai_with_retry(
        f"{base_url}/sse",
        {"model": "m", "messages": []},
        {"Content-Type": "application/json"},
        timeout_s=10,
        max_retries=1,
    )
    assert text2 == "hello world"
    assert srv.tcp_connections == 2


def test_url_redaction_and_retry_after_backoff(loopback_server, monkeypatch: pytest.MonkeyPatch) -> None:
    srv, base_url = loopback_server
    sleeps: list[float] = []
    monkeypatch.setattr("forkbench.runner.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr("forkbench.decision_model.time.sleep", lambda s: sleeps.append(s))

    # 1. Fatal HTTP 400 redacts key, api_key, token across all 4 entrypoints
    secret_query = "key=SEC_KEY_1&api_key=SEC_API_2&token=SEC_TOK_3&keep=ok"
    for fn in (
        lambda: _post_json_with_retry(f"{base_url}/json?{secret_query}", {}, {}, max_retries=1),
        lambda: _post_sse_openai_with_retry(f"{base_url}/sse?{secret_query}", {}, {}, max_retries=1),
        lambda: TypeSafeJevClient(
            api_key="k", base_url=f"{base_url}/jev?{secret_query}", max_retries=1
        )._single_call("s", {"q": {"type": "choice"}}),
        lambda: OpenRouterDecisionsClient(
            model_name="m", api_key="k", base_url=f"{base_url}/openrouter?{secret_query}", max_retries=1
        )._single_call("s", {"q": {"type": "choice"}}),
    ):
        srv.response_sequence = [(400, {}, b'{"error":"bad request"}')]
        with pytest.raises(RuntimeError) as exc_info:
            fn()
        msg = str(exc_info.value)
        assert "SEC_KEY_1" not in msg
        assert "SEC_API_2" not in msg
        assert "SEC_TOK_3" not in msg
        assert "REDACTED" in msg
        assert "keep=ok" in msg

    # 2. HTTP 429 with Retry-After and HTTP 503 exponential backoff
    sleeps.clear()
    srv.response_sequence = [
        (429, {"Retry-After": "3"}, b'{"error":"rate limited"}'),
        (503, {}, b'{"error":"unavailable"}'),
        (200, {}, b'{"ok": true}'),
    ]
    res = _post_json_with_retry(f"{base_url}/json", {}, {}, max_retries=4)
    assert res == {"ok": True}
    assert len(sleeps) == 2
    assert sleeps[0] == pytest.approx(3.0)
    # attempt=1, base=1.5 -> raw=3.0, jitter in [0.85, 1.15] => [2.55, 3.45]
    assert 2.5 <= sleeps[1] <= 3.5

    # 3. Decision model client honors Retry-After on 429 + retries 503
    sleeps.clear()
    srv.response_sequence = [
        (429, {"Retry-After": "2.5"}, b"slow down"),
        (503, {}, b"overloaded"),
    ]
    jev = TypeSafeJevClient(api_key="k", base_url=f"{base_url}/jev", max_retries=4)
    out = jev._single_call("state", {"q1": {"type": "choice"}})
    assert "q1" in out.answers
    assert len(sleeps) == 2
    assert sleeps[0] == pytest.approx(2.5)
    # attempt=1, base=1.0 -> raw=2.0, jitter in [0.85, 1.15] => [1.7, 2.3]
    assert 1.65 <= sleeps[1] <= 2.35


def test_proxy_fallback_routes_via_urlopen(monkeypatch: pytest.MonkeyPatch) -> None:
    import forkbench.http_pool as hp

    called: list[str] = []

    class _FakeResp:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return b'{"proxied": true}'

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8888")
    monkeypatch.setattr(hp.urllib.request, "proxy_bypass", lambda host: False)
    monkeypatch.setattr(hp.urllib.request, "urlopen", lambda req, timeout=120: (called.append(req.full_url) or _FakeResp()))

    resp = hp.post_bytes("http://example.org/v1/test", b"{}", {"Content-Type": "application/json"}, timeout_s=5.0)
    assert resp.status == 200
    assert json.loads(resp.body.decode("utf-8")) == {"proxied": True}
    assert called == ["http://example.org/v1/test"]


def test_decision_clients_parallel_chunking_speedup_and_determinism(loopback_server) -> None:
    srv, base_url = loopback_server
    srv.artificial_delay_s = 0.08
    questions = {f"cand:{i:02d}": {"type": "choice", "criteria": {"accept": "yes"}} for i in range(8)}

    # TypeSafeJevClient: 4 chunks of 2 questions each
    jev_serial = TypeSafeJevClient(
        api_key="k",
        base_url=f"{base_url}/jev",
        max_questions_per_batch=2,
        max_chunk_workers=1,
    )
    t0 = time.perf_counter()
    res_serial = jev_serial.ask("state", questions)
    t_serial = time.perf_counter() - t0

    jev_par = TypeSafeJevClient(
        api_key="k",
        base_url=f"{base_url}/jev",
        max_questions_per_batch=2,
        max_chunk_workers=4,
    )
    t1 = time.perf_counter()
    res_par = jev_par.ask("state", questions)
    t_par = time.perf_counter() - t1

    assert list(res_par.answers.keys()) == list(res_serial.answers.keys())
    assert res_par.answers == res_serial.answers
    assert res_par.input_tokens == res_serial.input_tokens
    assert res_par.output_tokens == res_serial.output_tokens
    assert t_par < t_serial * 0.75

    # OpenRouterDecisionsClient: deterministic chunk ordering + speedup
    or_serial = OpenRouterDecisionsClient(
        model_name="cloudflare/clef-2",
        api_key="k",
        base_url=f"{base_url}/openrouter",
        max_questions_per_batch=2,
        max_chunk_workers=1,
    )
    t0 = time.perf_counter()
    or_res_serial = or_serial.ask("state", questions)
    t_or_serial = time.perf_counter() - t0

    or_par = OpenRouterDecisionsClient(
        model_name="cloudflare/clef-2",
        api_key="k",
        base_url=f"{base_url}/openrouter",
        max_questions_per_batch=2,
        max_chunk_workers=4,
    )
    t1 = time.perf_counter()
    or_res_par = or_par.ask("state", questions)
    t_or_par = time.perf_counter() - t1

    assert list(or_res_par.answers.keys()) == list(or_res_serial.answers.keys())
    assert or_res_par.answers == or_res_serial.answers
    assert or_res_par.model_version == or_res_serial.model_version
    assert t_or_par < t_or_serial * 0.75


def test_run_self_fork_pair_parallel_and_mock_serial() -> None:
    class _DelayedStatelessBackend(LLMBackend):
        model_name = "delayed-stateless"

        def __init__(self, delay_s: float = 0.05) -> None:
            self.delay_s = delay_s
            self._lock = threading.Lock()
            self.active = 0
            self.max_concurrent = 0

        def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
            with self._lock:
                self.active += 1
                if self.active > self.max_concurrent:
                    self.max_concurrent = self.active
            try:
                time.sleep(self.delay_s)
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            call_id="call_submit",
                            name="submit_actions",
                            arguments={
                                "next_posture": "balanced",
                                "candidate_decisions": {},
                                "mitigate_active_ids": [],
                                "early_exit_ids": [],
                            },
                        )
                    ],
                    text="",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10),
                )
            finally:
                with self._lock:
                    self.active -= 1

    backend = _DelayedStatelessBackend(delay_s=0.04)
    runner = BenchmarkRunner(backend, runoff_samples=100)
    out = runner.run_self_fork_pair(
        world_seed=401,
        tier=DifficultyTier.D2_FRONTIER,
        t_fork=3,
        horizon_k=2,
        perturbation=PerturbationType.HUB_DEGRADATION_SHOCK,
    )
    assert out["status"] == "ok"
    assert backend.max_concurrent == 2
    assert out["self_cold"]["delta_v"] == out["self_warm"]["delta_v"]

    # Stateful MockPersonaBackend must stay serial and deterministic
    mock_runner = BenchmarkRunner(MockPersonaBackend("frontier_multihop"), runoff_samples=100)
    out_mock_1 = mock_runner.run_self_fork_pair(
        world_seed=401,
        tier=DifficultyTier.D2_FRONTIER,
        t_fork=3,
        horizon_k=2,
        perturbation=PerturbationType.HUB_DEGRADATION_SHOCK,
    )
    out_mock_2 = mock_runner.run_self_fork_pair(
        world_seed=401,
        tier=DifficultyTier.D2_FRONTIER,
        t_fork=3,
        horizon_k=2,
        perturbation=PerturbationType.HUB_DEGRADATION_SHOCK,
    )
    assert out_mock_1["self_cold"]["delta_v"] == out_mock_2["self_cold"]["delta_v"]
    assert out_mock_1["self_warm"]["delta_v"] == out_mock_2["self_warm"]["delta_v"]


def test_small_llm_single_doc_agent_parallel_determinism_and_serial_fallback() -> None:
    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=False)
    it = next(x for x in pack.items if x.group == "base")
    cfg = WorldConfig.from_tier(DifficultyTier(it.tier))

    class _DelayedExtractorBackend(LLMBackend):
        model_name = "delayed-small-llm"

        def __init__(self, delay_s: float = 0.04) -> None:
            self.delay_s = delay_s
            self._lock = threading.Lock()
            self.active = 0
            self.max_concurrent = 0

        def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
            with self._lock:
                self.active += 1
                if self.active > self.max_concurrent:
                    self.max_concurrent = self.active
            try:
                time.sleep(self.delay_s)
                brief = messages[-1]["content"]
                # Trigger deterministic parse fallback on one brief to verify counter aggregation
                if "C_00_00" in brief or "C_01_00" in brief:
                    txt = "not-valid-json"
                else:
                    txt = json.dumps(_fallback_parse_paraphrased_surface(brief))
                return LLMResponse(
                    tool_calls=[],
                    text=txt,
                    usage=TokenUsage(prompt_tokens=50, completion_tokens=20),
                )
            finally:
                with self._lock:
                    self.active -= 1

    # Serial (max_workers=1)
    h_ser, _ = AgentHarness.from_snapshot(it.snapshot, config=cfg, prose_style=ProseStyle.PARAPHRASED, window_horizon_k=8)
    be_ser = _DelayedExtractorBackend(delay_s=0.04)
    ag_ser = SmallLLMSingleDocAgent(backend=be_ser, max_workers=1)
    t0 = time.perf_counter()
    ab_ser = ag_ser.run_period(h_ser)
    t_ser = time.perf_counter() - t0

    # Parallel (max_workers=4)
    h_par, _ = AgentHarness.from_snapshot(it.snapshot, config=cfg, prose_style=ProseStyle.PARAPHRASED, window_horizon_k=8)
    be_par = _DelayedExtractorBackend(delay_s=0.04)
    ag_par = SmallLLMSingleDocAgent(backend=be_par, max_workers=4)
    t1 = time.perf_counter()
    ab_par = ag_par.run_period(h_par)
    t_par = time.perf_counter() - t1

    assert ab_par == ab_ser
    assert list(ab_par.candidate_decisions.items()) == list(ab_ser.candidate_decisions.items())
    assert ag_par.total_prompt_tokens == ag_ser.total_prompt_tokens
    assert ag_par.total_completion_tokens == ag_ser.total_completion_tokens
    assert ag_par.parse_fallbacks == ag_ser.parse_fallbacks
    assert be_ser.max_concurrent == 1
    assert be_par.max_concurrent >= 2
    assert t_par < t_ser * 0.75

    # backend=None stays serial and produces deterministic ActionBundle
    h_none, _ = AgentHarness.from_snapshot(it.snapshot, config=cfg, prose_style=ProseStyle.PARAPHRASED, window_horizon_k=8)
    ag_none = SmallLLMSingleDocAgent(backend=None, max_workers=4)
    ab_none = ag_none.run_period(h_none)
    assert ab_none == ab_ser
    assert ag_none.total_prompt_tokens == 0
    assert ag_none.parse_fallbacks == 0
