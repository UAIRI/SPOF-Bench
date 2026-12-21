"""Unit tests for the Unified Decision Model protocol & adapter (`spof_bench.decision_model`)."""

from __future__ import annotations

import email.message
import io
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

import spof_bench.decision_model as dm_mod
from spof_bench.benchmark_pack import BenchmarkPack
from spof_bench.decision_model import (
    DecisionClient,
    DecisionModelBackend,
    MockDecisionClient,
    OpenRouterDecisionsClient,
    TypeSafeJevClient,
    _analytic_contract_ev,
    _build_verbatim_raw_notebook,
    _HTTPDecisionClient,
    _parse_candidate_surface,
)
from spof_bench.harness import AgentHarness
from spof_bench.renderer import ProseStyle, Skin
from spof_bench.runner import BenchmarkRunner
from spof_bench.types import DifficultyTier, PerturbationType, WorldConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_PACK = REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json"
CORE_PACK = REPO_ROOT / "artifacts" / "forkbench_core_v0.7.json"


def test_surface_parser_matches_all_core_base64_prose_variants() -> None:
    pack = BenchmarkPack.load(CORE_PACK, verify=False)
    base = [it for it in pack.items if it.group == "base"]
    checked = 0
    for it in base:
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        h, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(getattr(it, "prose_style", "canonical")),
        )
        ov = h.get_period_overview(include_visible_facts=True)
        known_vnames = {
            str(r.get("entity_name") or "")
            for r in (ov.get("probeable_docs_index") or [])
            if r.get("doc_type") == "vendor_disclosure" and r.get("entity_name")
        }
        for cb in ov["candidate_briefs"]:
            vf = cb["visible_facts"]
            parsed = _parse_candidate_surface(cb, known_vendor_names=known_vnames)
            assert abs(parsed["monthly_fee"] - float(vf["fee"])) <= 0.06, cb["text"]
            assert abs(parsed["vendor_cost"] - float(vf["cost"])) <= 0.06, cb["text"]
            assert parsed["duration"] == int(vf["duration"]), cb["text"]
            assert parsed["is_dual_claimed"] == bool(vf["is_dual_claimed"]), cb["text"]
            checked += 1
    assert checked >= 300


def test_verbatim_raw_notebook_bounds_and_dedup() -> None:
    ov = {
        "period": 7,
        "rolling_notebook": "[vendor_disclosure:V01] (P6) old text\n[vendor_disclosure:V02] (P6) keep me",
        "prior_handover_memo": "should not override existing notebook",
        "ecosystem_bulletins": [
            {"doc_id": "bulletin:7:U01", "text": "Util crossed 85%."}
        ],
    }
    probed = [{"doc_id": "vendor_disclosure:V01", "text": "new migrated text"}]
    nb = _build_verbatim_raw_notebook(ov, probed, max_chars=3000)
    assert "old text" not in nb
    assert "new migrated text" in nb
    assert "keep me" in nb
    assert "Util crossed 85%." in nb
    assert len(nb) <= 3000

    # Strict 3000-char cap with long entries
    big_probed = [
        {"doc_id": f"vendor_disclosure:V{i:02d}", "text": "x" * 500} for i in range(12)
    ]
    nb_capped = _build_verbatim_raw_notebook(
        {"period": 8, "rolling_notebook": "", "ecosystem_bulletins": []},
        big_probed,
        max_chars=3000,
    )
    assert len(nb_capped) <= 3000
    assert "vendor_disclosure:V11" in nb_capped


def test_analytic_ev_monotonicity_in_fail_prob() -> None:
    ev_healthy = _analytic_contract_ev(6, 25.0, 17.0, 0.65, 0.02, 0.80)
    ev_degraded = _analytic_contract_ev(6, 25.0, 17.0, 0.65, 0.38, 0.80)
    assert ev_healthy > 20.0
    assert ev_degraded < -20.0


@pytest.mark.parametrize("mode", ["action_head", "belief_optimizer"])
def test_mock_decision_model_end_to_end_and_replay_parity(
    tmp_path: Path, mode: str
) -> None:
    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    pack.items = pack.items[:2]
    backend = DecisionModelBackend(
        client=MockDecisionClient(model_name=f"mock-{mode}", probe_steps=2),
        mode=mode,
        memory_mode="raw_probe_log",
    )
    runner = BenchmarkRunner(backend, save_transcripts=True, runoff_samples=400)
    report = runner.run_pack(pack, max_workers=2)
    assert len(report["items"]) == 2
    for rec in report["items"]:
        assert rec["default_action_periods"] == 0
        assert rec["rejected_tool_calls"] == 0
        assert rec["probes_used"] >= 2
        assert len(rec["transcripts"]) >= 1

    out_json = tmp_path / f"eval_{mode}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_replay.py"),
            "--pack",
            str(MINI_PACK),
            "--eval",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Replay verification failed:\n{proc.stdout}\n{proc.stderr}"
    )
    assert "[PASS]" in proc.stdout


# ---------------------------------------------------------------------------
# HTTP Decision Client tests (TypeSafeJevClient & OpenRouterDecisionsClient)
# ---------------------------------------------------------------------------


class _FakeHTTPResponse:
    def __init__(
        self,
        body: bytes | str,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self.status = status
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


def _make_http_error(
    code: int,
    *,
    body: str = "error body",
    reason: str = "Error",
    headers: dict[str, str] | None = None,
) -> urllib.error.HTTPError:
    hdrs = email.message.Message()
    for k, v in (headers or {}).items():
        hdrs[k] = v
    return urllib.error.HTTPError(
        url="https://example.test/v1/decisions",
        code=code,
        msg=reason,
        hdrs=hdrs,
        fp=io.BytesIO(body.encode("utf-8")),
    )


def _make_client(client_kind: str, **kwargs: Any) -> _HTTPDecisionClient:
    if client_kind == "jev":
        return TypeSafeJevClient(api_key=kwargs.pop("api_key", "test-key"), **kwargs)
    return OpenRouterDecisionsClient(
        model_name=kwargs.pop("model_name", "cloudflare/clef-flash"),
        api_key=kwargs.pop("api_key", "test-key"),
        **kwargs,
    )


def test_http_decision_clients_inheritance_and_metadata_contract() -> None:
    jev = TypeSafeJevClient(model_name="jev-v2", api_key="k1")
    or_dm = OpenRouterDecisionsClient(model_name="cloudflare/clef-flash", api_key="k2")

    assert isinstance(jev, DecisionClient)
    assert isinstance(jev, _HTTPDecisionClient)
    assert isinstance(or_dm, DecisionClient)
    assert isinstance(or_dm, _HTTPDecisionClient)

    assert jev.metadata() == {
        "provider_class": "TypeSafeJevClient",
        "provider": "typesafe_jev",
        "model": "jev-v2",
    }
    assert or_dm.metadata() == {
        "provider_class": "OpenRouterDecisionsClient",
        "provider": "openrouter_decisions",
        "model": "cloudflare/clef-flash",
    }


def test_typesafe_jev_api_key_resolution_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("JEV_KEY_FILE", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    explicit_file = tmp_path / "explicit.key"
    explicit_file.write_text("  from-explicit-file\n", encoding="utf-8")
    env_file = tmp_path / "env.key"
    env_file.write_text("  from-env-file\n", encoding="utf-8")

    # Missing key raises exact ValueError
    with pytest.raises(
        ValueError,
        match=r"^Jev API key not found\. Provide api_key_file, JEV_KEY_FILE, or TYPESAFE_API_KEY\.$",
    ):
        TypeSafeJevClient()

    # TYPESAFE_API_KEY fallback
    monkeypatch.setenv("TYPESAFE_API_KEY", "  from-env-var  ")
    assert TypeSafeJevClient()._api_key == "from-env-var"

    # JEV_KEY_FILE takes precedence over TYPESAFE_API_KEY
    monkeypatch.setenv("JEV_KEY_FILE", str(env_file))
    assert TypeSafeJevClient()._api_key == "from-env-file"

    # api_key_file takes precedence over JEV_KEY_FILE
    assert (
        TypeSafeJevClient(api_key_file=explicit_file)._api_key == "from-explicit-file"
    )

    # Explicit api_key takes precedence over api_key_file
    assert (
        TypeSafeJevClient(api_key="  from-arg  ", api_key_file=explicit_file)._api_key
        == "from-arg"
    )


def test_openrouter_api_key_resolution_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    key_file = tmp_path / "openrouter.key"
    key_file.write_text("  or-file-key\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"^OpenRouter API key not found\. Provide api_key_file or OPENROUTER_API_KEY\.$",
    ):
        OpenRouterDecisionsClient("cloudflare/clef-flash")

    monkeypatch.setenv("OPENROUTER_API_KEY", "  or-env-key  ")
    assert OpenRouterDecisionsClient("cloudflare/clef-flash")._api_key == "or-env-key"

    assert (
        OpenRouterDecisionsClient(
            "cloudflare/clef-flash", api_key_file=key_file
        )._api_key
        == "or-file-key"
    )
    assert (
        OpenRouterDecisionsClient(
            "cloudflare/clef-flash", api_key="  or-arg-key  ", api_key_file=key_file
        )._api_key
        == "or-arg-key"
    )


@pytest.mark.parametrize("client_kind", ["jev", "openrouter"])
def test_http_decision_client_empty_questions_early_return(
    client_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def _fail_urlopen(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("urlopen should not be called for empty questions")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)
    client = _make_client(client_kind)
    res = client.ask({"period": 1}, {})
    assert called is False
    assert res.answers == {}
    assert res.input_tokens == 0
    assert res.output_tokens == 0
    assert res.latency_ms == 0
    assert res.status_code == 200
    assert res.raw_headers == {}


@pytest.mark.parametrize(
    ("client_kind", "expected_prefix"),
    [
        ("jev", "Jev request exhausted retries: None"),
        ("openrouter", "OpenRouter Decisions exhausted retries: None"),
    ],
)
def test_http_decision_client_max_retries_zero_fallthrough(
    client_kind: str,
    expected_prefix: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("should not call urlopen")
        ),
    )
    client = _make_client(client_kind, max_retries=0)
    with pytest.raises(RuntimeError) as exc_info:
        client.ask({"period": 1}, {"q1": {"type": "noul"}})
    assert str(exc_info.value) == expected_prefix


@pytest.mark.parametrize("client_kind", ["jev", "openrouter"])
@pytest.mark.parametrize("status_code", [408, 429, 500, 502, 503, 504])
def test_http_decision_client_retries_transient_http_errors_with_retry_after(
    client_kind: str,
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    calls = 0

    def _fake_urlopen(
        req: urllib.request.Request, timeout: float | None = None
    ) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _make_http_error(
                status_code,
                body="rate limited",
                headers={"Retry-After": "3.5"},
            )
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "model": "resolved-v1",
                    "answers": {"q1": {"type": "noul", "noul": 0.42}},
                    "usage": {"input_tokens": 10, "output_tokens": 4},
                }
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(dm_mod.time, "sleep", lambda s: sleeps.append(s))

    client = _make_client(client_kind, max_retries=3)
    res = client.ask({"period": 1}, {"q1": {"type": "noul"}})

    assert calls == 2
    assert sleeps == [3.5]
    assert res.answers == {"q1": {"type": "noul", "noul": 0.42}}
    assert res.input_tokens == 10
    assert res.output_tokens == 4
    assert res.model_version == "resolved-v1"


@pytest.mark.parametrize(
    ("client_kind", "expected_prefix"),
    [
        ("jev", "Jev API error HTTP 400: bad payload"),
        ("openrouter", "OpenRouter Decisions error HTTP 400: bad payload"),
    ],
)
def test_http_decision_client_non_retryable_http_error_fails_immediately(
    client_kind: str,
    expected_prefix: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    calls = 0

    def _fake_urlopen(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise _make_http_error(400, body="bad payload", reason="Bad Request")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(dm_mod.time, "sleep", lambda s: sleeps.append(s))

    client = _make_client(client_kind, max_retries=4)
    with pytest.raises(RuntimeError) as exc_info:
        client.ask({"period": 1}, {"q1": {"type": "noul"}})

    assert str(exc_info.value) == expected_prefix
    assert calls == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("client_kind", "expected_prefix"),
    [
        ("jev", "Jev request failed after 3 attempts:"),
        ("openrouter", "OpenRouter Decisions request failed after 3 attempts:"),
    ],
)
@pytest.mark.parametrize("failure_mode", ["json", "network"])
def test_http_decision_client_retries_json_and_generic_errors_with_cap(
    client_kind: str,
    expected_prefix: str,
    failure_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    retry_delay_caps: list[float] = []
    calls = 0

    def _fake_urlopen(*_args: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        if failure_mode == "json":
            return _FakeHTTPResponse("{not-valid-json")
        raise TimeoutError("timed out")

    def _spy_retry_delay(
        attempt: int,
        base: float = 1.0,
        cap: float = 30.0,
        retry_after: str | None = None,
    ) -> float:
        retry_delay_caps.append(cap)
        return 0.0

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(dm_mod, "_retry_delay_s", _spy_retry_delay)
    monkeypatch.setattr(dm_mod.time, "sleep", lambda s: sleeps.append(s))

    client = _make_client(client_kind, max_retries=3)
    with pytest.raises(RuntimeError) as exc_info:
        client.ask({"period": 1}, {"q1": {"type": "noul"}})

    assert str(exc_info.value).startswith(expected_prefix)
    assert calls == 3
    assert len(sleeps) == 2
    assert retry_delay_caps == [20.0, 20.0]


@pytest.mark.parametrize("client_kind", ["jev", "openrouter"])
def test_http_decision_client_batch_chunking_aggregates_and_omits_chunk_headers(
    client_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_chunks: list[list[str]] = []

    def _fake_urlopen(
        req: urllib.request.Request, timeout: float | None = None
    ) -> _FakeHTTPResponse:
        payload = json.loads(req.data.decode("utf-8"))
        qkeys = list(payload["questions"].keys())
        seen_chunks.append(qkeys)
        answers = {k: {"choice": f"ans-{k}"} for k in qkeys}
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "model": "chunk-model-v1",
                    "answers": answers,
                    "usage": {"input_tokens": 100, "output_tokens": 5},
                }
            ),
            status=201,
            headers={"X-Request-Id": f"req-{len(seen_chunks)}"},
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    client = _make_client(client_kind, max_questions_per_batch=2)
    questions = {f"q{i}": {"type": "choice", "choices": ["a", "b"]} for i in range(5)}

    res = client.ask({"period": 2}, questions)

    assert seen_chunks == [["q0", "q1"], ["q2", "q3"], ["q4"]]
    assert set(res.answers.keys()) == {"q0", "q1", "q2", "q3", "q4"}
    assert res.input_tokens == 300
    assert res.output_tokens == 15
    assert res.model_version == "chunk-model-v1"
    assert res.status_code == 200
    assert res.raw_headers == {}


def test_typesafe_jev_provider_headers_utf8_byte_threshold_and_model_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_requests: list[urllib.request.Request] = []

    def _fake_urlopen(
        req: urllib.request.Request, timeout: float | None = None
    ) -> _FakeHTTPResponse:
        captured_requests.append(req)
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "answers": {"q1": {"type": "noul", "noul": 0.9}},
                    "usage": {"input_tokens": 12, "output_tokens": 3},
                }
            ),
            status=200,
            headers={
                "X-Trace-Id": "t-1",
                "Retry-After": "0",
                "Request-Id": "r-1",
                "TypeSafe-Region": "us-west",
                "Server": "nginx",
            },
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # Multibyte UTF-8 state: char count (100) < threshold (180) < UTF-8 encoded body bytes (>300)
    multibyte_state = "中" * 100
    client = TypeSafeJevClient(
        model_name="jev-latest",
        api_key="jev-secret",
        long_context_char_threshold=180,
    )
    res_long = client.ask(multibyte_state, {"q1": {"type": "noul"}})

    req_long = captured_requests[0]
    assert req_long.get_header("Authorization") == "Bearer jev-secret"
    assert req_long.get_header("Typesafe-danger-zone-long-context") == "true"
    assert res_long.model_version is None
    assert res_long.raw_headers == {
        "X-Trace-Id": "t-1",
        "Retry-After": "0",
        "Request-Id": "r-1",
        "TypeSafe-Region": "us-west",
    }

    # Short ASCII payload does not send long-context header
    client.ask("short", {"q1": {"type": "noul"}})
    req_short = captured_requests[1]
    assert req_short.get_header("Typesafe-danger-zone-long-context") is None


def test_openrouter_headers_qkey_roundtrip_fallbacks_and_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_requests: list[urllib.request.Request] = []
    orig_key_1 = "cand:V01/primary:risk"
    orig_key_2 = "very:long:" + ("x" * 70)
    expected_enc_1 = OpenRouterDecisionsClient._encode_qkey(orig_key_1)
    expected_enc_2 = OpenRouterDecisionsClient._encode_qkey(orig_key_2)

    assert expected_enc_1 == "cand__V01__primary__risk"
    assert len(expected_enc_2) == 64

    def _fake_urlopen(
        req: urllib.request.Request, timeout: float | None = None
    ) -> _FakeHTTPResponse:
        captured_requests.append(req)
        payload = json.loads(req.data.decode("utf-8"))
        assert set(payload["questions"].keys()) == {expected_enc_1, expected_enc_2}
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "results": {
                        expected_enc_1: {"type": "noul", "noul": 0.15},
                        expected_enc_2: {"type": "noul", "noul": 0.85},
                        "unmapped_extra": {"type": "noul", "noul": 0.5},
                    },
                    "usage": {
                        "prompt_tokens": 77,
                        "completion_tokens": 9,
                        "cost": 0.00123,
                    },
                }
            ),
            status=200,
            headers={
                "X-Request-Id": "or-req-1",
                "TypeSafe-Ignored": "nope",
                "Server": "cloudflare",
            },
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    client = OpenRouterDecisionsClient(
        model_name="cloudflare/clef-flash",
        api_key="or-secret",
    )
    res = client.ask(
        {"period": 3},
        {
            orig_key_1: {"type": "noul"},
            orig_key_2: {"type": "noul"},
        },
    )

    req = captured_requests[0]
    assert req.get_header("Authorization") == "Bearer or-secret"
    assert req.get_header("Http-referer") == "https://spof-bench.uairi.org"
    assert req.get_header("X-title") == "SPOF-Bench Decision Model Edition"
    assert res.answers == {
        orig_key_1: {"type": "noul", "noul": 0.15},
        orig_key_2: {"type": "noul", "noul": 0.85},
        "unmapped_extra": {"type": "noul", "noul": 0.5},
    }
    assert res.input_tokens == 77
    assert res.output_tokens == 9
    assert res.model_version == "cloudflare/clef-flash"
    assert res.raw_headers == {
        "X-Request-Id": "or-req-1",
        "x-openrouter-cost": "0.00123",
    }


@pytest.mark.parametrize("client_kind", ["jev", "openrouter"])
@pytest.mark.parametrize("status_code", [401, 500])
def test_http_decision_client_redacts_http_error_echoes_and_suppresses_cause(
    client_kind: str,
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dm_mod.time, "sleep", lambda _s: None)
    api_key = f"dm-secret-{client_kind}-8899"

    def _raise_http_error(
        req: urllib.request.Request, timeout: float | None = None
    ) -> Any:
        body = (
            f'{{"error": "invalid Bearer {api_key} at '
            f"https://api.example.test/v1?token=DMQUERYSECRET77&ok=1 "
            f'with sk-or-v1-abcdef1234567890"}}'
        )
        raise _make_http_error(
            status_code,
            body=body,
            reason="Unauthorized" if status_code == 401 else "Internal Server Error",
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_http_error)
    client = _make_client(client_kind, api_key=api_key, max_retries=2)

    with pytest.raises(RuntimeError) as exc_info:
        client.ask({"period": 1}, {"q1": {"type": "noul"}})

    msg = str(exc_info.value)
    assert f"HTTP {status_code}" in msg
    for leaked in (api_key, "DMQUERYSECRET77", "sk-or-v1-abcdef1234567890"):
        assert leaked not in msg
    assert "REDACTED" in msg
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


@pytest.mark.parametrize("client_kind", ["jev", "openrouter"])
def test_http_decision_client_redacts_urlerror_query_secrets_and_suppresses_cause(
    client_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dm_mod.time, "sleep", lambda _s: None)
    api_key = f"dm-net-secret-{client_kind}-4455"

    def _raise_url_error(
        req: urllib.request.Request, timeout: float | None = None
    ) -> Any:
        raise urllib.error.URLError(
            f"connection failed for {req.full_url}?api_key=URLERRSECRET66 using {api_key}"
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_url_error)
    client = _make_client(client_kind, api_key=api_key, max_retries=2)

    with pytest.raises(RuntimeError) as exc_info:
        client.ask({"period": 1}, {"q1": {"type": "noul"}})

    msg = str(exc_info.value)
    assert api_key not in msg
    assert "URLERRSECRET66" not in msg
    assert "REDACTED" in msg
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


@pytest.mark.parametrize("client_kind", ["jev", "openrouter"])
def test_http_decision_client_filters_sensitive_response_headers_while_keeping_request_id(
    client_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_urlopen(
        req: urllib.request.Request, timeout: float | None = None
    ) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "model": "test-dm-v1",
                    "answers": {"q1": {"type": "noul", "noul": 0.5}},
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                }
            ),
            status=200,
            headers={
                "X-Request-Id": "req-keep-123",
                "X-Api-Key": "leaked-api-key",
                "X-Session-Token": "leaked-token",
                "X-Auth-User": "leaked-auth",
                "X-Client-Secret": "leaked-secret",
                "X-Set-Cookie": "session=leaked-cookie",
                "TypeSafe-Api-Key": "leaked-ts-key",
                "Request-Auth": "leaked-req-auth",
                "Retry-After": "0",
            },
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    client = _make_client(client_kind, api_key="safe-test-key-1234")
    res = client.ask({"period": 1}, {"q1": {"type": "noul"}})

    assert res.raw_headers == {
        "X-Request-Id": "req-keep-123",
        "Retry-After": "0",
    }


def test_http_decision_client_keyless_local_and_allow_empty_api_key_omits_auth_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "should-not-leak-to-localhost")
    monkeypatch.setenv("OPENROUTER_API_KEY", "should-not-leak-or-localhost")
    monkeypatch.delenv("JEV_KEY_FILE", raising=False)

    captured: list[urllib.request.Request] = []

    def _fake_urlopen(
        req: urllib.request.Request, timeout: float | None = None
    ) -> _FakeHTTPResponse:
        captured.append(req)
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "model": "openjev-local",
                    "answers": {"q1": {"type": "noul", "noul": 0.5}},
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                }
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # 1. Local loopback Jev client (openjev) works keyless and omits Authorization header
    local_jev = TypeSafeJevClient(
        model_name="openjev-local",
        base_url="http://127.0.0.1:8000/v1/systemone",
    )
    assert local_jev._api_key == ""
    local_jev.ask({"period": 1}, {"q1": {"type": "noul"}})
    assert captured[-1].get_header("Authorization") is None

    # 2. Remote self-hosted client with allow_empty_api_key=True omits Authorization header
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    remote_keyless = TypeSafeJevClient(
        model_name="openjev-remote",
        base_url="https://selfhosted.example.com/v1/systemone",
        allow_empty_api_key=True,
    )
    assert remote_keyless._api_key == ""
    remote_keyless.ask({"period": 1}, {"q1": {"type": "noul"}})
    assert captured[-1].get_header("Authorization") is None


@pytest.mark.parametrize("mode", ["action_head", "belief_optimizer"])
def test_decision_model_backend_preserves_openrouter_cost_in_telemetry_and_run_metadata(
    mode: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _CostedMockDecisionClient(DecisionClient):
        provider_name = "openrouter_decisions"

        def __init__(self) -> None:
            self.model_name = "cloudflare/clef-flash"
            self._delegate = MockDecisionClient(
                model_name="cloudflare/clef-flash", probe_steps=1
            )
            self.calls = 0

        def ask(
            self,
            state: str | dict[str, Any],
            questions: dict[str, dict[str, Any]],
        ) -> dm_mod.DecisionBatchResponse:
            self.calls += 1
            res = self._delegate.ask(state, questions)
            res.raw_headers = {"x-openrouter-cost": "0.00125"}
            return res

    pack = BenchmarkPack.load(MINI_PACK, verify=True)
    pack.items = pack.items[:1]
    client = _CostedMockDecisionClient()
    backend = DecisionModelBackend(client=client, mode=mode)
    runner = BenchmarkRunner(backend, save_transcripts=True, runoff_samples=200)
    report = runner.run_pack(pack)
    stderr_out = capsys.readouterr().err

    # Telemetry inside transcripts retains per-call openrouter_cost_usd
    transcripts = report["items"][0]["transcripts"]
    telemetry_costs: list[float] = []
    for period_tr in transcripts:
        for msg in period_tr["messages"]:
            if msg.get("role") == "assistant" and msg.get("reasoning_content"):
                tel = json.loads(msg["reasoning_content"])
                if "openrouter_cost_usd" in tel:
                    telemetry_costs.append(float(tel["openrouter_cost_usd"]))
                for ev in tel.get("prior_events") or []:
                    if "openrouter_cost_usd" in ev:
                        telemetry_costs.append(float(ev["openrouter_cost_usd"]))
    assert len(telemetry_costs) == client.calls
    assert all(c == pytest.approx(0.00125) for c in telemetry_costs)

    # Progress output and run_metadata report actual billed USD without altering TokenUsage
    expected_total_cost = round(client.calls * 0.00125, 6)
    assert report["run_metadata"]["actual_cost_usd"] == pytest.approx(
        expected_total_cost
    )
    assert "billed $" in stderr_out
    assert set(report["items"][0]["usage"].keys()) == {
        "prompt_tokens",
        "cached_prompt_tokens",
        "cache_creation_tokens",
        "completion_tokens",
        "reasoning_tokens",
    }
