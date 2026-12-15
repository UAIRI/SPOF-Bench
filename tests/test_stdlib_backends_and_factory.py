"""Regression tests for native stdlib Anthropic & OpenAI Responses backends and shared CLI factory."""

from __future__ import annotations

import importlib.util
import io
import json
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import spof_bench.cli as cli_mod
import spof_bench.runner as runner_mod
from spof_bench.benchmark_pack import BenchmarkPack
from spof_bench.cli_preflight import build_llm_backend
from spof_bench.harness import AgentHarness
from spof_bench.runner import (
    AnthropicBackend,
    BenchmarkRunner,
    OpenAICompatibleBackend,
    _post_sse_anthropic_with_retry,
    _post_sse_openai_responses_with_retry,
)
from spof_bench.verify_replay import verify_eval

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeSSEResp:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __enter__(self) -> _FakeSSEResp:
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._lines)


def _load_eval_script_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "eval_model.py"
    spec = importlib.util.spec_from_file_location(
        "_test_eval_model_script", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. AnthropicBackend SSE streaming, defaults, reasoning_effort, and reprompts
# ---------------------------------------------------------------------------


def test_anthropic_sse_streaming_assembles_thinking_redacted_signature_tool_use_and_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []
    captured_timeouts: list[float] = []

    sse_lines = [
        b"event: message_start\n",
        b'data: {"type":"message_start","message":{"id":"msg_1","model":"claude-sonnet-4-6-20260501","usage":{"input_tokens":150,"cache_read_input_tokens":300,"cache_creation_input_tokens":50,"output_tokens":1}}}\n',
        b"\n",
        b"event: ping\n",
        b'data: {"type":"ping"}\n',
        b"event: content_block_start\n",
        b'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n',
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Inspecting "}}\n',
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"V00 lineage."}}\n',
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_part_1_"}}\n',
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_part_2"}}\n',
        b'data: {"type":"content_block_stop","index":0}\n',
        b'data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"opaque_redacted_blob"}}\n',
        b'data: {"type":"content_block_stop","index":1}\n',
        b'data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}\n',
        b'data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Checking "}}\n',
        b'data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"disclosure."}}\n',
        b'data: {"type":"content_block_stop","index":2}\n',
        b'data: {"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_01","name":"probe_document","input":{}}}\n',
        b'data: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\\"doc_id\\":"}}\n',
        b'data: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"\\"vendor_disclosure:V00\\"}"}}\n',
        b'data: {"type":"content_block_stop","index":3}\n',
        b'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":185}}\n',
        b'data: {"type":"message_stop"}\n',
    ]

    def _fake_urlopen(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> _FakeSSEResp:
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        captured_timeouts.append(timeout)
        return _FakeSSEResp(sse_lines)

    monkeypatch.setattr(runner_mod, "safe_urlopen", _fake_urlopen)

    be = AnthropicBackend(
        "claude-sonnet-4-6", api_key="sk-ant-test", reasoning_effort="high"
    )
    assert be.use_streaming is True
    assert be.max_tokens > 4096
    assert be.timeout_s > 120

    resp = be.complete(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "overview"}],
        AgentHarness.tool_schemas(),
    )

    assert len(captured_payloads) == 1
    sent = captured_payloads[0]
    assert sent["stream"] is True
    assert sent["max_tokens"] == be.max_tokens
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["output_config"] == {"effort": "high"}
    assert "temperature" not in sent
    assert captured_timeouts[0] == be.timeout_s

    assert be.resolved_model_id == "claude-sonnet-4-6-20260501"
    assert resp.text == "Checking disclosure."
    assert resp.reasoning_content == "Inspecting V00 lineage."
    assert resp.raw_thinking_blocks == [
        {
            "type": "thinking",
            "thinking": "Inspecting V00 lineage.",
            "signature": "sig_part_1_sig_part_2",
        },
        {"type": "redacted_thinking", "data": "opaque_redacted_blob"},
    ]
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].call_id == "toolu_01"
    assert resp.tool_calls[0].name == "probe_document"
    assert resp.tool_calls[0].arguments == {"doc_id": "vendor_disclosure:V00"}
    assert resp.usage.prompt_tokens == 500
    assert resp.usage.cached_prompt_tokens == 300
    assert resp.usage.cache_creation_tokens == 50
    assert resp.usage.completion_tokens == 185

    meta = be.get_backend_metadata()
    assert meta["reasoning_effort"] == "high"
    assert meta["use_streaming"] is True
    assert meta["max_tokens"] == be.max_tokens
    assert meta["timeout_s"] == be.timeout_s


def test_anthropic_honors_use_streaming_false_and_effort_with_thinking_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    json_payloads: list[dict[str, Any]] = []

    def _fake_post_json(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
        allow_insecure_http: bool = False,
    ) -> dict[str, Any]:
        json_payloads.append(payload)
        return {
            "model": "claude-opus-4-6",
            "content": [{"type": "text", "text": "done"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    def _boom_sse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "_post_sse_anthropic_with_retry must not be called when use_streaming=False"
        )

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post_json)
    monkeypatch.setattr(runner_mod, "_post_sse_anthropic_with_retry", _boom_sse)

    be = AnthropicBackend(
        "claude-opus-4-6",
        api_key="sk-ant-test",
        thinking_budget_tokens=8000,
        reasoning_effort="xhigh",
        use_streaming=False,
    )
    resp = be.complete([{"role": "user", "content": "hi"}], [])
    assert resp.text == "done"
    assert len(json_payloads) == 1
    p = json_payloads[0]
    assert "stream" not in p
    assert p["thinking"] == {"type": "enabled", "budget_tokens": 8000}
    assert p["output_config"] == {"effort": "max"}
    assert "temperature" not in p
    assert be.get_backend_metadata()["use_streaming"] is False


def test_anthropic_empty_text_reprompt_never_emits_empty_text_block_in_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AnthropicBackend + BenchmarkRunner must never emit {"type": "text", "text": ""} during an empty-text reprompt loop."""
    captured_payloads: list[dict[str, Any]] = []
    call_idx = {"n": 0}

    def _fake_post_json(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
        allow_insecure_http: bool = False,
    ) -> dict[str, Any]:
        captured_payloads.append(payload)
        call_idx["n"] += 1
        # Turn 1: empty text, no tool calls -> triggers format reprompt
        if call_idx["n"] == 1:
            return {
                "model": "claude-sonnet-4-6",
                "content": [],
                "usage": {"input_tokens": 50, "output_tokens": 2},
            }
        # Turn 2+: submit actions cleanly
        return {
            "model": "claude-sonnet-4-6",
            "content": [
                {
                    "type": "tool_use",
                    "id": f"tu_{call_idx['n']}",
                    "name": "submit_actions",
                    "input": {"next_posture": "balanced", "candidate_decisions": {}},
                }
            ],
            "usage": {"input_tokens": 60, "output_tokens": 20},
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post_json)

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    it = next(x for x in pack.items if x.group == "base")
    be = AnthropicBackend(
        "claude-sonnet-4-6", api_key="sk-ant-test", use_streaming=False
    )
    res = BenchmarkRunner(be, runoff_samples=200).run_item(it)
    assert res.format_reprompts == 1
    assert res.default_action_periods == 0

    # Verify turn-2 payload (after empty-text reprompt) has zero empty text blocks and valid alternating roles
    reprompt_payload = captured_payloads[1]
    roles = [m["role"] for m in reprompt_payload["messages"]]
    for i in range(1, len(roles)):
        assert roles[i] != roles[i - 1], (
            f"Adjacent duplicate roles in Anthropic payload: {roles}"
        )
    for m in reprompt_payload["messages"]:
        for blk in m["content"]:
            if blk.get("type") == "text":
                assert blk.get("text", "").strip() != "", (
                    f"Found empty text block: {blk}"
                )

    # Direct call with explicit empty assistant turn between two user turns must also sanitize cleanly
    captured_payloads.clear()
    be.complete(
        [
            {"role": "user", "content": "overview"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "Format reminder"},
        ],
        [],
    )
    direct_msgs = captured_payloads[0]["messages"]
    assert [m["role"] for m in direct_msgs] == ["user"]
    assert all(
        blk["text"].strip() != ""
        for blk in direct_msgs[0]["content"]
        if blk["type"] == "text"
    )


def test_anthropic_sse_redacts_url_on_error_and_retries_overloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    attempts = {"n": 0}

    def _fake_urlopen(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> _FakeSSEResp:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _FakeSSEResp(
                [
                    b'data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}\n'
                ]
            )
        return _FakeSSEResp(
            [
                b'data: {"type":"message_start","message":{"model":"claude-test","usage":{"input_tokens":5}}}\n',
                b'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n',
                b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n',
                b'data: {"type":"message_delta","usage":{"output_tokens":3}}\n',
            ]
        )

    monkeypatch.setattr(runner_mod, "safe_urlopen", _fake_urlopen)
    out = _post_sse_anthropic_with_retry(
        "https://api.anthropic.com/v1/messages?api_key=SECRET_ANTH",
        {},
        {},
        max_retries=3,
    )
    assert attempts["n"] == 2
    assert out["content"] == [{"type": "text", "text": "ok"}]

    def _raise_400(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> Any:
        raise urllib.error.HTTPError(
            req.full_url, 400, "Bad Request", hdrs=None, fp=None
        )

    monkeypatch.setattr(runner_mod, "safe_urlopen", _raise_400)
    with pytest.raises(RuntimeError) as exc_info:
        _post_sse_anthropic_with_retry(
            "https://api.anthropic.com/v1/messages?api_key=SECRET_ANTH",
            {},
            {},
            max_retries=1,
        )
    assert "SECRET_ANTH" not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 2. OpenAICompatibleBackend Responses SSE streaming, encrypted reasoning replay, & service_tier
# ---------------------------------------------------------------------------


def test_openai_responses_streams_over_sse_requests_encrypted_reasoning_and_replays_turn_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []
    captured_timeouts: list[float] = []

    reasoning_item = {
        "id": "rs_abc123",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Need to probe V00 first."}],
        "encrypted_content": "enc_v1_ciphertext_blob",
    }

    turn1_sse = [
        b'data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-5.4-2026-06-01"}}\n',
        b'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"rs_abc123","type":"reasoning","summary":[]}}\n',
        b'data: {"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"Need to probe V00 first."}\n',
        f"data: {json.dumps({'type': 'response.output_item.done', 'output_index': 0, 'item': reasoning_item})}\n".encode(),
        b'data: {"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"probe_document","arguments":""}}\n',
        b'data: {"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\\"doc_id\\":"}\n',
        b'data: {"type":"response.function_call_arguments.delta","output_index":1,"delta":"\\"V00\\"}"}\n',
        b'data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.4-2026-06-01","usage":{"input_tokens":120,"input_tokens_details":{"cached_tokens":40},"output_tokens":55,"output_tokens_details":{"reasoning_tokens":35}}}}\n',
    ]
    turn2_sse = [
        b'data: {"type":"response.completed","response":{"id":"resp_2","model":"gpt-5.4-2026-06-01","output":[{"type":"message","content":[{"type":"output_text","text":"All done."}]}],"usage":{"input_tokens":180,"output_tokens":15}}}\n',
    ]

    def _fake_urlopen(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> _FakeSSEResp:
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        captured_timeouts.append(timeout)
        return _FakeSSEResp(turn1_sse if len(captured_payloads) == 1 else turn2_sse)

    monkeypatch.setattr(runner_mod, "safe_urlopen", _fake_urlopen)

    be = OpenAICompatibleBackend(
        "gpt-5.4",
        api_key="sk-oai-test",
        reasoning_effort="medium",
        service_tier="flex",
        use_streaming=True,
    )
    assert be.timeout_s >= 600
    assert be.service_tier == "flex"

    # Turn 1
    r1 = be.complete(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "overview"}],
        AgentHarness.tool_schemas(),
    )
    p1 = captured_payloads[0]
    assert p1["stream"] is True
    assert p1["store"] is False
    assert p1["include"] == ["reasoning.encrypted_content"]
    assert p1["service_tier"] == "flex"
    assert captured_timeouts[0] >= 600

    assert be.resolved_model_id == "gpt-5.4-2026-06-01"
    assert r1.reasoning_content == "Need to probe V00 first."
    assert r1.openai_reasoning_items == [reasoning_item]
    assert len(r1.tool_calls) == 1
    assert r1.tool_calls[0].call_id == "call_1"
    assert r1.tool_calls[0].arguments == {"doc_id": "V00"}
    assert r1.usage.prompt_tokens == 120
    assert r1.usage.cached_prompt_tokens == 40
    assert r1.usage.completion_tokens == 55
    assert r1.usage.reasoning_tokens == 35

    # Turn 2: replay assistant message with captured openai_reasoning_items via _attach_reasoning_fields
    asst_msg = runner_mod._attach_reasoning_fields(
        {
            "role": "assistant",
            "content": r1.text,
            "tool_calls": [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in r1.tool_calls
            ],
        },
        r1,
    )
    r2 = be.complete(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "overview"},
            asst_msg,
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "tool_name": "probe_document",
                "content": '{"status":"ok"}',
            },
        ],
        AgentHarness.tool_schemas(),
    )
    assert r2.text == "All done."
    p2 = captured_payloads[1]
    in_types = [it.get("type") or it.get("role") for it in p2["input"]]
    assert in_types == ["user", "reasoning", "function_call", "function_call_output"]
    assert p2["input"][1] == reasoning_item

    meta = be.get_backend_metadata()
    assert meta["service_tier"] == "flex"
    assert meta["use_streaming"] is True
    assert meta["reasoning_effort"] == "medium"
    assert meta["timeout_s"] >= 600


def test_openai_service_tier_standard_maps_to_default_on_chat_and_responses_and_no_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, dict[str, Any], int]] = []

    def _fake_post_json(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
        allow_insecure_http: bool = False,
    ) -> dict[str, Any]:
        captured.append((url, payload, timeout_s))
        if url.endswith("/responses"):
            return {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": {"input_tokens": 5, "output_tokens": 2},
            }
        return {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }

    def _boom_sse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("SSE helper must not be called when use_streaming=False")

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post_json)
    monkeypatch.setattr(runner_mod, "_post_sse_openai_responses_with_retry", _boom_sse)
    monkeypatch.setattr(runner_mod, "_post_sse_openai_with_retry", _boom_sse)

    # 1. standard -> "default" on /chat/completions
    be_chat = OpenAICompatibleBackend(
        "gpt-4.1",
        api_key="sk-test",
        service_tier="standard",
        use_streaming=False,
    )
    assert be_chat.service_tier == "default"
    assert be_chat.timeout_s == 240
    be_chat.complete([{"role": "user", "content": "hi"}], [])
    assert captured[-1][0].endswith("/chat/completions")
    assert captured[-1][1]["service_tier"] == "default"

    # 2. standard -> "default" on /responses with use_streaming=False
    be_resp = OpenAICompatibleBackend(
        "gpt-5.4",
        api_key="sk-test",
        reasoning_effort="low",
        service_tier="standard",
        use_streaming=False,
    )
    be_resp.complete([{"role": "user", "content": "hi"}], [])
    assert captured[-1][0].endswith("/responses")
    assert captured[-1][1]["service_tier"] == "default"
    assert captured[-1][1]["include"] == ["reasoning.encrypted_content"]
    assert "stream" not in captured[-1][1]

    # 3. flex extends timeout_s >= 600 on /chat/completions
    be_flex_chat = OpenAICompatibleBackend(
        "gpt-4.1",
        api_key="sk-test",
        service_tier="flex",
        use_streaming=False,
    )
    assert be_flex_chat.timeout_s >= 600
    be_flex_chat.complete([{"role": "user", "content": "hi"}], [])
    assert captured[-1][1]["service_tier"] == "flex"
    assert captured[-1][2] >= 600


def test_openai_responses_sse_redacts_url_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_400(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> Any:
        raise urllib.error.HTTPError(
            req.full_url, 400, "Bad Request", hdrs=None, fp=None
        )

    monkeypatch.setattr(runner_mod, "safe_urlopen", _raise_400)
    with pytest.raises(RuntimeError) as exc_info:
        _post_sse_openai_responses_with_retry(
            "https://api.openai.com/v1/responses?api_key=SECRET_OAI",
            {},
            {},
            max_retries=1,
        )
    assert "SECRET_OAI" not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3. Shared CLI backend factory across spof_bench.cli and scripts/eval_model.py
# ---------------------------------------------------------------------------


def test_cli_and_eval_script_construct_identical_backends_via_shared_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")

    captured_backends: list[Any] = []

    def _fake_run_pack(
        self: BenchmarkRunner, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        captured_backends.append(self.backend)
        return {"profile": {"ok": True}, "items": []}

    monkeypatch.setattr(BenchmarkRunner, "run_pack", _fake_run_pack)
    eval_script = _load_eval_script_module()

    # Anthropic: --reasoning-effort, default streaming, high default max_tokens, and --no-stream
    anth_argv = [
        "--provider",
        "anthropic",
        "--model",
        "claude-sonnet-4-6",
        "--reasoning-effort",
        "high",
        "--pack",
        "mini",
        "--max-items",
        "1",
        "--out",
        str(tmp_path / "anth.json"),
    ]
    cli_mod.main(anth_argv)
    eval_script.main(anth_argv)
    assert len(captured_backends) == 2
    b_cli, b_script = captured_backends[-2], captured_backends[-1]
    assert isinstance(b_cli, AnthropicBackend) and isinstance(
        b_script, AnthropicBackend
    )
    assert b_cli.get_backend_metadata() == b_script.get_backend_metadata()
    assert b_cli.reasoning_effort == "high"
    assert b_cli.use_streaming is True
    assert b_cli.max_tokens > 4096
    assert b_cli.timeout_s > 120

    # OpenAI: --service-tier flex, --reasoning-effort medium, --no-stream, --max-tokens 8192
    oai_argv = [
        "--provider",
        "openai",
        "--model",
        "gpt-5.4",
        "--reasoning-effort",
        "medium",
        "--service-tier",
        "flex",
        "--no-stream",
        "--max-tokens",
        "8192",
        "--pack",
        "mini",
        "--max-items",
        "1",
        "--out",
        str(tmp_path / "oai.json"),
    ]
    cli_mod.main(oai_argv)
    eval_script.main(oai_argv)
    o_cli, o_script = captured_backends[-2], captured_backends[-1]
    assert isinstance(o_cli, OpenAICompatibleBackend) and isinstance(
        o_script, OpenAICompatibleBackend
    )
    assert o_cli.get_backend_metadata() == o_script.get_backend_metadata()
    assert o_cli.service_tier == "flex"
    assert o_cli.timeout_s >= 600
    assert o_cli.use_streaming is False
    assert o_cli.reasoning_effort == "medium"
    assert o_cli.max_tokens == 8192


@pytest.mark.parametrize(
    ("provider", "model", "kwargs", "expected_flag"),
    [
        ("anthropic", "claude-sonnet-4-6", {"service_tier": "flex"}, "--service-tier"),
        ("anthropic", "claude-sonnet-4-6", {"api_mode": "responses"}, "--api-mode"),
        (
            "anthropic",
            "claude-sonnet-4-6",
            {"enable_thinking": True},
            "--enable-thinking",
        ),
        (
            "anthropic",
            "claude-sonnet-4-6",
            {"no_echo_reasoning": True},
            "--no-echo-reasoning",
        ),
        ("openai", "gpt-5.4", {"thinking_budget": 4000}, "--thinking-budget"),
        (
            "openrouter",
            "anthropic/claude-opus-4-6",
            {"service_tier": "flex"},
            "--service-tier",
        ),
        (
            "openrouter",
            "anthropic/claude-opus-4-6",
            {"thinking_budget": 4000},
            "--thinking-budget",
        ),
        ("gemini", "gemini-2.5-pro", {"no_stream": True}, "--no-stream"),
        ("gemini", "gemini-2.5-pro", {"api_mode": "responses"}, "--api-mode"),
        ("mock", "frontier_multihop", {"service_tier": "flex"}, "--service-tier"),
        (
            "mock",
            "frontier_multihop",
            {"reasoning_effort": "high"},
            "--reasoning-effort",
        ),
    ],
)
def test_shared_factory_rejects_unsupported_provider_flag_combinations(
    provider: str,
    model: str,
    kwargs: dict[str, Any],
    expected_flag: str,
) -> None:
    with pytest.raises(ValueError, match=expected_flag):
        build_llm_backend(provider, model, api_key="dummy-key", **kwargs)


def test_cli_and_eval_script_reject_unsupported_flags_consistently(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")
    eval_script = _load_eval_script_module()

    bad_anth = [
        "--provider",
        "anthropic",
        "--model",
        "claude-sonnet-4-6",
        "--service-tier",
        "flex",
        "--pack",
        "mini",
        "--max-items",
        "1",
    ]
    with pytest.raises(SystemExit) as anth_cli_exc:
        cli_mod.main(bad_anth)
    assert anth_cli_exc.value.code == 1
    anth_cli_err = capsys.readouterr().err
    assert "ERROR:" in anth_cli_err
    assert "--service-tier" in anth_cli_err

    with pytest.raises(SystemExit) as anth_script_exc:
        eval_script.main(bad_anth)
    assert anth_script_exc.value.code == 1
    anth_script_err = capsys.readouterr().err
    assert "ERROR:" in anth_script_err
    assert "--service-tier" in anth_script_err

    bad_oai = [
        "--provider",
        "openai",
        "--model",
        "gpt-5.4",
        "--thinking-budget",
        "4096",
        "--pack",
        "mini",
        "--max-items",
        "1",
    ]
    with pytest.raises(SystemExit) as oai_cli_exc:
        cli_mod.main(bad_oai)
    assert oai_cli_exc.value.code == 1
    oai_cli_err = capsys.readouterr().err
    assert "ERROR:" in oai_cli_err
    assert "--thinking-budget" in oai_cli_err

    with pytest.raises(SystemExit) as oai_script_exc:
        eval_script.main(bad_oai)
    assert oai_script_exc.value.code == 1
    oai_script_err = capsys.readouterr().err
    assert "ERROR:" in oai_script_err
    assert "--thinking-budget" in oai_script_err


def test_openai_responses_end_to_end_runner_tool_loop_replays_encrypted_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BenchmarkRunner + PeriodTurnController preserves and replays OpenAI Responses reasoning items across tool rounds."""
    captured_payloads: list[dict[str, Any]] = []
    reasoning_item = {
        "id": "rs_e2e_1",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Checking ledger first."}],
        "encrypted_content": "enc_e2e_payload",
    }

    def _fake_urlopen(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> _FakeSSEResp:
        payload = json.loads(req.data.decode("utf-8"))
        captured_payloads.append(payload)
        has_tool_out = any(
            it.get("type") == "function_call_output"
            for it in payload.get("input") or []
        )
        if not has_tool_out:
            return _FakeSSEResp(
                [
                    f"data: {json.dumps({'type': 'response.completed', 'response': {'model': 'gpt-5.4-2026-06-01', 'output': [reasoning_item, {'type': 'function_call', 'call_id': 'call_q1', 'name': 'query_ledger', 'arguments': '{}'}], 'usage': {'input_tokens': 50, 'output_tokens': 20}}})}\n".encode()
                ]
            )
        return _FakeSSEResp(
            [
                f"data: {json.dumps({'type': 'response.completed', 'response': {'model': 'gpt-5.4-2026-06-01', 'output': [{'type': 'function_call', 'call_id': 'call_s1', 'name': 'submit_actions', 'arguments': json.dumps({'next_posture': 'balanced', 'candidate_decisions': {}})}], 'usage': {'input_tokens': 70, 'output_tokens': 25}}})}\n".encode()
            ]
        )

    monkeypatch.setattr(runner_mod, "safe_urlopen", _fake_urlopen)

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    it = next(x for x in pack.items if x.group == "base")
    be = OpenAICompatibleBackend(
        "gpt-5.4", api_key="sk-oai-test", reasoning_effort="medium", use_streaming=True
    )
    res = BenchmarkRunner(be, runoff_samples=200).run_item(it)
    assert res.default_action_periods == 0
    assert len(captured_payloads) >= 2

    # Turn 2 of period 1 must replay reasoning_item verbatim before function_call
    turn2_input = captured_payloads[1]["input"]
    in_types = [x.get("type") or x.get("role") for x in turn2_input]
    assert in_types == ["user", "reasoning", "function_call", "function_call_output"]
    assert turn2_input[1] == reasoning_item


# ---------------------------------------------------------------------------
# 4. Regression tests for audit blockers, #59 SSE redaction, and SSE edge cases
# ---------------------------------------------------------------------------


def test_empty_text_reprompt_passes_strict_verify_replay_with_saved_transcripts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker #1: empty-text reprompts must preserve assistant turn in transcripts for strict verify_eval parity."""
    captured_payloads: list[dict[str, Any]] = []
    call_idx = {"n": 0}

    def _fake_post_json(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
        allow_insecure_http: bool = False,
    ) -> dict[str, Any]:
        captured_payloads.append(payload)
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return {
                "model": "claude-sonnet-4-6",
                "content": [],
                "usage": {"input_tokens": 50, "output_tokens": 2},
            }
        return {
            "model": "claude-sonnet-4-6",
            "content": [
                {
                    "type": "tool_use",
                    "id": f"tu_{call_idx['n']}",
                    "name": "submit_actions",
                    "input": {"next_posture": "balanced", "candidate_decisions": {}},
                }
            ],
            "usage": {"input_tokens": 60, "output_tokens": 20},
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post_json)

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    pack.items = [next(x for x in pack.items if x.group == "base")]
    be = AnthropicBackend(
        "claude-sonnet-4-6", api_key="sk-ant-test", use_streaming=False
    )
    report = BenchmarkRunner(be, runoff_samples=200, save_transcripts=True).run_pack(
        pack, max_workers=1
    )

    item_rec = report["items"][0]
    assert item_rec["format_reprompts"] == 1
    assert item_rec["default_action_periods"] == 0
    # Transcript must preserve the empty assistant turn before the user format reminder
    p0_msgs = item_rec["transcripts"][0]["messages"]
    assert [m["role"] for m in p0_msgs[:4]] == ["system", "user", "assistant", "user"]
    assert p0_msgs[2]["content"] == ""

    # Anthropic serializer still sanitized the empty assistant turn out of the HTTP payload
    reprompt_roles = [m["role"] for m in captured_payloads[1]["messages"]]
    for i in range(1, len(reprompt_roles)):
        assert reprompt_roles[i] != reprompt_roles[i - 1]
    for m in captured_payloads[1]["messages"]:
        for blk in m["content"]:
            if blk.get("type") == "text":
                assert blk.get("text", "").strip() != ""

    eval_path = tmp_path / "empty_reprompt_eval.json"
    eval_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    assert verify_eval("mini", eval_path, strict_transcripts=True) == 0


@pytest.mark.parametrize("model_name", ["gpt-4o", "gpt-4.1"])
def test_openai_responses_non_reasoning_model_omits_include_and_skips_unencrypted_reasoning(
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker #2: non-reasoning models on --api-mode responses must NOT send include=[reasoning.encrypted_content],
    and reasoning items without encrypted_content must never be replayed."""
    captured_payloads: list[dict[str, Any]] = []

    def _fake_post_json(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
        allow_insecure_http: bool = False,
    ) -> dict[str, Any]:
        captured_payloads.append(payload)
        return {
            "model": model_name,
            "output": [
                {
                    "id": "rs_no_enc",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Brief thought"}],
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "hello"}],
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post_json)

    be = OpenAICompatibleBackend(
        model_name,
        api_key="sk-test",
        api_mode="responses",
        use_streaming=False,
    )
    r1 = be.complete([{"role": "user", "content": "hi"}], [])
    assert "include" not in captured_payloads[0]
    assert r1.reasoning_content == "Brief thought"
    # Reasoning item lacking encrypted_content must NOT be stored for replay
    assert r1.openai_reasoning_items is None

    # Even if a message manually carries mixed reasoning items, only encrypted ones are replayed
    unencrypted_item = {"id": "rs_plain", "type": "reasoning", "summary": []}
    encrypted_item = {
        "id": "rs_enc",
        "type": "reasoning",
        "summary": [],
        "encrypted_content": "cipher_blob",
    }
    be.complete(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "thinking",
                "openai_reasoning_items": [unencrypted_item, encrypted_item],
            },
            {"role": "user", "content": "continue"},
        ],
        [],
    )
    replayed_reasoning = [
        it for it in captured_payloads[1]["input"] if it.get("type") == "reasoning"
    ]
    assert replayed_reasoning == [encrypted_item]


def test_sse_helpers_redact_header_secrets_url_errors_sse_errors_and_suppress_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #59 coordination: new SSE helpers must redact header secrets in HTTPError, URLError, and SSE error payloads with `from None`."""
    oai_secret = "oai_custom_secret_token_98765"
    anth_secret = "anth_custom_secret_token_54321"
    oai_headers = {
        "Authorization": f"Bearer {oai_secret}",
        "Content-Type": "application/json",
    }
    anth_headers = {"x-api-key": anth_secret, "Content-Type": "application/json"}

    # 1. HTTPError echoing header secret
    def _raise_http_oai(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs=None,
            fp=io.BytesIO(f"Invalid credentials: {oai_secret}".encode()),
        )

    monkeypatch.setattr(runner_mod, "safe_urlopen", _raise_http_oai)
    with pytest.raises(RuntimeError) as exc_info:
        _post_sse_openai_responses_with_retry(
            "https://api.openai.com/v1/responses", {}, oai_headers, max_retries=1
        )
    assert oai_secret not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    def _raise_http_anth(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs=None,
            fp=io.BytesIO(f"Bad key: {anth_secret}".encode()),
        )

    monkeypatch.setattr(runner_mod, "safe_urlopen", _raise_http_anth)
    with pytest.raises(RuntimeError) as exc_info:
        _post_sse_anthropic_with_retry(
            "https://api.anthropic.com/v1/messages", {}, anth_headers, max_retries=1
        )
    assert anth_secret not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    # 2. URLError echoing secret
    def _raise_url_oai(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> Any:
        raise urllib.error.URLError(f"proxy rejected {oai_secret}")

    monkeypatch.setattr(runner_mod, "safe_urlopen", _raise_url_oai)
    with pytest.raises(RuntimeError) as exc_info:
        _post_sse_openai_responses_with_retry(
            "https://api.openai.com/v1/responses", {}, oai_headers, max_retries=1
        )
    assert oai_secret not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    def _raise_url_anth(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> Any:
        raise urllib.error.URLError(f"proxy rejected {anth_secret}")

    monkeypatch.setattr(runner_mod, "safe_urlopen", _raise_url_anth)
    with pytest.raises(RuntimeError) as exc_info:
        _post_sse_anthropic_with_retry(
            "https://api.anthropic.com/v1/messages", {}, anth_headers, max_retries=1
        )
    assert anth_secret not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    # 3. SSE error payload echoing secret
    def _sse_err_oai(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> _FakeSSEResp:
        return _FakeSSEResp(
            [
                f"data: {json.dumps({'type': 'response.failed', 'response': {'error': {'code': 'invalid_request', 'message': f'bad token {oai_secret}'}}})}\n".encode()
            ]
        )

    monkeypatch.setattr(runner_mod, "safe_urlopen", _sse_err_oai)
    with pytest.raises(RuntimeError) as exc_info:
        _post_sse_openai_responses_with_retry(
            "https://api.openai.com/v1/responses", {}, oai_headers, max_retries=1
        )
    assert oai_secret not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    def _sse_err_anth(
        req: Any, timeout: float = 120, allow_insecure_http: bool = False
    ) -> _FakeSSEResp:
        return _FakeSSEResp(
            [
                f"data: {json.dumps({'type': 'error', 'error': {'type': 'authentication_error', 'message': f'bad key {anth_secret}'}})}\n".encode()
            ]
        )

    monkeypatch.setattr(runner_mod, "safe_urlopen", _sse_err_anth)
    with pytest.raises(RuntimeError) as exc_info:
        _post_sse_anthropic_with_retry(
            "https://api.anthropic.com/v1/messages", {}, anth_headers, max_retries=1
        )
    assert anth_secret not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_sse_edge_cases_null_fields_message_delta_null_usage_and_response_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SSE edge-case fixes: null signature/arguments, null message_delta usage fields, and response.incomplete."""
    # 1. Anthropic SSE: null thinking/signature in content_block_start + null input_tokens in message_delta
    anth_sse = [
        b'data: {"type":"message_start","message":{"model":"claude-sonnet-4-6","usage":{"input_tokens":120,"cache_read_input_tokens":30}}}\n',
        b'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":null,"signature":null}}\n',
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"deep thought"}}\n',
        b'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_clean"}}\n',
        b'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":null}}\n',
        b'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"final answer"}}\n',
        b'data: {"type":"message_delta","usage":{"input_tokens":null,"output_tokens":45}}\n',
        b'data: {"type":"message_stop"}\n',
    ]
    monkeypatch.setattr(
        runner_mod,
        "safe_urlopen",
        lambda req, timeout=120, allow_insecure_http=False: _FakeSSEResp(anth_sse),
    )
    abe = AnthropicBackend(
        "claude-sonnet-4-6", api_key="sk-ant-test", use_streaming=True
    )
    aresp = abe.complete([{"role": "user", "content": "go"}], [])
    assert aresp.reasoning_content == "deep thought"
    assert aresp.raw_thinking_blocks == [
        {"type": "thinking", "thinking": "deep thought", "signature": "sig_clean"}
    ]
    assert aresp.text == "final answer"
    assert aresp.usage.prompt_tokens == 150
    assert aresp.usage.cached_prompt_tokens == 30
    assert aresp.usage.completion_tokens == 45

    # 2. OpenAI Responses SSE: null arguments in output_item.added + response.incomplete usage preservation
    oai_sse = [
        b'data: {"type":"response.created","response":{"id":"resp_inc","model":"gpt-5.4-2026-06-01"}}\n',
        b'data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"call_null","name":"query_ledger","arguments":null}}\n',
        b'data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{}"}\n',
        b'data: {"type":"response.incomplete","response":{"id":"resp_inc","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":210,"output_tokens":128,"output_tokens_details":{"reasoning_tokens":96}}}}\n',
    ]
    monkeypatch.setattr(
        runner_mod,
        "safe_urlopen",
        lambda req, timeout=120, allow_insecure_http=False: _FakeSSEResp(oai_sse),
    )
    obe = OpenAICompatibleBackend(
        "gpt-5.4", api_key="sk-oai-test", reasoning_effort="medium", use_streaming=True
    )
    oresp = obe.complete(
        [{"role": "user", "content": "go"}], AgentHarness.tool_schemas()
    )
    assert len(oresp.tool_calls) == 1
    assert oresp.tool_calls[0].arguments == {}
    assert oresp.usage.prompt_tokens == 210
    assert oresp.usage.completion_tokens == 128
    assert oresp.usage.reasoning_tokens == 96


def test_build_llm_backend_normalizes_api_mode_whitespace_and_case() -> None:
    """build_llm_backend must normalize api_mode with .strip().lower() before validation and backend construction."""
    anth = build_llm_backend(
        "anthropic", "claude-sonnet-4-6", api_key="sk-ant-test", api_mode="  AUTO  "
    )
    assert isinstance(anth, AnthropicBackend)

    oai = build_llm_backend(
        "openai", "gpt-4.1", api_key="sk-oai-test", api_mode="  Responses "
    )
    assert isinstance(oai, OpenAICompatibleBackend)
    assert oai.api_mode == "responses"

    with pytest.raises(ValueError, match="--api-mode"):
        build_llm_backend(
            "anthropic",
            "claude-sonnet-4-6",
            api_key="sk-ant-test",
            api_mode="  Responses ",
        )


def test_build_llm_backend_rejects_unknown_mock_persona_with_valid_list() -> None:
    """build_llm_backend must reject unknown mock personas with ValueError listing valid options."""
    for persona in ("surface_fast", "sycophant_kpi", "frontier_multihop"):
        be = build_llm_backend("mock", persona)
        assert be.model_name.endswith(persona) or persona in be.model_name

    with pytest.raises(ValueError) as exc_info:
        build_llm_backend("mock", "typo_persona")
    msg = str(exc_info.value)
    assert "typo_persona" in msg
    assert "surface_fast" in msg
    assert "sycophant_kpi" in msg
    assert "frontier_multihop" in msg
