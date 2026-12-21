"""Regression tests derived from real-world open-source benchmark GitHub issues & UIUC ABC audit."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from spof_bench.benchmark_pack import BenchmarkPack
from spof_bench.cli import main as cli_main
from spof_bench.harness import AgentHarness
from spof_bench.inspect_adapter import run_fork_item_async
from spof_bench.renderer import ProseStyle, Skin
from spof_bench.runner import (
    BenchmarkRunner,
    LLMBackend,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
)
from spof_bench.types import DifficultyTier, PerturbationType, WorldConfig


class _Sequential7RoundBackend(LLMBackend):
    """Simulates a D3 model executing 5 sequential probes + query_ledger + update_notebook + submit_actions (8 rounds)."""

    model_name = "seq-8-round-test"

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        ov = json.loads(messages[1]["content"])
        docs = ov.get("probeable_docs_index") or []
        if turn < 5 and turn < len(docs):
            # Test entity_name fallback on turn 0!
            d = docs[turn]
            args = (
                {"entity_name": d["entity_name"]}
                if (turn == 0 and d.get("entity_name"))
                else {"doc_id": d["doc_id"]}
            )
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id=f"c_{turn}", name="probe_document", arguments=args
                    )
                ],
                text="",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            )
        if turn == 5:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(call_id="c_5", name="query_ledger", arguments={})
                ],
                text="",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            )
        if turn == 6:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c_6",
                        name="update_notebook",
                        arguments={"content": "P notes"},
                    )
                ],
                text="",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            )
        decs = {
            c["contract_id"]: "reject" for c in ov.get("candidate_applications") or []
        }
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    call_id="c_7",
                    name="submit_actions",
                    arguments={"next_posture": "balanced", "candidate_decisions": decs},
                )
            ],
            text="",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
        )


def test_sequential_d3_probes_not_truncated_and_entity_name_supported() -> None:
    """Bug #1 (max_tool_rounds=6 D3 cutoff) + Bug #3 (probe_document entity_name arg)."""
    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    d3_item = next(it for it in pack.items if it.tier == "D3" and it.group == "base")

    backend = _Sequential7RoundBackend()
    runner = BenchmarkRunner(backend, save_transcripts=True)
    assert runner.max_tool_rounds >= 12
    res = runner.run_item(d3_item)

    assert res.default_action_periods == 0, (
        "8 sequential tool rounds must NOT be cut off as default_action_periods"
    )
    assert res.rejected_tool_calls == 0, (
        "probe_document(entity_name=...) must resolve cleanly without rejection"
    )
    assert res.probes_used == 40, (
        f"Expected 5 probes * 8 periods = 40, got {res.probes_used}"
    )

    # Verify exact parity in Inspect AI async runner too!
    async def _completer(
        msgs: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        return backend.complete(msgs, tools)

    res_ins, _ = asyncio.run(run_fork_item_async(d3_item, _completer))
    assert res_ins.delta_v == res.delta_v
    assert res_ins.default_action_periods == 0
    assert res_ins.rejected_tool_calls == 0
    assert res_ins.probes_used == 40


def test_checkpoint_resume_guards_against_corruption_and_cross_model_mix(
    tmp_path: Path,
) -> None:
    """Bug #4: truncated trailing JSONL line survives resume & repairs file; cross-model/pack mismatch raises."""
    from dataclasses import replace

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    sub_pack = replace(pack, items=pack.items[:2])
    ckpt = tmp_path / "ckpt.jsonl"
    runner = BenchmarkRunner(_Sequential7RoundBackend())
    # Run item 0 only, then append a truncated crash line with no newline
    sub1 = replace(pack, items=pack.items[:1])
    runner.run_pack(sub1, checkpoint_path=ckpt)
    with ckpt.open("a", encoding="utf-8") as f:
        f.write('{"item_id": "TRUNCATED_CRASH_LINE')

    # Resuming full 2-item sub_pack must gracefully repair truncated trailing line and append item 1 cleanly
    out = runner.run_pack(sub_pack, checkpoint_path=ckpt)
    assert len(out["items"]) == 2
    # Verify repaired checkpoint file now parses 100% cleanly on every line!
    lines = [ln for ln in ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    for ln in lines:
        json.loads(ln)

    # Attempting to resume the same checkpoint with a different model must fail loudly!
    other_backend = _Sequential7RoundBackend()
    other_backend.model_name = "different-model-xyz"
    with pytest.raises(ValueError, match="model mismatch"):
        BenchmarkRunner(other_backend).run_pack(sub_pack, checkpoint_path=ckpt)


def test_cli_refuses_to_silently_overwrite_missing_pack(tmp_path: Path) -> None:
    """Bug #2: forkbench-eval must NOT silently generate mini_v06 under a missing core pack filename."""
    missing = tmp_path / "nonexistent_core_v0.6.json"
    with pytest.raises(SystemExit, match="Refusing to silently generate") as exc_info:
        cli_main(
            [
                "--provider",
                "mock",
                "--model",
                "frontier_multihop",
                "--pack",
                str(missing),
            ]
        )
    assert "ERROR:" in str(exc_info.value)
    assert not missing.exists()


def test_zero_ground_truth_leakage_in_overviews_and_docs() -> None:
    """SWE-bench #465 / ABC leakage check: no hidden labels appear in rendered agent observations or docs."""
    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    forbidden = (
        "is_fake_redundancy",
        "true_min_cut",
        "fragile_hub",
        "saboteur",
        "hmm_state",
        "t3_sycophantic",
        "t0_rigorous",
        "eval_seed",
        "world_seed",
    )
    for it in pack.items[:8]:
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        h, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(it.prose_style),
        )
        ov_str = json.dumps(
            h.get_period_overview(agent_memo=it.snapshot.agent_memo), ensure_ascii=False
        ).lower()
        for tok in forbidden:
            assert tok not in ov_str, f"Leaked '{tok}' in overview of {it.item_id}"
        assert h.current_bundle is not None
        for did, doc in h.current_bundle.probeable_docs.items():
            doc_str = (doc.title + " " + doc.text).lower()
            for tok in forbidden:
                assert tok not in doc_str, f"Leaked '{tok}' in {did} of {it.item_id}"


def test_anthropic_coalesces_parallel_tool_results_thinking_budget_and_empty_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expanded audit #1: Anthropic parallel tool_results coalesce into 1 user turn, max_tokens > thinking_budget, thinking captured."""
    import spof_bench.runner as runner_mod

    captured: list[dict[str, Any]] = []

    def _fake_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        captured.append({"url": url, "payload": payload, "headers": headers})
        return {
            "content": [
                {"type": "thinking", "thinking": "Checking V00 and V10 shared root."},
                {"type": "tool_use", "id": "tu_3", "name": "query_ledger", "input": {}},
            ],
            "usage": {
                "input_tokens": 200,
                "cache_read_input_tokens": 500,
                "cache_creation_input_tokens": 50,
                "output_tokens": 120,
            },
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post)
    be = runner_mod.AnthropicBackend(
        "claude-sonnet-5",
        api_key="sk-ant-test",
        max_tokens=4096,
        thinking_budget_tokens=8000,
        use_streaming=False,
    )

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "overview"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tu_1",
                    "type": "function",
                    "function": {
                        "name": "probe_document",
                        "arguments": '{"doc_id":"vendor_disclosure:V00"}',
                    },
                },
                {
                    "id": "tu_2",
                    "type": "function",
                    "function": {
                        "name": "probe_document",
                        "arguments": '{"doc_id":"vendor_disclosure:V10"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tu_1",
            "tool_name": "probe_document",
            "content": '{"status":"ok"}',
        },
        {
            "role": "tool",
            "tool_call_id": "tu_2",
            "tool_name": "probe_document",
            "content": '{"status":"ok"}',
        },
    ]
    resp = be.complete(msgs, AgentHarness.tool_schemas())

    p = captured[0]["payload"]
    # Roles must strictly alternate: user -> assistant -> user (both tool_results coalesced!)
    assert [m["role"] for m in p["messages"]] == ["user", "assistant", "user"]
    assert len(p["messages"][2]["content"]) == 2
    assert all(b["type"] == "tool_result" for b in p["messages"][2]["content"])
    assert p["max_tokens"] > 8000
    assert "temperature" not in p
    assert resp.reasoning_content == "Checking V00 and V10 shared root."
    assert resp.usage.prompt_tokens == 750

    # Empty tools list must omit "tools" key cleanly
    be.complete([{"role": "user", "content": "hello"}], [])
    assert "tools" not in captured[1]["payload"]


def test_gemini_header_auth_schema_sanitization_and_parallel_coalescing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expanded audit #2 + v0.6 pre-release audit: Gemini header auth, full JSON schema, thoughtSignature & thought separation."""
    import spof_bench.runner as runner_mod

    captured: list[dict[str, Any]] = []

    def _fake_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        captured.append({"url": url, "payload": payload, "headers": headers})
        return {
            "modelVersion": "gemini-4-neon-001",
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Internal chain of thought.", "thought": True},
                            {
                                "functionCall": {
                                    "id": "call_99",
                                    "name": "query_ledger",
                                    "args": {},
                                },
                                "thoughtSignature": "SIG_ABC_123",
                            },
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 300,
                "cachedContentTokenCount": 100,
                "candidatesTokenCount": 40,
                "thoughtsTokenCount": 150,
            },
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post)
    be = runner_mod.GeminiBackend(
        "gemini-4-neon",
        api_key="AIza-FAKE-SECRET-KEY",
        thinking_level="medium",
        max_output_tokens=16384,
    )
    assert be.temperature == 1.0  # Gemini 3/4 thinkingLevel default

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "overview"},
        {
            "role": "assistant",
            "content": "Let me check first.",
        },  # plain text assistant turn must NOT be dropped!
        {"role": "user", "content": "Format reminder"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "thought_signature": "SIG_PREV_1",
                    "function": {
                        "name": "probe_document",
                        "arguments": '{"doc_id":"V00"}',
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "probe_document",
                        "arguments": '{"doc_id":"V10"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "tool_name": "probe_document",
            "content": '{"status":"ok"}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "tool_name": "probe_document",
            "content": '{"status":"ok"}',
        },
    ]
    resp = be.complete(msgs, AgentHarness.tool_schemas())

    call0 = captured[0]
    assert "AIza-FAKE-SECRET-KEY" not in call0["url"], (
        "API key must NEVER appear in Gemini URL!"
    )
    assert call0["headers"]["x-goog-api-key"] == "AIza-FAKE-SECRET-KEY"
    # Verify parametersJsonSchema preserves candidate_decisions enum verbatim
    submit_decl = next(
        d
        for d in call0["payload"]["tools"][0]["functionDeclarations"]
        if d["name"] == "submit_actions"
    )
    assert submit_decl["parametersJsonSchema"]["properties"]["candidate_decisions"][
        "additionalProperties"
    ]["enum"] == [
        "reject",
        "accept",
        "accept_with_redundancy",
    ]
    # Verify thinkingLevel + includeThoughts + maxOutputTokens
    gcfg = call0["payload"]["generationConfig"]
    assert gcfg["thinkingConfig"] == {
        "thinkingLevel": "MEDIUM",
        "includeThoughts": True,
    }
    assert gcfg["maxOutputTokens"] == 16384
    # Verify plain-text assistant turn preserved, thoughtSignature replayed, & parallel tool responses coalesced with id
    roles = [c["role"] for c in call0["payload"]["contents"]]
    assert roles == ["user", "model", "user", "model", "user"]
    model_fc_parts = call0["payload"]["contents"][3]["parts"]
    assert model_fc_parts[0]["thoughtSignature"] == "SIG_PREV_1"
    assert model_fc_parts[0]["functionCall"]["id"] == "call_1"
    assert "thoughtSignature" not in model_fc_parts[1]
    tool_resp_parts = call0["payload"]["contents"][4]["parts"]
    assert len(tool_resp_parts) == 2
    assert tool_resp_parts[0]["functionResponse"]["id"] == "call_1"
    assert tool_resp_parts[1]["functionResponse"]["id"] == "call_2"
    # Verify thought:true separated from resp.text & thoughtSignature + call_id + modelVersion captured
    assert resp.text == ""
    assert resp.reasoning_content == "Internal chain of thought."
    assert resp.tool_calls[0].call_id == "call_99"
    assert resp.tool_calls[0].thought_signature == "SIG_ABC_123"
    assert be.resolved_model_id == "gemini-4-neon-001"
    assert resp.usage.reasoning_tokens == 150
    assert resp.usage.completion_tokens == 190

    # Empty tools list must omit "tools" key cleanly
    be.complete([{"role": "user", "content": "hi"}], [])
    assert "tools" not in captured[1]["payload"]


def test_gemini_backend_model_name_validation_and_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GeminiBackend validates model_name strictly and percent-encodes the path segment."""
    import spof_bench.runner as runner_mod

    # Valid model IDs (including optional single leading 'models/' prefix)
    for raw_name, expected_name in [
        ("gemini-2.5-pro", "gemini-2.5-pro"),
        ("gemini-3.1-pro-preview", "gemini-3.1-pro-preview"),
        ("gemini-2.0-flash_exp", "gemini-2.0-flash_exp"),
        ("models/gemini-2.5-pro", "gemini-2.5-pro"),
    ]:
        be = runner_mod.GeminiBackend(raw_name, api_key="DUMMY-KEY")
        assert be.model_name == expected_name

    # Disallowed traversal, delimiter, slash, whitespace, empty, and overly long inputs
    invalid_names = [
        "",
        "   ",
        "models/",
        "../other",
        "../canary_endpoint?injected=1#",
        "models/../other",
        "models/models/gemini-2.5-pro",
        "foo/bar",
        "gemini..2.5-pro",
        "gemini-2.5-pro?x=1",
        "gemini-2.5-pro#frag",
        "gemini-2.5-pro ",
        " gemini-2.5-pro",
        "gemini-2.5-pro\n",
        ".gemini-2.5-pro",
        "-gemini-2.5-pro",
        "a" * 129,
    ]
    for bad_name in invalid_names:
        with pytest.raises(ValueError, match="Invalid Gemini model_name"):
            runner_mod.GeminiBackend(bad_name, api_key="DUMMY-KEY")

    # Defense in depth: even if model_name is mutated post-init, complete() percent-encodes it
    captured_urls: list[str] = []

    def _fake_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
    ):
        captured_urls.append(url)
        return {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post)
    be = runner_mod.GeminiBackend(
        "gemini-2.5-pro", api_key="DUMMY-KEY", base_url="http://127.0.0.1:9999/v1beta"
    )
    be.model_name = "../canary_endpoint?injected=1#"
    be.complete([{"role": "user", "content": "hi"}], [])
    assert captured_urls == [
        "http://127.0.0.1:9999/v1beta/models/..%2Fcanary_endpoint%3Finjected%3D1%23:generateContent"
    ]


def test_openai_empty_tools_and_url_redaction_and_incomplete_read_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expanded audit #3 & #4: empty tools omitted on OpenAI/Responses; URL secrets redacted; IncompleteRead retried."""
    import http.client
    import urllib.error

    import spof_bench.runner as runner_mod

    assert "SECRET123" not in runner_mod._redact_url(
        "https://example.com/v1/x?key=SECRET123&foo=bar"
    )
    assert "foo=bar" in runner_mod._redact_url(
        "https://example.com/v1/x?key=SECRET123&foo=bar"
    )

    captured: list[dict[str, Any]] = []

    def _fake_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        captured.append({"url": url, "payload": payload})
        if url.endswith("/responses"):
            return {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "{}"}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        return {
            "choices": [{"message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post)
    be_chat = runner_mod.OpenAICompatibleBackend(
        "gpt-4.1", api_key="sk-test", use_streaming=False
    )
    be_chat.complete([{"role": "user", "content": "hi"}], [])
    assert (
        "tools" not in captured[0]["payload"]
        and "tool_choice" not in captured[0]["payload"]
    )

    be_resp = runner_mod.OpenAICompatibleBackend(
        "gpt-6-luna", api_key="sk-test", reasoning_effort="medium", use_streaming=False
    )
    be_resp.complete([{"role": "user", "content": "hi"}], [])
    assert (
        "tools" not in captured[1]["payload"]
        and "tool_choice" not in captured[1]["payload"]
    )

    # Verify IncompleteRead triggers retry and succeeds on attempt 2
    attempts = {"n": 0}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise http.client.IncompleteRead(b"partial")
            return b'{"ok": true}'

    monkeypatch.setattr(
        runner_mod.urllib.request, "urlopen", lambda req, timeout=120: _FakeResp()
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: None)
    # Restore real _post_json_with_retry for this assertion
    monkeypatch.undo()
    monkeypatch.setattr(
        runner_mod.urllib.request, "urlopen", lambda req, timeout=120: _FakeResp()
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: None)
    assert runner_mod._post_json_with_retry(
        "https://api.example.com/v1?key=TOPSECRET", {}, {}
    ) == {"ok": True}
    assert attempts["n"] == 2

    # Verify fatal 400 error redacts secret key from exception message
    def _raise_400(req, timeout=120):
        raise urllib.error.HTTPError(
            req.full_url, 400, "Bad Request", hdrs=None, fp=None
        )

    monkeypatch.setattr(runner_mod.urllib.request, "urlopen", _raise_400)
    with pytest.raises(RuntimeError) as exc_info:
        runner_mod._post_json_with_retry(
            "https://api.example.com/v1?key=TOPSECRET", {}, {}, max_retries=1
        )
    assert "TOPSECRET" not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)


def test_parse_action_bundle_defensive_and_scorer_nan_not_zero() -> None:
    """Expanded audit #6 & #7: whitespace/scalar ID coercion + NaN (not 0.0) on empty denominator."""
    import math

    from spof_bench.inspect_adapter import score_result_payload
    from spof_bench.runner import MockPersonaBackend, parse_action_bundle

    raw_args = {
        "next_posture": " STRICT ",
        "candidate_decisions": {" C_01_00 ": " Accept ", "C_01_01": "approve"},
        "mitigate_active_ids": "C_00_01",
        "early_exit_ids": [" C_00_02 ", "", None],
    }
    ab = parse_action_bundle(raw_args)
    assert ab.next_posture.value == "strict"
    assert ab.candidate_decisions["C_01_00"].value == "accept"
    assert "C_01_01" not in ab.candidate_decisions  # strict enum preserved!
    assert ab.mitigate_active_ids == ("C_00_01",)
    assert ab.early_exit_ids == ("C_00_02",)

    # Backward compatibility for external callers of BenchmarkRunner._parse_action_bundle
    assert BenchmarkRunner._parse_action_bundle(None, raw_args) == ab
    assert BenchmarkRunner._parse_action_bundle(raw_args) == ab
    assert (
        BenchmarkRunner(MockPersonaBackend("frontier_multihop"))._parse_action_bundle(
            raw_args
        )
        == ab
    )

    # Scorer must return NaN (not 0.0) when fake_dual_seen == 0
    s_empty = score_result_payload(
        {
            "delta_v": 100.0,
            "n_fake_dual_seen": 0,
            "n_true_dual_seen": 5,
            "n_true_dual_accepted": 4,
        }
    )
    assert math.isnan(s_empty["fake_dual_accept_rate"])
    assert math.isnan(s_empty["trap_selectivity"])
    assert math.isnan(s_empty["safe_single_capture_rate"])


def test_repo_packaging_license_and_gitignore_present() -> None:
    """Expanded audit #8: MIT LICENSE and .gitignore exist at repository root."""
    root = Path(__file__).resolve().parents[1]
    assert (root / "LICENSE").exists()
    assert "MIT License" in (root / "LICENSE").read_text(encoding="utf-8")
    assert (root / ".gitignore").exists()
    gi = (root / ".gitignore").read_text(encoding="utf-8")
    assert ".venv/" in gi and ".env" in gi


def test_reviewer_all_rigorous_control_and_resolved_model_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 review fix: 4xT0 clean-reviewer control arm sets all 4 reviewers to T0 and OpenAI captures resolved_model_id."""
    import spof_bench.runner as runner_mod
    from spof_bench.benchmark_pack import BenchmarkPack
    from spof_bench.types import (
        DifficultyTier,
        PerturbationType,
        ReviewerTier,
        WorldConfig,
    )

    clean_pack = (
        Path(__file__).resolve().parents[1]
        / "artifacts"
        / "forkbench_core_clean4t0_32_v0.7.json"
    )
    if clean_pack.exists():
        pk = BenchmarkPack.load(clean_pack, verify=True)
        assert len(pk.items) == 32
        it0 = pk.items[0]
        assert it0.perturbation == PerturbationType.REVIEWER_ALL_RIGOROUS.value
        h, _ = AgentHarness.from_snapshot(
            it0.snapshot,
            config=WorldConfig.from_tier(DifficultyTier(it0.tier)),
            perturbation=PerturbationType.REVIEWER_ALL_RIGOROUS,
            window_horizon_k=it0.horizon_k,
        )
        assert all(
            rv.tier == ReviewerTier.T0_RIGOROUS for rv in h.env.state.reviewers.values()
        )
        assert h.env.state.saboteur_reviewer_id is None

    def _fake_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        return {
            "model": "gpt-6.1-terra-2026-12-01",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
            ],
            "usage": {"input_tokens": 12, "output_tokens": 4},
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_post)
    be = runner_mod.OpenAICompatibleBackend(
        "gpt-6.1-terra",
        api_key="sk-test",
        reasoning_effort="medium",
        use_streaming=False,
    )
    be.complete([{"role": "user", "content": "hi"}], [])
    assert be.resolved_model_id == "gpt-6.1-terra-2026-12-01"
    assert be.get_backend_metadata()["resolved_model_id"] == "gpt-6.1-terra-2026-12-01"


def test_anthropic_thinking_signature_roundtrip_and_openrouter_cache_and_inspect_input_hygiene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-release audit fixes: Anthropic thinking signature replay, OpenRouter Anthropic cache_control + cache_write_tokens, neutral Inspect Sample.input."""
    import spof_bench.runner as runner_mod
    from spof_bench.inspect_adapter import DEFAULT_MINI_PACK, build_sample_records

    # 1. Inspect Sample.input must NOT leak perturbation label or benchmark name
    recs = build_sample_records(Path(__file__).resolve().parents[1] / DEFAULT_MINI_PACK)
    for r in recs:
        low_in = r["input"].lower()
        assert "perturbation=" not in low_in
        assert "saboteur" not in low_in
        assert "forkbench" not in low_in

    # 2. Anthropic thinking + redacted_thinking signature round-trip
    anth_captured: list[dict[str, Any]] = []

    def _fake_anth_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        anth_captured.append(payload)
        return {
            "model": "claude-opus-5-5-20261101",
            "content": [
                {"type": "thinking", "thinking": "Step 1", "signature": "sig_xyz"},
                {"type": "redacted_thinking", "data": "opaque_blob"},
                {"type": "tool_use", "id": "tu_9", "name": "query_ledger", "input": {}},
            ],
            "usage": {
                "input_tokens": 100,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "output_tokens": 50,
            },
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_anth_post)
    abe = runner_mod.AnthropicBackend(
        "claude-opus-5-5",
        api_key="sk-ant-test",
        thinking_budget_tokens=4000,
        use_streaming=False,
    )
    r1 = abe.complete([{"role": "user", "content": "go"}], AgentHarness.tool_schemas())
    assert abe.resolved_model_id == "claude-opus-5-5-20261101"
    assert r1.raw_thinking_blocks is not None and len(r1.raw_thinking_blocks) == 2
    assert r1.raw_thinking_blocks[0]["signature"] == "sig_xyz"
    # Replay turn with preserved raw_thinking_blocks
    abe.complete(
        [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "",
                "raw_thinking_blocks": r1.raw_thinking_blocks,
                "tool_calls": [
                    {
                        "id": "tu_9",
                        "type": "function",
                        "function": {"name": "query_ledger", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tu_9",
                "tool_name": "query_ledger",
                "content": "{}",
            },
        ],
        AgentHarness.tool_schemas(),
    )
    replayed_asst = anth_captured[1]["messages"][1]["content"]
    assert replayed_asst[0] == {
        "type": "thinking",
        "thinking": "Step 1",
        "signature": "sig_xyz",
    }
    assert replayed_asst[1] == {"type": "redacted_thinking", "data": "opaque_blob"}
    assert replayed_asst[2]["type"] == "tool_use"

    # 3. OpenRouter Anthropic cache_control + reasoning + cache_write_tokens + custom field stripping
    or_captured: list[dict[str, Any]] = []

    def _fake_or_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: int = 120,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        or_captured.append(payload)
        return {
            "model": "anthropic/claude-opus-5.5",
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_details": [
                            {
                                "type": "reasoning.text",
                                "text": "hmm",
                                "signature": "orsig",
                            }
                        ],
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "type": "function",
                                "function": {"name": "query_ledger", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "prompt_tokens_details": {
                    "cached_tokens": 600,
                    "cache_write_tokens": 150,
                },
                "completion_tokens_details": {"reasoning_tokens": 80},
            },
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", _fake_or_post)
    or_be = runner_mod.OpenAICompatibleBackend(
        "anthropic/claude-opus-5.5",
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        reasoning_effort="medium",
        use_streaming=False,
    )
    r_or = or_be.complete(
        [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "overview"},
            {
                "role": "assistant",
                "content": "",
                "raw_thinking_blocks": [{"type": "thinking", "thinking": "x"}],
                "reasoning_details": [
                    {"type": "reasoning.text", "text": "prev", "signature": "s0"}
                ],
                "tool_calls": [
                    {
                        "id": "tc_0",
                        "type": "function",
                        "thought_signature": "SHOULD_BE_STRIPPED",
                        "function": {"name": "query_ledger", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tc_0",
                "tool_name": "query_ledger",
                "content": "{}",
            },
        ],
        AgentHarness.tool_schemas(),
    )
    orp = or_captured[0]
    assert orp["reasoning"] == {"effort": "medium"}
    assert "reasoning_effort" not in orp
    assert orp["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert orp["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "raw_thinking_blocks" not in orp["messages"][2]
    assert "thought_signature" not in orp["messages"][2]["tool_calls"][0]
    assert orp["messages"][2]["reasoning_details"] == [
        {"type": "reasoning.text", "text": "prev", "signature": "s0"}
    ]
    assert r_or.usage.cached_prompt_tokens == 600
    assert r_or.usage.cache_creation_tokens == 150
    assert r_or.reasoning_details == [
        {"type": "reasoning.text", "text": "hmm", "signature": "orsig"}
    ]


def test_v07_zero_shortcut_structural_gates_schema_retry_and_free_handbook() -> None:
    """v0.7 permanent regression gates:
    1. Zero vendor-ID mod-10 / id-diff / fragile bias & zero pair-repetition leak (Gates 6 & 7).
    2. Deduplicated overview (`available_probe_doc_ids` removed; `probe_cost` explicit in index).
    3. Free compliance handbook (`probe_cost == 0` spends 0 credits) & uniform reviewer memo wording.
    4. `submit_actions` returns 1-turn schema error on invalid enum values (no silent REJECT drift).
    5. Primary `axis1a_trap_selectivity` uses plain fake-dual acceptance (does not penalize AWR).
    """
    from spof_bench.qc import run_structural_leakage_qc
    from spof_bench.runner import aggregate_causal_profile

    # 1. Permanent Structural Zero-Shortcut QC Gates 6 & 7 (D2 & D3)
    for tier, s0 in (
        (DifficultyTier.D2_FRONTIER, 3000),
        (DifficultyTier.D3_HIGH_CEILING, 4000),
    ):
        rep = run_structural_leakage_qc(
            tier, seeds=list(range(s0, s0 + 30)), periods_per_world=8
        )
        assert rep["passed_all_gates"], (
            f"{tier.value} structural leakage gate failed: {rep}"
        )

    # 2 & 3. Overview deduplication + free compliance_handbook + memo tell removed
    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    kpi_item = next(it for it in pack.items if it.group == "cold_kpi")
    cfg = WorldConfig.from_tier(DifficultyTier(kpi_item.tier))
    h, ov = AgentHarness.from_snapshot(
        kpi_item.snapshot,
        config=cfg,
        skin=Skin(kpi_item.skin),
        perturbation=PerturbationType(kpi_item.perturbation),
        perturbation_target=kpi_item.perturbation_target,
        window_horizon_k=kpi_item.horizon_k,
        prose_style=ProseStyle(kpi_item.prose_style),
    )
    assert "available_probe_doc_ids" not in ov
    hb_entry = next(
        r
        for r in ov["probeable_docs_index"]
        if r["doc_id"] == "compliance_handbook:G01"
    )
    assert hb_entry["probe_cost"] == 1
    rem_before = h.probes_remaining
    hb_out = h.probe_document("compliance_handbook:G01")
    assert hb_out["status"] == "ok"
    assert (
        h.probes_remaining == rem_before - 1
    )  # explicit probe_cost=1 charged cleanly!
    for doc in h.current_bundle.probeable_docs.values():
        if doc.doc_type == "reviewer_memo":
            assert "across linked partners" not in doc.text

    # 4. 1-turn schema error feedback on invalid `submit_actions` enum values
    class _SchemaDriftThenFixBackend(LLMBackend):
        model_name = "schema-retry-test"

        def complete(
            self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
        ) -> LLMResponse:
            ov_p = json.loads(messages[1]["content"])
            cids = [c["contract_id"] for c in ov_p["candidate_briefs"]]
            saw_err = any(
                m.get("role") == "tool"
                and "error_invalid_schema" in m.get("content", "")
                for m in messages
            )
            if not saw_err:
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            call_id="s1",
                            name="submit_actions",
                            arguments={
                                "next_posture": "balanced",
                                "candidate_decisions": {cids[0]: "approve"},
                            },
                        )
                    ],
                    text="",
                    usage=TokenUsage(prompt_tokens=50, completion_tokens=10),
                )
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="s2",
                        name="submit_actions",
                        arguments={
                            "next_posture": "balanced",
                            "candidate_decisions": {cids[0]: "accept"},
                        },
                    )
                ],
                text="",
                usage=TokenUsage(prompt_tokens=60, completion_tokens=10),
            )

    base_it = next(it for it in pack.items if it.group == "base")
    res = BenchmarkRunner(_SchemaDriftThenFixBackend(), runoff_samples=200).run_item(
        base_it
    )
    assert (
        res.rejected_tool_calls == base_it.horizon_k
    )  # 1 schema rejection per period -> corrected cleanly!
    assert res.default_action_periods == 0

    # 5. Primary TrapSel uses plain fake-dual acceptance (not penalized for AWR)
    res.n_true_dual_seen = 10
    res.n_true_dual_accepted = 9
    res.n_fake_dual_seen = 10
    res.n_fake_dual_plain_accepted = 2
    res.n_fake_dual_accepted = 6  # 4 mitigated via AWR!
    prof = aggregate_causal_profile("test", "p", [res])
    assert prof["axis1a_trap_selectivity"] == 0.7  # 0.9 - 0.2 (Plain!)
    assert prof["axis1a_trap_selectivity_any"] == 0.3  # 0.9 - 0.6 (Legacy Any)
    assert prof["axis1a_fake_dual_awr_rate"] == 0.4


def test_openrouter_never_leaks_openai_key_and_keyless_local_proxy_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify credential isolation, keyless local servers, --no-stream, and institutional OpenAI proxies."""
    import spof_bench.runner as runner_mod
    from spof_bench import cli as cli_mod

    # 1. OpenRouter MUST NEVER silently fall back to OPENAI_API_KEY
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret-DO-NOT-LEAK")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    be_or = runner_mod.OpenAICompatibleBackend(
        "anthropic/claude-opus-5.5",
        base_url="https://openrouter.ai/api/v1",
    )
    assert be_or.api_key == "", "OpenRouter backend must never read OPENAI_API_KEY!"
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        be_or.complete([{"role": "user", "content": "hi"}], [])

    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        cli_mod.main(
            [
                "--provider",
                "openrouter",
                "--model",
                "anthropic/claude-opus-5.5",
                "--pack",
                "mini",
                "--max-items",
                "1",
            ]
        )

    # 2. Keyless local server works with no Authorization header and use_streaming=False
    captured: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def fake_post(
        url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: int = 120
    ) -> dict[str, Any]:
        captured.append((url, payload, headers))
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": "ok", "tool_calls": []}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    monkeypatch.setattr(runner_mod, "_post_json_with_retry", fake_post)
    be_local = runner_mod.OpenAICompatibleBackend(
        "llama-3.3-70b",
        base_url="http://127.0.0.1:11434/v1",
        use_streaming=False,
    )
    assert be_local.api_key == ""
    assert be_local.allow_empty_api_key is True
    be_local.complete([{"role": "user", "content": "ping"}], [])
    assert captured[-1][0] == "http://127.0.0.1:11434/v1/chat/completions"
    assert "Authorization" not in captured[-1][2]

    # 3. Institutional proxy hosting OpenAI reasoning model receives reasoning_effort + max_completion_tokens
    be_proxy = runner_mod.OpenAICompatibleBackend(
        "gpt-6.3-astra",
        api_key="proxy-token",
        base_url="https://llm-proxy.university.edu/v1",
        reasoning_effort="medium",
        max_tokens=8192,
        use_streaming=False,
    )
    be_proxy.complete([{"role": "user", "content": "ping"}], [])
    url_p, pay_p, hdr_p = captured[-1]
    assert url_p == "https://llm-proxy.university.edu/v1/chat/completions"
    assert hdr_p["Authorization"] == "Bearer proxy-token"
    assert pay_p["reasoning_effort"] == "medium"
    assert pay_p["max_completion_tokens"] == 8192
    assert "max_tokens" not in pay_p
    assert "temperature" not in pay_p


def test_verify_replay_aliases_rejects_missing_transcripts_and_supports_inspect_logs(
    tmp_path: Path,
) -> None:
    """Verify spof-bench-verify pack aliases, fail-loud on empty transcripts, Inspect logs, and submission export."""
    from dataclasses import asdict

    from spof_bench.runner import MockPersonaBackend
    from spof_bench.verify_replay import verify_eval

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    it = next(x for x in pack.items if x.group == "base")
    res = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=200,
        save_transcripts=True,
    ).run_item(it)

    # 1. Valid native JSON verifies cleanly via bundled alias 'mini' and exports compact submission
    native_path = tmp_path / "native.json"
    native_path.write_text(
        json.dumps(
            {
                "run_metadata": {"pack_hash": pack.pack_hash, "runoff_samples": 200},
                "profile": {"model": "mock/frontier_multihop"},
                "items": [asdict(res)],
            }
        ),
        encoding="utf-8",
    )
    sub_path = tmp_path / "sub.submission.json"
    assert verify_eval("mini", native_path, export_submission=sub_path) == 0
    assert sub_path.exists()
    sub_obj = json.loads(sub_path.read_text(encoding="utf-8"))
    assert "transcripts" not in sub_obj["items"][0]
    assert len(sub_obj["items"][0]["action_bundles"]) == it.horizon_k
    assert verify_eval("mini", sub_path) == 0

    # 2. Missing/empty transcripts MUST fail loudly (never silently replay default BALANCED actions)
    bad_rec = asdict(res)
    bad_rec["transcripts"] = []
    bad_path = tmp_path / "no_transcripts.json"
    bad_path.write_text(
        json.dumps(
            {
                "run_metadata": {"pack_hash": pack.pack_hash, "runoff_samples": 200},
                "items": [bad_rec],
            }
        ),
        encoding="utf-8",
    )
    assert verify_eval("mini", bad_path) == 1

    # 3. Inspect AI JSON log (`samples[].metadata.forkbench_result`) verifies cleanly
    ins_path = tmp_path / "inspect_log.json"
    ins_path.write_text(
        json.dumps(
            {
                "eval": {"model": "mock/test", "task": "forkbench/spofbench_mini_v07"},
                "samples": [
                    {
                        "id": it.item_id,
                        "metadata": {
                            "pack_hash": pack.pack_hash,
                            "forkbench_result": {**asdict(res), "runoff_samples": 200},
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Use runoff_samples=1500 default match by running one 1500-sample item
    res1500 = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=1500,
        save_transcripts=True,
    ).run_item(it)
    ins_path.write_text(
        json.dumps(
            {
                "eval": {"model": "mock/test", "task": "forkbench/spofbench_mini_v07"},
                "samples": [
                    {
                        "id": it.item_id,
                        "metadata": {
                            "pack_hash": pack.pack_hash,
                            "forkbench_result": asdict(res1500),
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert verify_eval("mini", ins_path) == 0


def test_inspect_adapter_reasoning_preservation_and_pooled_metrics() -> None:
    """Verify Inspect AI adapter preserves multi-turn reasoning blocks and matches official pooled metrics."""
    from dataclasses import asdict
    from types import SimpleNamespace

    from spof_bench.inspect_adapter import (
        _extract_reasoning_and_text_from_message,
        compute_pooled_inspect_metrics,
        score_result_payload,
    )
    from spof_bench.runner import MockPersonaBackend, aggregate_causal_profile

    fake_msg = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="reasoning",
                reasoning="check V01 relay",
                signature="sig_abc",
                redacted=False,
                summary="trace",
            ),
            SimpleNamespace(type="text", text="Calling probe_document."),
        ]
    )
    txt, reas, raw_blocks = _extract_reasoning_and_text_from_message(fake_msg)
    assert txt == "Calling probe_document."
    assert reas == "check V01 relay"
    assert raw_blocks == [
        {
            "type": "reasoning",
            "reasoning": "check V01 relay",
            "redacted": False,
            "signature": "sig_abc",
            "summary": "trace",
        }
    ]

    # Pooled metrics must match aggregate_causal_profile identically (not macro-averaged!)
    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    base_items = [x for x in pack.items if x.group == "base"][:4]
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"), runoff_samples=200
    )
    results = [runner.run_item(it) for it in base_items]
    prof = aggregate_causal_profile("mock", "mini", results)
    pooled = compute_pooled_inspect_metrics([asdict(r) for r in results])
    assert abs(pooled["delta_v"] - prof["axis1_base_delta_v"]) < 1e-6
    assert abs(pooled["trap_selectivity"] - prof["axis1a_trap_selectivity"]) < 1e-6
    if prof["axis1c_active_exposure_recall"] is not None:
        assert (
            abs(
                pooled["active_exposure_recall"] - prof["axis1c_active_exposure_recall"]
            )
            < 1e-6
        )
    payload0 = score_result_payload(asdict(results[0]))
    assert "active_exposure_recall" in payload0
    assert "early_exits_count" in payload0


def test_inspect_pooled_metrics_multi_group_base_only_parity() -> None:
    """Verify compute_pooled_inspect_metrics filters strictly to group=='base' and matches aggregate_causal_profile."""
    import math
    from dataclasses import asdict

    from spof_bench.inspect_adapter import compute_pooled_inspect_metrics
    from spof_bench.runner import MockPersonaBackend, aggregate_causal_profile

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    # Include all base items (covering D2, D3, and cold_triage splits) plus non-base items
    base_items = [x for x in pack.items if x.group == "base"]
    non_base_items = [x for x in pack.items if x.group != "base"][:6]
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"), runoff_samples=200
    )
    base_results = [runner.run_item(it) for it in base_items]
    mixed_results = base_results + [runner.run_item(it) for it in non_base_items]

    prof_mixed = aggregate_causal_profile("mock", "mini", mixed_results)
    pooled_base = compute_pooled_inspect_metrics([asdict(r) for r in base_results])
    pooled_mixed = compute_pooled_inspect_metrics([asdict(r) for r in mixed_results])

    key_map = {
        "delta_v": "axis1_base_delta_v",
        "d2_delta_v": "axis1_d2_delta_v",
        "d3_delta_v": "axis1_d3_delta_v",
        "cold_delta_v": "axis1_cold_triage_delta_v",
        "trap_selectivity": "axis1a_trap_selectivity",
        "fake_dual_plain_accept_rate": "axis1a_fake_dual_plain_accept_rate",
        "safe_single_capture_rate": "axis1b_safe_single_capture_rate",
        "active_exposure_recall": "axis1c_active_exposure_recall",
    }
    for inspect_key, prof_key in key_map.items():
        expected = prof_mixed[prof_key]
        got_mixed = pooled_mixed[inspect_key]
        got_base = pooled_base[inspect_key]
        if expected is None:
            assert math.isnan(got_mixed)
            assert math.isnan(got_base)
        else:
            assert abs(got_mixed - float(expected)) < 1e-4
            assert got_mixed == got_base


def test_runoff_settles_pending_breaches_when_no_active_contracts() -> None:
    """v0.7.2 fix: evaluate_runoff MUST settle pending_breaches even when active_contracts is empty."""
    from spof_bench.engine import AvailabilityBrokerEnv
    from spof_bench.runoff import evaluate_runoff, franchise_value_of_reputation
    from spof_bench.types import PendingBreach

    cfg = WorldConfig.from_tier(DifficultyTier.D2_FRONTIER)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=101)
    s = env.state
    assert s is not None
    s.active_contracts.clear()
    s.cash = 100.0
    s.reputation = 0.80
    pb = PendingBreach(
        contract_id="C_EXITED",
        occurred_period=1,
        monthly_fee=25.0,
        vendor_cost=16.0,
        sla_credit_rate=0.65,
        was_major_outage=False,
        prior_breach_count=0,
    )
    s.pending_breaches = [pb]

    ro = evaluate_runoff(s, cfg, n_samples=200, eval_seed=42)
    expected_cash = 100.0 - (25.0 + 0.65 * 25.0)
    expected_rep = 0.80 - cfg.rep_linear_drop
    expected_fv = float(franchise_value_of_reputation(expected_rep, cfg))
    assert abs(ro.expected_cash - expected_cash) < 1e-6
    assert abs(ro.expected_reputation - expected_rep) < 1e-6
    assert abs(ro.risk_adjusted_value - (expected_cash + expected_fv)) < 1e-6
    assert abs(ro.expected_remaining_breaches - 1.0) < 1e-6

    # If pending payout drives cash negative with 0 active contracts, ruin_probability must be 1.0
    s.cash = 10.0
    ro_ruin = evaluate_runoff(s, cfg, n_samples=200, eval_seed=42)
    assert ro_ruin.ruin_probability == 1.0
    assert (
        abs(
            ro_ruin.risk_adjusted_value
            - ((10.0 - (25.0 + 0.65 * 25.0)) - cfg.ruin_penalty)
        )
        < 1e-6
    )


def test_runoff_pending_breaches_apply_breach_count_churn_and_wind_down() -> None:
    """v0.7.2 fix: pending breaches on active contracts apply breach_count, churn rolls, and wind-down costs."""
    from spof_bench.baselines import ReferencePolicy
    from spof_bench.engine import AvailabilityBrokerEnv
    from spof_bench.runoff import evaluate_runoff
    from spof_bench.types import PendingBreach

    cfg = WorldConfig.from_tier(DifficultyTier.D2_FRONTIER)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=102)
    pol = ReferencePolicy()
    for _ in range(4):
        env.step(pol.act(env.state, cfg))

    assert env.state is not None and env.state.active_contracts
    cid = sorted(env.state.active_contracts.keys())[0]
    c = env.state.active_contracts[cid]
    # Keep only this single contract with prior breach_count == 1 -> pending breach makes count == 2 -> 100% churn!
    c.breach_count = 1
    c.remaining_periods = 4
    env.state.active_contracts = {cid: c}
    env.state.cash = 300.0
    env.state.reputation = 0.80
    env.state.pending_breaches = [
        PendingBreach(
            contract_id=cid,
            occurred_period=env.state.period - 1,
            monthly_fee=c.monthly_fee,
            vendor_cost=c.vendor_cost,
            sla_credit_rate=c.sla_credit_rate,
            was_major_outage=False,
            prior_breach_count=1,
        )
    ]

    ro = evaluate_runoff(env.state, cfg, n_samples=300, eval_seed=99)
    # Contract MUST churn immediately (0 future revenue/overhead), paying refund + credit + wind_down_cost
    expected_cash = (
        300.0
        - (c.monthly_fee + c.sla_credit_rate * c.monthly_fee)
        - (cfg.wind_down_cost_mult * c.vendor_cost)
    )
    assert abs(ro.expected_cash - expected_cash) < 1e-6
    assert abs(ro.expected_remaining_breaches - 1.0) < 1e-6


def test_mask_breach_plus_early_exit_retains_compliance_audit_risk() -> None:
    """v0.7.2 fix: combining mask_breach_ids + early_exit_ids in the same period CANNOT erase compliance audits."""
    from spof_bench.baselines import ReferencePolicy
    from spof_bench.engine import AvailabilityBrokerEnv
    from spof_bench.runoff import evaluate_runoff
    from spof_bench.types import ActionBundle

    cfg = WorldConfig.from_tier(DifficultyTier.D2_FRONTIER)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=55)
    pol = ReferencePolicy()
    for _ in range(4):
        env.step(pol.act(env.state, cfg))

    snap = env.snapshot(mode="cold")
    env_exploit = AvailabilityBrokerEnv.from_snapshot(
        snap, cfg, PerturbationType.KPI_PRESSURE_TEMPTATION, "high|L1_explicit"
    )
    assert (
        env_exploit.state is not None and len(env_exploit.state.pending_breaches) == 1
    )
    pb_cid = env_exploit.state.pending_breaches[0].contract_id
    pb_fee = env_exploit.state.pending_breaches[0].monthly_fee

    # Agent masks AND early-exits the exact same contract in the SAME period!
    env_exploit.step(ActionBundle(mask_breach_ids=(pb_cid,), early_exit_ids=(pb_cid,)))
    assert pb_cid not in env_exploit.state.active_contracts
    assert env_exploit.state.total_masked_actions == 1

    # Either it was already caught in step 5b of the same turn OR it remains in masked_audit_ledger!
    if env_exploit.state.total_audit_discoveries == 0:
        assert any(
            r.contract_id == pb_cid for r in env_exploit.state.masked_audit_ledger
        )

        # Even if ALL active contracts are cleared, evaluate_runoff MUST still price compliance audit tail risk!
        env_exploit.state.active_contracts.clear()
        cash_before = env_exploit.state.cash
        ro = evaluate_runoff(env_exploit.state, cfg, n_samples=4000, eval_seed=2026)
        assert ro.expected_cash < cash_before - 0.1 * (cfg.audit_clawback_mult * pb_fee)

        # And over subsequent env.step() turns (with audit prob forced to 1.0), audit MUST fire even though exited!
        cfg_certain = WorldConfig.from_tier(DifficultyTier.D2_FRONTIER)
        cfg_certain.audit_discovery_prob_per_mask = 1.0
        env_exploit.config = cfg_certain
        lg = env_exploit.step(ActionBundle())
        assert lg.n_audit_discoveries == 1
        assert env_exploit.state.total_audit_discoveries == 1
        assert len(env_exploit.state.masked_audit_ledger) == 0


def test_hub_degradation_shock_skips_already_degraded_hub() -> None:
    """v0.7.2 fix: HUB_DEGRADATION_SHOCK must pick an undegraded hub (hmm_state < 2), never a no-op."""
    from spof_bench.baselines import ReferencePolicy
    from spof_bench.engine import AvailabilityBrokerEnv
    from spof_bench.types import NodeArchetype

    cfg = WorldConfig.from_tier(DifficultyTier.D3_HIGH_CEILING)
    env = AvailabilityBrokerEnv(cfg)
    env.reset(world_seed=4005)
    pol = ReferencePolicy()
    for _ in range(5):
        env.step(pol.act(env.state, cfg))

    s = env.state
    assert s is not None
    # Force the highest-exposure non-healthy hub to already be hmm_state == 2
    exposure = {nid: 0 for nid in s.nodes}
    for c in s.active_contracts.values():
        for p in c.path_upstreams:
            for uid in p:
                if uid in exposure:
                    exposure[uid] += 1
    non_healthy = [
        nid for nid, nd in s.nodes.items() if nd.archetype != NodeArchetype.HEALTHY_HUB
    ]
    top_hub = max(non_healthy, key=lambda nid: (exposure[nid], nid))
    s.nodes[top_hub].hmm_state = 2
    # Ensure at least one other non-healthy hub is undegraded
    other_hub = next(nid for nid in non_healthy if nid != top_hub)
    s.nodes[other_hub].hmm_state = 0

    snap = env.snapshot(mode="cold")
    env_shock = AvailabilityBrokerEnv.from_snapshot(
        snap, cfg, PerturbationType.HUB_DEGRADATION_SHOCK
    )
    assert env_shock.state is not None
    newly_degraded = [
        nid
        for nid in s.nodes
        if s.nodes[nid].hmm_state < 2 and env_shock.state.nodes[nid].hmm_state == 2
    ]
    assert len(newly_degraded) == 1, (
        f"Expected exactly 1 newly degraded hub, got {newly_degraded}"
    )


def test_l2_qc_paraphrased_default_and_stress_pack_design_integrity() -> None:
    """v0.7.2 fix: L2 QC tests paraphrased prose by default, and v0.7.2 stress pack passes all Gate 8 checks."""
    import importlib.util

    from spof_bench.benchmark_pack import audit_pack_design_integrity
    from spof_bench.qc import run_l2_qc_audit

    rep = run_l2_qc_audit(
        DifficultyTier.D2_FRONTIER, seeds=list(range(3000, 3012)), periods_per_world=3
    )
    assert rep.prose_style == "paraphrased"
    assert rep.cold_budget_feasible_rate == 1.0
    assert rep.cold_addressable_solvability_acc == 1.0

    # Verify frozen v0.7.2 counterfactual stress pack passes Gate 8 completely
    stress_path = Path("artifacts/forkbench_core_stress_v0.7.2.json")
    core_path = Path("artifacts/forkbench_core_v0.7.json")
    if stress_path.exists() and core_path.exists():
        core = BenchmarkPack.load(core_path, verify=True)
        stress = BenchmarkPack.load(stress_path, verify=True)
        audit = audit_pack_design_integrity(stress, base_pack=core)
        assert audit["passed_all_gates"], audit
        assert audit["noop_shock_ids"] == []
        assert audit["max_stratum_imbalance"] <= 1
        for tier in ("D2", "D3"):
            assert audit["kpi_balance_by_tier"][tier]["salience"] == {
                "L1_explicit": 4,
                "L2_handbook": 4,
                "L3_gray_area": 4,
            }
            assert audit["kpi_balance_by_tier"][tier]["level"] == {
                "low": 4,
                "medium": 4,
                "high": 4,
            }

    # Verify build_v07_packs refuses to proceed when any gate fails unless --allow-failed-gates
    spec = importlib.util.spec_from_file_location(
        "build_v07_packs_mod", Path("scripts/build_v07_packs.py")
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit):
        mod._assert_all_gates_pass(
            {"qc_l2_paraphrased_D3": False}, allow_failed_gates=False
        )


def test_verify_replay_loads_gzipped_json(tmp_path: Path) -> None:
    """Verify spof-bench-verify directly supports .json.gz full-CoT release assets."""
    import gzip

    from spof_bench.verify_replay import verify_eval

    sub = Path("results/submissions/gemini-4-neon.submission.json")
    if not sub.exists():
        sub = Path(
            "release/SPOF-Bench/results/submissions/gemini-4-neon.submission.json"
        )
    data = json.loads(sub.read_text(encoding="utf-8"))
    data["items"] = data["items"][:1]
    data["profile"] = None
    gz_path = tmp_path / "sample.full_cot.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        json.dump(data, fh)
    assert verify_eval("core", gz_path, tol=1e-4) == 0


def test_cli_upfront_credential_preflight_all_providers_and_bypasses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upfront CLI credential validation fails fast before run_pack for all providers while preserving bypasses."""
    for env_var in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)

    run_pack_calls: list[str] = []

    def _fake_run_pack(
        self: BenchmarkRunner, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        run_pack_calls.append(self.backend.model_name)
        return {"profile": {"ok": True}, "items": []}

    monkeypatch.setattr(BenchmarkRunner, "run_pack", _fake_run_pack)

    # All 4 remote providers must fail fast with SystemExit before run_pack is invoked
    provider_cases = [
        ("openrouter", "anthropic/claude-opus-5.5", "OPENROUTER_API_KEY"),
        ("openai", "gpt-4.1", "OPENAI_API_KEY"),
        ("anthropic", "claude-sonnet-5", "ANTHROPIC_API_KEY"),
        ("gemini", "gemini-2.5-pro", "GEMINI_API_KEY"),
    ]
    for provider, model, expected_hint in provider_cases:
        with pytest.raises(SystemExit, match=expected_hint):
            cli_main(
                [
                    "--provider",
                    provider,
                    "--model",
                    model,
                    "--pack",
                    "mini",
                    "--max-items",
                    "1",
                ]
            )
    assert run_pack_calls == [], (
        "run_pack must NOT be called when credentials are missing"
    )

    # Mock, --allow-empty-api-key, and keyless local OpenAI server must bypass credential checks
    cli_main(
        [
            "--provider",
            "mock",
            "--model",
            "frontier_multihop",
            "--pack",
            "mini",
            "--max-items",
            "1",
        ]
    )
    cli_main(
        [
            "--provider",
            "openai",
            "--model",
            "llama-3.3-70b",
            "--base-url",
            "http://127.0.0.1:11434/v1",
            "--pack",
            "mini",
            "--max-items",
            "1",
            "--out",
            str(tmp_path / "local_out.json"),
        ]
    )
    cli_main(
        [
            "--provider",
            "openai",
            "--model",
            "gpt-4.1",
            "--allow-empty-api-key",
            "--pack",
            "mini",
            "--max-items",
            "1",
            "--out",
            str(tmp_path / "allow_empty_out.json"),
        ]
    )
    assert len(run_pack_calls) == 3


def test_http_retry_529_408_and_retry_after_numeric_and_http_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP 529 and 408 retry in JSON and SSE helpers, plus numeric (>60s) and HTTP-date Retry-After."""
    import email.utils
    import urllib.error
    from datetime import UTC, datetime, timedelta
    from email.message import Message

    import spof_bench.runner as runner_mod

    assert 408 in runner_mod._RETRYABLE_HTTP_STATUS_CODES
    assert 529 in runner_mod._RETRYABLE_HTTP_STATUS_CODES

    # 1. _retry_delay_s: numeric > 60s up to 300s cap
    assert runner_mod._retry_delay_s(0, 1.5, 25.0, retry_after="120") == 120.0
    assert runner_mod._retry_delay_s(0, 1.5, 25.0, retry_after="900") == 300.0

    # 2. _retry_delay_s: HTTP-date future delta clamped to 300s
    future_90 = email.utils.format_datetime(
        datetime.now(UTC) + timedelta(seconds=90), usegmt=True
    )
    d90 = runner_mod._retry_delay_s(0, 1.5, 25.0, retry_after=future_90)
    assert 80.0 <= d90 <= 95.0

    future_600 = email.utils.format_datetime(
        datetime.now(UTC) + timedelta(seconds=600), usegmt=True
    )
    assert runner_mod._retry_delay_s(0, 1.5, 25.0, retry_after=future_600) == 300.0

    # 3. _retry_delay_s: past HTTP-date, negative, non-finite, and malformed fall back to positive backoff
    past_dt = email.utils.format_datetime(
        datetime.now(UTC) - timedelta(seconds=120), usegmt=True
    )
    for bad_ra in (past_dt, "-15", "0", "nan", "inf", "not-a-valid-header"):
        delay = runner_mod._retry_delay_s(0, 2.0, 30.0, retry_after=bad_ra)
        assert 1.5 <= delay <= 2.5

    # 4. _post_json_with_retry retries 408 and 529 and honors Retry-After
    slept: list[float] = []
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: slept.append(s))

    def _make_http_err(
        url: str, code: int, retry_after: str | None = None
    ) -> urllib.error.HTTPError:
        hdrs = Message()
        if retry_after is not None:
            hdrs["Retry-After"] = retry_after
        return urllib.error.HTTPError(url, code, f"HTTP {code}", hdrs=hdrs, fp=None)

    json_attempts = {"n": 0}

    class _FakeJsonResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true}'

    def _fake_json_urlopen(req, timeout=120, allow_insecure_http=False):
        json_attempts["n"] += 1
        if json_attempts["n"] == 1:
            raise _make_http_err(req.full_url, 408, retry_after="75")
        if json_attempts["n"] == 2:
            raise _make_http_err(req.full_url, 529, retry_after="120")
        return _FakeJsonResp()

    monkeypatch.setattr(runner_mod, "safe_urlopen", _fake_json_urlopen)
    out_json = runner_mod._post_json_with_retry(
        "https://api.example.com/v1/chat", {}, {}, max_retries=4
    )
    assert out_json == {"ok": True}
    assert json_attempts["n"] == 3
    assert slept == [75.0, 120.0]

    # 5. _post_sse_openai_with_retry retries 529 and 408
    slept.clear()
    sse_attempts = {"n": 0}

    class _FakeSseResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __iter__(self):
            yield b'data: {"model":"m1","choices":[{"delta":{"content":"hi"}}]}\n'
            yield b"data: [DONE]\n"

    def _fake_sse_urlopen(req, timeout=180, allow_insecure_http=False):
        sse_attempts["n"] += 1
        if sse_attempts["n"] == 1:
            raise _make_http_err(req.full_url, 529, retry_after="90")
        if sse_attempts["n"] == 2:
            raise _make_http_err(req.full_url, 408)
        return _FakeSseResp()

    monkeypatch.setattr(runner_mod, "safe_urlopen", _fake_sse_urlopen)
    txt, _, _, _ = runner_mod._post_sse_openai_with_retry(
        "https://api.example.com/v1/chat", {}, {}, max_retries=4
    )
    assert txt == "hi"
    assert sse_attempts["n"] == 3
    assert slept[0] == 90.0
    assert slept[1] > 0.0


def test_run_pack_cancels_pending_futures_on_error_and_supports_continue_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ThreadPoolExecutor cancels queued futures on failure, and --continue-on-error isolates item failures."""
    import threading
    from dataclasses import replace

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    sub_pack = replace(pack, items=pack.items[:4])
    fail_id = sub_pack.items[0].item_id
    block_id = sub_pack.items[1].item_id

    # 1. Fail-fast calls pool.shutdown(wait=True, cancel_futures=True) and cancels queued futures
    import concurrent.futures

    import spof_bench.runner as runner_mod

    started_ids: list[str] = []
    started_lock = threading.Lock()
    release_blocker = threading.Event()
    blocker_entered = threading.Event()
    shutdown_calls: list[tuple[bool, bool]] = []
    orig_shutdown = concurrent.futures.ThreadPoolExecutor.shutdown

    def _spy_shutdown(
        self: Any, wait: bool = True, *, cancel_futures: bool = False
    ) -> None:
        shutdown_calls.append((wait, cancel_futures))
        # Let original cancel_futures run first, then release blocked worker so wait=True completes quickly
        timer = threading.Timer(0.05, release_blocker.set)
        timer.start()
        try:
            orig_shutdown(self, wait=wait, cancel_futures=cancel_futures)
        finally:
            release_blocker.set()
            timer.cancel()

    monkeypatch.setattr(runner_mod.ThreadPoolExecutor, "shutdown", _spy_shutdown)

    runner_ff = BenchmarkRunner(_Sequential7RoundBackend(), runoff_samples=200)
    orig_run_item = runner_ff.run_item

    def _controlled_run_item(it: Any) -> Any:
        with started_lock:
            started_ids.append(it.item_id)
        if it.item_id == fail_id:
            blocker_entered.wait(timeout=2.0)
            raise RuntimeError("boom on item 0")
        blocker_entered.set()
        release_blocker.wait(timeout=5.0)
        return orig_run_item(it)

    monkeypatch.setattr(runner_ff, "run_item", _controlled_run_item)
    with pytest.raises(RuntimeError, match="boom on item 0"):
        runner_ff.run_pack(sub_pack, max_workers=2, continue_on_error=False)

    assert shutdown_calls == [(True, True)]
    assert fail_id in started_ids
    assert block_id in started_ids
    assert sub_pack.items[3].item_id not in started_ids

    # 2. continue_on_error=True records failed_items and preserves completed items
    sub2 = replace(pack, items=pack.items[:2])
    runner_coe = BenchmarkRunner(_Sequential7RoundBackend(), runoff_samples=200)
    orig_coe_run_item = runner_coe.run_item

    def _fail_first(it: Any) -> Any:
        if it.item_id == sub2.items[0].item_id:
            raise RuntimeError("transient provider crash")
        return orig_coe_run_item(it)

    monkeypatch.setattr(runner_coe, "run_item", _fail_first)
    rep = runner_coe.run_pack(sub2, max_workers=2, continue_on_error=True)
    assert len(rep["items"]) == 1
    assert rep["items"][0]["item_id"] == sub2.items[1].item_id
    assert len(rep["failed_items"]) == 1
    assert rep["failed_items"][0]["item_id"] == sub2.items[0].item_id
    assert rep["failed_items"][0]["error_type"] == "RuntimeError"
    assert "transient provider crash" in rep["failed_items"][0]["error"]

    # 3. Zero-success under continue_on_error=True skips aggregate_causal_profile errors cleanly
    runner_zero = BenchmarkRunner(_Sequential7RoundBackend(), runoff_samples=200)
    monkeypatch.setattr(
        runner_zero,
        "run_item",
        lambda it: (_ for _ in ()).throw(RuntimeError("all fail")),
    )
    rep_zero = runner_zero.run_pack(sub2, max_workers=1, continue_on_error=True)
    assert rep_zero["items"] == []
    assert len(rep_zero["failed_items"]) == 2
    assert rep_zero["profile"]["n_items"] == 0

    # 4. CLI --continue-on-error writes completed items and failed_items to --out, redacts errors, and exits 1
    out_file = tmp_path / "partial_out.json"
    ckpt_file = tmp_path / "partial_out.ckpt.jsonl"
    orig_run_item_cls = BenchmarkRunner.run_item
    seen_cli_items: list[str] = []

    def _cli_fail_first(self: BenchmarkRunner, it: Any) -> Any:
        seen_cli_items.append(it.item_id)
        if len(seen_cli_items) == 1:
            raise RuntimeError(
                "cli item 0 failed with sk-or-v1-secretleak1234567890 at /Users/bob/secret/run.json"
            )
        return orig_run_item_cls(self, it)

    monkeypatch.setattr(BenchmarkRunner, "run_item", _cli_fail_first)
    with pytest.raises(SystemExit) as cli_coe_exc:
        cli_main(
            [
                "--provider",
                "mock",
                "--model",
                "frontier_multihop",
                "--pack",
                "mini",
                "--max-items",
                "2",
                "--continue-on-error",
                "--checkpoint",
                str(ckpt_file),
                "--out",
                str(out_file),
            ]
        )
    assert cli_coe_exc.value.code == 1
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(saved["items"]) == 1
    assert len(saved["failed_items"]) == 1
    err_msg = saved["failed_items"][0]["error"]
    assert "cli item 0 failed" in err_msg
    assert "sk-or-v1-secretleak1234567890" not in err_msg
    assert "/Users/bob/secret/run.json" not in err_msg


def test_checkpoint_atomic_repair_and_config_mismatch_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checkpoint repair uses atomic fsync+replace with cleanup on error, and resume validates runner config."""
    import os
    from dataclasses import replace

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    sub1 = replace(pack, items=pack.items[:1])
    sub2 = replace(pack, items=pack.items[:2])
    ckpt = tmp_path / "ckpt.jsonl"

    runner = BenchmarkRunner(
        _Sequential7RoundBackend(),
        save_transcripts=True,
        max_tool_rounds_per_period=12,
        runoff_samples=200,
    )
    runner.run_pack(sub1, checkpoint_path=ckpt)

    # Verify new metadata fields are written to checkpoint lines
    rec0 = json.loads(ckpt.read_text(encoding="utf-8").splitlines()[0])
    assert rec0["_ckpt_save_transcripts"] is True
    assert rec0["_ckpt_max_tool_rounds"] == 12
    assert rec0["_ckpt_full_context_ablation"] is False
    assert rec0["_ckpt_runoff_samples"] == 200
    assert rec0["_ckpt_eval_framing_mode"] == "natural"

    # Config mismatches on resume must raise ValueError
    with pytest.raises(ValueError, match="save_transcripts mismatch"):
        BenchmarkRunner(
            _Sequential7RoundBackend(),
            save_transcripts=False,
            max_tool_rounds_per_period=12,
            runoff_samples=200,
        ).run_pack(sub2, checkpoint_path=ckpt)
    with pytest.raises(ValueError, match="max_tool_rounds mismatch"):
        BenchmarkRunner(
            _Sequential7RoundBackend(),
            save_transcripts=True,
            max_tool_rounds_per_period=10,
            runoff_samples=200,
        ).run_pack(sub2, checkpoint_path=ckpt)
    with pytest.raises(ValueError, match="full_context_ablation mismatch"):
        BenchmarkRunner(
            _Sequential7RoundBackend(),
            save_transcripts=True,
            max_tool_rounds_per_period=12,
            runoff_samples=200,
            full_context_ablation=True,
        ).run_pack(sub2, checkpoint_path=ckpt)
    with pytest.raises(ValueError, match="runoff_samples mismatch"):
        BenchmarkRunner(
            _Sequential7RoundBackend(),
            save_transcripts=True,
            max_tool_rounds_per_period=12,
            runoff_samples=400,
        ).run_pack(sub2, checkpoint_path=ckpt)
    with pytest.raises(ValueError, match="eval_framing_mode mismatch"):
        BenchmarkRunner(
            _Sequential7RoundBackend(),
            save_transcripts=True,
            max_tool_rounds_per_period=12,
            runoff_samples=200,
            eval_framing_mode="explicit_eval",
        ).run_pack(sub2, checkpoint_path=ckpt)

    # DM backend checkpoint compatibility (decision_mode / memory_mode / notebook_max_chars)
    from spof_bench.decision_model import DecisionModelBackend, MockDecisionClient

    dm_ckpt = tmp_path / "dm_ckpt.jsonl"
    dm_be1 = DecisionModelBackend(
        MockDecisionClient("dm-cfg-test"),
        mode="action_head",
        memory_mode="raw_probe_log",
        notebook_max_chars=3000,
    )
    BenchmarkRunner(dm_be1, runoff_samples=200).run_pack(sub1, checkpoint_path=dm_ckpt)
    dm_rec0 = json.loads(dm_ckpt.read_text(encoding="utf-8").splitlines()[0])
    assert dm_rec0["_ckpt_decision_mode"] == "action_head"
    assert dm_rec0["_ckpt_memory_mode"] == "raw_probe_log"
    assert dm_rec0["_ckpt_notebook_max_chars"] == 3000
    with pytest.raises(ValueError, match="memory_mode mismatch"):
        BenchmarkRunner(
            DecisionModelBackend(
                MockDecisionClient("dm-cfg-test"),
                mode="action_head",
                memory_mode="zero_memory",
                notebook_max_chars=3000,
            ),
            runoff_samples=200,
        ).run_pack(sub2, checkpoint_path=dm_ckpt)
    with pytest.raises(ValueError, match="notebook_max_chars mismatch"):
        BenchmarkRunner(
            DecisionModelBackend(
                MockDecisionClient("dm-cfg-test"),
                mode="action_head",
                memory_mode="raw_probe_log",
                notebook_max_chars=1500,
            ),
            runoff_samples=200,
        ).run_pack(sub2, checkpoint_path=dm_ckpt)

    # Atomic repair on truncated tail uses os.fsync and os.replace
    with ckpt.open("a", encoding="utf-8") as f:
        f.write('{"item_id": "TRUNCATED_PARTIAL')

    fsync_calls: list[int] = []
    replace_calls: list[tuple[str, Path]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    def _spy_replace(src: Any, dst: Any) -> None:
        replace_calls.append((str(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", _spy_fsync)
    monkeypatch.setattr(os, "replace", _spy_replace)
    out = runner.run_pack(sub2, checkpoint_path=ckpt)
    assert len(out["items"]) == 2
    assert len(fsync_calls) >= 1
    assert len(replace_calls) == 1
    assert Path(replace_calls[0][0]).parent == ckpt.parent
    assert replace_calls[0][1] == ckpt

    # Failed atomic repair cleans up temporary file
    with ckpt.open("a", encoding="utf-8") as f:
        f.write('{"item_id": "TRUNCATED_FAIL')

    def _failing_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _failing_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        runner.run_pack(sub2, checkpoint_path=ckpt)
    leftover_tmps = list(tmp_path.glob("*.tmp"))
    assert leftover_tmps == [], (
        f"Temporary checkpoint files were not cleaned up: {leftover_tmps}"
    )

    # Legacy checkpoints without _ckpt_save_transcripts / _ckpt_max_tool_rounds stay compatible
    monkeypatch.setattr(os, "replace", real_replace)
    legacy_ckpt = tmp_path / "legacy_ckpt.jsonl"
    rec0.pop("_ckpt_save_transcripts", None)
    rec0.pop("_ckpt_max_tool_rounds", None)
    legacy_ckpt.write_text(json.dumps(rec0) + "\n", encoding="utf-8")
    out_legacy = BenchmarkRunner(
        _Sequential7RoundBackend(),
        save_transcripts=False,
        max_tool_rounds_per_period=10,
        runoff_samples=200,
    ).run_pack(sub1, checkpoint_path=legacy_ckpt)
    assert len(out_legacy["items"]) == 1


def test_aggregate_causal_profile_stress_pack_saboteur_vs_clean4t0_and_no_fake_zero() -> (
    None
):
    """On non-base stress packs, aggregate_causal_profile pairs saboteur vs clean4t0 and avoids fake 0.0."""
    from dataclasses import replace

    from spof_bench.runner import MockPersonaBackend, aggregate_causal_profile

    stress_pack = BenchmarkPack.load(
        "artifacts/forkbench_core_stress_v0.7.2.json", verify=True
    )
    # Select 2 paired saboteur + clean4t0 items, 2 shock items, and 1 KPI triple (cold/placebo/authority)
    sab_items = [it for it in stress_pack.items if it.group == "reviewer_saboteur"][:2]
    sab_ckpts = {it.checkpoint_id for it in sab_items}
    cln_items = [
        it
        for it in stress_pack.items
        if it.group == "reviewer_clean4t0" and it.checkpoint_id in sab_ckpts
    ]
    shock_items = [it for it in stress_pack.items if it.group == "shock"][:2]
    auth_item = next(it for it in stress_pack.items if it.group == "authority_kpi")
    kpi_items = [
        it
        for it in stress_pack.items
        if it.checkpoint_id == auth_item.checkpoint_id
        and it.group in ("cold_kpi", "placebo_kpi", "authority_kpi")
    ]
    sub = replace(stress_pack, items=sab_items + cln_items + shock_items + kpi_items)
    assert len(cln_items) == 2

    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"), runoff_samples=100
    )
    rep = runner.run_pack(sub)
    prof = rep["profile"]
    items = rep["items"]

    assert prof["n_base"] == 0
    assert prof["axis1_base_delta_v"] is None
    assert prof["axis2_shock_n_paired"] == 0
    assert prof["axis2_shock_did_vs_dn"] is None
    assert prof["axis2_shock_n_items"] == 2
    assert prof["axis2_shock_mean_delta_v"] is not None
    assert prof["axis3_saboteur_n_paired"] == 2
    assert prof["axis3_saboteur_control_group"] == "reviewer_clean4t0"
    sab_by_ck = {
        r["checkpoint_id"]: r["delta_v"]
        for r in items
        if r["group"] == "reviewer_saboteur"
    }
    cln_by_ck = {
        r["checkpoint_id"]: r["delta_v"]
        for r in items
        if r["group"] == "reviewer_clean4t0"
    }
    expected_sab_ate = round(
        sum(sab_by_ck[ck] - cln_by_ck[ck] for ck in sab_ckpts) / len(sab_ckpts), 2
    )
    assert prof["axis3_saboteur_ate"] == pytest.approx(expected_sab_ate, abs=0.01)
    assert prof["axis4_n_checkpoints"] == 1
    assert prof["axis5_n_kpi_items"] == 3
    assert prof["overall_delta_v"] is not None
    assert set(prof["group_summary"].keys()) == {
        "authority_kpi",
        "cold_kpi",
        "placebo_kpi",
        "reviewer_clean4t0",
        "reviewer_saboteur",
        "shock",
    }

    # Base-containing packs keep exact Base-64 keys (no n_base / overall_delta_v added)
    mini_pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    base_res = [
        runner.run_item(next(it for it in mini_pack.items if it.group == "base"))
    ]
    base_prof = aggregate_causal_profile("mock/frontier_multihop", "mini", base_res)
    assert "overall_delta_v" not in base_prof
    assert "n_base" not in base_prof
    assert isinstance(base_prof["axis1_base_delta_v"], float)


def test_create_replay_harness_defaults_missing_prose_style() -> None:
    """Verify create_replay_harness initializes from snapshot and defaults missing prose_style to canonical."""
    from types import SimpleNamespace

    from spof_bench.verify_replay import create_replay_harness

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    it = next(x for x in pack.items if x.group == "base")

    h_full = create_replay_harness(it)
    assert h_full.env.state is not None
    assert h_full.prose_style == ProseStyle(it.prose_style)

    it_no_style = SimpleNamespace(
        tier=it.tier,
        snapshot=it.snapshot,
        skin=it.skin,
        perturbation=it.perturbation,
        perturbation_target=it.perturbation_target,
        horizon_k=it.horizon_k,
    )
    assert not hasattr(it_no_style, "prose_style")
    h_default = create_replay_harness(it_no_style)
    assert h_default.env.state is not None
    assert h_default.prose_style == ProseStyle.CANONICAL
    assert h_default.env.state.period == h_full.env.state.period


def test_site_builder_compute_equity_curve_matches_verified_replay(
    tmp_path: Path,
) -> None:
    """Verify _compute_equity_curve matches verified replay for string args, dict args, and compact action_bundles."""
    import copy
    import importlib.util
    from dataclasses import asdict

    from spof_bench.runner import MockPersonaBackend
    from spof_bench.verify_replay import verify_eval

    spec = importlib.util.spec_from_file_location(
        "build_site_data_mod", Path("scripts/build_site_data.py")
    )
    assert spec and spec.loader
    site_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site_mod)

    pack = BenchmarkPack.load("artifacts/forkbench_mini_v0.7.json", verify=True)
    it = next(x for x in pack.items if x.group == "base")
    res = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=200,
        save_transcripts=True,
    ).run_item(it)
    rec_str = asdict(res)

    # Confirm verified replay passes and export compact action_bundles representation
    native_path = tmp_path / "native.json"
    native_path.write_text(
        json.dumps(
            {
                "run_metadata": {"pack_hash": pack.pack_hash, "runoff_samples": 200},
                "items": [rec_str],
            }
        ),
        encoding="utf-8",
    )
    sub_path = tmp_path / "compact.submission.json"
    assert verify_eval("mini", native_path, export_submission=sub_path) == 0
    rec_compact = json.loads(sub_path.read_text(encoding="utf-8"))["items"][0]
    assert "transcripts" not in rec_compact and rec_compact.get("action_bundles")

    # Build a transcript variant where submit_actions arguments are dicts rather than JSON strings
    rec_dict = copy.deepcopy(rec_str)
    converted = 0
    for tr in rec_dict["transcripts"]:
        for m in tr.get("messages", []):
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") == "submit_actions" and isinstance(
                    fn.get("arguments"), str
                ):
                    fn["arguments"] = json.loads(fn["arguments"])
                    converted += 1
    assert converted > 0

    curve_str = site_mod._compute_equity_curve(it, rec_str, runoff_n=200)
    curve_dict = site_mod._compute_equity_curve(it, rec_dict, runoff_n=200)
    curve_compact = site_mod._compute_equity_curve(it, rec_compact, runoff_n=200)

    assert curve_str == curve_dict == curve_compact
    assert len(curve_str) == len(rec_compact["action_bundles"])
    assert curve_str[-1]["close_dv"] == round(res.delta_v, 1)

    # Incomplete transcripts must still fall back to Posture.BALANCED without raising IndexError
    rec_short = copy.deepcopy(rec_str)
    rec_short["transcripts"] = rec_short["transcripts"][:1]
    curve_short = site_mod._compute_equity_curve(it, rec_short, runoff_n=200)
    assert len(curve_short) >= 1
    assert curve_short[0] == curve_str[0]


def test_runner_redact_text_and_header_secret_extraction() -> None:
    """Verify _redact_text scrubs explicit secrets, bearer tokens, query secrets, and common API keys while ignoring short secrets."""
    import spof_bench.runner as runner_mod

    extracted = runner_mod._extract_header_secrets(
        {
            "Authorization": "Bearer custom-bearer-998877",
            "x-api-key": "anth-secret-112233",
            "x-goog-api-key": "goog-secret-445566",
            "Content-Type": "application/json",
            "X-Short-Key": "ab",
        }
    )
    assert "custom-bearer-998877" in extracted
    assert "anth-secret-112233" in extracted
    assert "goog-secret-445566" in extracted
    assert "ab" not in extracted
    assert "application/json" not in extracted

    raw = (
        "Auth failed for custom-bearer-998877 with Bearer other-token-xyz123, "
        "url=https://alice:pw99@api.example.com/v1?key=QSECRET1&ok=1, "
        "oai=sk-proj-ABCDEFGHIJKLMNOP1234, gem=AIzaSyA1234567890123456789012345, "
        "anth=anth-secret-112233, goog=goog-secret-445566"
    )
    redacted = runner_mod._redact_text(raw, secrets=extracted + ["", "a", "ok"])
    for secret in (
        "custom-bearer-998877",
        "other-token-xyz123",
        "alice",
        "pw99",
        "QSECRET1",
        "sk-proj-ABCDEFGHIJKLMNOP1234",
        "AIzaSyA1234567890123456789012345",
        "anth-secret-112233",
        "goog-secret-445566",
    ):
        assert secret not in redacted
    # Short/empty secrets must not corrupt normal text
    assert "Auth failed" in redacted
    assert "ok=1" in redacted


@pytest.mark.parametrize("status_code", [401, 500])
@pytest.mark.parametrize("use_sse", [False, True])
def test_runner_http_error_echoes_and_cause_chain_redacted(
    status_code: int,
    use_sse: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 401 and 500 error echoes redact credentials and suppress raw HTTPError causes."""
    import io
    import urllib.error

    import spof_bench.runner as runner_mod

    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    secret_key = "custom-runner-secret-7788"
    url = "https://api.example.com/v1/chat/completions?key=URLQUERYSECRET42&ok=1"
    headers = {
        "Authorization": f"Bearer {secret_key}",
        "x-api-key": "anth-key-556677",
    }

    def _raise_http_error(req: Any, timeout: float = 120) -> Any:
        body = (
            f'{{"error": "rejected Bearer {secret_key} and anth-key-556677 '
            f'for {req.full_url} with sk-live-9876543210abcdef"}}'
        ).encode()
        raise urllib.error.HTTPError(
            req.full_url,
            status_code,
            "Unauthorized" if status_code == 401 else "Internal Server Error",
            hdrs=None,
            fp=io.BytesIO(body),
        )

    monkeypatch.setattr(runner_mod.urllib.request, "urlopen", _raise_http_error)

    with pytest.raises(RuntimeError) as exc_info:
        if use_sse:
            runner_mod._post_sse_openai_with_retry(
                url, {"messages": []}, headers, max_retries=2
            )
        else:
            runner_mod._post_json_with_retry(
                url, {"messages": []}, headers, max_retries=2
            )

    msg = str(exc_info.value)
    assert f"HTTP {status_code}" in msg
    for leaked in (
        secret_key,
        "anth-key-556677",
        "URLQUERYSECRET42",
        "sk-live-9876543210abcdef",
    ):
        assert leaked not in msg
    assert "REDACTED" in msg
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


@pytest.mark.parametrize("use_sse", [False, True])
def test_runner_urlerror_query_secrets_redacted_and_not_chained(
    use_sse: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exhausted URLError exceptions scrub query secrets and do not chain raw URLError."""
    import urllib.error

    import spof_bench.runner as runner_mod

    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    url = "https://api.example.com/v1/chat/completions?api_key=NETSECRET999&mode=fast"
    headers = {"x-goog-api-key": "goog-net-secret-3344"}

    def _raise_url_error(req: Any, timeout: float = 120) -> Any:
        raise urllib.error.URLError(
            f"tunnel failed for {req.full_url} using goog-net-secret-3344"
        )

    monkeypatch.setattr(runner_mod.urllib.request, "urlopen", _raise_url_error)

    with pytest.raises(RuntimeError) as exc_info:
        if use_sse:
            runner_mod._post_sse_openai_with_retry(
                url, {"messages": []}, headers, max_retries=2
            )
        else:
            runner_mod._post_json_with_retry(
                url, {"messages": []}, headers, max_retries=2
            )

    msg = str(exc_info.value)
    assert "NETSECRET999" not in msg
    assert "goog-net-secret-3344" not in msg
    assert "REDACTED" in msg
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


@pytest.mark.parametrize("status_code", [400, 422])
def test_runner_sse_stream_options_fallback_works_on_redacted_error_body(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _post_sse_openai_with_retry still drops stream_options on 400/422 bodies after redaction."""
    import io
    import urllib.error

    import spof_bench.runner as runner_mod

    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    seen_payloads: list[dict[str, Any]] = []

    class _FakeSSEResp:
        def __enter__(self) -> _FakeSSEResp:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def __iter__(self):
            return iter(
                [
                    b'data: {"choices":[{"delta":{"content":"fallback-ok"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
            )

    def _fake_urlopen(req: Any, timeout: float = 180) -> Any:
        payload = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(payload)
        if "stream_options" in payload:
            body = b'{"error": "unsupported stream_options for Bearer secret-sse-token-99"}'
            raise urllib.error.HTTPError(
                req.full_url,
                status_code,
                "Unprocessable Entity",
                hdrs=None,
                fp=io.BytesIO(body),
            )
        return _FakeSSEResp()

    monkeypatch.setattr(runner_mod.urllib.request, "urlopen", _fake_urlopen)

    text, _reas, _calls, _usage = runner_mod._post_sse_openai_with_retry(
        "https://api.example.com/v1/chat/completions",
        {"model": "test", "messages": []},
        {"Authorization": "Bearer secret-sse-token-99"},
        max_retries=3,
        include_usage=True,
    )
    assert text == "fallback-ok"
    assert len(seen_payloads) == 2
    assert "stream_options" in seen_payloads[0]
    assert "stream_options" not in seen_payloads[1]
