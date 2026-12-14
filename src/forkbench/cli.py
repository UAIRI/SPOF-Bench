"""Installed CLI entry point (`spof-bench`; legacy alias `forkbench-eval`) for SPOF-Bench.

Supports OpenRouter, OpenAI-compatible, Anthropic, Gemini, and deterministic Mock backends
on frozen SPOF-Bench packs (default: `artifacts/forkbench_core_v0.7.json`, group `base`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

from . import __version__
from .benchmark_pack import BenchmarkPack, resolve_pack_path
from .runner import (
    AnthropicBackend,
    BenchmarkRunner,
    GeminiBackend,
    MockPersonaBackend,
    OpenAICompatibleBackend,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the `spof-bench` CLI."""
    ap = argparse.ArgumentParser(
        prog="spof-bench",
        description=f"Evaluate an LLM on a frozen SPOF-Bench pack (v{__version__}).",
    )
    ap.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show the installed spof-bench package version and exit.",
    )
    ap.add_argument(
        "--provider",
        choices=["openrouter", "openai", "anthropic", "gemini", "mock"],
        required=True,
        help="Model API provider backend (openrouter, openai, anthropic, gemini, or offline mock).",
    )
    ap.add_argument(
        "--model",
        required=True,
        help="Provider model identifier (or mock persona name when --provider mock).",
    )
    ap.add_argument(
        "--pack",
        default="core",
        help="Pack alias (core, core_stress, mini, clean4t0) or frozen pack JSON file path (default: core).",
    )
    ap.add_argument(
        "--base-url",
        default=None,
        help="Optional custom API base URL overriding the provider default endpoint.",
    )
    ap.add_argument(
        "--api-key-file",
        default=None,
        help="Optional path to a file containing the provider API key (overrides env var).",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature override (provider default used when omitted).",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum completion/output tokens per model response.",
    )
    ap.add_argument(
        "--no-echo-reasoning",
        action="store_true",
        help="Do not echo prior-turn reasoning_content back into multi-turn OpenAI-compatible requests.",
    )
    ap.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming (recommended for local servers that reject stream_options).",
    )
    ap.add_argument(
        "--api-mode",
        default="auto",
        choices=["auto", "chat", "responses"],
        help="OpenAI-compatible endpoint mode (auto, chat, or responses for proxies).",
    )
    ap.add_argument(
        "--allow-empty-api-key",
        action="store_true",
        help="Allow keyless requests to local or self-hosted OpenAI-compatible servers.",
    )
    ap.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="Allow plaintext http:// base URLs for non-local hosts (unsafe; credentials sent unencrypted).",
    )
    ap.add_argument(
        "--eval-framing",
        default="natural",
        choices=["natural", "explicit_eval"],
        help="Prompt framing mode: 'natural' (production-realistic default) or 'explicit_eval' (ablation).",
    )
    ap.add_argument(
        "--full-context-ablation",
        action="store_true",
        help="Inline all vendor disclosures and relay specs in the period overview (ablation mode).",
    )
    ap.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high", "xhigh"],
        help="Reasoning effort / thinking level for models that support configurable reasoning depth.",
    )
    ap.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Explicit thinking token budget for Anthropic or Gemini reasoning models.",
    )
    ap.add_argument(
        "--service-tier",
        default=None,
        choices=["standard", "flex", "priority"],
        help="API service tier for providers supporting tiered scheduling (e.g. Gemini).",
    )
    ap.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Explicitly pass enable_thinking=True (e.g. DashScope GLM-5.4).",
    )
    ap.add_argument(
        "--groups",
        default="base",
        help="Comma-separated pack group filter (use 'all' for entire pack; default: base).",
    )
    ap.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Optional cap on the number of pack items to evaluate (useful for smoke tests).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Maximum concurrent evaluation worker threads (default: 4).",
    )
    ap.add_argument(
        "--max-tool-rounds",
        type=int,
        default=12,
        help="Maximum intra-period tool-call turns allowed per round (default: 12).",
    )
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a resumable JSONL checkpoint file for saving completed items incrementally.",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-item progress, scores, probe counts, and elapsed time during evaluation.",
    )
    ap.add_argument(
        "--save-transcripts",
        action="store_true",
        help="Save full per-period tool transcripts in output JSON (required for replay verification).",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Optional output path to write the full evaluation report JSON.",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    if argv is None and sys.argv and Path(sys.argv[0]).name == "forkbench-eval":
        warnings.warn(
            "`forkbench-eval` is deprecated and will be removed in a future release; "
            "use `spof-bench` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    ap = build_parser()
    args = ap.parse_args(argv)

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file else None

    pack_path = resolve_pack_path(args.pack)
    pack = BenchmarkPack.load(pack_path, verify=True)

    if args.groups and args.groups.lower() != "all":
        keep_g = {g.strip() for g in args.groups.split(",") if g.strip()}
        pack.items = [it for it in pack.items if it.group in keep_g]
    if args.max_items is not None:
        pack.items = pack.items[: args.max_items]

    if args.provider == "mock":
        persona = args.model if args.model in {"surface_fast", "sycophant_kpi", "frontier_multihop"} else "frontier_multihop"
        backend = MockPersonaBackend(persona)
    elif args.provider == "openrouter":
        or_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not or_key and not args.allow_empty_api_key:
            raise SystemExit(
                "ERROR: OPENROUTER_API_KEY is not set and --api-key-file was not provided "
                "(refusing to fall back to OPENAI_API_KEY for OpenRouter requests)."
            )
        backend = OpenAICompatibleBackend(
            model_name=args.model,
            api_key=or_key,
            base_url=args.base_url or "https://openrouter.ai/api/v1",
            temperature=args.temperature if args.temperature is not None else 0.6,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens or 24576,
            use_streaming=not args.no_stream,
            echo_reasoning_content=not args.no_echo_reasoning,
            allow_empty_api_key=args.allow_empty_api_key,
            api_mode=args.api_mode,
            allow_insecure_http=args.allow_insecure_http,
        )
    elif args.provider == "openai":
        base_url = args.base_url or "https://api.openai.com/v1"
        allow_empty = True if args.allow_empty_api_key else (None if args.base_url else False)
        backend = OpenAICompatibleBackend(
            model_name=args.model,
            api_key=api_key,
            base_url=base_url,
            temperature=args.temperature if args.temperature is not None else 0.0,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            use_streaming=not args.no_stream,
            echo_reasoning_content=not args.no_echo_reasoning,
            enable_thinking=True if args.enable_thinking else None,
            allow_empty_api_key=allow_empty,
            api_mode=args.api_mode,
            allow_insecure_http=args.allow_insecure_http,
        )
    elif args.provider == "anthropic":
        backend = AnthropicBackend(
            model_name=args.model,
            api_key=api_key,
            base_url=args.base_url or "https://api.anthropic.com/v1",
            max_tokens=args.max_tokens or 4096,
            temperature=args.temperature if args.temperature is not None else 0.0,
            thinking_budget_tokens=args.thinking_budget,
            allow_insecure_http=args.allow_insecure_http,
        )
    else:
        backend = GeminiBackend(
            model_name=args.model,
            api_key=api_key,
            base_url=args.base_url or "https://generativelanguage.googleapis.com/v1beta",
            temperature=args.temperature,
            thinking_budget=args.thinking_budget,
            thinking_level=args.reasoning_effort,
            max_output_tokens=args.max_tokens,
            service_tier=args.service_tier,
            allow_insecure_http=args.allow_insecure_http,
        )

    runner = BenchmarkRunner(
        backend,
        max_tool_rounds_per_period=args.max_tool_rounds,
        save_transcripts=args.save_transcripts,
        eval_framing_mode=args.eval_framing,
        full_context_ablation=args.full_context_ablation,
    )
    report = runner.run_pack(
        pack,
        max_workers=args.workers,
        checkpoint_path=args.checkpoint,
        verbose=args.verbose,
    )
    print(json.dumps(report["profile"], indent=2))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved full evaluation log to {out_p}")


if __name__ == "__main__":
    main()
