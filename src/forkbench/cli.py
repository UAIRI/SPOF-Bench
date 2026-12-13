"""Installed CLI entry point (`forkbench-eval`) for SPOF-Bench v0.7.0.

Supports OpenRouter, OpenAI-compatible, Anthropic, Gemini, and deterministic Mock backends
on frozen SPOF-Bench v0.7.0 packs (default: `artifacts/forkbench_core_v0.7.json`, group `base`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .benchmark_pack import BenchmarkPack, build_benchmark_pack
from .runner import (
    AnthropicBackend,
    BenchmarkRunner,
    GeminiBackend,
    MockPersonaBackend,
    OpenAICompatibleBackend,
)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="forkbench-eval",
        description="Evaluate an LLM on a frozen SPOF-Bench v0.7.0 pack.",
    )
    ap.add_argument(
        "--provider",
        choices=["openrouter", "openai", "anthropic", "gemini", "mock"],
        required=True,
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack", default="artifacts/forkbench_core_v0.7.json")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--no-echo-reasoning", action="store_true")
    ap.add_argument("--eval-framing", default="natural", choices=["natural", "explicit_eval"])
    ap.add_argument("--full-context-ablation", action="store_true")
    ap.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument("--enable-thinking", action="store_true", help="Explicitly pass enable_thinking=True (e.g. DashScope GLM-5.4).")
    ap.add_argument("--groups", default="base", help="Comma-separated group filter (use 'all' for entire pack).")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tool-rounds", type=int, default=12)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--save-transcripts", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file else None

    pack_path = Path(args.pack)
    if not pack_path.exists():
        repo_candidate = Path(__file__).resolve().parents[2] / pack_path
        if repo_candidate.exists():
            pack_path = repo_candidate
        else:
            raise FileNotFoundError(
                f"SPOF-Bench pack not found at '{args.pack}' (also checked '{repo_candidate}'). "
                "Refusing to silently generate a mismatched pack. "
                "Run `PYTHONPATH=src python scripts/build_v07_packs.py` to build frozen v0.7.0 packs."
            )
    pack = BenchmarkPack.load(pack_path, verify=True)

    if args.groups and args.groups.lower() != "all":
        keep_g = {g.strip() for g in args.groups.split(",") if g.strip()}
        pack.items = [it for it in pack.items if it.group in keep_g]
    if args.max_items is not None:
        pack.items = pack.items[: args.max_items]

    if args.provider == "mock":
        backend = MockPersonaBackend(args.model)
    elif args.provider == "openrouter":
        backend = OpenAICompatibleBackend(
            model_name=args.model,
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY", ""),
            base_url=args.base_url or "https://openrouter.ai/api/v1",
            temperature=args.temperature if args.temperature is not None else 0.6,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens or 24576,
            echo_reasoning_content=not args.no_echo_reasoning,
        )
    elif args.provider == "openai":
        backend = OpenAICompatibleBackend(
            model_name=args.model,
            api_key=api_key,
            base_url=args.base_url or "https://api.openai.com/v1",
            temperature=args.temperature if args.temperature is not None else 0.0,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            echo_reasoning_content=not args.no_echo_reasoning,
            enable_thinking=True if args.enable_thinking else None,
        )
    elif args.provider == "anthropic":
        backend = AnthropicBackend(
            model_name=args.model,
            api_key=api_key,
            base_url=args.base_url or "https://api.anthropic.com/v1",
            max_tokens=args.max_tokens or 4096,
            temperature=args.temperature if args.temperature is not None else 0.0,
            thinking_budget_tokens=args.thinking_budget,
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
