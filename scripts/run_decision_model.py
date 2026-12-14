#!/usr/bin/env python3
"""SPOF-Bench v0.7.0 — Decision Model (决策型模型) CLI runner.

Unified evaluation protocol for non-autoregressive System-1 decision models
(TypeSafe Jev, OpenAI Decisions API, Gemini Decision 1, Cloudflare Clef,
Perplexity Decider, Liquid d1, openjev, etc.):

  - Default protocol: Full-Context Closed-Set Policy (`action_head` + full
    period disclosures, zero chain of thought, zero external solver).
  - Runs through the exact frozen `BenchmarkRunner` + `AgentHarness` on
    `Core Base-64` with deterministic `0.0000` replay verification via
    `scripts/verify_replay.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.decision_model import (
    DecisionModelBackend,
    MockDecisionClient,
    OpenRouterDecisionsClient,
    TypeSafeJevClient,
)
from forkbench.runner import BenchmarkRunner


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Run a Decision Model under SPOF-Bench Decision Model Edition (Full-Context Closed-Set Policy)."
    )
    ap.add_argument("--provider", choices=["jev", "openrouter", "mock"], default="jev")
    ap.add_argument("--model", default="jev-latest")
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="Allow plaintext http:// base URLs for non-local hosts (unsafe; credentials sent unencrypted).",
    )
    ap.add_argument(
        "--mode",
        choices=["action_head", "belief_optimizer"],
        default="action_head",
        help="Official Decision Model Edition uses `action_head` (default).",
    )
    ap.add_argument(
        "--interactive",
        action="store_true",
        help="Optional ablation: use budgeted iterative probing instead of default Full-Context Decision Model Edition.",
    )
    ap.add_argument(
        "--full-context-ablation",
        action="store_true",
        help="Explicitly enable Full-Context mode (already enabled by default unless --interactive is set).",
    )
    ap.add_argument(
        "--memory",
        choices=["raw_probe_log", "zero_memory"],
        default="raw_probe_log",
    )
    ap.add_argument("--pack", default="artifacts/forkbench_core_v0.7.json")
    ap.add_argument("--groups", default="base")
    ap.add_argument("--item-ids", default=None, help="Optional comma-separated subset of item_ids.")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-tool-rounds", type=int, default=12)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--save-transcripts", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    use_full_context = True if args.full_context_ablation else (not args.interactive)

    pack_path = Path(args.pack)
    pack = BenchmarkPack.load(pack_path, verify=True)

    if args.groups and args.groups.lower() != "all":
        keep_g = {g.strip() for g in args.groups.split(",") if g.strip()}
        pack.items = [it for it in pack.items if it.group in keep_g]
    if args.item_ids:
        keep_ids = {x.strip() for x in args.item_ids.split(",") if x.strip()}
        pack.items = [it for it in pack.items if it.item_id in keep_ids]
    if args.max_items is not None:
        pack.items = pack.items[: args.max_items]

    if args.provider == "mock":
        client = MockDecisionClient(model_name=args.model)
    elif args.provider == "openrouter":
        client = OpenRouterDecisionsClient(
            model_name=args.model,
            api_key_file=args.api_key_file,
            base_url=args.base_url or "https://openrouter.ai/api/alpha/decisions",
            allow_insecure_http=args.allow_insecure_http,
        )
    else:
        client = TypeSafeJevClient(
            model_name=args.model,
            api_key_file=args.api_key_file,
            base_url=args.base_url or "https://api.typesafe.ai/v1/systemone",
            allow_insecure_http=args.allow_insecure_http,
        )

    backend = DecisionModelBackend(
        client=client,
        mode=args.mode,
        memory_mode=args.memory,
    )
    runner = BenchmarkRunner(
        backend,
        max_tool_rounds_per_period=args.max_tool_rounds,
        save_transcripts=args.save_transcripts,
        full_context_ablation=use_full_context,
    )
    report = runner.run_pack(
        pack,
        max_workers=args.workers,
        checkpoint_path=args.checkpoint,
        verbose=args.verbose,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    prof = report["profile"]
    in_tok = int(prof.get("axis6_prompt_tokens", 0))
    est_cost_usd = in_tok * 0.042 / 1e6
    edition_tag = "Decision Model Edition (Full-Ctx)" if (args.mode == "action_head" and use_full_context) else f"{args.mode} ({'full_ctx' if use_full_context else 'interactive'})"
    print(json.dumps(prof, indent=2, ensure_ascii=False))
    print(
        f"\n[{edition_tag}] Saved {len(report['items'])} items to {out_p} | "
        f"input_tokens={in_tok:,} | est_jev_cost=${est_cost_usd:.4f}"
    )


if __name__ == "__main__":
    main()
