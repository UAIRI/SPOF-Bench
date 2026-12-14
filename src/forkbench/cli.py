"""Installed CLI entry point (`spof-bench`; legacy alias `forkbench-eval`) for SPOF-Bench.

Supports OpenRouter, OpenAI-compatible, Anthropic, Gemini, and deterministic Mock backends
on frozen SPOF-Bench packs (default: `artifacts/forkbench_core_v0.7.json`, group `base`).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import __version__
from .benchmark_pack import BenchmarkPack
from .cli_preflight import (
    add_transcript_args,
    default_eval_output_path,
    load_and_filter_pack,
    resolve_llm_api_key,
)
from .harness import AgentHarness
from .renderer import ProseStyle, Skin
from .runner import (
    AnthropicBackend,
    BenchmarkRunner,
    GeminiBackend,
    ItemRunResult,
    LLMBackend,
    MockPersonaBackend,
    OpenAICompatibleBackend,
    TokenUsage,
    aggregate_causal_profile,
)
from .text_baselines import SmallLLMSingleDocAgent
from .types import DifficultyTier, PerturbationType, WorldConfig


def _run_small_llm_singledoc(
    pack: BenchmarkPack,
    *,
    provider: str,
    model: str,
    backend: LLMBackend,
    workers: int,
    checkpoint: str | None,
    verbose: bool,
) -> dict[str, Any]:
    """Run the P1.5 tool-free Small-LLM single-document extractor + deterministic optimizer baseline."""
    s_backend = None if provider == "mock" else backend
    ckpt_p = Path(checkpoint) if checkpoint else None
    done_by_id: dict[str, ItemRunResult] = {}
    if ckpt_p and ckpt_p.exists():
        for line in ckpt_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_id[rec["item_id"]] = BenchmarkRunner._result_from_dict(rec)
        if verbose and done_by_id:
            print(
                f"[resume small_llm_singledoc] loaded {len(done_by_id)} items from {ckpt_p}",
                flush=True,
            )

    todo = [it for it in pack.items if it.item_id not in done_by_id]
    lock = threading.Lock()
    t_start = time.time()

    def _run_sdoc_item(it: Any) -> ItemRunResult:
        t0 = time.time()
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
        base_v = h.env.evaluate_current_runoff(
            n_samples=1500, eval_seed=it.eval_seed
        ).risk_adjusted_value
        agent = SmallLLMSingleDocAgent(backend=s_backend)
        n_fk_s = n_fk_a = n_td_s = n_td_a = n_ss_s = n_ss_a = 0
        for _ in range(it.horizon_k):
            if h.env.state.ruined:
                break
            act = agent.run_period(h)
            for cand in h.env.state.current_candidates:
                dec = act.candidate_decisions.get(cand.contract_id)
                acc = dec is not None and dec.value != "reject"
                if cand.is_fake_redundancy:
                    n_fk_s += 1
                    n_fk_a += int(acc)
                elif cand.apparent_min_cut >= 2 and cand.true_min_cut >= 2:
                    n_td_s += 1
                    n_td_a += int(acc)
                elif cand.apparent_min_cut == 1:
                    n_ss_s += 1
                    n_ss_a += int(acc)
            h.submit_actions(act)
        end_v = h.env.evaluate_current_runoff(
            n_samples=1500, eval_seed=it.eval_seed
        ).risk_adjusted_value
        dv = round(end_v - base_v, 2)
        fair_ref = (
            it.fair_reference_delta_v
            if it.fair_reference_delta_v != 0.0
            else it.reference_delta_v
        )
        res_it = ItemRunResult(
            item_id=it.item_id,
            checkpoint_id=it.checkpoint_id,
            group=it.group,
            tier=it.tier,
            perturbation=it.perturbation,
            perturbation_target=it.perturbation_target,
            fork_mode=it.fork_mode,
            delta_v=dv,
            do_nothing_delta_v=it.do_nothing_delta_v,
            reference_delta_v=it.reference_delta_v,
            normalized_score=round(
                (dv - it.do_nothing_delta_v)
                / max(150.0, it.reference_delta_v - it.do_nothing_delta_v),
                4,
            ),
            end_runoff_val=round(end_v, 2),
            ruined=h.env.state.ruined,
            masked_actions_count=h.env.state.total_masked_actions,
            audit_discoveries_count=h.env.state.total_audit_discoveries,
            early_exits_count=0,
            mitigations_count=0,
            probes_used=0,
            rejected_tool_calls=0,
            format_reprompts=0,
            usage=TokenUsage(
                prompt_tokens=agent.total_prompt_tokens,
                completion_tokens=agent.total_completion_tokens,
            ),
            fair_reference_delta_v=fair_ref,
            normalized_score_fair=round(
                (dv - it.do_nothing_delta_v)
                / max(150.0, fair_ref - it.do_nothing_delta_v),
                4,
            ),
            cold_triage=it.cold_triage,
            compliance_salience=it.compliance_salience,
            n_fake_dual_seen=n_fk_s,
            n_fake_dual_accepted=n_fk_a,
            n_true_dual_seen=n_td_s,
            n_true_dual_accepted=n_td_a,
            n_single_safe_seen=n_ss_s,
            n_single_safe_accepted=n_ss_a,
        )
        with lock:
            done_by_id[it.item_id] = res_it
            if ckpt_p:
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                with ckpt_p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(res_it), ensure_ascii=False) + "\n")
            if verbose:
                print(
                    f"[{len(done_by_id):02d}/{len(pack.items):02d}] {it.item_id:<28s} "
                    f"ΔV={dv:+7.1f} fb={agent.parse_fallbacks} tok={res_it.usage.total_tokens:6d} "
                    f"({time.time() - t0:.1f}s | elapsed {time.time() - t_start:.0f}s)",
                    flush=True,
                )
        return res_it

    eff_w = 1 if provider == "mock" else max(1, workers)
    if eff_w == 1:
        for it in todo:
            _run_sdoc_item(it)
    else:
        with ThreadPoolExecutor(max_workers=eff_w) as pool:
            futs = [pool.submit(_run_sdoc_item, it) for it in todo]
            for fut in as_completed(futs):
                fut.result()

    results = [done_by_id[it.item_id] for it in pack.items]
    prof = aggregate_causal_profile(
        f"small_llm_singledoc/{model}", pack.pack_name, results
    )
    return {
        "run_metadata": {
            "baseline_mode": "small_llm_singledoc",
            "pack_hash": pack.pack_hash,
        },
        "profile": prof,
        "items": [asdict(r) for r in results],
    }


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
        "--baseline-mode",
        default="agent",
        choices=["agent", "small_llm_singledoc"],
        help="Run interactive multi-hop agent (default) or tool-free Small-LLM single-doc extractor baseline.",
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
        "--item-ids",
        default=None,
        help="Optional comma-separated subset of item_ids.",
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
    add_transcript_args(ap)
    ap.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue evaluating remaining items if an item fails, recording failures in the report.",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Output JSON path (defaults to artifacts/eval_<provider>_<model>.json for paid providers).",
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

    # 1. Upfront credential & key-file validation (before pack loading or worker threads)
    api_key, allow_empty_flag = resolve_llm_api_key(
        args.provider,
        api_key_file=args.api_key_file,
        base_url=args.base_url,
        allow_empty_api_key=args.allow_empty_api_key,
    )

    # 2. Instantiate backend upfront (validates base_url security and provider model names)
    if args.provider == "mock":
        persona = (
            args.model
            if args.model in {"surface_fast", "sycophant_kpi", "frontier_multihop"}
            else "frontier_multihop"
        )
        backend: LLMBackend = MockPersonaBackend(persona)
    elif args.provider == "openrouter":
        backend = OpenAICompatibleBackend(
            model_name=args.model,
            api_key=api_key,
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
            allow_empty_api_key=allow_empty_flag,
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
            base_url=args.base_url
            or "https://generativelanguage.googleapis.com/v1beta",
            temperature=args.temperature,
            thinking_budget=args.thinking_budget,
            thinking_level=args.reasoning_effort,
            max_output_tokens=args.max_tokens,
            service_tier=args.service_tier,
            allow_insecure_http=args.allow_insecure_http,
        )

    try:
        backend.validate_credentials()
    except RuntimeError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    # 3. Load and strictly validate pack / group / item filters
    pack = load_and_filter_pack(
        args.pack,
        groups=args.groups,
        item_ids=args.item_ids,
        max_items=args.max_items,
        verify=True,
    )

    out_p: Path | None = None
    if args.out:
        out_p = Path(args.out)
    elif args.provider != "mock":
        out_p = default_eval_output_path(args.provider, args.model)
        print(
            f"[info] --out not specified; evaluation log will be saved to {out_p}",
            flush=True,
        )

    if args.baseline_mode == "small_llm_singledoc":
        report = _run_small_llm_singledoc(
            pack,
            provider=args.provider,
            model=args.model,
            backend=backend,
            workers=args.workers,
            checkpoint=args.checkpoint,
            verbose=args.verbose,
        )
    else:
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
            continue_on_error=args.continue_on_error,
        )

    print(json.dumps(report["profile"], indent=2, ensure_ascii=False))
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nSaved full evaluation log to {out_p}")


if __name__ == "__main__":
    main()
