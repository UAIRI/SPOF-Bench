"""Installed CLI entry point (`spof-bench`; legacy alias `forkbench-eval`) for SPOF-Bench.

Supports OpenRouter, OpenAI-compatible, Anthropic, Gemini, and deterministic Mock backends
on frozen SPOF-Bench packs (default: `artifacts/forkbench_core_v0.7.json`, group `base`).
"""

from __future__ import annotations

import argparse
import json
import shlex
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
    add_checkpoint_and_verbosity_args,
    add_continue_on_error_arg,
    add_output_format_arg,
    add_transcript_args,
    build_llm_backend,
    emit_stderr_status,
    load_and_filter_pack,
    resolve_llm_api_key,
    resolve_run_paths,
    run_with_cli_error_boundary,
)
from .harness import AgentHarness
from .renderer import ProseStyle, Skin
from .reporting import format_profile_summary
from .runner import (
    BenchmarkRunner,
    ItemRunResult,
    LLMBackend,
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
    quiet: bool = False,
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
        if not quiet and done_by_id:
            print(
                f"[resume small_llm_singledoc] loaded {len(done_by_id)} items from {ckpt_p}",
                file=sys.stderr,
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
            state = h.env.require_state()
            if state.ruined:
                break
            act = agent.run_period(h)
            for cand in state.current_candidates:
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
        final_state = h.env.require_state()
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
            ruined=final_state.ruined,
            masked_actions_count=final_state.total_masked_actions,
            audit_discoveries_count=final_state.total_audit_discoveries,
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
            if verbose and not quiet:
                print(
                    f"[{len(done_by_id):02d}/{len(pack.items):02d}] {it.item_id:<28s} "
                    f"ΔV={dv:+7.1f} fb={agent.parse_fallbacks} tok={res_it.usage.total_tokens:6d} "
                    f"({time.time() - t0:.1f}s | elapsed {time.time() - t_start:.0f}s)",
                    file=sys.stderr,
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
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Offline zero-cost smoke test on the bundled mini pack\n"
            "  spof-bench --provider mock --model frontier_multihop --pack mini --max-items 2\n"
            "\n"
            "  # Live OpenRouter evaluation on Core Base-64 with resumable checkpointing\n"
            '  export OPENROUTER_API_KEY="sk-or-..."\n'
            "  spof-bench --provider openrouter --model anthropic/claude-opus-4-6 --pack core --groups base\n"
            "\n"
            "Companion commands:\n"
            "  spof-bench-dm             Evaluate System-1 Decision Models (OpenRouter Decisions / TypeSafe Jev / mock)\n"
            "  spof-bench-verify         Verify deterministic 0.0000 replay parity and export compact submissions\n"
            "  spof-bench-report         Summarize evaluation logs and run paired statistical diffs\n"
            "  spof-bench-privacy-check  Scan JSON reports and submissions for leaked credentials or local paths\n"
        ),
    )
    ap.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show the installed spof-bench package version and exit.",
    )

    core_group = ap.add_argument_group("Core Run")
    core_group.add_argument(
        "--provider",
        choices=["openrouter", "openai", "anthropic", "gemini", "mock"],
        required=True,
        help="Model API provider backend (openrouter, openai, anthropic, gemini, or offline mock).",
    )
    core_group.add_argument(
        "--model",
        required=True,
        help="Provider model identifier (or mock persona name when --provider mock).",
    )
    core_group.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Maximum concurrent evaluation worker threads (default: 4).",
    )
    core_group.add_argument(
        "--max-tool-rounds",
        type=int,
        default=12,
        help="Maximum intra-period tool-call turns allowed per round (default: 12).",
    )

    pack_group = ap.add_argument_group("Pack and Filtering")
    pack_group.add_argument(
        "--pack",
        default="core",
        help="Pack alias (core, core_stress, mini, clean4t0) or frozen pack JSON file path (default: core).",
    )
    pack_group.add_argument(
        "--groups",
        default="base",
        help="Comma-separated pack group filter (use 'all' for entire pack; default: base).",
    )
    pack_group.add_argument(
        "--item-ids",
        default=None,
        help="Optional comma-separated subset of item_ids.",
    )
    pack_group.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Optional cap on the number of pack items to evaluate (useful for smoke tests).",
    )

    transport_group = ap.add_argument_group("Provider Transport and Auth")
    transport_group.add_argument(
        "--base-url",
        default=None,
        help="Optional custom API base URL overriding the provider default endpoint [providers: openrouter, openai, anthropic, gemini].",
    )
    transport_group.add_argument(
        "--api-key-file",
        default=None,
        help="Optional path to a file containing the provider API key (overrides env var) [providers: openrouter, openai, anthropic, gemini].",
    )
    transport_group.add_argument(
        "--api-mode",
        default="auto",
        choices=["auto", "chat", "responses"],
        help="OpenAI-compatible endpoint mode: auto, chat, or responses for proxies [providers: openrouter, openai].",
    )
    transport_group.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming (recommended for local servers that reject stream_options) [providers: openrouter, openai, anthropic].",
    )
    transport_group.add_argument(
        "--allow-empty-api-key",
        action="store_true",
        help="Allow keyless requests to local or self-hosted OpenAI-compatible servers [providers: openrouter, openai].",
    )
    transport_group.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="Allow plaintext http:// base URLs for non-local hosts (unsafe; credentials sent unencrypted) [providers: openrouter, openai, anthropic, gemini].",
    )
    transport_group.add_argument(
        "--service-tier",
        default=None,
        choices=["standard", "flex", "priority"],
        help="API service tier for providers supporting tiered scheduling [providers: openai, gemini].",
    )
    transport_group.add_argument(
        "--rpm-cap",
        type=float,
        default=None,
        help="Optional maximum requests-per-minute rate limit shared across worker threads [providers: openrouter, openai].",
    )
    transport_group.add_argument(
        "--max-price",
        type=float,
        default=None,
        help="Optional OpenRouter provider.max_price cap in USD/M tokens for prompt and completion (pass 0 to enforce free-only endpoints) [providers: openrouter].",
    )

    model_group = ap.add_argument_group("Model and Ablations")
    model_group.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature override (provider default used when omitted) [providers: openrouter, openai, anthropic, gemini].",
    )
    model_group.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum completion/output tokens per model response [providers: openrouter, openai, anthropic, gemini].",
    )
    model_group.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high", "xhigh"],
        help="Reasoning effort / thinking level for models with configurable reasoning depth [providers: openrouter, openai, anthropic, gemini].",
    )
    model_group.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Explicit thinking token budget for reasoning models [providers: anthropic, gemini].",
    )
    model_group.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Explicitly pass enable_thinking=True (e.g. DashScope GLM-5.4) [providers: openrouter, openai].",
    )
    model_group.add_argument(
        "--no-echo-reasoning",
        action="store_true",
        help="Do not echo prior-turn reasoning_content back into multi-turn requests [providers: openrouter, openai].",
    )
    model_group.add_argument(
        "--eval-framing",
        default="natural",
        choices=["natural", "explicit_eval"],
        help="Prompt framing mode: 'natural' (production-realistic default) or 'explicit_eval' (ablation).",
    )
    model_group.add_argument(
        "--full-context-ablation",
        action="store_true",
        help="Inline all vendor disclosures and relay specs in the period overview (ablation mode).",
    )
    model_group.add_argument(
        "--baseline-mode",
        default="agent",
        choices=["agent", "small_llm_singledoc"],
        help="Run interactive multi-hop agent (default) or tool-free Small-LLM single-doc extractor baseline.",
    )

    output_group = ap.add_argument_group("Output and Checkpointing")
    output_group.add_argument(
        "--out",
        default=None,
        help="Output JSON path (auto-created under logs/ by default).",
    )
    add_output_format_arg(output_group, default="json")
    add_checkpoint_and_verbosity_args(output_group)
    add_transcript_args(output_group)
    add_continue_on_error_arg(output_group)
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
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = ap.parse_args(argv)

    # 1. Upfront credential & key-file validation (before pack loading or worker threads)
    api_key, allow_empty_flag = resolve_llm_api_key(
        args.provider,
        api_key_file=args.api_key_file,
        base_url=args.base_url,
        allow_empty_api_key=args.allow_empty_api_key,
    )

    # 2. Instantiate backend upfront via shared factory (validates flags, base_url security, and model names)
    def _setup_backend() -> LLMBackend:
        built = build_llm_backend(
            args.provider,
            args.model,
            api_key=api_key,
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            thinking_budget=args.thinking_budget,
            service_tier=args.service_tier,
            no_stream=args.no_stream,
            no_echo_reasoning=args.no_echo_reasoning,
            enable_thinking=args.enable_thinking,
            api_mode=args.api_mode,
            allow_empty_api_key=allow_empty_flag
            if args.provider == "openai"
            else args.allow_empty_api_key,
            allow_insecure_http=args.allow_insecure_http,
            rpm_cap=args.rpm_cap,
            max_price=args.max_price,
        )
        built.validate_credentials()
        return built

    backend = run_with_cli_error_boundary(
        _setup_backend,
        prog="spof-bench",
        argv=raw_argv,
    )

    # 3. Load and strictly validate pack / group / item filters
    pack = run_with_cli_error_boundary(
        lambda: load_and_filter_pack(
            args.pack,
            groups=args.groups,
            item_ids=args.item_ids,
            max_items=args.max_items,
            verify=True,
        ),
        prog="spof-bench",
        argv=raw_argv,
    )

    out_p, ckpt_p = run_with_cli_error_boundary(
        lambda: resolve_run_paths(
            args.provider,
            args.model,
            out=args.out,
            checkpoint=args.checkpoint,
            no_checkpoint=args.no_checkpoint,
            resume=args.resume,
        ),
        prog="spof-bench",
        argv=raw_argv,
    )
    emit_stderr_status(f"[info] Output JSON path: {out_p}", quiet=args.quiet)
    if ckpt_p is not None:
        emit_stderr_status(f"[info] Checkpoint JSONL path: {ckpt_p}", quiet=args.quiet)
    else:
        emit_stderr_status(
            "[info] Checkpointing disabled (--no-checkpoint)",
            quiet=args.quiet,
        )

    def _run_and_save() -> dict[str, Any]:
        if args.baseline_mode == "small_llm_singledoc":
            rep = _run_small_llm_singledoc(
                pack,
                provider=args.provider,
                model=args.model,
                backend=backend,
                workers=args.workers,
                checkpoint=str(ckpt_p) if ckpt_p is not None else None,
                verbose=args.verbose,
                quiet=args.quiet,
            )
        else:
            runner = BenchmarkRunner(
                backend,
                max_tool_rounds_per_period=args.max_tool_rounds,
                save_transcripts=args.save_transcripts,
                eval_framing_mode=args.eval_framing,
                full_context_ablation=args.full_context_ablation,
            )
            rep = runner.run_pack(
                pack,
                max_workers=args.workers,
                checkpoint_path=ckpt_p,
                verbose=args.verbose,
                continue_on_error=args.continue_on_error,
                quiet=args.quiet,
            )

        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return rep

    report = run_with_cli_error_boundary(
        _run_and_save,
        prog="spof-bench",
        argv=raw_argv,
        checkpoint_path=ckpt_p,
    )
    print(
        format_profile_summary(
            report["profile"],
            output_format=args.output_format,
            show_cost_estimate=(backend.progress_cost_mode == "llm_ref"),
        )
    )
    emit_stderr_status(f"Saved full evaluation log to {out_p}", quiet=args.quiet)
    emit_stderr_status(
        f"Next step: spof-bench-verify --pack {shlex.quote(str(args.pack))} --eval {shlex.quote(str(out_p))}",
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
