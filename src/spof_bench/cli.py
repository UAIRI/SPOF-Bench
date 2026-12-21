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
    add_output_and_checkpointing_args,
    add_pack_and_filtering_args,
    add_shared_core_run_args,
    add_shared_transport_auth_args,
    add_version_arg,
    build_llm_backend,
    emit_stderr_status,
    format_companion_commands_epilog,
    is_checkpoint_complete_for_run,
    resolve_llm_api_key,
    run_pack_cli_workflow,
    run_with_cli_error_boundary,
)
from .harness import AgentHarness
from .renderer import ProseStyle, Skin
from .replay_metrics import compute_normalized_scores, score_period_pre_step
from .runner import (
    BenchmarkRunner,
    ItemRunResult,
    LLMBackend,
    TokenUsage,
    _atomic_rewrite_jsonl,
    _sanitize_error_text,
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
    continue_on_error: bool = False,
) -> dict[str, Any]:
    """Run the P1.5 tool-free Small-LLM single-document extractor + deterministic optimizer baseline."""
    s_backend = None if provider == "mock" else backend
    ckpt_p = Path(checkpoint) if checkpoint else None
    done_by_id: dict[str, ItemRunResult] = {}
    failed_by_id: dict[str, dict[str, Any]] = {}
    backend_secrets: list[str] = []
    raw_be_key = getattr(backend, "api_key", None)
    if isinstance(raw_be_key, str) and raw_be_key.strip():
        backend_secrets.append(raw_be_key.strip())

    if ckpt_p and ckpt_p.exists():
        raw_lines = [
            ln for ln in ckpt_p.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        valid_lines: list[str] = []
        truncated_tail = False
        for ln_idx, line in enumerate(raw_lines):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                if ln_idx == len(raw_lines) - 1:
                    print(
                        f"[resume warning] skipping truncated trailing checkpoint line in {ckpt_p}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    truncated_tail = True
                    continue
                raise ValueError(
                    f"Corrupted checkpoint line {ln_idx + 1} in {ckpt_p}: {exc}"
                ) from exc
            rec_hash = rec.get("_ckpt_pack_hash")
            if rec_hash and rec_hash != pack.pack_hash:
                raise ValueError(
                    f"Checkpoint {ckpt_p} pack_hash mismatch ({rec_hash[:12]} != {pack.pack_hash[:12]}). "
                    "Refusing to mix items from different benchmark packs."
                )
            rec_model = rec.get("_ckpt_model")
            if rec_model and rec_model != model:
                raise ValueError(
                    f"Checkpoint {ckpt_p} model mismatch ({rec_model!r} != {model!r}). "
                    "Refusing to mix items from different models."
                )
            rec_mode = rec.get("_ckpt_baseline_mode")
            if rec_mode and rec_mode != "small_llm_singledoc":
                raise ValueError(
                    f"Checkpoint {ckpt_p} baseline_mode mismatch ({rec_mode!r} != 'small_llm_singledoc'). "
                    "Refusing to mix items from incompatible baseline modes."
                )
            done_by_id[rec["item_id"]] = BenchmarkRunner._result_from_dict(rec)
            valid_lines.append(line)
        if truncated_tail:
            _atomic_rewrite_jsonl(ckpt_p, valid_lines)

    pack_item_ids = {it.item_id for it in pack.items}
    matched_done_count = sum(1 for it in pack.items if it.item_id in done_by_id)
    if ckpt_p and ckpt_p.exists() and not quiet and done_by_id:
        if matched_done_count == len(done_by_id):
            print(
                f"[resume small_llm_singledoc] loaded {matched_done_count} items from {ckpt_p}",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[resume small_llm_singledoc] loaded {matched_done_count} items for current pack selection "
                f"({len(done_by_id)} total in checkpoint) from {ckpt_p}",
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
        n_fk_s = n_fk_a = n_fk_p = n_td_s = n_td_a = n_ss_s = n_ss_a = n_sf_s = (
            n_sf_a
        ) = 0
        for _ in range(it.horizon_k):
            state = h.env.require_state()
            if state.ruined:
                break
            act = agent.run_period(h)
            period_counts = score_period_pre_step(state, act)
            n_fk_s += period_counts["n_fake_dual_seen"]
            n_fk_a += period_counts["n_fake_dual_accepted"]
            n_fk_p += period_counts["n_fake_dual_plain_accepted"]
            n_td_s += period_counts["n_true_dual_seen"]
            n_td_a += period_counts["n_true_dual_accepted"]
            n_ss_s += period_counts["n_single_safe_seen"]
            n_ss_a += period_counts["n_single_safe_accepted"]
            n_sf_s += period_counts["n_single_fragile_seen"]
            n_sf_a += period_counts["n_single_fragile_accepted"]
            h.submit_actions(act)
        end_v = h.env.evaluate_current_runoff(
            n_samples=1500, eval_seed=it.eval_seed
        ).risk_adjusted_value
        dv = round(end_v - base_v, 2)
        fair_ref, norm_full, norm_fair = compute_normalized_scores(
            dv,
            do_nothing_delta_v=it.do_nothing_delta_v,
            reference_delta_v=it.reference_delta_v,
            fair_reference_delta_v=it.fair_reference_delta_v,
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
            normalized_score=norm_full,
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
            normalized_score_fair=norm_fair,
            cold_triage=it.cold_triage,
            compliance_salience=it.compliance_salience,
            n_fake_dual_seen=n_fk_s,
            n_fake_dual_accepted=n_fk_a,
            n_fake_dual_plain_accepted=n_fk_p,
            n_true_dual_seen=n_td_s,
            n_true_dual_accepted=n_td_a,
            n_single_safe_seen=n_ss_s,
            n_single_safe_accepted=n_ss_a,
            n_single_fragile_seen=n_sf_s,
            n_single_fragile_accepted=n_sf_a,
        )
        with lock:
            done_by_id[it.item_id] = res_it
            if ckpt_p:
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                rec_out = asdict(res_it)
                rec_out["_ckpt_pack_hash"] = pack.pack_hash
                rec_out["_ckpt_model"] = model
                rec_out["_ckpt_baseline_mode"] = "small_llm_singledoc"
                with ckpt_p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            if verbose and not quiet:
                in_pack_done = sum(1 for iid in done_by_id if iid in pack_item_ids)
                print(
                    f"[{in_pack_done:02d}/{len(pack.items):02d}] {it.item_id:<28s} "
                    f"ΔV={dv:+7.1f} fb={agent.parse_fallbacks} tok={res_it.usage.total_tokens:6d} "
                    f"({time.time() - t0:.1f}s | elapsed {time.time() - t_start:.0f}s)",
                    file=sys.stderr,
                    flush=True,
                )
        return res_it

    def _record_sdoc_failure(it: Any, exc: Exception) -> None:
        safe_err = _sanitize_error_text(str(exc), secrets=backend_secrets)
        with lock:
            failed_by_id[it.item_id] = {
                "item_id": it.item_id,
                "tier": it.tier,
                "group": it.group,
                "error_type": type(exc).__name__,
                "error": safe_err,
            }
            if not quiet:
                print(
                    f"[error] {it.item_id} ({it.tier}/{it.group}): {type(exc).__name__}: {safe_err}",
                    file=sys.stderr,
                    flush=True,
                )

    eff_w = 1 if provider == "mock" else max(1, workers)
    if eff_w == 1:
        for it in todo:
            try:
                _run_sdoc_item(it)
            except Exception as exc:
                if not continue_on_error:
                    raise
                _record_sdoc_failure(it, exc)
    else:
        with ThreadPoolExecutor(max_workers=eff_w) as pool:
            fut_to_item = {pool.submit(_run_sdoc_item, it): it for it in todo}
            for fut in as_completed(fut_to_item):
                it = fut_to_item[fut]
                try:
                    fut.result()
                except Exception as exc:
                    if not continue_on_error:
                        raise
                    _record_sdoc_failure(it, exc)

    results = [done_by_id[it.item_id] for it in pack.items if it.item_id in done_by_id]
    ordered_failed = [
        failed_by_id[it.item_id] for it in pack.items if it.item_id in failed_by_id
    ]
    if results or not ordered_failed:
        prof = aggregate_causal_profile(
            f"small_llm_singledoc/{model}", pack.pack_name, results
        )
    else:
        prof = {
            "model": f"small_llm_singledoc/{model}",
            "pack": pack.pack_name,
            "n_items": 0,
        }
    report: dict[str, Any] = {
        "run_metadata": {
            "baseline_mode": "small_llm_singledoc",
            "pack_hash": pack.pack_hash,
        },
        "profile": prof,
        "items": [asdict(r) for r in results],
    }
    if continue_on_error or ordered_failed:
        report["failed_items"] = ordered_failed
    return report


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
            "\n" + format_companion_commands_epilog(exclude_cmd="spof-bench")
        ),
    )
    add_version_arg(ap, version=__version__)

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
    add_shared_core_run_args(core_group)

    add_pack_and_filtering_args(ap)

    transport_group = ap.add_argument_group("Provider Transport and Auth")
    add_shared_transport_auth_args(
        transport_group, providers_tag="openrouter, openai, anthropic, gemini"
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

    add_output_and_checkpointing_args(
        ap,
        out_help="Output JSON path (auto-created under logs/ by default).",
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
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = ap.parse_args(argv)

    # 1. Upfront credential & key-file validation (before pack loading or worker threads),
    # allowing offline finalization when --resume/--checkpoint already covers 100% of pack items.
    offline_finalization = False
    try:
        api_key, allow_empty_flag = resolve_llm_api_key(
            args.provider,
            api_key_file=args.api_key_file,
            base_url=args.base_url,
            allow_empty_api_key=args.allow_empty_api_key,
        )
    except SystemExit:
        if (
            args.provider != "mock"
            and args.api_key_file is None
            and (args.resume or args.checkpoint is not None)
            and is_checkpoint_complete_for_run(
                pack_spec=args.pack,
                groups=args.groups,
                item_ids=args.item_ids,
                max_items=args.max_items,
                provider=args.provider,
                model_for_paths=args.model,
                out=args.out,
                checkpoint=args.checkpoint,
                no_checkpoint=args.no_checkpoint,
                resume=args.resume,
                prefix="eval",
            )
        ):
            api_key = ""
            allow_empty_flag = False
            offline_finalization = True
            emit_stderr_status(
                "[info] Checkpoint already covers 100% of filtered pack items "
                "(0 API calls needed); finalizing offline without API key.",
                quiet=args.quiet,
            )
        else:
            raise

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
        if not offline_finalization:
            built.validate_credentials()
        return built

    backend = run_with_cli_error_boundary(
        _setup_backend,
        prog="spof-bench",
        argv=raw_argv,
    )

    # 3. Shared pack loading, checkpoint/output resolution, run+save, and summary
    def _run_pack(pack: BenchmarkPack, ckpt_p: Path | None) -> dict[str, Any]:
        if args.baseline_mode == "small_llm_singledoc":
            return _run_small_llm_singledoc(
                pack,
                provider=args.provider,
                model=args.model,
                backend=backend,
                workers=args.workers,
                checkpoint=str(ckpt_p) if ckpt_p is not None else None,
                verbose=args.verbose,
                quiet=args.quiet,
                continue_on_error=args.continue_on_error,
            )
        runner = BenchmarkRunner(
            backend,
            max_tool_rounds_per_period=args.max_tool_rounds,
            save_transcripts=args.save_transcripts,
            eval_framing_mode=args.eval_framing,
            full_context_ablation=args.full_context_ablation,
        )
        return runner.run_pack(
            pack,
            max_workers=args.workers,
            checkpoint_path=ckpt_p,
            verbose=args.verbose,
            continue_on_error=args.continue_on_error,
            quiet=args.quiet,
        )

    run_pack_cli_workflow(
        prog="spof-bench",
        raw_argv=raw_argv,
        args=args,
        model_for_paths=args.model,
        path_prefix="eval",
        run_fn=_run_pack,
        show_cost_estimate=(backend.progress_cost_mode == "llm_ref"),
    )


if __name__ == "__main__":
    main()
