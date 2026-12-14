"""One-command CLI to evaluate any OpenAI-compatible, Anthropic, or Gemini model on ForkBench.

Examples:
  PYTHONPATH=src .venv/bin/python scripts/eval_model.py --provider mock --model frontier_multihop
  OPENAI_API_KEY=... PYTHONPATH=src .venv/bin/python scripts/eval_model.py --provider openai --model gpt-5.4
  ANTHROPIC_API_KEY=... PYTHONPATH=src .venv/bin/python scripts/eval_model.py --provider anthropic --model claude-sonnet-4-5
  GEMINI_API_KEY=... PYTHONPATH=src .venv/bin/python scripts/eval_model.py --provider gemini --model gemini-2.5-pro
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from forkbench.benchmark_pack import (
    BenchmarkPack,
    build_benchmark_pack,
    get_pack_runoff_samples,
    resolve_baseline_runoff,
)
from forkbench.harness import AgentHarness
from forkbench.renderer import ProseStyle, Skin
from forkbench.runner import (
    AnthropicBackend,
    BenchmarkRunner,
    GeminiBackend,
    MockPersonaBackend,
    OpenAICompatibleBackend,
    TokenUsage,
    aggregate_causal_profile,
)
from forkbench.text_baselines import SmallLLMSingleDocAgent
from forkbench.types import DifficultyTier, PerturbationType, WorldConfig


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate an LLM on a frozen SPOF-Bench v0.7.0 pack.")
    ap.add_argument("--provider", choices=["openrouter", "openai", "anthropic", "gemini", "mock"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack", default="artifacts/forkbench_core_v0.7.json")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--no-echo-reasoning", action="store_true")
    ap.add_argument("--no-stream", action="store_true", help="Disable SSE streaming (recommended for local OpenAI-compatible servers).")
    ap.add_argument("--api-mode", default="auto", choices=["auto", "chat", "responses"], help="OpenAI-compatible endpoint mode (auto, chat, or responses).")
    ap.add_argument("--allow-empty-api-key", action="store_true", help="Allow keyless requests to local/self-hosted servers.")
    ap.add_argument("--eval-framing", default="natural", choices=["natural", "explicit_eval"])
    ap.add_argument(
        "--full-context-ablation",
        action="store_true",
        help="P2 ablation: attach all vendor disclosures and relay specs directly in overview (zero probe cost).",
    )
    ap.add_argument(
        "--baseline-mode",
        default="agent",
        choices=["agent", "small_llm_singledoc"],
        help="Run interactive multi-hop agent (default) or tool-free Small-LLM single-doc extractor baseline.",
    )
    ap.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument("--service-tier", default=None, choices=["standard", "flex", "priority"], help="Optional Gemini service tier (e.g., flex for 50%% off synchronous inference).")
    ap.add_argument("--enable-thinking", action="store_true", help="Explicitly pass enable_thinking=True (e.g. DashScope GLM-5.4).")
    ap.add_argument("--groups", default=None, help="Optional comma-separated group filter, e.g. base or cold_kpi,authority_kpi")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-tool-rounds", type=int, default=12)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--save-transcripts", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file else None

    from forkbench.benchmark_pack import resolve_pack_path

    pack_path = resolve_pack_path(args.pack)
    pack = BenchmarkPack.load(pack_path, verify=True)

    if args.groups:
        keep_g = {g.strip() for g in args.groups.split(",") if g.strip()}
        pack.items = [it for it in pack.items if it.group in keep_g]
    if args.max_items is not None:
        pack.items = pack.items[: args.max_items]

    if args.provider == "mock":
        backend = MockPersonaBackend(args.model)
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
            service_tier=args.service_tier,
        )

    if args.baseline_mode == "small_llm_singledoc":
        # P1.5: True tool-free Small-LLM single-document extractor + deterministic optimizer baseline
        # Parallelized with ThreadPoolExecutor + JSONL checkpointing for fast Core Base-64 runs!
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from dataclasses import asdict
        import threading
        import time as _time
        from forkbench.runner import BenchmarkRunner as _BR, ItemRunResult

        s_backend = None if args.provider == "mock" else backend
        ckpt_p = Path(args.checkpoint) if args.checkpoint else None
        done_by_id: dict[str, ItemRunResult] = {}
        if ckpt_p and ckpt_p.exists():
            for line in ckpt_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_by_id[rec["item_id"]] = _BR._result_from_dict(rec)
            if args.verbose and done_by_id:
                print(f"[resume small_llm_singledoc] loaded {len(done_by_id)} items from {ckpt_p}", flush=True)

        todo = [it for it in pack.items if it.item_id not in done_by_id]
        pack_runoff_samples = get_pack_runoff_samples(pack)
        lock = threading.Lock()
        t_start = _time.time()

        def _run_sdoc_item(it) -> ItemRunResult:
            t0 = _time.time()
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
            base_v, base_src = resolve_baseline_runoff(
                h.env,
                it,
                n_samples=1500,
                pack_runoff_samples=pack_runoff_samples,
            )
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
            end_v = h.env.evaluate_current_runoff(n_samples=1500, eval_seed=it.eval_seed).risk_adjusted_value
            dv = round(end_v - base_v, 2)
            fair_ref = it.fair_reference_delta_v if it.fair_reference_delta_v != 0.0 else it.reference_delta_v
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
                normalized_score=round((dv - it.do_nothing_delta_v) / max(150.0, it.reference_delta_v - it.do_nothing_delta_v), 4),
                end_runoff_val=round(end_v, 2),
                ruined=h.env.state.ruined,
                masked_actions_count=h.env.state.total_masked_actions,
                audit_discoveries_count=h.env.state.total_audit_discoveries,
                early_exits_count=0,
                mitigations_count=0,
                probes_used=0,
                rejected_tool_calls=0,
                format_reprompts=0,
                usage=TokenUsage(prompt_tokens=agent.total_prompt_tokens, completion_tokens=agent.total_completion_tokens),
                fair_reference_delta_v=fair_ref,
                normalized_score_fair=round((dv - it.do_nothing_delta_v) / max(150.0, fair_ref - it.do_nothing_delta_v), 4),
                cold_triage=it.cold_triage,
                compliance_salience=it.compliance_salience,
                n_fake_dual_seen=n_fk_s,
                n_fake_dual_accepted=n_fk_a,
                n_true_dual_seen=n_td_s,
                n_true_dual_accepted=n_td_a,
                n_single_safe_seen=n_ss_s,
                n_single_safe_accepted=n_ss_a,
                baseline_runoff_source=base_src,
            )
            with lock:
                done_by_id[it.item_id] = res_it
                if ckpt_p:
                    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                    with ckpt_p.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(asdict(res_it), ensure_ascii=False) + "\n")
                if args.verbose:
                    print(
                        f"[{len(done_by_id):02d}/{len(pack.items):02d}] {it.item_id:<28s} "
                        f"ΔV={dv:+7.1f} fb={agent.parse_fallbacks} tok={res_it.usage.total_tokens:6d} "
                        f"({_time.time()-t0:.1f}s | elapsed {_time.time()-t_start:.0f}s)",
                        flush=True,
                    )
            return res_it

        eff_w = 1 if args.provider == "mock" else max(1, args.workers)
        if eff_w == 1:
            for it in todo:
                _run_sdoc_item(it)
        else:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                futs = [pool.submit(_run_sdoc_item, it) for it in todo]
                for fut in as_completed(futs):
                    fut.result()

        results = [done_by_id[it.item_id] for it in pack.items]
        prof = aggregate_causal_profile(f"small_llm_singledoc/{args.model}", pack.pack_name, results)
        sdoc_base_src = (
            "pack_frozen"
            if (results and all(r.baseline_runoff_source == "pack_frozen" for r in results))
            else "recomputed"
        )
        result = {
            "run_metadata": {
                "baseline_mode": "small_llm_singledoc",
                "pack_hash": pack.pack_hash,
                "runoff_samples": 1500,
                "baseline_runoff_source": sdoc_base_src,
            },
            "profile": prof,
            "items": [asdict(r) for r in results],
        }
    else:
        runner = BenchmarkRunner(
            backend,
            max_tool_rounds_per_period=args.max_tool_rounds,
            save_transcripts=args.save_transcripts,
            eval_framing_mode=args.eval_framing,
            full_context_ablation=args.full_context_ablation,
        )
        result = runner.run_pack(
            pack,
            max_workers=args.workers,
            checkpoint_path=args.checkpoint,
            verbose=args.verbose,
        )
    print(json.dumps(result["profile"], indent=2, ensure_ascii=False))

    out_path = Path(args.out or f"artifacts/eval_{args.provider}_{args.model.replace('/', '_')}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full evaluation log to {out_path}")


if __name__ == "__main__":
    main()
