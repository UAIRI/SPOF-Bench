# Verified Evaluation Results (v0.7.0)

This directory stores machine-readable leaderboard summaries and compact CI-replayable action submissions derived from full 64-game Core Base-64 evaluation logs that passed deterministic offline replay verification (`max |ΔV_live - ΔV_replay| == 0.0000`).

- `leaderboard_v0.7.json` — Complete 23-model matched-budget (`B = 4/5`) summary metrics (`11` tool-calling LLMs + `12` Interactive Mode A System-1 decision models across `All / 1-Hop / 2-Hop / Cold Takeover`), plus the 12-model Full-Context Mode A upper-bound ablation (`v07_fullctx_models`), non-LLM reference policies, dataset validation checks (including `qc_l2` numeric leakage audits), and all 253 matched-budget paired Choice A tests.
- `submissions/*.submission.json` — Compact deterministic action-bundle submissions (~320–420 KB per model, exported via `spof-bench-verify --export-submission`) for all 23 primary matched-budget leaderboard entries. GitHub Actions CI replays every file in `submissions/` against `artifacts/forkbench_core_v0.7.json` on every push and pull request to verify `0.0000` parity.
- `submissions_fullctx/*.submission.json` — Archived deterministic action-bundle submissions (`0.0000` parity) for all 12 Full-Context Mode A Decision Model ablations used to compute per-model Information Rent (`ΔV_FullCtx − ΔV_Interactive`).

Multi-megabyte raw model transcripts with full chain-of-thought text (~271.0 MB raw JSON, ~53.6 MB lossless `.json.gz`) are omitted from git history to keep clones lightweight and are hosted as privacy-sanitized, replay-verified assets on the **[`v0.7.0` GitHub Release](https://github.com/UAIRI/SPOF-Bench/releases/tag/v0.7.0)** (`SHA256SUMS.txt` and `transcripts_manifest.json` included). Curated round-by-round replay traces powering [spof-bench.uairi.org/replays.html](https://spof-bench.uairi.org/replays.html) are stored in `site/data/replays_data.json`.

## Full Raw CoT Transcripts (`v0.7.0` GitHub Release Assets)

Every archive below has been privacy-scrubbed (zero API keys, zero local paths, zero hostnames/usernames) and independently verified at `max |ΔV_live - ΔV_replay| == 0.0000` directly from `.json.gz`:

```bash
# Example: download and deterministically verify Gemini 4 Neon full-CoT transcripts
curl -LO https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/gemini-4-neon.core_base64.full_cot.json.gz
spof-bench-verify --pack core --eval gemini-4-neon.core_base64.full_cot.json.gz

# Inspect summary tables across saved submissions, raw .json.gz archives, or Inspect .eval logs
spof-bench-report summary results/submissions/gemini-4-neon.submission.json results/submissions/claude-opus-5.5.submission.json

# Run paired statistical comparisons (automatic Holm-Bonferroni correction for 2+ baselines)
spof-bench-report diff results/submissions/gemini-4-neon.submission.json results/submissions/claude-opus-5.5.submission.json results/submissions/qwen4-max.submission.json
```

| Model | Protocol | Release Asset (`.json.gz`) | Size (gz / raw) |
|---|---|---|---|
| Gemini 4 Neon (Med) | Tool-Calling LLM | [`gemini-4-neon.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/gemini-4-neon.core_base64.full_cot.json.gz) | 14.03 MB / 30.5 MB |
| Claude Opus 5.5 (Med) | Tool-Calling LLM | [`claude-opus-5.5.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/claude-opus-5.5.core_base64.full_cot.json.gz) | 1.38 MB / 14.1 MB |
| Qwen4-Max | Tool-Calling LLM | [`qwen4-max.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/qwen4-max.core_base64.full_cot.json.gz) | 5.70 MB / 24.2 MB |
| Clef 2 | Decision Model | [`clef-2.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/clef-2.core_base64.full_cot.json.gz) | 2.62 MB / 19.7 MB |
| DeepSeek-V4.1-Flash-1017 (isoquant) | Tool-Calling LLM | [`deepseek-v4.1-flash-isoquant.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/deepseek-v4.1-flash-isoquant.core_base64.full_cot.json.gz) | 10.50 MB / 41.8 MB |
| GPT-6.3-Astra (Med) | Tool-Calling LLM | [`gpt-6.3-astra.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/gpt-6.3-astra.core_base64.full_cot.json.gz) | 1.28 MB / 14.5 MB |
| GLM-5.4 (high) | Tool-Calling LLM | [`glm-5.4.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/glm-5.4.core_base64.full_cot.json.gz) | 4.56 MB / 21.3 MB |
| Qwen4-35B-A3B | Tool-Calling LLM | [`qwen4-35b-a3b.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/qwen4-35b-a3b.core_base64.full_cot.json.gz) | 4.16 MB / 19.8 MB |
| Clef Flash | Decision Model | [`clef-flash.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/clef-flash.core_base64.full_cot.json.gz) | 2.49 MB / 19.2 MB |
| Qwen-Max (non-R) | Tool-Calling LLM | [`qwen-max.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/qwen-max.core_base64.full_cot.json.gz) | 1.34 MB / 13.5 MB |
| Jev-1.14.0 | Decision Model | [`jev-1.14.0.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/jev-1.14.0.core_base64.full_cot.json.gz) | 1.85 MB / 17.6 MB |
| Jev-1.13.0 | Decision Model | [`jev-1.13.0.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/jev-1.13.0.core_base64.full_cot.json.gz) | 1.76 MB / 17.3 MB |
| Microsoft-Decision-1.1 | Decision Model | [`ms-decision-1.1.core_base64.full_cot.json.gz`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/ms-decision-1.1.core_base64.full_cot.json.gz) | 1.87 MB / 17.5 MB |

Integrity files: [`SHA256SUMS.txt`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/SHA256SUMS.txt) · [`transcripts_manifest.json`](https://github.com/UAIRI/SPOF-Bench/releases/download/v0.7.0/transcripts_manifest.json)

> **Note:** Recent matched-budget additions (`Perplexity Decider V1.2`, `Drex Max V2`, `Liquid d1.3-ultra`, `Drex Max Finance`, `Gemini Decision 2`, `Gemini Decision 1`, `GPT-6 Luna Decisions`, `Meta Muse Ember 1.1`, `DeepSeek-V4.1-Flash-1214`, and `Nemotron 3 Ultra (550B-A55B)`) are CI replay-verified (`max |ΔV_live - ΔV_replay| == 0.0000`) via their full action bundles in `results/submissions/*.submission.json`.
