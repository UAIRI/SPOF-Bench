# SPOF-Bench

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [Français](README.fr.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221039.svg)](https://doi.org/10.5281/zenodo.25221039)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/spof_bench/decision_model.py)

**SPOF-Bench** is an eight-round **simulated-operations AI benchmark** maintained by [UAIRI](https://uairi.org/) for evaluating how **tool-calling LLM agents** and **System-1 decision models** detect and manage hidden single points of failure (SPOFs).

Two third-party vendors presented as mutual backups may depend on the same upstream provider, causing one outage to take down both paths at once. Unlike post-incident debugging benchmarks, SPOF-Bench requires models to verify vendor dependencies under a fixed inspection budget before signing, re-assess active contracts as upstream health degrades or relays silently migrate, and trade off adding backup, exiting early, and holding active exposure.

- **Interactive Leaderboard, Per-Model Reports, 3D Topology Lab, 60s Playable Round & Case Replays:** [spof-bench.uairi.org](https://spof-bench.uairi.org/) ([Model Reports Directory](https://spof-bench.uairi.org/models/))
- **Preprint & Immutable Archival Artifact (Zenodo Concept DOI):** [10.5281/zenodo.25221039](https://doi.org/10.5281/zenodo.25221039)
- **Evaluation Protocol & Metrics:** [docs/protocol.md](docs/protocol.md)
- **Leaderboard Submission Guide:** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 Leaderboard (21 Verified Models)

Primary split: **64 paired frozen games** (`32` 1-Hop D2 + `32` 2-Hop D3, including `4` no-handoff Cold Takeover games; `8` operating rounds each; `30` degree-symmetric synthetic vendors over `10` hidden Markov cores; fixed-seed, policy-free `1,500`-path Monte Carlo runoff valuation). All **21 primary leaderboard models** (`10` tool-calling LLM agents + `11` Interactive Mode A System-1 decision models; `210` total pairs, with `164/164` Net Gain and `168/170` Selectivity raw-significant pairs surviving global BH-FDR `q_210 < 0.05`) operate under the identical **4–5 checks/round probing budget (`B = 4/5`)** and pass deterministic offline replay verification (`max |ΔV_live − ΔV_replay| == 0.0000`). Across `22` realistic ±20%–30% scoring-parameter perturbations (measured on the 18-model baseline), the matched-budget ranking holds `min Spearman ρ = 0.9959` (`min τ = 0.9739`; 8-LLM baseline `ρ = 1.0000`, 10-DM baseline `min ρ = 0.9879`, `#1 Gemini 4 Neon (Med)` and `#2 Claude Opus 5.5 (Med)` remain invariant across all 23 regimes including extreme cash-only, where `min ρ = 0.9835`).

[![SPOF-Bench v0.7.0 Core Base-64 Leaderboard](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **Full interactive leaderboard, split filters (`All / 1-Hop / 2-Hop / Cold`), 3D Topology Lab, 60s playable round, and round-by-round case replays:**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## Decision Model Evaluation Protocol (System-1)

Non-autoregressive **System-1 decision models** (`Perplexity Decider V1.2`, `Clef 2`, `Drex Max Finance`, `Liquid d1.3-ultra`, `Gemini Decision 2`, `Clef Flash`, `Gemini Decision 1`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`, `GPT-6 Luna Decisions`) score typed closed-set schemas in single forward passes (~100–800 ms latency, `$0.37–$4.44` per 64-game Interactive run; `$0.12–$1.58` Full-Context ablation) without chain-of-thought generation.

SPOF-Bench ships a vendor-neutral adapter ([src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)) and installed CLI runner (`spof-bench-dm`, with a compatibility wrapper at [scripts/run_decision_model.py](scripts/run_decision_model.py)) supporting both **OpenRouter Decisions API** (`/api/alpha/decisions`) and **TypeSafe Jev** (`/v1/systemone`) under three modes:

- **Primary Matched-Budget Protocol (`Interactive Mode A`, `--interactive`):** Each round, the model sequentially selects documents to probe within the identical `4` (1-Hop) or `5` (2-Hop) check budget as tool-calling LLMs, then directly answers closed-set portfolio choices (`next_posture`, per-candidate `reject / accept / accept_with_redundancy`, per-active-contract `keep / mitigate / early_exit`) with zero chain of thought and zero external solvers.
- **Full-Context Upper-Bound Ablation (`Mode A · Full-Context`, default flag omitted):** Presents all period disclosures inline (`0` probes) to isolate each model's **Information Rent** (`ΔV_FullCtx − ΔV_Interactive`) and diagnose 2-hop context distraction; archived in `results/submissions_fullctx/` and shown in the website's `Decision Models · Full-Ctx (11)` tab.
- **Diagnostic Calibration Probe (`Mode B · Belief Optimizer`, `--mode belief_optimizer`):** Queries binary risk probabilities (`p_fake`, `p_deg`) interactively or in full-context to separate zero-CoT multi-hop graph perception (AUROC) from rare-event economic calibration (ECE).

> **Matched-Budget Comparability:** All 21 models on the primary leaderboard (`10` tool-calling LLMs + `11` Interactive Mode A decision models) share the identical `B = 4/5` check budget and pass `0.0000` replay verification. Use the website's fourth tab (`Decision Models · Full-Ctx (11)`) to compare Full-Context upper bounds and per-model Information Rents side-by-side.

### Key Empirical Findings

1. **Frontier LLM 2-hop resilience and matched-budget leadership.** Under the identical `B = 4/5` probing budget, frontier reasoning LLMs sweep the top three spots: `Gemini 4 Neon (Med)` leads all 21 models at `+$525.3k ± 61.7k` (`+$106.1k` over `Claude Opus 5.5`, $p_{\mathrm{Holm}} = 0.0230$; `+$139.0k` over `Qwen4-Max`, $p_{\mathrm{Holm}} = 0.0013$; `+$139.6k` over Interactive `Perplexity Decider V1.2`, $p_{\mathrm{Holm}} = 0.0019$; `+$182.0k` over `Meta Muse Ember 1.1`, $p_{\mathrm{Holm}} = 0.0004$; `+$187.0k` over `DeepSeek-V4.1-Flash-1214`, $p_{\mathrm{Holm}} = 0.0002$; `+$218.8k` over `GPT-6.3-Astra`, $p_{\mathrm{Holm}} = 0.0001$), holding near-zero 2-Hop decay (`+$534.0k` → `+$516.7k`) while leading Silent-Switch Re-Probing (`81.6%`). Meanwhile, `Meta Muse Ember 1.1` (#7, `+$343.4k`, `$0.00` OpenRouter free tier) leads all 21 models in Active Loss-Cut Recall (`47.7%`, ahead of `Gemini 4 Neon`'s `46.2%`) and takes #2 on Cold Takeover (`+$125.5k`), while `Perplexity Decider V1.2` leads all 21 models in Backup Selectivity (`+69.8pp`, $p_{\mathrm{boot}} = 0.0002$ vs `Gemini 4 Neon`), `Gemini Decision 2` vaults to #2 (`+65.2pp`, `100.0%` primary-doc share), and `Drex Max Finance` takes #3 (`+61.2pp`, `100.0%` primary-doc share), demonstrating sharp dissociation between pre-signing screening, active loss-cutting, and multi-period wealth.
2. **Fast System-1 models rival mid-tier reasoning LLMs at `~138×` lower cost—while matched probing exposes Information Rents and 2-hop context distraction.** At `$0.37` for 64 games (`~138×` cheaper than `Gemini 4 Neon` and `~78×` cheaper than `Qwen4-Max`), Interactive 27B `Perplexity Decider V1.2` (`+$385.7k ± 67.4k`, `99.8%` primary-doc share) virtually ties `#3 Qwen4-Max` (`-$0.6k`, $p = 0.988$), and Interactive `Clef 2` (`+$355.0k`, `99.2%` primary-doc share) beats over half of all tool-calling LLMs without chain of thought. Comparing Full-Context against Interactive Mode A quantifies positive Information Rents for `Liquid d1.3-ultra` (`+$144.1k`, $p = 3.7 \times 10^{-5}$), `Gemini Decision 2` (`+$113.3k`, $p = 0.0004$, `+$356.1k` FC vs `+$242.8k` Interactive), `Drex Max Finance` (`+$62.7k`, $p = 0.028$), and `Perplexity Decider V1.2` (`+$60.1k`, $p = 0.057$). Strikingly, **5 of 11 decision models score higher on 2-Hop D3 under budgeted probing (`B = 5`) than under 50-doc Full-Context disclosure**—including both Cloudflare Clef models (`Clef 2` `+$42.7k` on D3; `Clef Flash` `+$41.8k` on D3 and `+$11.3k` overall), `Gemini Decision 1` (`+$50.7k`), `Microsoft-Decision-1.1` (`+$53.4k`), and `GPT-6 Luna Decisions` (`+$126.7k` on D3 and `+$102.4k` overall, $p = 1.6 \times 10^{-7}$, though still `-$45.8k` below Do-Nothing, $p = 0.0061$)—revealing both context distraction and over-hedging amplification under inline full disclosure.
3. **`Claude Opus 5.5 (Med)` (#2, `+$419.2k`) vs. `GPT-6.3-Astra (Med)` (#9, `+$306.5k`): efficiency vs. aggressive intake pathology.** Using `1.06M` output tokens (`0.52M` thinking, `1/6.8` of `Gemini 4 Neon`), `Claude Opus 5.5` leads all 21 models on True-Dual Capture (`95.5%`) and Cold Takeover (`+$155.1k`, Game #51 `+$727.0k`), before dropping `-$187.5k` on 2-Hop (`+$325.5k`). `GPT-6.3-Astra` leads all 21 models on Active Loss-Cut Precision (`88.0%`, `132/150`) at the lowest LLM token spend (`10.0M`), yet drops to `+$306.5k` because `79.5%` aggressive posture (`407/512` rounds) injects `+18pp` adverse selection (Cold Takeover `-$256.0k`) while parallel tool-batching cuts Layer-1.5 relay follow-ups to `6.2%`.
4. **Diagnosis-to-action gap, Cold Takeover shifts, and generational resolution.** `DeepSeek-V4.1-Flash-1017 (isoquant)` reaches `+50.1pp` selectivity with only `7.4%` active loss-cutting, trailing `Qwen4-Max` (`+$386.3k`, `42.0%` active loss-cutting), whereas the official `DeepSeek-V4.1-Flash-1214` release (#8, `+$338.4k`, `$7.08` off-peak) lifts active loss-cutting 3.7× to `27.6%` (`65.3%` mitigation precision) and 1-Hop to `+$421.4k` (`+51.9pp` selectivity, `89.2%` primary checks) while dipping on 2-Hop re-probing (`57.1%`), and free-tier `Meta Muse Ember 1.1` (#7, `+$343.4k`) demonstrates strong active defense (`47.7%` loss-cut recall, #1 overall). Across the 4 no-handoff Cold Takeover games under matched probing, five of 21 models finish positive: `Claude Opus 5.5` (`+$155.1k`), `Meta Muse Ember 1.1` (`+$125.5k`), `Gemini 4 Neon` (`+$111.3k`), `Perplexity Decider V1.2` (`+$71.0k`), and `GLM-5.4` (`+$12.4k`), whereas Full-Context Cold Takeover gains collapse once models must probe. Within System-1 families under matched probing, SPOF-Bench cleanly tracks the generational leap from `Gemini Decision 1 → Gemini Decision 2` (`+$306.8 ± 37.1k`, $p = 1.2 \times 10^{-11}$, `55/64` wins; `-$64.1k → +$242.8k` at `$1.52`, `+65.2pp` selectivity), `Clef Flash → Clef 2` (`+$248.4k`, $p = 1.6 \times 10^{-8}$, `50/64` wins), and minor upgrade `Jev-1.13.0 → 1.14.0` (`+$104.1 ± 18.4k`, $p = 4.0 \times 10^{-7}$, `46/64` wins).

---

## Quickstart

### 1. Install (10-Second Quickstart)

Frozen `v0.7.0` benchmark packs (`core`, `mini`, `clean4t0`) are bundled directly inside the PyPI wheel:

```bash
pip install spof-bench
# Optional: include UK AISI Inspect AI integration
pip install "spof-bench[inspect]"

# Zero-cost offline smoke test (runs immediately with bundled mini pack)
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

Or install from source for development:

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

> **Package Namespace Note:** `spof_bench` is the canonical Python API and Inspect AI task namespace (`spof_bench/spofbench_*`); legacy `forkbench` imports, CLI (`forkbench-eval`), and Inspect aliases remain supported for backward compatibility through v0.7.x.

### 2. Run Evaluation

Set the API key environment variable for your chosen provider before running live evaluations:

| Provider | Environment Variable |
| :--- | :--- |
| OpenAI / OpenAI-compatible | `OPENAI_API_KEY` |
| OpenRouter (LLMs & Decisions API) | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev (Decision Models) | `TYPESAFE_API_KEY` |

#### Option A — UK AISI Inspect AI (Tool-Calling LLMs, Recommended)

Saves `.eval` logs with replayable transcripts under `logs/` by default:

```bash
# Fast 12-game smoke test
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# Full 64-game primary leaderboard run
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
# Wheel compatibility alias: inspect eval forkbench/spofbench_core_v07 --model openai/your-model

# Hardened 168-item Core Stress v0.7.2 companion pack
inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
```

#### Option B — Native CLI (Tool-Calling LLMs with Resumable Checkpoints)

Supports OpenAI-compatible APIs (OpenAI, OpenRouter, DeepSeek, DashScope, local vLLM / Ollama / SGLang, etc.), Anthropic, and Google Gemini. Transcripts are saved by default and timestamped outputs and `.ckpt.jsonl` checkpoints are auto-created under `logs/` automatically:

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8

# Resume the newest interrupted run under logs/ (reuses its checkpoint and sibling output JSON)
spof-bench --pack core --groups base --provider openai --model your-model --resume

# Reasoning / thinking configuration (provider-dependent):
#   --reasoning-effort {low,medium,high,xhigh}   (OpenAI / OpenRouter / Anthropic / Gemini)
#   --thinking-budget <tokens>                   (Anthropic / Gemini)
#   --enable-thinking                            (OpenAI-compatible proxies, e.g. DashScope / Qwen / GLM)
spof-bench \
  --pack core --groups base \
  --provider anthropic --model claude-sonnet-4-6 \
  --thinking-budget 8192 --workers 8

# Local / self-hosted OpenAI-compatible server (vLLM, Ollama, or SGLang)
spof-bench \
  --pack core --groups base \
  --provider openai --model Qwen/Qwen3-32B \
  --base-url http://localhost:8000/v1 \
  --allow-empty-api-key --no-stream --api-mode chat \
  --workers 4
```

#### Option C — Decision Model Protocol (System-1 Models)

Runs any supported System-1 decision model under the primary **Matched-Budget Interactive Mode A (`--interactive`, `B = 4/5` checks/round, `$0.37–$4.44` for 64 games)**; omit `--interactive` for the Full-Context upper-bound ablation (`$0.12–$1.58`). Transcripts, checkpoints, and outputs are written under `logs/` by default; supports `--resume` to continue the latest `logs/` checkpoint and `--continue-on-error` to record per-item failures without aborting the run:

```bash
# OpenRouter Decisions API (requires OPENROUTER_API_KEY) — Primary Matched-Budget Interactive Mode A
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive \
  --pack core --groups base --workers 8 \
  --continue-on-error

# Resume the newest interrupted Decision Model run under logs/
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive --pack core --groups base --resume

# TypeSafe Jev System One API (requires TYPESAFE_API_KEY) — Primary Matched-Budget Interactive Mode A
spof-bench-dm \
  --provider jev --model jev-latest \
  --interactive \
  --pack core --groups base --workers 8
```

### 3. Verify Deterministic Offline Replay Parity

Before submitting any LLM, Inspect AI, or Decision Model result to the leaderboard, run `spof-bench-verify` with `--strict-submission` (matching PR CI) to confirm exact `0.0000` valuation parity against the frozen pack and export a compact CI-replayable submission (~300 KB). For Inspect AI runs, pass the default `logs/<run>.eval` path together with `--export-submission` so the verifier computes and populates the required `profile` summary from replay. Do **not** commit multi-megabyte raw transcripts or `.ckpt.jsonl` files into git:

```bash
# Native CLI / Decision Model JSON log (written under logs/ by default)
spof-bench-verify \
  --pack core \
  --eval logs/<run>/eval_<run>.json \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json

# Inspect AI .eval log (written to logs/*.eval by default; --export-submission populates profile)
spof-bench-verify \
  --pack core \
  --eval logs/<run>.eval \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json
```

### 4. Inspect Summaries & Paired Statistical Diffs (`spof-bench-report`)

Summarize one or more saved runs (`.json`, `.json.gz`, `.submission.json`, or Inspect AI `.eval`) or run paired statistical comparisons with automatic Holm-Bonferroni correction across multiple baselines:

```bash
# Print a Markdown summary table across saved runs (use --output-format table|json for ASCII/JSON)
spof-bench-report summary \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json

# Compare a candidate against one or more baselines (paired t-test + clustered behavioral bootstrap CI)
spof-bench-report diff \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json \
  results/submissions/qwen4-max.submission.json
```

---

## Frozen v0.7.x Benchmark Packs

| Split | File Path | Games | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 200 total (**64 Base primary**) | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Core Stress v0.7.2** | `artifacts/forkbench_core_stress_v0.7.2.json` | 168 counterfactual stress & KPI items | `9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 42 total (**12 Base smoke**) | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 Control** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

### v0.7 Scope, Known Limitations & v0.8 Roadmap

- **Primary split & stress companion:** The 19-model leaderboard covers the frozen 64-game `Core Base-64` split under IT availability framing (`Skin A`). For optional counterfactual stress, saboteur, and KPI evaluation without the arm confounds present in the legacy `Core-200` non-base arms, use the hardened `Core Stress v0.7.2` companion pack (`--pack core_stress`).
- **Fixed-seed Monte Carlo runoff (single RNG stream in v0.7.x):** In `v0.7.x`, `evaluate_runoff()` draws exogenous upstream transitions and portfolio-dependent contract churn from one shared per-item RNG stream. When two models end with different portfolio sizes, later runoff periods draw from offset RNG positions (increasing paired Monte Carlo variance while remaining unbiased). To preserve exact `0.0000` replay parity across all 19 frozen `v0.7.x` submissions, the single-stream implementation is intentionally kept frozen; decoupled exogenous/portfolio RNG streams (strict multi-period Common Random Numbers) are scheduled for `v0.8`.
- **Planned for v0.8:** Multi-domain physical supply-chain packs (`Skin B`), correlated upstream and backup-path failure topologies beyond the uniform 10-upstream v0.7 graph, decoupled multi-period CRN runoff valuation, and rebuilt D3 pack generation—introduced under a new versioned pack series so all `v0.7.x` results remain permanently reproducible.

---

## Repository Structure

```text
SPOF-Bench/
├── .github/                      # CI workflow, Leaderboard PR template, Held-Out issue template
├── artifacts/                    # Frozen v0.7.0 public packs and automated pack-integrity audit
├── docs/                         # Evaluation protocol & submission guide
├── results/                      # Verified v0.7.0 21-model leaderboard JSON + CI-replayable submissions/
├── scripts/                      # Pack generator, thin CLI compatibility wrappers (eval_model/run_decision_model/verify_replay), submission ingestion, site builder
├── site/                         # Bilingual website (Cloudflare: spof-bench.uairi.org)
├── src/spof_bench/               # Canonical package: simulator, runoff valuation, renderer, harness, Inspect AI, verifier & DM adapters
├── src/forkbench/                # Deprecated v0.7.x compatibility shim re-exporting spof_bench
├── tests/                        # Automated unit, security, replay-parity, and Inspect/DM protocol tests
├── README.md                     # English README (default)
├── README.zh-CN.md               # Simplified Chinese README (简体中文)
├── README.ja.md                  # Japanese README (日本語)
├── README.fr.md                  # French README (Français)
├── CITATION.cff                  # Machine-readable citation metadata
├── CONTRIBUTING.md               # Contribution & leaderboard submission instructions
├── LICENSE                       # MIT License
└── pyproject.toml                # Python package configuration
```

---

## Submitting to the Leaderboard

See [docs/submission_guide.md](docs/submission_guide.md) and [CONTRIBUTING.md](CONTRIBUTING.md):

1. **Public Track (CI Replay-Verified PR):** Run `core` (`--groups base`, 64 games) using `spof-bench`, `spof-bench-dm`, or Inspect AI (which write logs under `logs/` by default), run `spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json` (or `--eval logs/<run>.eval` for Inspect AI) to confirm `0.0000` parity and privacy cleanliness, and open a Pull Request committing that compact submission file (CI replays it automatically).
2. **Held-Out Private Split:** Open an issue using the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) template for contamination-free server-side verification on undisclosed vendor vocabularies and seeds (`50,000–59,999`).

---

## Cited By

External articles, papers, and references citing SPOF-Bench ([spof-bench.uairi.org/cited-by.html](https://spof-bench.uairi.org/cited-by.html) · [docs/citations.md](docs/citations.md)):

- **2026-12-15 · Bitwidth** — [The Qwen4-35B-A3B Fine-Tune Wave](https://bitwidth.ai/articles/the-qwen4-35b-a3b-fine-tune-wave)

---

## Citation

```bibtex
@misc{zhu2026spofbench,
  title        = {SPOF-Bench: Counterfactual State-Forking Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and Decision Models},
  author       = {Zhu, Zidan},
  organization = {Universal Artificial Intelligence Research Institute Inc},
  publisher    = {Zenodo},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25221039},
  url          = {https://doi.org/10.5281/zenodo.25221039},
  note         = {Concept DOI (all versions); v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, deterministic replay suite, and interactive leaderboard at https://spof-bench.uairi.org/}
}
```
