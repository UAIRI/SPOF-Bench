# SPOF-Bench

**English** | [Français](https://github.com/UAIRI/SPOF-Bench/blob/main/README.fr.md) | [简体中文](https://github.com/UAIRI/SPOF-Bench/blob/main/README.zh-CN.md) | [日本語](https://github.com/UAIRI/SPOF-Bench/blob/main/README.ja.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.46406-b31b1b.svg)](https://arxiv.org/abs/2612.46406)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221039.svg)](https://doi.org/10.5281/zenodo.25221039)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](https://github.com/UAIRI/SPOF-Bench/blob/main/LICENSE)<br>
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-UAIRI%2FSPOF--Bench-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/UAIRI/SPOF-Bench)
[![Every Eval Ever](https://img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981?logo=huggingface&logoColor=fff)](https://huggingface.co/datasets/evaleval/EEE_datastore)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](https://github.com/UAIRI/SPOF-Bench/blob/main/src/spof_bench/inspect_adapter.py)

SPOF-Bench is an operational benchmark from [UAIRI](https://uairi.org/) for testing whether tool-calling LLM agents and single-pass decision models can uncover and manage hidden single points of failure.

Two third-party vendors sold as mutual backups can quietly share one upstream provider. When that upstream fails, both paths go down together. Models must inspect vendor dependencies under a fixed check budget before signing, re-check active contracts when upstream paths shift, and decide when to add backup, exit early, or hold exposure.

This repository provides the frozen v0.7 benchmark packs, unified evaluation harnesses for both tool-calling LLMs and System-1 decision models, and a deterministic offline verifier for exact replay parity.

- Interactive leaderboard, model reports, 3D Topology Lab, playable round, and case replays: [spof-bench.uairi.org](https://spof-bench.uairi.org/) ([Model Reports](https://spof-bench.uairi.org/models))
- Hugging Face dataset (frozen packs, 23-model leaderboard & Dataset Viewer): [UAIRI/SPOF-Bench](https://huggingface.co/datasets/UAIRI/SPOF-Bench) ([UAIRI Org](https://huggingface.co/UAIRI))
- Every Eval Ever standardized datastore (`data/spof-bench`, EvalEval Coalition): [evaleval/EEE_datastore](https://huggingface.co/datasets/evaleval/EEE_datastore)
- Preprint (arXiv, `cs.CL` / `cs.AI`): [arXiv:2612.46406](https://arxiv.org/abs/2612.46406) (DOI: [10.48550/arXiv.2612.46406](https://doi.org/10.48550/arXiv.2612.46406))
- Archival artifact bundle (Zenodo Concept DOI): [10.5281/zenodo.25221039](https://doi.org/10.5281/zenodo.25221039)
- Evaluation protocol and metrics: [docs/protocol.md](https://github.com/UAIRI/SPOF-Bench/blob/main/docs/protocol.md)
- Leaderboard submission guide: [docs/submission_guide.md](https://github.com/UAIRI/SPOF-Bench/blob/main/docs/submission_guide.md)

---

## Leaderboard

The primary `Core v0.7.0 Base-64` split pairs 64 frozen games across 1-hop and 2-hop dependency graphs, including Cold Takeover scenarios where models inherit active contracts with no handoff notes. All 23 verified models (11 tool-calling LLMs and 12 System-1 decision models) run under the same per-round probing budget (`4` checks on 1-hop, `5` on 2-hop) and pass exact `0.0000` offline replay verification. We will continue updating this leaderboard to cover newly released frontier models.

[![SPOF-Bench v0.7.0 Core Base-64 Leaderboard](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

*Compare net-gain bars across 1-hop, 2-hop, and Cold Takeover splits. Full 23-model metrics, paired statistical tests, and round replays are available at [spof-bench.uairi.org](https://spof-bench.uairi.org/).*

---

## Key Findings

Frontier reasoning models take the top three spots under the matched probing budget. Gemini 4 Neon leads all 23 models because it continues checking active contracts after signing, catching silent relay shifts in 2-hop games where other models lose ground. Claude Opus 5.5 places second using far fewer output tokens and leads on Cold Takeover, though its score drops on 2-hop chains.

Single-pass System-1 decision models close much of the gap without chain-of-thought generation. Running in interactive mode under the same check budget, Perplexity Decider V1.2 nearly matches third-place Qwen4-Max at over a hundred times lower cost than Gemini 4 Neon, and Clef 2 outperforms more than half of all tool-calling LLMs. Dumping every disclosure into context does not always help: on 2-hop games, five of the twelve decision models score higher under budgeted probing than in full-context ablations, where extra context distracts the model and encourages over-hedging.

Pre-signing detection alone does not protect portfolio wealth. Several models screen candidate vendors well yet fail to cut losses once active contracts degrade. When models start mid-stream with no handoff notes in the exploratory Cold Takeover split (`n = 4` D3 games), only five of the 23 models finish positive.

| Model | Track | Net Gain | Cost / Footprint | Highlight |
| :--- | :--- | :--- | :--- | :--- |
| Gemini 4 Neon (Med) | LLM (#1) | `+$525.3k` | Frontier reasoning | Near-zero 2-hop drop; leads silent-switch re-probing (`81.6%`) |
| Claude Opus 5.5 (Med) | LLM (#2) | `+$419.2k` | `1.06M` output tokens | Leads true-dual capture (`95.5%`) and Cold Takeover (`+$155.1k`) |
| Qwen4-Max | LLM (#3) | `+$386.3k` | Mid-tier reasoning | Strong active loss-cutting (`42.0%`) |
| Perplexity Decider V1.2 | System-1 (Interactive) | `+$385.7k` | `$0.37` / 64 games | Leads backup selectivity (`+69.8pp`) with no chain of thought |
| Clef 2 | System-1 (Interactive) | `+$355.0k` | Single-pass System-1 | Beats over half of all tool-calling LLMs |
| Meta Muse Ember 1.1 | LLM (#7) | `+$343.4k` | Free tier | Leads active loss-cut recall (`47.7%`); #2 on Cold Takeover |
| GPT-6.3-Astra (Med) | LLM (#9) | `+$306.5k` | Lowest LLM token spend | Highest loss-cut precision (`88.0%`), but aggressive intake hurts wealth |

See the preprint and [spof-bench.uairi.org](https://spof-bench.uairi.org/) for full 23-model tables, Information Rent comparisons (`Decision Models · Full-Ctx (12)` tab), and perturbation checks.

---

## Quickstart

### Install

Frozen `v0.7.x` packs (`core`, `core_stress`, `mini`, `clean4t0`) ship inside the PyPI wheel, so you can run an offline smoke test right after installing.

```bash
pip install spof-bench
# Optional: include UK AISI Inspect AI integration
pip install "spof-bench[inspect]"

# Zero-cost offline smoke test using the bundled mini pack
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

For local development from source:

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

Use `spof_bench` as the canonical Python API and Inspect AI namespace (`spof_bench/spofbench_*`).

### Run an Evaluation

Set the API key for your provider before running live evaluations.

| Provider | Environment Variable |
| :--- | :--- |
| OpenAI / OpenAI-compatible | `OPENAI_API_KEY` |
| OpenRouter (LLMs & Decisions API) | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev (Decision Models) | `TYPESAFE_API_KEY` |

#### Option A: Inspect AI (Recommended for LLMs)

Writes replayable `.eval` logs under `logs/` by default.

```bash
# Fast 12-game smoke test
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# Full 64-game primary leaderboard run
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model

# Hardened 168-item Core Stress v0.7.2 companion pack
inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
```

#### Option B: Native CLI

Supports OpenAI-compatible APIs (OpenAI, OpenRouter, DeepSeek, DashScope, vLLM, Ollama, SGLang), Anthropic, and Google Gemini. Outputs and `.ckpt.jsonl` checkpoints save under `logs/` so interrupted runs can resume.

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8

# Resume the newest interrupted run under logs/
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

#### Option C: Decision Models (System-1)

`spof-bench-dm` (adapter in [src/spof_bench/decision_model.py](https://github.com/UAIRI/SPOF-Bench/blob/main/src/spof_bench/decision_model.py)) evaluates non-autoregressive decision models over OpenRouter Decisions (`/api/alpha/decisions`) and TypeSafe Jev (`/v1/systemone`). Pass `--interactive` for the primary matched-budget protocol, omit it for the full-context ablation, or pass `--mode belief_optimizer` to probe risk calibration directly.

```bash
# OpenRouter Decisions API (requires OPENROUTER_API_KEY): Matched-Budget Interactive Mode
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive \
  --pack core --groups base --workers 8 \
  --continue-on-error

# Resume the newest interrupted Decision Model run under logs/
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive --pack core --groups base --resume

# TypeSafe Jev System One API (requires TYPESAFE_API_KEY): Matched-Budget Interactive Mode
spof-bench-dm \
  --provider jev --model jev-latest \
  --interactive \
  --pack core --groups base --workers 8
```

### Verify Replay Parity and Compare Runs

Before submitting any run, verify exact `0.0000` replay parity and export a compact submission file (~300 KB) with `spof-bench-verify`. Do not commit raw transcripts or `.ckpt.jsonl` files to git.

```bash
# Native CLI or Decision Model JSON log
spof-bench-verify \
  --pack core \
  --eval logs/<run>/eval_<run>.json \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json

# Inspect AI .eval log (--export-submission populates profile from replay)
spof-bench-verify \
  --pack core \
  --eval logs/<run>.eval \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json
```

Use `spof-bench-report` to summarize saved runs or compare a candidate against baselines.

```bash
# Print a Markdown summary table (use --output-format table|json for ASCII/JSON)
spof-bench-report summary \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json

# Paired statistical diff against one or more baselines
spof-bench-report diff \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json \
  results/submissions/qwen4-max.submission.json
```

### Query Standardized Results (Every Eval Ever)

SPOF-Bench v0.7.0 matched-budget results are indexed in the EvalEval Coalition's [Every Eval Ever Datastore (`evaleval/EEE_datastore`)](https://huggingface.co/datasets/evaleval/EEE_datastore). Query the flattened Parquet preview in one line with Hugging Face `datasets` or DuckDB (the full canonical 21-model v0.7.0 JSON records live under `data/spof-bench/`, while the latest 23-model leaderboard and frozen packs are mirrored in [UAIRI/SPOF-Bench](https://huggingface.co/datasets/UAIRI/SPOF-Bench)):

```python
# Hugging Face datasets (100-row Parquet preview)
from datasets import load_dataset
ds = load_dataset("evaleval/EEE_datastore", "spof-bench", split="sample")

# DuckDB (zero-download SQL query over hf://)
import duckdb
duckdb.sql("SELECT model_id, CAST(score AS DOUBLE) AS net_gain_k FROM 'hf://datasets/evaleval/EEE_datastore/viewer_parquets/spof-bench/dataset.parquet' WHERE evaluation_name='spof-bench.core_v07.base64' AND metric_id='spof-bench.net_gain_usd_k' ORDER BY net_gain_k DESC").show()
```

---

## Frozen Benchmark Packs

| Split | File Path | Games | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 200 total (**64 Base primary**) | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Core Stress v0.7.2** | `artifacts/forkbench_core_stress_v0.7.2.json` | 168 counterfactual stress & KPI items | `9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 42 total (**12 Base smoke**) | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 Control** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

The `v0.7.x` packs are frozen under IT availability framing (`Skin A`) so all leaderboard runs remain permanently replayable. Use `--pack core_stress --groups all` for counterfactual stress, saboteur, and KPI evaluation. Planned `v0.8` updates, including physical supply-chain packs (`Skin B`), correlated failure topologies, and decoupled multi-period CRN valuation, will ship as a separate versioned pack series.

---

## Repository Structure

```text
SPOF-Bench/
├── .github/                      # CI workflow, Leaderboard PR template, Held-Out issue template
├── artifacts/                    # Frozen v0.7.0 public packs and automated pack-integrity audit
├── docs/                         # Evaluation protocol & submission guide
├── results/                      # Verified v0.7.0 23-model leaderboard JSON + CI-replayable submissions/
├── scripts/                      # Pack generator, thin CLI compatibility wrappers (eval_model/run_decision_model/verify_replay), submission ingestion, site builder
├── site/                         # Bilingual website (Cloudflare: spof-bench.uairi.org)
├── src/spof_bench/               # Canonical package: simulator, runoff valuation, renderer, harness, Inspect AI, verifier & DM adapters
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

See [docs/submission_guide.md](https://github.com/UAIRI/SPOF-Bench/blob/main/docs/submission_guide.md) and [CONTRIBUTING.md](https://github.com/UAIRI/SPOF-Bench/blob/main/CONTRIBUTING.md) for full instructions.

1. Public Track (CI Replay-Verified PR): Run `core` with `--groups base` using `spof-bench`, `spof-bench-dm --interactive`, or Inspect AI. Run `spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json` (or `--eval logs/<run>.eval` for Inspect AI) to verify `0.0000` parity and clean privacy checks, then open a pull request with that submission file.
2. Held-Out Private Split (Planned for v0.8 · Waitlist): Pluggable disjoint-vocabulary private held-out packs and the **Held-Out Verified** badge are planned for `v0.8` (not yet live in `v0.7`; see [docs/protocol.md](https://github.com/UAIRI/SPOF-Bench/blob/main/docs/protocol.md)). Open an issue using the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) template to join the v0.8 waitlist.

---

## Cited By

External articles, papers, and references citing SPOF-Bench ([spof-bench.uairi.org/cited-by](https://spof-bench.uairi.org/cited-by) · [docs/citations.md](https://github.com/UAIRI/SPOF-Bench/blob/main/docs/citations.md)):

- 2026-12-24 · Benchmark Almanac: [SPOF-Bench v0.7 leaderboard and scores](https://www.benchmarkalmanac.com/benchmarks/spof-bench-v0-7/)
- 2026-12-15 · Bitwidth: [The Qwen4-35B-A3B Fine-Tune Wave](https://bitwidth.ai/articles/the-qwen4-35b-a3b-fine-tune-wave)

---

## Citation

```bibtex
@misc{zhu2026spofbench,
  title        = {SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models},
  author       = {Zhu, Zidan},
  organization = {Universal Artificial Intelligence Research Institute Inc},
  year         = {2026},
  month        = dec,
  eprint       = {2612.46406},
  archivePrefix= {arXiv},
  primaryClass = {cs.CL},
  doi          = {10.5281/zenodo.25221039},
  url          = {https://arxiv.org/abs/2612.46406},
  note         = {arXiv:2612.46406 (DOI: 10.48550/arXiv.2612.46406) and Zenodo Concept DOI https://doi.org/10.5281/zenodo.25221039; v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, deterministic replay suite, and interactive leaderboard at https://spof-bench.uairi.org/}
}
```
