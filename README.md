# SPOF-Bench (v0.7.0)

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [Français](README.fr.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/forkbench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/forkbench/decision_model.py)

**SPOF-Bench** is an eight-round **simulated-operations AI benchmark** maintained by [UAIRI](https://uairi.org/) for evaluating how **tool-calling LLM agents** and **System-1 decision models** detect and manage hidden single points of failure (SPOFs).

Two third-party vendors presented as mutual backups may depend on the same upstream provider, causing one outage to take down both paths at once. Unlike post-incident debugging benchmarks, SPOF-Bench requires models to verify vendor dependencies under a fixed inspection budget before signing, re-assess active contracts as upstream health degrades or relays silently migrate, and trade off adding backup, exiting early, and holding active exposure.

- **Interactive Leaderboard, 3D Topology Lab, 60s Playable Round & Case Replays:** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **Evaluation Protocol & Metrics:** [docs/protocol.md](docs/protocol.md)
- **Leaderboard Submission Guide:** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 Leaderboard (11 Verified Models)

Primary split: **64 paired frozen games** (`32` 1-Hop D2 + `32` 2-Hop D3, including `4` no-handoff Cold Takeover games; `8` operating rounds each; `30` degree-symmetric synthetic vendors over `10` hidden Markov cores; fixed-liquidation `1,500`-path paired Monte Carlo runoff valuation). Every evaluated entry passes deterministic offline replay verification (`max |ΔV_live − ΔV_replay| == 0.0000`), and across all `23` scoring-parameter perturbations the 11-model ranking holds `min Spearman ρ = 0.9909` (`17/23` exact order; `#1 Gemini 4 Neon (Med)` and ranks `#4–#11` are 100% invariant across all 23 regimes, while the only swaps occur between the statistically tied `#2/#3` pair `Qwen4-Max` vs `Clef 2`, $p = 0.908$).

[![SPOF-Bench v0.7.0 Core Base-64 Leaderboard](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **Full interactive leaderboard, split filters (`All / 1-Hop / 2-Hop / Cold`), 3D Topology Lab, 60s playable round, and round-by-round case replays:**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## Decision Model Evaluation Protocol (System-1)

Non-autoregressive **System-1 decision models** (`Clef 2`, `Clef Flash`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`) score typed closed-set schemas in a single forward pass (~100–800 ms latency, `$0.20–$1.58` per 64-game run) without chain-of-thought generation.

SPOF-Bench ships a vendor-neutral adapter ([src/forkbench/decision_model.py](src/forkbench/decision_model.py)) and installed CLI runner (`spof-bench-dm`, with a compatibility wrapper at [scripts/run_decision_model.py](scripts/run_decision_model.py)) supporting both **OpenRouter Decisions API** (`/api/alpha/decisions`) and **TypeSafe Jev** (`/v1/systemone`) under two protocols:

- **Official Scoreboard Protocol (`Mode A · Full-Context Direct Action Head`, default):** Each round, the model sees the full period state plus all vendor disclosures and relay specs and directly answers closed-set choices (`next_posture`, per-candidate `reject / accept / accept_with_redundancy`, per-active-contract `keep / mitigate / early_exit`) with zero external solvers or heuristics.
- **Diagnostic Calibration Probe (`Mode B · Belief Optimizer`, `--mode belief_optimizer`):** Queries binary risk probabilities (`p_fake`, `p_deg`) interactively or in full-context to separate zero-CoT multi-hop graph perception (AUROC) from rare-event economic calibration (ECE).

### Key Empirical Findings

1. **`Gemini 4 Neon (Med)` sets a new #1 across every core axis with near-zero 2-hop decay.** At Medium reasoning effort, `Gemini 4 Neon` reaches `+$525.3k ± 61.7k` (`110.2%` of FullRef; `+$139.0k` over `Qwen4-Max`, $p_{\mathrm{Holm}} = 0.0025$; `+$143.3k` over `Clef 2`, $p_{\mathrm{Holm}} = 0.0032$), while also leading Backup Selectivity (`+58.0pp`), Active Loss-Cut Recall (`46.2%`, `36` exits / `256` backups), Silent-Switch Re-Probing (`81.6%`), and Cold Takeover (`+$111.3k`). Directing `97.2%` of checks to primary filings, it drops only `-$17.3k` from 1-Hop (`+$534.0k`) to 2-Hop (`+$516.7k`), beating `Qwen4-Max` by `+$172.9k` ($p = 0.0156$) and `Clef 2` by `+$301.5k` ($p = 8.3 \times 10^{-5}$) on 2-Hop.
2. **Risk recognition and portfolio execution dissociate across the rest of the field.** `DeepSeek-V4.1-Flash-1017 (isoquant)` ranks second in Backup Selectivity (`+50.1pp`) with only `7.4%` active loss-cutting, trailing `Qwen4-Max` (`+$386.3k`, `42.0%` active loss-cutting across `76` early exits and `186` backups). In Game #38 (`CORE_V07_038_D3_BASE`), both `Qwen4-Max` and `GLM-5.4` trace the shared root (`Fjord-Ledger-Store`) in Round 11, yet after Round 15 failure `Qwen4-Max` clears exposed contracts (`+$781.5k`) while `GLM-5.4` executes zero interventions (`+$199.1k`).
3. **Cold Takeover separates proactive risk throttling.** Across the 4 no-handoff Cold Takeover games, only `Gemini 4 Neon` (`+$111.3k`) and `GLM-5.4` (`+$12.5k`) finish positive out of 11 models. `GLM-5.4` flips ahead of `Qwen4-Max` (`-$53.7k`) by switching immediately to `strict` intake in Round 1 (`+$121.8k` on Game #51 vs `Qwen4-Max -$517.3k`).
4. **1-Hop vs. 2-Hop crossover for System-1 `Clef 2` (`+$382.0k` at `$1.58`) and generational sensitivity.** Without chain of thought, `Clef 2` solves System-1 over-hedging (`76.9%` active loss-cut precision, `90/117`, vs. `14.1%` for `Clef Flash` and `18.1%` for `Jev-1.14.0`), leaping `+$286.7k` over `Clef Flash` ($p = 9.4 \times 10^{-9}$, `55/64` wins) and taking #1 on 1-Hop (`+$548.9k`, beating `Qwen4-Max` by `+$120.0k`, $p = 0.024$) under full disclosure context. Yet on 2-Hop (`vendor → relay → root`), `Clef 2` drops `-$333.7k` to `+$215.2k` (active recall falls 7× from `60.0%` to `8.4%`). Open-weight 9B `Clef Flash` (`+$95.3k`, `$0.20`) still beats non-reasoning `Qwen-Max` by `+$116.1k` ($p_{\mathrm{Holm}} = 0.0071$, `44/64` wins), and SPOF-Bench resolves a single minor upgrade (`Jev-1.13.0 → 1.14.0`) at `+$115.5 ± 20.2k` ($t = 5.71, p = 3.2 \times 10^{-7}$, `49/64` wins), where Mode B probing isolates `0.9996 / 0.9964` probed AUROC (`0.5038` unprobed) vs `ECE = 0.1572` low-base-rate inflation (`708` false-positive hedges).

---

## Quickstart

### 1. Install (10-Second Quickstart)

Frozen `v0.7.0` benchmark packs (`core`, `mini`, `clean4t0`) are bundled directly inside the PyPI wheel:

```bash
pip install spof-bench
# Optional: include UK AISI Inspect AI integration
pip install "spof-bench[inspect]"

# Zero-cost offline smoke test (auto-saves JSON log + pack/config-scoped sibling .ckpt.jsonl under artifacts/)
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2
# Add --no-checkpoint / --no-save-transcripts for ephemeral smoke tests or smaller logs
```

Or install from source for development:

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

> **Package Namespace Note:** The internal Python package retains the `forkbench` namespace so frozen v0.7.0 pack SHA-256 hashes and saved replay trajectories remain 100% deterministically reproducible.

### 2. Run Evaluation

#### Option A — UK AISI Inspect AI (Tool-Calling LLMs, Recommended)

```bash
# Fast 12-game smoke test
inspect eval forkbench/spofbench_mini_v07 --model openai/your-model

# Full 64-game primary leaderboard run (saves replayable transcripts by default)
inspect eval forkbench/spofbench_core_v07 --model openai/your-model
# Equivalent alias: inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
```

#### Option B — Native CLI (Tool-Calling LLMs with Resumable Checkpoints)

Supports OpenAI-compatible APIs (OpenAI, OpenRouter, DeepSeek, DashScope, etc.), Anthropic, and Google Gemini. By default, `spof-bench` saves a deterministic JSON log under `artifacts/`, writes a resumable pack/config-scoped sibling checkpoint (`.ckpt.jsonl`), fails fast on worker errors (canceling queued pool futures while preserving completed checkpoint items), and records full transcripts so every default run passes `spof-bench-verify`:

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8
```

Explicit `--out`, `--checkpoint`, and `--save-transcripts` flags remain supported; pass `--no-save-transcripts` for smaller logs (compact `action_bundles` are recorded instead for offline replay), `--no-checkpoint` for ephemeral smoke tests, or `--continue-on-error` to isolate per-item worker failures instead of failing fast.

#### Option C — Decision Model Protocol (System-1 Models)

Runs any supported System-1 decision model under the standardized **Mode A Full-Context Closed-Set Policy** (`~$0.20` for 64 games). Like `spof-bench`, `spof-bench-dm` (and `scripts/run_decision_model.py`) auto-saves outputs under `artifacts/`, writes a pack/config-scoped sibling `.ckpt.jsonl` checkpoint, and saves full transcripts by default (with `--no-save-transcripts`, `--no-checkpoint`, and `--continue-on-error` flags):

```bash
# OpenRouter Decisions API (e.g., cloudflare/clef-2, cloudflare/clef-flash, microsoft/microsoft-decision-1.1)
export OPENROUTER_API_KEY="sk-or-..."
spof-bench-dm \
  --provider openrouter --model cloudflare/clef-2 \
  --pack core --groups base --workers 8

# TypeSafe Jev System One API (e.g., jev-latest, jev-1.13.0)
export TYPESAFE_API_KEY="..."
spof-bench-dm \
  --provider jev --model jev-latest \
  --pack core --groups base --workers 8
```

### 3. Verify Deterministic Offline Replay Parity

Before submitting any LLM, Inspect AI, or Decision Model result to the leaderboard, confirm exact `0.0000` valuation parity against the frozen pack and export a compact CI-replayable submission (~300 KB):

```bash
spof-bench-verify \
  --pack core \
  --eval artifacts/eval_openai_your-model.json \
  --tol 1e-4 \
  --export-submission results/submissions/your-model.submission.json
```

---

## Frozen v0.7.0 Benchmark Packs

| Split | File Path | Games | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 200 total (**64 Base primary**) | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 42 total (**12 Base smoke**) | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 Control** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

---

## Repository Structure

```text
SPOF-Bench/
├── .github/                      # CI workflow, Leaderboard PR template, Held-Out issue template
├── artifacts/                    # Frozen v0.7.0 public packs and automated pack-integrity audit
├── docs/                         # Evaluation protocol & submission guide
├── results/                      # Verified v0.7.0 11-model leaderboard JSON + CI-replayable submissions/
├── scripts/                      # Pack generator, thin CLI compatibility wrappers (eval_model/run_decision_model/verify_replay), submission ingestion, site builder
├── site/                         # Bilingual website (Cloudflare: spof-bench.uairi.org)
├── src/forkbench/                # Simulator, runoff valuation, renderer, harness, Inspect AI, verifier & DM adapters
├── src/spof_bench/               # Public namespace shim & Inspect AI task registry alias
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

1. **Public Track (CI Replay-Verified PR):** Run `core` (`--groups base`, 64 games) using `spof-bench`, `spof-bench-dm`, or Inspect AI, run `spof-bench-verify --pack core --eval eval_out.json --export-submission results/submissions/<model>.submission.json` to confirm `0.0000` parity, and open a Pull Request committing that compact submission file (CI replays it automatically).
2. **Held-Out Private Split:** Open an issue using the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) template for contamination-free server-side verification on undisclosed vendor vocabularies and seeds (`50,000–59,999`).

---

## Citation

```bibtex
@misc{spofbench2026uairi,
  title        = {SPOF-Bench: Eight-Round Simulated-Operations AI Benchmark for Detecting and Managing Hidden Single Points of Failure},
  author       = {Universal Artificial Intelligence Research Institute (UAIRI)},
  organization = {UAIRI},
  year         = {2026},
  note         = {v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, and deterministic replay suite},
  url          = {https://spof-bench.uairi.org/}
}
```
